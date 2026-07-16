
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import config
from app.ocr_engine import OCREngine
from app.question_parser import QuestionParser, QuestionParserError
from app.chatbot import VocabChatbot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ai-service")

app = FastAPI(
    title="E-Learning AI Service",
    description="OCR + Question parsing for Japanese E-Learning platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ocr_engine: Optional[OCREngine] = None
_chatbot: Optional[VocabChatbot] = None

def get_ocr_engine() -> OCREngine:
    global _ocr_engine
    if _ocr_engine is None:
        logger.info("Initializing OCR engine...")
        _ocr_engine = OCREngine(use_gpu=config.USE_GPU)
    return _ocr_engine

def get_chatbot() -> VocabChatbot:
    global _chatbot
    if _chatbot is None:
        logger.info("Initializing Vocab Chatbot...")
        _chatbot = VocabChatbot()
    return _chatbot

class QuestionResponse(BaseModel):
    type: str = "unknown"
    stem: str = ""
    choices: List[str] = Field(default_factory=list)
    correct_answer: Optional[str] = None
    explanation: Optional[str] = None
    difficulty: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    needs_review: bool = True
    warnings: List[str] = Field(default_factory=list)

class ExtractQuestionsResponse(BaseModel):
    success: bool = True
    questions: List[QuestionResponse] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

class OCRRawResponse(BaseModel):
    success: bool = True
    plain_text: str = ""
    lines: List[Dict[str, Any]] = Field(default_factory=list)
    corrections: List[Dict[str, Any]] = Field(default_factory=list)
    box_count: int = 0
    line_count: int = 0
    timing_ms: float = 0.0

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None

class ChatResponseModel(BaseModel):
    response_type: str = "plain_text"
    text: str = ""
    intent: str = ""
    meaning_vi: Optional[str] = None
    word: Optional[Dict[str, Any]] = None
    vocab_data: List[Dict[str, Any]] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
    timing: Dict[str, float] = Field(default_factory=dict)

class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "ai-service"
    ocr_engine_loaded: bool = False
    chatbot_loaded: bool = False
    gpu_enabled: bool = config.USE_GPU

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
MAX_FILE_SIZE = 20 * 1024 * 1024  

async def read_image_from_upload(file: UploadFile) -> np.ndarray:
    
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {ALLOWED_EXTENSIONS}",
        )

    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large ({len(contents)} bytes). Max: {MAX_FILE_SIZE} bytes.",
        )

    if not contents:
        raise HTTPException(status_code=400, detail="Empty file.")

    import cv2
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode image file.")

    return img

@app.get("/health", response_model=HealthResponse)
async def health_check():
    
    return HealthResponse(
        status="ok",
        ocr_engine_loaded=_ocr_engine is not None,
        chatbot_loaded=_chatbot is not None,
        gpu_enabled=config.USE_GPU,
    )

@app.post("/api/ocr/extract-questions", response_model=ExtractQuestionsResponse)
async def extract_questions(
    file: UploadFile = File(..., description="Image file containing exam questions"),
    enhance: bool = Query(False, description="Apply contrast enhancement (CLAHE)"),
    denoise: bool = Query(False, description="Apply denoising filter"),
):
    t_start = time.perf_counter()

    img = await read_image_from_upload(file)

    engine = get_ocr_engine()
    t_ocr_start = time.perf_counter()

    ocr_result = engine.process(
        img,
        enhance_contrast=enhance,
        denoise=denoise,
    )

    t_ocr_end = time.perf_counter()
    ocr_ms = round((t_ocr_end - t_ocr_start) * 1000, 1)

    t_parse_start = time.perf_counter()

    parser = QuestionParser()

    try:
        draft = parser.parse_ocr_result(ocr_result)
    except QuestionParserError as exc:
        raise HTTPException(status_code=500, detail=f"Question parsing failed: {exc}")

    t_parse_end = time.perf_counter()
    parse_ms = round((t_parse_end - t_parse_start) * 1000, 1)
    total_ms = round((t_parse_end - t_start) * 1000, 1)

    draft_dict = draft.model_dump() if hasattr(draft, "model_dump") else draft.dict()

    questions = [QuestionResponse(**q) for q in draft_dict["questions"]]

    metadata = {
        "ocr_timing_ms": ocr_ms,
        "parse_timing_ms": parse_ms,
        "total_timing_ms": total_ms,
        "ocr_box_count": len(ocr_result["boxes"]),
        "ocr_line_count": len(ocr_result["lines"]),
        "image_shape": list(ocr_result["image_shape"]),
        "ocr_corrections": ocr_result.get("corrections", []),
        "mode": "rule_based_only",
        "rule_parse_timing_ms": parser.last_timing_ms.get("rule_parse_ms", 0.0),
    }

    return ExtractQuestionsResponse(
        success=True,
        questions=questions,
        warnings=draft_dict.get("warnings", []),
        metadata=metadata,
    )

@app.post("/api/ocr/raw", response_model=OCRRawResponse)
async def ocr_raw(
    file: UploadFile = File(..., description="Image file to OCR"),
    enhance: bool = Query(False, description="Apply contrast enhancement (CLAHE)"),
    denoise: bool = Query(False, description="Apply denoising filter"),
):
    img = await read_image_from_upload(file)

    engine = get_ocr_engine()
    ocr_result = engine.process(
        img,
        enhance_contrast=enhance,
        denoise=denoise,
    )

    lines_data = []
    for line in ocr_result["lines"]:
        lines_data.append(line.to_dict())

    return OCRRawResponse(
        success=True,
        plain_text=ocr_result["plain_text"],
        lines=lines_data,
        corrections=ocr_result.get("corrections", []),
        box_count=len(ocr_result["boxes"]),
        line_count=len(ocr_result["lines"]),
        timing_ms=ocr_result["timing_ms"],
    )

@app.post("/api/chat", response_model=ChatResponseModel)
async def chat(
    request: ChatRequest,
):
    request_id = uuid4().hex[:12]
    logger.info(
        "[chat:%s] request received | conversation_id=%s | message=%s",
        request_id,
        request.conversation_id,
        request.message,
    )

    if not request.message.strip():
        logger.warning("[chat:%s] rejected empty message", request_id)
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        chatbot = get_chatbot()
        result = chatbot.chat(
            message=request.message,
            conversation_id=request.conversation_id,
            trace_id=request_id,
        )
        response = ChatResponseModel(**result.to_dict())
        response_payload = response.model_dump() if hasattr(response, "model_dump") else response.dict()
        logger.info("[chat:%s] response sent | payload=%s", request_id, response_payload)
        return response
    except FileNotFoundError as exc:
        logger.error("[chat:%s] vocab database not ready: %s", request_id, exc)
        raise HTTPException(
            status_code=503,
            detail=f"Vocab database not ready: {exc}. Run: python build_vocab_db.py",
        )
    except Exception as exc:
        logger.error("[chat:%s] Chat error: %s", request_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chat error: {exc}")

@app.on_event("startup")
async def startup_event():
    logger.info("=" * 50)
    logger.info("E-Learning AI Service starting...")
    logger.info("GPU enabled: %s", config.USE_GPU)
    logger.info("Detection model: %s", config.DET_MODEL_DIR)
    logger.info("Recognition model: %s", config.REC_MODEL_DIR)
    logger.info("Vocab DB: %s", config.VOCAB_DB_PATH)
    logger.info("=" * 50)
