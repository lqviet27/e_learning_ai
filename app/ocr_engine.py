from __future__ import annotations

import time
import logging
from pathlib import Path
from typing import Union, Optional, List, Dict, Any

import cv2
import numpy as np

import config
from app.preprocessor import load_and_preprocess
from app.layout import OCRBox, TextLine, sort_reading_order, boxes_to_plain_text

logger = logging.getLogger(__name__)

def _elapsed_ms(start: float, end: float) -> float:
    
    return round((end - start) * 1000, 1)

class OCREngine:

    def __init__(
        self,
        det_model_dir: Optional[str] = None,
        rec_model_dir: Optional[str] = None,
        lang: str = config.OCR_LANG,
        use_gpu: bool = config.USE_GPU,
        show_log: bool = config.SHOW_LOG,
    ):
        self._det_model_dir = det_model_dir or config.DET_MODEL_DIR
        self._rec_model_dir = rec_model_dir or config.REC_MODEL_DIR
        self._lang = lang
        self._use_gpu = use_gpu
        self._show_log = show_log
        self._ocr = None       
        self._det_model = None  

    def _ensure_loaded(self):
        
        if self._ocr is not None:
            return

        logger.info("Initialising PaddleOCR 3.x engine …")
        logger.info("  text_detection_model_dir : %s", self._det_model_dir)
        logger.info("  lang                     : %s", self._lang)
        logger.info("  device                   : %s", "gpu:0" if self._use_gpu else "cpu")

        from paddleocr import PaddleOCR

        kwargs: Dict[str, Any] = dict(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="gpu:0" if self._use_gpu else "cpu",
            enable_mkldnn=False,
            det_db_unclip_ratio=1.6,
        )
        if self._det_model_dir:
            kwargs["text_detection_model_dir"] = self._det_model_dir
        if self._rec_model_dir:
            kwargs["text_recognition_model_dir"] = self._rec_model_dir

        if not self._use_gpu:
            kwargs["device"] = "cpu"

        self._ocr = PaddleOCR(**kwargs)
        logger.info("PaddleOCR engine ready.")

    def _ensure_det_loaded(self):
        
        if self._det_model is not None:
            return

        logger.info("Initialising PaddleOCR TextDetection model …")
        from paddleocr import TextDetection

        kwargs: Dict[str, Any] = dict(
            device="gpu:0" if self._use_gpu else "cpu",
            enable_mkldnn=False,
        )
        if self._det_model_dir:
            kwargs["model_dir"] = self._det_model_dir
        if not self._use_gpu:
            kwargs["device"] = "cpu"

        self._det_model = TextDetection(**kwargs)
        logger.info("TextDetection model ready.")

    def process(
        self,
        source: Union[str, Path, np.ndarray],
        enhance_contrast: bool = False,
        denoise: bool = False,
    ) -> Dict[str, Any]:
        self._ensure_loaded()

        t0 = time.perf_counter()

        img = load_and_preprocess(source, enhance_contrast=enhance_contrast, denoise=denoise)
        t1 = time.perf_counter()

        results = list(self._ocr.predict(input=img))
        t2 = time.perf_counter()

        boxes = self._parse_results(results)

        lines = sort_reading_order(boxes)
        plain_text = boxes_to_plain_text(lines)
        t3 = time.perf_counter()

        result: Dict[str, Any] = {
            "boxes": boxes,
            "lines": lines,
            "plain_text": plain_text,
            "image_shape": img.shape,
        }
        t4 = time.perf_counter()

        detail = {
            "total_ms": _elapsed_ms(t0, t4),
            "preprocess_ms": _elapsed_ms(t0, t1),
            "paddle_predict_ms": _elapsed_ms(t1, t2),
            "layout_ms": _elapsed_ms(t2, t3),
            "postprocess_ms": _elapsed_ms(t3, t4),
        }
        result["timing_ms"] = detail["total_ms"]
        result["timing_detail_ms"] = detail

        logger.info(
            "OCR — thời gian (ms): tổng=%.1f | tiền xử lý=%.1f | "
            "Paddle predict (det+rec)=%.1f | layout=%.1f | hậu xử lý=%.1f",
            detail["total_ms"],
            detail["preprocess_ms"],
            detail["paddle_predict_ms"],
            detail["layout_ms"],
            detail["postprocess_ms"],
        )
        return result

    def detect_only(
        self,
        source: Union[str, Path, np.ndarray],
        enhance_contrast: bool = False,
        denoise: bool = False,
    ) -> Dict[str, Any]:
        self._ensure_det_loaded()

        t0 = time.perf_counter()
        img = load_and_preprocess(source, enhance_contrast=enhance_contrast, denoise=denoise)
        t1 = time.perf_counter()

        results = list(self._det_model.predict(input=img))
        t2 = time.perf_counter()

        polygons = []
        scores = []
        if results:
            for res in results:
                res_dict = res.json if hasattr(res, 'json') else res
                if isinstance(res_dict, dict) and 'res' in res_dict:
                    res_dict = res_dict['res']

                dt_polys = res_dict.get('dt_polys', [])
                dt_scores = res_dict.get('dt_scores', [])

                if hasattr(dt_polys, 'tolist'):
                    dt_polys = dt_polys.tolist()
                if hasattr(dt_scores, 'tolist'):
                    dt_scores = dt_scores.tolist()

                polygons.extend(dt_polys)
                scores.extend(dt_scores)

        detail = {
            "total_ms": _elapsed_ms(t0, t2),
            "preprocess_ms": _elapsed_ms(t0, t1),
            "detection_ms": _elapsed_ms(t1, t2),
        }
        out = {
            "polygons": polygons,
            "scores": scores,
            "count": len(polygons),
            "timing_ms": detail["total_ms"],
            "timing_detail_ms": detail,
            "image_shape": img.shape,
        }
        logger.info(
            "Detection-only — thời gian (ms): tổng=%.1f | tiền xử lý=%.1f | detection=%.1f",
            detail["total_ms"],
            detail["preprocess_ms"],
            detail["detection_ms"],
        )
        return out

    def _parse_results(self, results) -> List[OCRBox]:
        boxes: List[OCRBox] = []

        if not results:
            logger.warning("OCR returned empty results.")
            return boxes

        for res_obj in results:
            res_dict = res_obj.json if hasattr(res_obj, 'json') else res_obj
            if isinstance(res_dict, dict) and 'res' in res_dict:
                res_dict = res_dict['res']

            rec_texts = res_dict.get('rec_texts', [])
            rec_scores = res_dict.get('rec_scores', [])
            rec_polys = res_dict.get('rec_polys', res_dict.get('dt_polys', []))

            if hasattr(rec_scores, 'tolist'):
                rec_scores = rec_scores.tolist()
            if hasattr(rec_polys, 'tolist'):
                rec_polys = rec_polys.tolist()

            for i, text in enumerate(rec_texts):
                conf = rec_scores[i] if i < len(rec_scores) else 0.0

                polygon = rec_polys[i] if i < len(rec_polys) else [[0, 0]] * 4

                if isinstance(polygon, np.ndarray):
                    polygon = polygon.tolist()

                if conf < config.MIN_CONFIDENCE:
                    logger.debug("Skipping low-conf box: %.3f '%s'", conf, text)
                    continue

                if not text or not text.strip():
                    continue

                box = OCRBox(
                    polygon=polygon,
                    text=text,
                    confidence=conf,
                    low_confidence=(conf < config.LOW_CONFIDENCE_THRESHOLD),
                )
                boxes.append(box)

        return boxes

def draw_ocr_result(
    image: np.ndarray,
    boxes: List[OCRBox],
    lines: Optional[List[TextLine]] = None,
    output_path: Optional[str] = None,
) -> np.ndarray:
    vis = image.copy()

    box_line_map: Dict[int, int] = {}
    if lines:
        for line_idx, line in enumerate(lines):
            for box in line.boxes:
                box_line_map[id(box)] = line_idx

    for box in boxes:
        pts = np.array(box.polygon, dtype=np.int32)

        color = (0, 165, 255) if box.low_confidence else (0, 200, 0)

        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)

        line_idx = box_line_map.get(id(box), -1)
        label = f"L{line_idx} {box.confidence:.2f}"
        label_pos = (int(box.min_x), int(box.min_y) - 5)
        cv2.putText(vis, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, color, 1, cv2.LINE_AA)

    if output_path:
        cv2.imwrite(output_path, vis)
        logger.info("Saved visualisation to %s", output_path)

    return vis
