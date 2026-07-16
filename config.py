import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DET_MODEL_DIR = None

REC_MODEL_DIR = None

TEST_IMAGES_DIR = str(BASE_DIR / "test_images")

OCR_LANG = os.getenv("OCR_LANG", "japan")

USE_GPU = os.getenv("OCR_USE_GPU", "true").lower() == "true"

SHOW_LOG = os.getenv("OCR_SHOW_LOG", "false").lower() == "true"

USE_ANGLE_CLS = True

MAX_EDGE_LENGTH = 4000

MIN_EDGE_LENGTH = 640

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE = (8, 8)

LINE_MERGE_Y_THRESHOLD = 0.5

WORD_GAP_THRESHOLD = 1.5

MIN_CONFIDENCE = 0.5

LOW_CONFIDENCE_THRESHOLD = 0.5

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-v4-flash")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "180"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "1"))

LLM_TOP_P = float(os.getenv("LLM_TOP_P", "0.9"))
LLM_TOP_K = int(os.getenv("LLM_TOP_K", "40"))
LLM_REPEAT_PENALTY = float(os.getenv("LLM_REPEAT_PENALTY", "1.1"))
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "8192"))
LLM_NUM_PREDICT = int(os.getenv("LLM_NUM_PREDICT", "4096"))

SEGMENT_QUESTIONS = os.getenv("SEGMENT_QUESTIONS", "true").lower() == "true"

LLM_REVIEW_ENABLED = False

VOCAB_DB_PATH = str(BASE_DIR / "vocab.db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
EMBEDDING_CACHE_PATH = str(BASE_DIR / "vocab_embeddings.npy")
EMBEDDING_ID_MAP_PATH = str(BASE_DIR / "vocab_id_map.npy")
CHAT_MAX_HISTORY = int(os.getenv("CHAT_MAX_HISTORY", "5"))
CHAT_MAX_RESULTS = int(os.getenv("CHAT_MAX_RESULTS", "10"))
FUZZY_MATCH_CUTOFF = float(os.getenv("FUZZY_MATCH_CUTOFF", "0.6"))
FUZZY_MAX_MATCHES = int(os.getenv("FUZZY_MAX_MATCHES", "10"))

TFIDF_MATRIX_PATH = str(BASE_DIR / "tfidf_matrix.npz")
TFIDF_ID_MAP_PATH = str(BASE_DIR / "tfidf_id_map.npy")
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.8
TFIDF_TOP_K = int(os.getenv("TFIDF_TOP_K", "5"))
