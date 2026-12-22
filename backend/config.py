from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PDF_PATH = BASE_DIR / "Problem 1 KLH_Document.pdf"
DATA_DIR = BASE_DIR / "data"
EXTRACTED_DIR = DATA_DIR / "extracted"
INDEX_DIR = DATA_DIR / "index"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
VISION_TABLES_PATH = EXTRACTED_DIR / "vision_tables.json"
PAGES_JSON_PATH = EXTRACTED_DIR / "pages.json"
FRONTEND_PAGES_DIR = BASE_DIR / "frontend" / "public" / "pages"

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")

LLM_MODELS = [
    m.strip()
    for m in os.getenv(
        "LLM_MODELS",
        "nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-3.5-lightning:free,recursive/flint-v1.1:free,z-ai/glm-5.3:free,google/gemma-4-31b-it:free,liquid/lfm-3-1.7b:free",
    ).split(",")
    if m.strip()
]

VISION_MODELS = [
    m.strip()
    for m in os.getenv(
        "VISION_MODELS",
        "google/gemma-4-31b-it:free,nvidia/nemotron-3.5-super-vl:free,google/gemma-4-26b-a4b-it:free",
    ).split(",")
    if m.strip()
]

TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "12"))
TOP_K_FINAL = int(os.getenv("TOP_K_FINAL", "7"))
RRF_K = int(os.getenv("RRF_K", "60"))
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.14"))

APP_SITE_URL = "http://localhost:5173"
APP_TITLE = "KLH Academic Rules Assistant"
