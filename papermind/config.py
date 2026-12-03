"""Settings from environment / .env. Nothing else lives here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()


def _model_chain(name: str, defaults: list[str]) -> list[str]:
    return [model.strip() for model in os.getenv(name, "").split(",") if model.strip()] or defaults


# First available model with quota left wins.
GEN_MODELS = _model_chain("GEMINI_GEN_MODELS", ["gemini-3.5-flash", "gemini-3.5-flash-lite"])
BULK_MODELS = _model_chain("GEMINI_BULK_MODELS", ["gemini-3.5-flash-lite", "gemini-3.5-flash"])
GEMINI_MODEL = GEN_MODELS[0]
DB_PATH = Path(os.getenv("PAPERMIND_DB", ROOT / "data" / "papermind.db"))
DATA_DIR = Path(__file__).resolve().parent / "data"
SYLLABUS_DIR = DATA_DIR / "syllabus"
MODEL_PATH = ROOT / "data" / "topic_model.joblib"
