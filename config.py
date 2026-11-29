
"""Gemini-only LLM configuration, plus the existing project settings."""

import os
from dotenv import load_dotenv

load_dotenv()


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# --- Gemini LLM ---------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite").strip()
GEMINI_FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", GEMINI_MODEL).strip()

MODELS = {
    "gemini": {
        "label": "Gemini",
        "provider": "gemini",
        "model": GEMINI_MODEL,
        "price": (
            _f("GEMINI_PRICE_IN", 0),
            _f("GEMINI_PRICE_OUT", 0),
        ),
    },
    "gemini_fast": {
        "label": "Gemini Fast",
        "provider": "gemini",
        "model": GEMINI_FAST_MODEL,
        "price": (
            _f("GEMINI_PRICE_IN", 0),
            _f("GEMINI_PRICE_OUT", 0),
        ),
    },
}

DRAFTERS = ["gemini"]


def ready(name: str) -> bool:
    model = MODELS.get(name)
    return bool(
        model
        and GEMINI_API_KEY
        and model["model"]
    )


def default_drafters() -> list[str]:
    wanted = [
        d.strip()
        for d in os.getenv("DRAFTERS", "gemini").split(",")
    ]
    return [d for d in wanted if d in DRAFTERS and ready(d)]


REWRITE_MODE = os.getenv("REWRITE_MODE", "same").strip().lower()


def rewriter_for(drafter: str) -> str:
    return "gemini"


def fast_model() -> str:
    """Model for small jobs."""
    return "gemini_fast" if ready("gemini_fast") else "gemini"


# --- AI detectors --------------------------------------------------------------
GPTZERO_API_KEY = os.getenv("GPTZERO_API_KEY", "")
GPTZERO_URL = os.getenv("GPTZERO_URL", "https://api.gptzero.me/v2/predict/text")

PANGRAM_API_KEY = os.getenv("PANGRAM_API_KEY", "")
PANGRAM_URL = os.getenv("PANGRAM_URL", "https://text.api.pangram.com/v3")
PANGRAM_TASK_URL = os.getenv("PANGRAM_TASK_URL", "https://text.external-api.pangram.com/task")

SAPLING_API_KEY = os.getenv("SAPLING_API_KEY", "")
SAPLING_URL = os.getenv("SAPLING_URL", "https://api.sapling.ai/api/v1/aidetect")

ORIGINALITY_API_KEY = os.getenv("ORIGINALITY_API_KEY", "")
ORIGINALITY_URL = os.getenv("ORIGINALITY_URL", "https://api.originality.ai/api/v1/scan/ai")


# --- to/human humanizer --------------------------------------------------------
TOHUMAN_API_KEY = os.getenv("TOHUMAN_API_KEY", "")
TOHUMAN_URL = os.getenv("TOHUMAN_URL", "https://tohuman.io/api/v1")
TOHUMAN_INTENSITY = os.getenv("TOHUMAN_INTENSITY", "medium")
COMBO_TOHUMAN_INTENSITY = os.getenv("COMBO_TOHUMAN_INTENSITY", "heavy")
COMBO_SHAPE = os.getenv("COMBO_SHAPE", "mistake")
COMBO_WRITER = os.getenv("COMBO_WRITER", "gemini")


# --- Local detector + fixer ----------------------------------------------------
LOCAL_DETECTOR = os.getenv("LOCAL_DETECTOR", "true").strip().lower() in (
    "1", "true", "yes"
)
LOCAL_LM_MODEL = os.getenv("LOCAL_LM_MODEL", "gpt2")
LOCAL_CLASSIFIER_MODEL = os.getenv("LOCAL_CLASSIFIER_MODEL", "")
LOCAL_PPL_PIVOT = _f("LOCAL_PPL_PIVOT", 30.0)
LOCAL_TARGET = _f("LOCAL_TARGET", 0.35)
LOCAL_ROUNDS = int(_f("LOCAL_ROUNDS", 3))
LOCAL_WORST_SHARE = _f("LOCAL_WORST_SHARE", 0.2)
LOCAL_SWAP_MIN_DROP = _f("LOCAL_SWAP_MIN_DROP", 0.03)
LOCAL_SWAP_MAX_DROP = _f("LOCAL_SWAP_MAX_DROP", 0.45)
BURST_TARGET = _f("BURST_TARGET", 0.55)


# --- Manual detectors -----------------------------------------------------------
MANUAL_DETECTORS = [
    d.strip()
    for d in os.getenv(
        "MANUAL_DETECTORS",
        "Grammarly,WriteHuman,ZeroGPT,CleverHumanizer,QuillBot",
    ).split(",")
    if d.strip()
]


# --- Local Ollama humanizer -----------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_HUMANIZER_MODEL = os.getenv(
    "OLLAMA_HUMANIZER_MODEL",
    "hf.co/gohumanize/gohumanize-open-humanizer:Q4_K_M",
).strip()


# --- Optional third-party humanizer --------------------------------------------
HUMANIZER_URL = os.getenv("HUMANIZER_URL", "")
HUMANIZER_API_KEY = os.getenv("HUMANIZER_API_KEY", "")
HUMANIZER_AUTH_HEADER = os.getenv("HUMANIZER_AUTH_HEADER", "Authorization")
HUMANIZER_AUTH_PREFIX = os.getenv("HUMANIZER_AUTH_PREFIX", "Bearer ")
HUMANIZER_TEXT_FIELD = os.getenv("HUMANIZER_TEXT_FIELD", "text")
HUMANIZER_RESULT_PATH = os.getenv("HUMANIZER_RESULT_PATH", "output")


# --- Loop settings --------------------------------------------------------------
FLAG_THRESHOLD = _f("FLAG_THRESHOLD", 0.5)
MAX_ROUNDS = int(_f("MAX_ROUNDS", 3))
REWRITE_WORKERS = int(_f("REWRITE_WORKERS", 4))
