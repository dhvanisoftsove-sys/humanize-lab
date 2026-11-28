"""All settings come from .env so you can swap providers, models and keys without touching code."""
import os

from dotenv import load_dotenv

load_dotenv()


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


# --- LLM keys ---------------------------------------------------------------
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# --- Models ---------------------------------------------------------------------
# Drafting models you can compare side by side. Claude is the default primary.
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
CLAUDE_FAST_MODEL = os.getenv("CLAUDE_FAST_MODEL", "claude-haiku-5-5")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "")                       # exact id from your OpenAI dashboard
OPENAI_FAST_MODEL = os.getenv("OPENAI_FAST_MODEL", "") or OPENAI_MODEL
# GPT-6.x models reason before answering; "low" keeps writing fast and cheap. Blank = model default.
OPENAI_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "low").strip()
# Extra output-token room for OpenAI reasoning tokens, so long articles are not cut off.
OPENAI_REASONING_HEADROOM = int(_f("OPENAI_REASONING_HEADROOM", 8000))

MODELS = {
    "claude": {"label": "Claude", "provider": "anthropic", "model": CLAUDE_MODEL,
               "price": (_f("CLAUDE_PRICE_IN", 2.0), _f("CLAUDE_PRICE_OUT", 10.0))},
    "openai": {"label": "OpenAI", "provider": "openai", "model": OPENAI_MODEL,
               "price": (_f("OPENAI_PRICE_IN", 2.0), _f("OPENAI_PRICE_OUT", 10.0))},
    "claude_fast": {"label": "Claude (fast)", "provider": "anthropic", "model": CLAUDE_FAST_MODEL,
                    "price": (_f("CLAUDE_FAST_PRICE_IN", 0.10), _f("CLAUDE_FAST_PRICE_OUT", 0.50))},
    "openai_fast": {"label": "OpenAI (fast)", "provider": "openai", "model": OPENAI_FAST_MODEL,
                    "price": (_f("OPENAI_FAST_PRICE_IN", 2.0), _f("OPENAI_FAST_PRICE_OUT", 10.0))},
}
DRAFTERS = ["claude", "openai"]   # order = default priority


def ready(name: str) -> bool:
    m = MODELS[name]
    key = ANTHROPIC_API_KEY if m["provider"] == "anthropic" else OPENAI_API_KEY
    return bool(key and m["model"])


def default_drafters() -> list[str]:
    wanted = [d.strip() for d in os.getenv("DRAFTERS", "claude,openai").split(",")]
    return [d for d in wanted if d in DRAFTERS and ready(d)]


# Rewrite pass (approaches C and D): "cross" = the OTHER model rewrites (Claude draft -> OpenAI rewrite,
# OpenAI draft -> Claude rewrite), which mixes styles. "same" = the drafting model rewrites itself.
REWRITE_MODE = os.getenv("REWRITE_MODE", "same").strip().lower()


def rewriter_for(drafter: str) -> str:
    other = "openai" if drafter == "claude" else "claude"
    return other if REWRITE_MODE == "cross" and ready(other) else drafter


def fast_model() -> str:
    """Model for small jobs (SEO title, meta description)."""
    pref = os.getenv("FAST_MODEL_FROM", "claude").strip().lower()
    order = ["claude_fast", "openai_fast"] if pref == "claude" else ["openai_fast", "claude_fast"]
    return next((m for m in order if ready(m)), order[0])


# --- AI detectors ------------------------------------------------------------
GPTZERO_API_KEY = os.getenv("GPTZERO_API_KEY", "")
GPTZERO_URL = os.getenv("GPTZERO_URL", "https://api.gptzero.me/v2/predict/text")

PANGRAM_API_KEY = os.getenv("PANGRAM_API_KEY", "")
PANGRAM_URL = os.getenv("PANGRAM_URL", "https://text.api.pangram.com/v3")
PANGRAM_TASK_URL = os.getenv("PANGRAM_TASK_URL", "https://text.external-api.pangram.com/task")

SAPLING_API_KEY = os.getenv("SAPLING_API_KEY", "")   # free trial key: 50,000 characters / 24h
SAPLING_URL = os.getenv("SAPLING_URL", "https://api.sapling.ai/api/v1/aidetect")

ORIGINALITY_API_KEY = os.getenv("ORIGINALITY_API_KEY", "")
ORIGINALITY_URL = os.getenv("ORIGINALITY_URL", "https://api.originality.ai/api/v1/scan/ai")

# --- to/human humanizer (approach T and the per-article button) ---------------------
TOHUMAN_API_KEY = os.getenv("TOHUMAN_API_KEY", "")
TOHUMAN_URL = os.getenv("TOHUMAN_URL", "https://tohuman.io/api/v1")
TOHUMAN_INTENSITY = os.getenv("TOHUMAN_INTENSITY", "medium")   # minimal | subtle | medium | heavy
COMBO_TOHUMAN_INTENSITY = os.getenv("COMBO_TOHUMAN_INTENSITY", "heavy")   # used by approach X
COMBO_SHAPE = os.getenv("COMBO_SHAPE", "mistake")   # approach X opening shape, or "random"
COMBO_WRITER = os.getenv("COMBO_WRITER", "openai")  # approach X writer model (falls back if not ready)

# --- Local detector + fixer (approach L; no third-party API) -----------------
LOCAL_DETECTOR = os.getenv("LOCAL_DETECTOR", "true").strip().lower() in ("1", "true", "yes")
LOCAL_LM_MODEL = os.getenv("LOCAL_LM_MODEL", "gpt2")                   # small causal LM for perplexity
LOCAL_CLASSIFIER_MODEL = os.getenv("LOCAL_CLASSIFIER_MODEL", "")       # optional, e.g. Hello-SimpleAI/chatgpt-detector-roberta
LOCAL_PPL_PIVOT = _f("LOCAL_PPL_PIVOT", 30.0)       # perplexity where the local score is 50/50
LOCAL_TARGET = _f("LOCAL_TARGET", 0.35)             # approach L stops when the local score is below this
LOCAL_ROUNDS = int(_f("LOCAL_ROUNDS", 3))
LOCAL_WORST_SHARE = _f("LOCAL_WORST_SHARE", 0.2)    # share of paragraphs fixed per round
LOCAL_SWAP_MIN_DROP = _f("LOCAL_SWAP_MIN_DROP", 0.03)   # word swap: how much less predictable (mean log-prob)
LOCAL_SWAP_MAX_DROP = _f("LOCAL_SWAP_MAX_DROP", 0.45)   # ... but not so much it reads as nonsense
BURST_TARGET = _f("BURST_TARGET", 0.55)             # sentence-length spread the 'sentences' tweak aims for

# Detectors you check by hand (no API). One score box per name in each result tab.
MANUAL_DETECTORS = [d.strip() for d in os.getenv(
    "MANUAL_DETECTORS", "Grammarly,WriteHuman,ZeroGPT,CleverHumanizer,QuillBot").split(",") if d.strip()]

# --- Local Ollama humanizer (approach O and the per-article button) ----------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_HUMANIZER_MODEL = os.getenv("OLLAMA_HUMANIZER_MODEL", "hf.co/gohumanize/gohumanize-open-humanizer:Q4_K_M").strip()

# --- Optional third-party humanizer (approach E) -----------------------------
HUMANIZER_URL = os.getenv("HUMANIZER_URL", "")
HUMANIZER_API_KEY = os.getenv("HUMANIZER_API_KEY", "")
HUMANIZER_AUTH_HEADER = os.getenv("HUMANIZER_AUTH_HEADER", "Authorization")
HUMANIZER_AUTH_PREFIX = os.getenv("HUMANIZER_AUTH_PREFIX", "Bearer ")
HUMANIZER_TEXT_FIELD = os.getenv("HUMANIZER_TEXT_FIELD", "text")
HUMANIZER_RESULT_PATH = os.getenv("HUMANIZER_RESULT_PATH", "output")  # dot path, e.g. data.output

# --- Loop settings ----------------------------------------------------------------
FLAG_THRESHOLD = _f("FLAG_THRESHOLD", 0.5)   # paragraph AI score above this gets rewritten
MAX_ROUNDS = int(_f("MAX_ROUNDS", 3))
REWRITE_WORKERS = int(_f("REWRITE_WORKERS", 4))