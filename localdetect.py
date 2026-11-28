"""Local, free AI-text scorer and word-level fixer. No third-party API.

It measures the same signals public detectors use:
  1. perplexity   - how predictable each word is, scored by a small open model (GPT-2 via transformers, runs on CPU)
  2. burstiness   - how much sentence length and predictability swing inside a paragraph
  3. classifier   - optional open-source AI-text classifier from HuggingFace (LOCAL_CLASSIFIER_MODEL in .env)
  4. surface tells - stock AI words, rule of three, "it's not just X, it's Y", hedging, recap closers

Install once:  pip install torch transformers nltk
The first run downloads the model (~500MB for gpt2) into the HuggingFace cache.
"""
from __future__ import annotations

import math
import re
import statistics
import threading
from functools import lru_cache

import config

_LOCK = threading.Lock()
_SENT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")


def available() -> bool:
    if not config.LOCAL_DETECTOR:
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def why_unavailable() -> str:
    if not config.LOCAL_DETECTOR:
        return "LOCAL_DETECTOR=false in .env"
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as e:
        return f"missing package ({e.name}): pip install torch transformers nltk"
    return ""


# ---------------------------------------------------------------- models (loaded once, lazily)
@lru_cache(maxsize=1)
def _lm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(config.LOCAL_LM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(config.LOCAL_LM_MODEL)
    model.eval()
    torch.set_grad_enabled(False)
    return tok, model


@lru_cache(maxsize=1)
def _classifier():
    if not config.LOCAL_CLASSIFIER_MODEL:
        return None
    from transformers import pipeline
    return pipeline("text-classification", model=config.LOCAL_CLASSIFIER_MODEL, truncation=True, max_length=512)


def token_logprobs(text: str, context: str = "") -> list[tuple[str, float]]:
    """(token, log-probability) for every token of `text`, given optional preceding context."""
    import torch
    tok, model = _lm()
    ctx_ids = tok.encode(context) if context else []
    ids = tok.encode((" " if context else "") + text)
    if not ids:
        return []
    full = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + ctx_ids + ids
    full = full[-1024:]
    n = min(len(ids), len(full) - 1)
    with _LOCK:
        logits = model(torch.tensor([full])).logits[0]
    logp = torch.log_softmax(logits.float(), dim=-1)
    out = []
    start = len(full) - n
    for pos in range(start, len(full)):
        t = full[pos]
        out.append((tok.decode([t]), float(logp[pos - 1, t])))
    return out


def sentence_logprob(sentence: str, context: str = "") -> float:
    """Mean token log-probability (higher = more predictable)."""
    lp = token_logprobs(sentence, context)
    return statistics.mean(v for _, v in lp) if lp else 0.0


# ---------------------------------------------------------------- surface tells
_TELL_PATTERNS = [
    r"\b(?:it'?s|it is|this is) not (?:just|only|merely) [^.,;]{2,40}[,;] (?:it'?s|it is|but)\b",
    r"^while [^,]{4,80}, ",                         # hedged balance opener
    r"\b\w+, \w+(?: \w+)?,? and \w+\b",            # rule of three (rough)
    r"^(?:in short|overall|all in all|ultimately|in the end|simply put|the bottom line is|in conclusion)\b",
    r"—",                                      # em dash
]
_TELL_RES = [re.compile(p, re.I) for p in _TELL_PATTERNS]


def tells(sentence: str) -> int:
    import prompts
    low = sentence.lower()
    n = sum(1 for r in _TELL_RES if r.search(sentence))
    n += sum(1 for p in prompts.BANNED_PHRASES if re.search(r"\b" + re.escape(p) + r"\b", low))
    return n


# ---------------------------------------------------------------- scoring
def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(re.sub(r"\s+", " ", text).strip()) if s.strip()]


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _ppl_to_ai(ppl: float) -> float:
    """Map perplexity to an AI-likeness 0-1. GPT-2 sees LLM text around 10-25 and human text around 40+."""
    return _sigmoid((math.log(config.LOCAL_PPL_PIVOT) - math.log(max(ppl, 1.0))) * 3.0)


def score_paragraph(text: str, context: str = "") -> dict:
    """Returns {'score': 0-1, 'ppl', 'burst', 'tells', 'classifier', 'sentences': [(sentence, ppl), ...]}."""
    sents = _sentences(text)
    if not sents:
        return {"score": None}
    sent_info, ctx = [], context
    for s in sents:
        lp = sentence_logprob(s, ctx[-600:])
        sent_info.append((s, math.exp(-lp)))
        ctx = (ctx + " " + s).strip()
    ppls = [p for _, p in sent_info]
    words = [len(s.split()) for s in sents]
    para_ppl = math.exp(statistics.mean(math.log(p) for p in ppls))
    ppl_ai = _ppl_to_ai(para_ppl)

    if len(sents) >= 3:
        len_cv = statistics.pstdev(words) / statistics.mean(words)
        ppl_cv = statistics.pstdev(ppls) / statistics.mean(ppls)
        burst = 0.5 * len_cv + 0.5 * ppl_cv
        burst_ai = _sigmoid((0.45 - burst) * 8)      # flat rhythm -> AI-like
    else:
        burst, burst_ai = None, None

    n_tells = sum(tells(s) for s in sents)
    tell_ai = min(1.0, n_tells / max(1, len(sents)) * 1.5)

    clf_ai = None
    clf = _classifier()
    if clf is not None and len(text.split()) >= 25:
        with _LOCK:
            r = clf(text[:2000])[0]
        lab = r["label"].lower()
        clf_ai = r["score"] if any(k in lab for k in ("fake", "ai", "chatgpt", "machine", "1")) else 1 - r["score"]

    parts = [(ppl_ai, 0.5), (tell_ai, 0.2)]
    if burst_ai is not None:
        parts.append((burst_ai, 0.3))
    if clf_ai is not None:
        parts.append((clf_ai, 0.4))
    score = sum(v * w for v, w in parts) / sum(w for _, w in parts)
    return {"score": round(score, 3), "ppl": round(para_ppl, 1), "burst": None if burst is None else round(burst, 2),
            "tells": n_tells, "classifier": None if clf_ai is None else round(clf_ai, 3), "sentences": sent_info}


def score_text(plain: str) -> tuple[float | None, list[tuple[int, int, float]]]:
    """Score plain text split on blank lines. Returns (document score, [(start, end, score), ...])."""
    spans, weighted, total, ctx, cursor = [], 0.0, 0, "", 0
    for para in [p for p in re.split(r"\n\s*\n", plain) if p.strip()]:
        start = plain.find(para, cursor)
        cursor = start + len(para) if start >= 0 else cursor
        n = len(para.split())
        if n < 8:                     # headings and tiny lines: skip, but keep as context
            ctx = (ctx + " " + para).strip()
            continue
        r = score_paragraph(para, ctx)
        ctx = (ctx + " " + para).strip()
        if r["score"] is None:
            continue
        if start >= 0:
            spans.append((start, start + len(para), r["score"]))
        weighted += r["score"] * n
        total += n
    return (round(weighted / total, 3) if total else None), spans


# ---------------------------------------------------------------- word swap (raises perplexity, no LLM)
_STOP = set("""a an the and or but so if then than that this these those there here is are was were be been being
have has had do does did of in on at to for from by with about into over after before under between your you
we our they their it its i me my he she his her them us not no yes very just also can could will would should
may might must more most some any all each every other such only own same too what which who whom when where
why how because while as up down out off again further once""".split())

_EXTRA_SYNS = {
    "important": ["key", "big", "major"], "help": ["aid", "back"], "use": ["apply", "run"], "big": ["hefty", "large"],
    "good": ["solid", "decent", "fine"], "great": ["excellent", "terrific"], "easy": ["simple", "painless"],
    "hard": ["tough", "tricky"], "fast": ["quick", "speedy"], "cheap": ["low-cost", "inexpensive"],
    "problem": ["snag", "issue", "headache"], "start": ["begin", "kick off"], "show": ["reveal", "point to"],
    "make": ["build", "turn out"], "choose": ["pick", "settle on"], "need": ["require", "want"],
    "often": ["frequently", "regularly"], "usually": ["typically", "mostly"], "really": ["truly", "genuinely"],
    "simple": ["plain", "basic"], "clear": ["plain", "obvious"], "best": ["top", "strongest"],
    "small": ["modest", "little"], "find": ["spot", "track down"], "change": ["shift", "tweak"],
}


@lru_cache(maxsize=4096)
def _wordnet_syns(word: str) -> tuple[str, ...]:
    try:
        from nltk.corpus import wordnet as wn
        try:
            wn.ensure_loaded()
        except LookupError:
            import nltk
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
        if wn.morphy(word) != word:          # only swap base forms, so tense and plural stay right
            return ()
        out = []
        for syn in wn.synsets(word)[:4]:
            for l in syn.lemmas():
                n = l.name().replace("_", " ")
                if n.lower() != word and n.isascii() and " " not in n and n not in out:
                    out.append(n)
        return tuple(out[:8])
    except Exception:
        return ()


def _candidates(word: str) -> list[str]:
    low = word.lower()
    c = list(_EXTRA_SYNS.get(low, [])) + [s for s in _wordnet_syns(low) if s.lower() not in _EXTRA_SYNS.get(low, [])]
    return c[:8]


def _match_case(src: str, new: str) -> str:
    return new[0].upper() + new[1:] if src[:1].isupper() else new


def swap_predictable_words(sentence: str, context: str = "", protect: tuple[str, ...] = (),
                           max_swaps: int = 2) -> str:
    """Replace the 1-2 most predictable content words with a synonym that is less predictable but still fits.
    The candidate must lower the sentence's mean log-prob a little (more surprising) but not a lot (nonsense)."""
    lp = token_logprobs(sentence, context)
    if not lp:
        return sentence
    # word-level predictability: token log-prob of the first sub-token of each word
    words = []
    for t, v in lp:
        w = t.strip()
        if t.startswith(" ") or not words:
            words.append([w, v])
        else:
            words[-1][0] += t
    prot = " ".join(protect).lower()
    ranked = sorted(
        (wv for wv in words
         if wv[0].isalpha() and len(wv[0]) >= 4 and wv[0].lower() not in _STOP and wv[0].lower() not in prot),
        key=lambda wv: -wv[1])
    base = sentence_logprob(sentence, context)
    done = 0
    for w, _ in ranked[:5]:
        if done >= max_swaps:
            break
        m = re.search(r"\b" + re.escape(w) + r"\b", sentence)
        if not m:
            continue
        best = None
        for c in _candidates(w):
            new = sentence[:m.start()] + _match_case(w, c) + sentence[m.end():]
            drop = base - sentence_logprob(new, context)
            if config.LOCAL_SWAP_MIN_DROP <= drop <= config.LOCAL_SWAP_MAX_DROP and (best is None or drop < best[0]):
                best = (drop, new)
        if best:
            sentence, base = best[1], base - best[0]
            done += 1
    return sentence
