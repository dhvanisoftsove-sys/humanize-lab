"""The approaches being compared.

Each approach runs once per drafting model (Claude, OpenAI).
A  baseline      drafting model, plain prompt
B  style         drafting model + human style rules + your writing samples
C  rewrite       B's draft, every paragraph redone by the rewrite model (the OTHER model by default)
D  loop          B's draft, detectors score each paragraph, only flagged ones rewritten, up to N rounds
E  humanizer     B's draft sent to a third-party humanizer API (only if configured in .env)
F  deep          B's draft, the other model rebuilds every paragraph with strong human-voice rules,
                 flat-rhythm paragraphs get a second pass, then a cleanup (contractions, no em dashes)
"""
from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor

import requests

import config
import prompts
import statistics
import time

from article import Block, join_blocks, plain_with_spans, split_markdown, to_plain
from detectors import block_scores, run_all
from llm import Usage, call_llm

APPROACHES = {
    "A": "A · Baseline (plain prompt)",
    "B": "B · Style prompt (rules + human samples)",
    "D": "D · Detector loop (B, rewrite only flagged paragraphs; needs a detector API key)",
    "E": "E · Humanizer API (B, then third-party humanizer)",
    "G": "G · From your notes (AI keeps your words, only adds structure)",
    "H": "H · Section by section (B's voice, one section per call)",
    "I": "I · Combined (your notes + 2 example articles + random shape + models take turns per section)",
    "T": "T · to/human humanizer (B, then to/human API)",
    "O": "O · Local Ollama humanizer (B, then local Ollama model)",
    "L": "L · Local loop (free local detector scores each paragraph, fixes the worst ones; no humanizer API)",
    "X": "X · Best combo (I with one writer + fixed shape, all tweaks, then to/human heavy; saves every step)",
}

_NUM_RE = re.compile(r"\d[\d,.]*%?")
_LINK_RE = re.compile(r"\[[^\]]+\]\([^)]+\)")


def _safe(original: str, new: str, keyword: str) -> bool:
    """Reject rewrites that lose facts, links or the keyword, or change length too much."""
    if not new or new.startswith("#"):
        return False
    if not set(_NUM_RE.findall(original)) <= set(_NUM_RE.findall(new)):
        return False
    if not set(_LINK_RE.findall(original)) <= set(_LINK_RE.findall(new)):
        return False
    if keyword and keyword.lower() in original.lower() and keyword.lower() not in new.lower():
        return False
    ratio = len(new) / max(1, len(original))
    return 0.6 <= ratio <= 1.7


def rewrite_paragraph(blocks: list[Block], i: int, keyword: str, usage: Usage, *, rewriter: str,
                      stronger: bool = False, temperature: float = 0.95) -> str:
    para = blocks[i].text
    prev = next((b.text for b in reversed(blocks[:i]) if b.kind == "paragraph"), "(none)")
    nxt = next((b.text for b in blocks[i + 1:] if b.kind == "paragraph"), "(none)")
    system = prompts.REWRITE_SYSTEM.format(keyword=keyword) + (prompts.REWRITE_STRONGER if stronger else "")
    user = prompts.REWRITE_USER.format(prev=prev[:1200], para=para, next=nxt[:1200])
    for attempt in range(2):
        new = call_llm(rewriter, system, user, temperature=min(1.2, temperature + 0.1 * attempt), usage=usage)
        new = new.strip().strip('"').strip()
        if _safe(para, new, keyword):
            return new
    return para   # keep the original rather than publish a broken rewrite


def _rewrite_many(blocks: list[Block], idxs: list[int], keyword: str, usage: Usage, stronger: bool,
                  rewriter: str) -> int:
    with ThreadPoolExecutor(max_workers=config.REWRITE_WORKERS) as ex:
        news = list(ex.map(lambda i: rewrite_paragraph(blocks, i, keyword, usage, rewriter=rewriter,
                                                         stronger=stronger), idxs))
    changed = 0
    for i, new in zip(idxs, news):
        if new != blocks[i].text:
            blocks[i] = Block("paragraph", new)
            changed += 1
    return changed


def run_multimodel(draft_md: str, keyword: str, usage: Usage, rewriter: str) -> str:
    blocks = split_markdown(draft_md)
    idxs = [i for i, b in enumerate(blocks) if b.kind == "paragraph"]
    _rewrite_many(blocks, idxs, keyword, usage, stronger=False, rewriter=rewriter)
    return join_blocks(blocks)


def run_loop(draft_md: str, keyword: str, detectors: list, usage: Usage, rewriter: str,
             threshold: float | None = None, max_rounds: int | None = None, log=print) -> tuple[str, list[dict]]:
    threshold = config.FLAG_THRESHOLD if threshold is None else threshold
    max_rounds = config.MAX_ROUNDS if max_rounds is None else max_rounds
    blocks = split_markdown(draft_md)
    history: list[dict] = []
    for rnd in range(1, max_rounds + 1):
        plain, spans = plain_with_spans(blocks)
        results = run_all(plain, detectors)
        scores = block_scores(results, spans)
        flagged = [i for i, (b, s) in enumerate(zip(blocks, scores))
                   if b.kind == "paragraph" and s is not None and s >= threshold]
        entry = {"round": rnd, "flagged": len(flagged),
                 **{r.name: (round(r.doc_score, 3) if r.doc_score is not None else r.error or "n/a") for r in results}}
        history.append(entry)
        log(f"Round {rnd}: {len(flagged)} paragraphs flagged · " +
            ", ".join(f"{k}={v}" for k, v in entry.items() if k not in ("round", "flagged")))
        if not flagged:
            break
        changed = _rewrite_many(blocks, flagged, keyword, usage, stronger=rnd > 1, rewriter=rewriter)
        history[-1]["rewritten"] = changed
    return join_blocks(blocks), history


def prose_only(md: str) -> str:
    """Only the prose paragraphs, separated by blank lines: what you paste into QuillBot.
    Headings, lists, tables and the FAQ questions stay out so their formatting survives."""
    return "\n\n".join(b.text for b in split_markdown(md) if b.kind == "paragraph")


def merge_prose(md: str, pasted: str, keyword: str = "") -> tuple[str | None, str]:
    """Put humanized paragraphs back into the article in order.
    Returns (merged_markdown, message). merged is None if the paragraph count doesn't match."""
    blocks = split_markdown(md)
    idxs = [i for i, b in enumerate(blocks) if b.kind == "paragraph"]
    new_paras = [p.strip() for p in re.split(r"\n\s*\n", pasted.strip()) if p.strip()]
    if len(new_paras) != len(idxs):
        return None, (f"Expected {len(idxs)} paragraphs but got {len(new_paras)}. "
                      "Keep one blank line between paragraphs in QuillBot, and don't merge or split them.")
    warnings = 0
    for i, new in zip(idxs, new_paras):
        if not _safe(blocks[i].text, new, keyword):
            warnings += 1      # QuillBot changed a number, link or keyword: keep it but report
        blocks[i] = Block("paragraph", new)
    msg = f"Merged {len(idxs)} paragraphs."
    if warnings:
        msg += f" {warnings} of them lost a number, link or the keyword, or changed length a lot: check them."
    return join_blocks(blocks), msg


def _dig(data, path: str):
    for part in path.split("."):
        if isinstance(data, dict):
            data = data.get(part)
        elif isinstance(data, list) and part.isdigit():
            data = data[int(part)]
        else:
            return None
    return data


def humanizer_available() -> bool:
    return bool(config.HUMANIZER_URL and config.HUMANIZER_API_KEY)


def run_humanizer(draft_md: str, keyword: str) -> str:
    """Send each prose paragraph to a generic humanizer API; headings, lists and tables stay untouched."""
    blocks = split_markdown(draft_md)
    headers = {config.HUMANIZER_AUTH_HEADER: f"{config.HUMANIZER_AUTH_PREFIX}{config.HUMANIZER_API_KEY}",
               "Content-Type": "application/json"}
    for i, b in enumerate(blocks):
        if b.kind != "paragraph":
            continue
        r = requests.post(config.HUMANIZER_URL, headers=headers, timeout=120,
                          json={config.HUMANIZER_TEXT_FIELD: b.text})
        r.raise_for_status()
        new = _dig(r.json(), config.HUMANIZER_RESULT_PATH)
        if isinstance(new, str) and _safe(b.text, new.strip(), keyword):
            blocks[i] = Block("paragraph", new.strip())
    return join_blocks(blocks)


# ---------------------------------------------------------------- built-in AI-signal checks
_SENT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")


def sentences(text: str) -> list[str]:
    return [s for s in _SENT_RE.split(to_plain(text).replace("\n", " ")) if s.strip()]


def variety(text: str) -> float | None:
    """Coefficient of variation of sentence length (std / mean). Human writing is usually 0.5+;
    flat AI text is often under 0.4. None if there are too few sentences to judge."""
    lens = [len(s.split()) for s in sentences(text)]
    if len(lens) < 3:
        return None
    mean = statistics.mean(lens)
    return round(statistics.pstdev(lens) / mean, 2) if mean else None


def ai_phrases(md: str) -> int:
    low = to_plain(md).lower()
    hits = sum(len(re.findall(r"\b" + re.escape(p) + r"\b", low)) for p in prompts.BANNED_PHRASES)
    return hits + md.count("\u2014") + md.count(";")


def article_stats(md: str) -> dict:
    paras = [b.text for b in split_markdown(md) if b.kind == "paragraph"]
    vals = [v for v in (variety(p) for p in paras) if v is not None]
    return {"variety": round(statistics.mean(vals), 2) if vals else None, "ai_phrases": ai_phrases(md),
            **readability(md)}


# ---------------------------------------------------------------- cleanup (no API calls)
_CONTRACTIONS = [
    ("do not", "don't"), ("does not", "doesn't"), ("did not", "didn't"), ("is not", "isn't"),
    ("are not", "aren't"), ("was not", "wasn't"), ("were not", "weren't"), ("cannot", "can't"),
    ("can not", "can't"), ("will not", "won't"), ("would not", "wouldn't"), ("should not", "shouldn't"),
    ("could not", "couldn't"), ("have not", "haven't"), ("has not", "hasn't"), ("it is", "it's"),
    ("that is", "that's"), ("there is", "there's"), ("you are", "you're"), ("we are", "we're"),
    ("they are", "they're"), ("you will", "you'll"), ("we will", "we'll"), ("you have", "you've"),
    ("we have", "we've"), ("i am", "I'm"), ("let us", "let's"), ("what is", "what's"),
]


def _contract(text: str) -> str:
    for full, short in _CONTRACTIONS:
        def rep(m, short=short):
            w = m.group(0)
            return short[0].upper() + short[1:] if w[0].isupper() else short
        # skip "it is" style matches followed by "not" etc. are fine; skip when followed by a comma-heavy legal phrase
        text = re.sub(r"\b" + full + r"\b(?!-)", rep, text, flags=re.I)
    return text


def cleanup(md: str) -> str:
    """Contractions and no em dashes/semicolons in prose paragraphs. Headings, lists and tables untouched."""
    blocks = split_markdown(md)
    for i, b in enumerate(blocks):
        if b.kind != "paragraph":
            continue
        t = _contract(b.text)
        t = re.sub(r"\s*\u2014\s*", ", ", t)          # em dash -> comma
        t = re.sub(r";\s+([a-z])", lambda m: ". " + m.group(1).upper(), t)   # semicolon -> new sentence
        blocks[i] = Block("paragraph", t)
    return join_blocks(blocks)


# ---------------------------------------------------------------- approach F: deep humanize
def _deep_one(blocks: list[Block], i: int, keyword: str, usage: Usage, rewriter: str) -> str:
    para = blocks[i].text
    prev = next((b.text for b in reversed(blocks[:i]) if b.kind == "paragraph"), "(none)")
    nxt = next((b.text for b in blocks[i + 1:] if b.kind == "paragraph"), "(none)")
    system = prompts.DEEP_SYSTEM.format(keyword=keyword)
    user = prompts.DEEP_USER.format(keyword=keyword, prev=prev[:1000], para=para, next=nxt[:1000])
    best = para
    for attempt in range(2):
        new = call_llm(rewriter, system + (prompts.DEEP_AGAIN if attempt else ""), user,
                       temperature=1.0, usage=usage).strip().strip('"').strip()
        if not _safe(para, new, keyword):
            continue
        best = new
        v = variety(new)
        if v is None or v >= 0.45:      # rhythm looks human enough, or too short to judge
            break
    return best


def run_deep(draft_md: str, keyword: str, usage: Usage, rewriter: str) -> str:
    blocks = split_markdown(draft_md)
    idxs = [i for i, b in enumerate(blocks) if b.kind == "paragraph"]
    with ThreadPoolExecutor(max_workers=config.REWRITE_WORKERS) as ex:
        news = list(ex.map(lambda i: _deep_one(blocks, i, keyword, usage, rewriter), idxs))
    for i, new in zip(idxs, news):
        blocks[i] = Block("paragraph", new)
    return cleanup(join_blocks(blocks))


# ---------------------------------------------------------------- fix-flagged loop (QuillBot highlights)
def _norm(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def fix_flagged(md: str, flagged_text: str, keyword: str, usage: Usage, rewriter: str) -> tuple[str, int, list[str]]:
    """Rewrite every paragraph that contains a sentence you pasted from QuillBot's highlights.
    Returns (new_markdown, paragraphs_rewritten, sentences_not_found)."""
    chunks = []
    for line in flagged_text.splitlines():
        chunks.extend(s for s in _SENT_RE.split(line.strip()) if len(s.split()) >= 3)
    blocks = split_markdown(md)
    plain = {i: _norm(to_plain(b.text)) for i, b in enumerate(blocks) if b.kind == "paragraph"}
    hits: dict[int, list[str]] = {}
    missing = []
    for c in chunks:
        n = _norm(c)
        probe = n[:60]
        found = [i for i, p in plain.items() if n in p or probe in p]
        if found:
            hits.setdefault(found[0], []).append(c.strip())
        else:
            missing.append(c.strip())
    if not hits:
        return md, 0, missing

    def work(item):
        i, sents = item
        para = blocks[i].text
        system = prompts.FIX_SYSTEM.format(keyword=keyword)
        user = prompts.FIX_USER.format(keyword=keyword, flagged="\n".join(f"- {s}" for s in sents), para=para)
        for _ in range(2):
            new = call_llm(rewriter, system, user, temperature=1.0, usage=usage).strip().strip('"').strip()
            if _safe(para, new, keyword):
                return i, new
        return i, para

    with ThreadPoolExecutor(max_workers=config.REWRITE_WORKERS) as ex:
        for i, new in ex.map(work, hits.items()):
            blocks[i] = Block("paragraph", new)
    return cleanup(join_blocks(blocks)), len(hits), missing


# ---------------------------------------------------------------- to/human humanizer
def tohuman_available() -> bool:
    return bool(config.TOHUMAN_API_KEY)


def _tohuman_call(text: str, intensity: str, title: str = "") -> dict:
    headers = {"Authorization": f"Bearer {config.TOHUMAN_API_KEY}", "Content-Type": "application/json"}
    body = {"content": text, "intensity": intensity, **({"title": title[:120]} if title else {})}
    r = requests.post(f"{config.TOHUMAN_URL}/humanizations/sync", headers=headers, json=body, timeout=120)
    if r.status_code == 422 and "estimated" in r.text.lower():
        # Too long for the sync endpoint: use the async one and poll.
        r = requests.post(f"{config.TOHUMAN_URL}/humanizations", headers=headers, json=body, timeout=60)
        r.raise_for_status()
        job = r.json()
        for _ in range(90):
            time.sleep(2)
            g = requests.get(f"{config.TOHUMAN_URL}/humanizations/{job['id']}", headers=headers, timeout=60)
            g.raise_for_status()
            data = g.json()
            if data.get("status") in ("completed", "failed"):
                break
        else:
            raise TimeoutError("to/human job did not finish in time")
    else:
        if r.status_code >= 400:
            raise RuntimeError(f"to/human error {r.status_code}: {r.text[:300]}")
        data = r.json()
    if data.get("status") == "failed" or not data.get("output_content"):
        raise RuntimeError(f"to/human failed: {data.get('error_message') or data}")
    return data


def _redistribute(original_paras: list[str], text: str) -> list[str]:
    """If the humanizer merged or split paragraphs, share its sentences out over the original
    paragraphs in proportion to their original length, so headings and lists stay in place."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip()) if s]
    total_words = sum(len(p.split()) for p in original_paras) or 1
    out, i = [], 0
    for k, p in enumerate(original_paras):
        if k == len(original_paras) - 1:
            out.append(" ".join(sents[i:]))
            break
        target = len(p.split()) / total_words * sum(len(s.split()) for s in sents)
        chunk, words = [], 0
        while i < len(sents) and (words < target * 0.85 or not chunk):
            chunk.append(sents[i]); words += len(sents[i].split()); i += 1
        out.append(" ".join(chunk))
    return [o if o.strip() else p for o, p in zip(out, original_paras)]


def run_tohuman(md: str, keyword: str, intensity: str | None = None, log=print) -> tuple[str, dict]:
    """Send only the prose paragraphs (one request) and put them back in place.
    Returns (markdown, info) where info has to/human's own scores."""
    intensity = intensity or config.TOHUMAN_INTENSITY
    blocks = split_markdown(md)
    idxs = [i for i, b in enumerate(blocks) if b.kind == "paragraph"]
    paras = [blocks[i].text for i in idxs]
    prose = "\n\n".join(paras)
    n_words = len(prose.split())
    if n_words > 1900:
        log(f"to/human: {n_words} words, over the sync limit; it will use the async endpoint.")
    data = _tohuman_call(prose, intensity, title=keyword)
    out = data["output_content"].strip()
    new = [p.strip() for p in re.split(r"\n\s*\n", out) if p.strip()]
    if len(new) != len(paras):
        new = _redistribute(paras, out)
    for i, t in zip(idxs, new):
        blocks[i] = Block("paragraph", t)
    info = {"intensity": intensity, "words_sent": n_words, **(data.get("scores") or {})}
    log(f"to/human ({intensity}): {n_words} words used. Its own detectability estimate: "
        f"{info.get('detectability', 'n/a')}")
    return join_blocks(blocks), info


# ---------------------------------------------------------------- local Ollama humanizer (approach O)
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def ollama_humanizer_available() -> bool:
    if not config.OLLAMA_HUMANIZER_MODEL:
        return False
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=1.5)
        return r.status_code == 200
    except requests.RequestException:
        return False


def _ollama_humanize_para(text: str, model: str) -> str:
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Rewrite the user's paragraph so it sounds naturally human-written. "
                    "Keep all facts, numbers, links, and meaning intact. "
                    "Return ONLY the rewritten paragraph with no preamble or commentary. /no_think"
                ),
            },
            {"role": "user", "content": text},
        ],
    }
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=180)
    r.raise_for_status()
    out = (r.json().get("message") or {}).get("content", "")
    out = _THINK_RE.sub("", out)
    if "</think>" in out:
        out = out.rsplit("</think>", 1)[-1]
    return out.strip().strip('"').strip()


def run_ollama_humanizer(md: str, keyword: str = "", model: str | None = None, log=print) -> str:
    """Humanize each prose paragraph locally via Ollama; headings, lists and tables stay untouched."""
    model = model or config.OLLAMA_HUMANIZER_MODEL
    blocks = split_markdown(md)
    idxs = [i for i, b in enumerate(blocks) if b.kind == "paragraph"]
    rewritten = 0
    for n, i in enumerate(idxs, 1):
        new = _ollama_humanize_para(blocks[i].text, model)
        if new:
            blocks[i] = Block("paragraph", new)
            rewritten += 1
        if n % 5 == 0 or n == len(idxs):
            log(f"Ollama ({model}): {n}/{len(idxs)} paragraphs done…")
    log(f"Ollama ({model}): rewrote {rewritten}/{len(idxs)} paragraphs.")
    return join_blocks(blocks)

# ---------------------------------------------------------------- to/human per section + fact guard (approach X)
def fact_guard(original_md: str, new_md: str, keyword: str) -> tuple[str, int]:
    """Put back any paragraph where the humanizer lost a number, a link or the keyword.
    Only works when both versions have the same block layout. Returns (markdown, paragraphs_restored)."""
    old, new = split_markdown(original_md), split_markdown(new_md)
    if len(old) != len(new):
        return new_md, 0
    restored = 0
    for i, (o, n) in enumerate(zip(old, new)):
        if o.kind == "paragraph" and n.kind == "paragraph" and o.text != n.text:
            # Length can swing a lot with heavy humanizing; only facts, links and the keyword matter here.
            lost_num = not set(_NUM_RE.findall(o.text)) <= set(_NUM_RE.findall(n.text))
            lost_link = not set(_LINK_RE.findall(o.text)) <= set(_LINK_RE.findall(n.text))
            lost_kw = bool(keyword) and keyword.lower() in o.text.lower() and keyword.lower() not in n.text.lower()
            if lost_num or lost_link or lost_kw:
                new[i] = o
                restored += 1
    return join_blocks(new), restored


def run_tohuman_sections(md: str, keyword: str, intensity: str | None = None, log=print) -> tuple[str, dict]:
    """Like run_tohuman, but sends each '## ' section's paragraphs as its own request. Smaller pieces
    keep the paragraph count matching, so sentences rarely end up in the wrong paragraph."""
    intensity = intensity or config.TOHUMAN_INTENSITY
    blocks = split_markdown(md)
    groups: list[list[int]] = [[]]
    for i, b in enumerate(blocks):
        if b.kind == "heading" and b.text.startswith("## "):
            groups.append([])
        if b.kind == "paragraph":
            groups[-1].append(i)
    groups = [g for g in groups if g]
    words_sent, redistributed, scores = 0, 0, []
    for g in groups:
        paras = [blocks[i].text for i in g]
        prose = "\n\n".join(paras)
        words_sent += len(prose.split())
        data = _tohuman_call(prose, intensity, title=keyword)
        out = data["output_content"].strip()
        new = [p.strip() for p in re.split(r"\n\s*\n", out) if p.strip()]
        if len(new) != len(paras):
            new = _redistribute(paras, out)
            redistributed += 1
        for i, t in zip(g, new):
            blocks[i] = Block("paragraph", t)
        det = (data.get("scores") or {}).get("detectability")
        if isinstance(det, (int, float)):
            scores.append(det)
    info = {"intensity": intensity, "words_sent": words_sent, "sections": len(groups),
            "redistributed": redistributed,
            "detectability": round(sum(scores) / len(scores), 3) if scores else "n/a"}
    log(f"to/human ({intensity}): {len(groups)} section(s), {words_sent} words used"
        + (f", {redistributed} section(s) had to be re-split" if redistributed else "")
        + f". Its own detectability estimate: {info['detectability']}")
    return join_blocks(blocks), info


def tohuman_paragraphs(md: str, idxs: list[int], keyword: str, intensity: str) -> tuple[str, int]:
    """Send only the given paragraph indexes to to/human (for fixing flagged paragraphs)."""
    blocks = split_markdown(md)
    paras = [blocks[i].text for i in idxs]
    data = _tohuman_call("\n\n".join(paras), intensity, title=keyword)
    out = data["output_content"].strip()
    new = [p.strip() for p in re.split(r"\n\s*\n", out) if p.strip()]
    if len(new) != len(paras):
        new = _redistribute(paras, out)
    for i, t in zip(idxs, new):
        blocks[i] = Block("paragraph", t)
    return join_blocks(blocks), sum(len(p.split()) for p in paras)


def find_flagged(md: str, flagged_text: str) -> tuple[list[int], list[str]]:
    """Block indexes of paragraphs that contain the pasted flagged sentences, and sentences not found."""
    chunks = []
    for line in flagged_text.splitlines():
        chunks.extend(s for s in _SENT_RE.split(line.strip()) if len(s.split()) >= 3)
    blocks = split_markdown(md)
    plain = {i: _norm(to_plain(b.text)) for i, b in enumerate(blocks) if b.kind == "paragraph"}
    hits, missing = [], []
    for c in chunks:
        n = _norm(c)
        found = [i for i, p in plain.items() if n in p or n[:60] in p]
        if found:
            if found[0] not in hits:
                hits.append(found[0])
        else:
            missing.append(c.strip())
    return sorted(hits), missing


# ---------------------------------------------------------------- readability
def _syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def readability(md: str) -> dict:
    """Flesch reading ease (60-80 = easy, under 50 = hard) and count of sentences over 35 words."""
    sents = [s for b in split_markdown(md) if b.kind == "paragraph" for s in sentences(b.text)]
    words = [w for s in sents for w in s.split()]
    if len(sents) < 3 or not words:
        return {"flesch": None, "long_sentences": 0}
    syl = sum(_syllables(w) for w in words)
    flesch = 206.835 - 1.015 * (len(words) / len(sents)) - 84.6 * (syl / len(words))
    return {"flesch": round(flesch, 1), "long_sentences": sum(1 for s in sents if len(s.split()) > 35)}


# ---------------------------------------------------------------- approach L: local score -> fix loop (no humanizer API)
def _predictable_words(sent_info: list, n: int = 6) -> list[str]:
    import localdetect
    words = []
    for s, _ in sorted(sent_info, key=lambda x: x[1])[:3]:          # the 3 lowest-perplexity sentences
        lp = localdetect.token_logprobs(s)
        words += [t.strip() for t, v in sorted(lp, key=lambda x: -x[1])
                  if t.strip().isalpha() and len(t.strip()) >= 4][:3]
    return list(dict.fromkeys(words))[:n]


def _local_fix_para(blocks: list[Block], i: int, info: dict, keyword: str, usage: Usage, rewriter: str) -> str:
    import localdetect
    para = blocks[i].text
    prev = next((b.text for b in reversed(blocks[:i]) if b.kind == "paragraph"), "")
    # 1) free word swap in the two most predictable sentences
    new = para
    protect = (keyword,) + tuple(_NUM_RE.findall(para))
    for s, _ in sorted(info["sentences"], key=lambda x: x[1])[:2]:
        if s in new and not _LINK_RE.search(s):
            new = new.replace(s, localdetect.swap_predictable_words(s, to_plain(prev)[-400:], protect=protect), 1)
    # 2) targeted LLM rewrite with exactly what the scorer found
    sents = [s for s, _ in info["sentences"]]
    user = prompts.TARGETED_FIX_USER.format(
        keyword=keyword, words=", ".join(_predictable_words(info["sentences"])) or "(none)",
        lengths="/".join(str(len(s.split())) for s in sents), burst=info.get("burst"),
        tells=info.get("tells") or "none", prev=prev[:800] or "(none)", para=new)
    system = prompts.TARGETED_FIX_SYSTEM.format(keyword=keyword)
    for attempt in range(2):
        out = call_llm(rewriter, system, user, temperature=1.0 + 0.1 * attempt, usage=usage).strip().strip('"').strip()
        if _safe(para, out, keyword):
            return out
    return new if _safe(para, new, keyword) else para


def run_local_loop(md: str, keyword: str, usage: Usage, rewriter: str, rounds: int | None = None,
                   target: float | None = None, log=print, on_round=None) -> tuple[str, list[dict]]:
    """Score each paragraph locally, fix the worst share (word swap + targeted rewrite), rescore, repeat.
    on_round(n, md, doc_score) is called after each round so every round can be saved as a version."""
    import localdetect
    rounds = config.LOCAL_ROUNDS if rounds is None else rounds
    target = config.LOCAL_TARGET if target is None else target
    history = []
    for rnd in range(0, rounds + 1):
        blocks = split_markdown(md)
        infos, ctx = {}, ""
        for i, b in enumerate(blocks):
            plain = to_plain(b.text)
            if b.kind == "paragraph" and len(plain.split()) >= 8:
                infos[i] = localdetect.score_paragraph(plain, ctx[-600:])
            ctx = (ctx + " " + plain).strip()
        scored = {i: r for i, r in infos.items() if r.get("score") is not None}
        words = {i: len(to_plain(blocks[i].text).split()) for i in scored}
        doc = round(sum(scored[i]["score"] * words[i] for i in scored) / max(1, sum(words.values())), 3) if scored else None
        history.append({"round": rnd, "local_score": doc,
                        "flagged": sum(1 for r in scored.values() if r["score"] >= target)})
        log(f"Local round {rnd}: score {doc} ({history[-1]['flagged']} paragraph(s) at or above {target})")
        if on_round:
            on_round(rnd, md, doc)
        if doc is None or doc < target or rnd == rounds:
            break
        worst = sorted((i for i in scored if scored[i]["score"] >= target), key=lambda i: -scored[i]["score"])
        worst = worst[:max(1, math.ceil(len(scored) * config.LOCAL_WORST_SHARE))]
        with ThreadPoolExecutor(max_workers=config.REWRITE_WORKERS) as ex:
            news = list(ex.map(lambda i: _local_fix_para(blocks, i, scored[i], keyword, usage, rewriter), worst))
        for i, new in zip(worst, news):
            blocks[i] = Block("paragraph", new)
        history[-1]["rewritten"] = len(worst)
        md = cleanup(join_blocks(blocks))
    return md, history
