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

import re
from concurrent.futures import ThreadPoolExecutor

import requests

import config
import prompts
import statistics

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
    return {"variety": round(statistics.mean(vals), 2) if vals else None, "ai_phrases": ai_phrases(md)}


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