"""Humanize an article on your CPU with your trained BART model. No GPU, no API calls.

    python finetune/run_bart.py --input article.md --output article.human.md --keyword "your keyword"

For each prose paragraph it writes --n versions, drops any that lost a number, link or the keyword
(or changed length too much), and keeps the one that changed the wording most while staying close in meaning.
Headings, lists and tables are left exactly as they are.
"""
from __future__ import annotations

import argparse
import difflib
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from article import Block, join_blocks, split_markdown  # noqa: E402
from humanize import _safe, variety  # noqa: E402

MAX_WORDS = 300                      # BART was trained on 80-300 word passages


def load(model_dir: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    model.eval()
    return tok, model


def generate(tok, model, text: str, n: int) -> list[str]:
    import torch

    ids = tok(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        outs = model.generate(**ids, do_sample=True, top_p=0.9, temperature=1.0, num_return_sequences=n,
                              max_new_tokens=int(ids["input_ids"].shape[1] * 1.6) + 20, no_repeat_ngram_size=4)
    return [tok.decode(o, skip_special_tokens=True).strip() for o in outs]


def chunks(paragraph: str) -> list[str]:
    """Split paragraphs longer than MAX_WORDS at sentence ends."""
    if len(paragraph.split()) <= MAX_WORDS:
        return [paragraph]
    out, cur = [], []
    for s in re.split(r"(?<=[.!?])\s+", paragraph):
        if cur and len(" ".join(cur + [s]).split()) > MAX_WORDS:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def pick(original: str, candidates: list[str], keyword: str) -> str:
    """Keep the safe candidate that changed most (but not into something unrelated)."""
    best, best_score = original, -1.0
    for c in candidates:
        if not _safe(original, c, keyword):
            continue
        sim = difflib.SequenceMatcher(None, original.lower(), c.lower()).ratio()
        if sim < 0.25:                    # changed so much it's probably off-topic
            continue
        score = (1 - sim) + 0.3 * (variety(c) or 0)
        if score > best_score:
            best, best_score = c, score
    return best


def humanize_markdown(md: str, tok, model, n: int, keyword: str, log=print) -> tuple[str, int, int]:
    blocks = split_markdown(md)
    paras = [i for i, b in enumerate(blocks) if b.kind == "paragraph"]
    changed = 0
    for k, i in enumerate(paras, 1):
        parts = []
        for part in chunks(blocks[i].text):
            if len(part.split()) < 12:       # too short to be worth rewriting
                parts.append(part)
                continue
            new = pick(part, generate(tok, model, part, n), keyword)
            changed += new != part
            parts.append(new)
        blocks[i] = Block("paragraph", " ".join(parts))
        log(f"  paragraph {k}/{len(paras)} done")
    return join_blocks(blocks), changed, len(paras)


def main():
    ap = argparse.ArgumentParser(description="Humanize a Markdown/text article with your BART model (CPU)")
    ap.add_argument("--input", required=True, help=".md or .txt article")
    ap.add_argument("--output", help="output file (default: <input>.human.md)")
    ap.add_argument("--model", default=str(ROOT / "models" / "humanizer-bart"), help="trained model folder")
    ap.add_argument("--n", type=int, default=4, help="versions per paragraph (more = better pick, slower)")
    ap.add_argument("--keyword", default="", help="keyword that must stay in the text")
    a = ap.parse_args()

    if not Path(a.model).exists():
        sys.exit(f"Model folder not found: {a.model}\nUnzip humanizer-bart.zip into models/humanizer-bart/")
    t0 = time.time()
    print(f"Loading model from {a.model}…")
    tok, model = load(a.model)
    md = Path(a.input).read_text(encoding="utf-8")
    out, changed, total = humanize_markdown(md, tok, model, a.n, a.keyword)
    dest = Path(a.output or Path(a.input).with_suffix(".human.md"))
    dest.write_text(out, encoding="utf-8")
    print(f"Rewrote {changed} passage(s) across {total} paragraph(s) in {time.time() - t0:.0f}s → {dest}")
    print("Paste it into QuillBot's AI Detector, and read it: check numbers and names.")


if __name__ == "__main__":
    main()
