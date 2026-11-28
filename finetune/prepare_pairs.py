"""Build a fine-tuning dataset for a humanizer model:  AI-style passage  ->  human original.

1. Reads human-written articles (.txt / .md) from samples/ (all sub-folders) or --input.
2. Cuts them into 80-300 word passages of prose (headings, lists and tables are skipped).
3. Asks Claude / GPT to rewrite each passage the way an AI assistant would write it.
4. Writes chat-format JSONL:  system + user (AI version) -> assistant (human original).

    python finetune/prepare_pairs.py --dry-run          # count passages, no API calls
    python finetune/prepare_pairs.py --max 300          # small first dataset (~$1-3)
    python finetune/prepare_pairs.py --max 2000 --variants 2   # 2 AI versions per passage (more data)

Output (finetune/data/):
  train.jsonl / val.jsonl            chat format, for Qwen / Phi (train_humanizer_colab.py)
  bart_train.jsonl / bart_val.jsonl  {"input": AI text, "target": human text}, for BART (train_bart_colab.py)
  stats.json
Resumable: pairs already in finetune/data/pairs.jsonl are skipped on the next run.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from article import split_markdown, to_plain  # noqa: E402
from llm import Usage, call_llm  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"

# Same system prompt is used at training time and when the trained model runs.
HUMANIZER_SYSTEM = ("Rewrite the text so it reads as if a person wrote it. Keep the meaning, every fact and "
                    "number, and the order of ideas. Return only the rewritten text.")

AIFY_PROMPTS = [
    "Rewrite the passage below the way a typical AI assistant would write it for a blog: polished, clear, "
    "well-organized, neutral and confident. Keep every fact, number, name and the order of ideas. Keep roughly "
    "the same length (80-120%). Output only the rewritten passage, no preamble.",
    "You are an AI writing assistant producing a section of an SEO blog post. Rewrite the passage below in your "
    "own natural default style. Keep all facts, numbers and names and the same order of ideas, about the same "
    "length. Output only the passage.",
    "Paraphrase the passage below into clean, professional web copy, as an AI content tool would. Same facts, "
    "same numbers, same order, similar length. Output only the paraphrased passage.",
]

_NUM = re.compile(r"\d[\d,.]*%?")


# ---------------------------------------------------------------- passages
def load_texts(paths: list[Path]) -> list[tuple[str, str]]:
    out = []
    for base in paths:
        files = [base] if base.is_file() else sorted(list(base.rglob("*.txt")) + list(base.rglob("*.md")))
        for f in files:
            if f.name.lower() == "readme.md":
                continue
            out.append((str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f),
                        f.read_text(encoding="utf-8", errors="ignore")))
    return out


def passages(text: str, lo: int = 80, hi: int = 300) -> list[str]:
    """Group consecutive prose paragraphs into passages of lo..hi words. Headings/lists/tables end a group."""
    out, cur = [], []

    def flush():
        if cur:
            p = "\n\n".join(cur)
            if lo <= len(p.split()) <= hi:
                out.append(p)
        cur.clear()

    for b in split_markdown(text):
        if b.kind != "paragraph":
            flush()
            continue
        t = to_plain(b.text).strip()
        n = len(t.split())
        if n < 8 or t.count("http") > 1:
            continue
        if n > hi:                                   # one very long paragraph: use it alone if it fits
            flush()
            continue
        if sum(len(c.split()) for c in cur) + n > hi:
            flush()
        cur.append(t)
        if sum(len(c.split()) for c in cur) >= 180:   # aim for ~180-300 word passages
            flush()
    flush()
    return out


def key(s: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", s.lower()).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- AI versions
def aify(human: str, model: str, prompt: str, usage: Usage) -> str | None:
    out = call_llm(model, prompt, human, temperature=0.8, max_tokens=900, usage=usage).strip()
    out = re.sub(r"^(here('|’)s|sure|certainly)[^\n]*\n+", "", out, flags=re.I).strip()
    ratio = len(out.split()) / max(1, len(human.split()))
    if not (0.7 <= ratio <= 1.5):
        return None
    if not set(_NUM.findall(human)) <= set(_NUM.findall(out)):
        return None                                  # the AI version must keep the facts
    if key(out) == key(human):
        return None
    # Too close to the human original = nothing for the model to learn from.
    if difflib.SequenceMatcher(None, out.lower(), human.lower()).ratio() > 0.85:
        return None
    return out


def to_chat(ai: str, human: str) -> dict:
    return {"messages": [{"role": "system", "content": HUMANIZER_SYSTEM},
                         {"role": "user", "content": ai},
                         {"role": "assistant", "content": human}]}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Make AI -> human training pairs")
    ap.add_argument("--input", nargs="+", default=[str(ROOT / "samples")], help="folders or files of human text")
    ap.add_argument("--max", type=int, default=300, help="max pairs to create in this run")
    ap.add_argument("--variants", type=int, default=1,
                    help="AI versions per human passage (2 = twice the pairs, different models/prompts)")
    ap.add_argument("--models", nargs="+", default=None, choices=list(config.MODELS),
                    help="models that write the AI versions (default: every ready main model, in turn)")
    ap.add_argument("--val", type=float, default=0.05, help="share kept for validation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="only count passages")
    a = ap.parse_args()

    texts = load_texts([Path(p) for p in a.input])
    pool, seen = [], set()
    for src, t in texts:
        for p in passages(t):
            k = key(p)
            if k not in seen:
                seen.add(k)
                pool.append((src, p))
    print(f"{len(texts)} files → {len(pool)} unique human passages (80-300 words).")
    if a.dry_run or not pool:
        if not pool:
            print("Add human-written articles first (python seed_samples.py, or --input your_folder).")
        return

    models = a.models or [m for m in ("claude", "openai") if config.ready(m)]
    if not models:
        sys.exit("No model ready: set ANTHROPIC_API_KEY and/or OPENAI_API_KEY + OPENAI_MODEL in .env")

    DATA.mkdir(parents=True, exist_ok=True)
    pairs_file = DATA / "pairs.jsonl"
    done: dict[str, int] = {}
    if pairs_file.exists():
        for line in pairs_file.read_text(encoding="utf-8").splitlines():
            k = json.loads(line)["human_key"]
            done[k] = done.get(k, 0) + 1
    usage, rng = Usage(), random.Random(42)
    jobs = []
    for i, (s, p) in enumerate(pool):
        for v in range(done.get(key(p), 0), a.variants):
            # each variant uses a different model and prompt, so the AI versions differ
            jobs.append((s, p, models[(i + v) % len(models)], AIFY_PROMPTS[(i + v) % len(AIFY_PROMPTS)]))
    jobs = jobs[: a.max]
    print(f"{sum(done.values())} pairs already made; creating up to {len(jobs)} more with {', '.join(models)}…")

    def work(job):
        src, human, model, prompt = job
        try:
            return src, human, model, aify(human, model, prompt, usage)
        except Exception as e:
            print(f"  ! {type(e).__name__}: {str(e)[:120]}")
            return src, human, model, None

    made = 0
    with open(pairs_file, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, (src, human, model, ai) in enumerate(ex.map(work, jobs), 1):
            if ai:
                f.write(json.dumps({"human_key": key(human), "source": src, "model": model,
                                    "ai": ai, "human": human}, ensure_ascii=False) + "\n")
                made += 1
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)} done · {made} kept · ${usage.cost:.2f}")

    # Rebuild train/val from all pairs (split by source file, so val articles are unseen in training)
    rows = [json.loads(l) for l in pairs_file.read_text(encoding="utf-8").splitlines()]
    sources = sorted({r["source"] for r in rows})
    random.Random(7).shuffle(sources)
    n_val = max(1, int(len(sources) * a.val)) if len(sources) > 1 else 0
    val_sources = set(sources[:n_val])
    with open(DATA / "train.jsonl", "w", encoding="utf-8") as tr, open(DATA / "val.jsonl", "w", encoding="utf-8") as va, \
            open(DATA / "bart_train.jsonl", "w", encoding="utf-8") as btr, \
            open(DATA / "bart_val.jsonl", "w", encoding="utf-8") as bva:
        for r in rows:
            is_val = r["source"] in val_sources
            (va if is_val else tr).write(json.dumps(to_chat(r["ai"], r["human"]), ensure_ascii=False) + "\n")
            (bva if is_val else btr).write(json.dumps({"input": r["ai"], "target": r["human"]},
                                                      ensure_ascii=False) + "\n")
    n_tr = sum(1 for r in rows if r["source"] not in val_sources)
    stats = {"pairs_total": len(rows), "train": n_tr, "val": len(rows) - n_tr, "made_this_run": made,
             "cost_this_run_usd": round(usage.cost, 3), "models": models, "system_prompt": HUMANIZER_SYSTEM}
    (DATA / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nKept {made} new pairs (${usage.cost:.2f}). Total {len(rows)}: {n_tr} train / {len(rows) - n_tr} val.")
    print(f"For BART: upload {DATA / 'bart_train.jsonl'} and {DATA / 'bart_val.jsonl'} to Colab.")
    print(f"For Qwen/Phi: upload {DATA / 'train.jsonl'} and {DATA / 'val.jsonl'} instead.")


if __name__ == "__main__":
    main()
