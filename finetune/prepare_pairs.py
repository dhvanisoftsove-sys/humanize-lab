
"""Generate AI-style -> human-original fine-tuning pairs using Gemini."""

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

import config
from article import split_markdown, to_plain
from llm import Usage, call_llm

DATA = Path(__file__).resolve().parent / "data"

HUMANIZER_SYSTEM = (
    "Rewrite the text so it reads as if a person wrote it. "
    "Keep the meaning, every fact and number, and the order of ideas. "
    "Return only the rewritten text."
)

AIFY_PROMPTS = [
    (
        "Rewrite the passage below the way a typical AI assistant "
        "would write it for a blog: polished, clear, well-organized, "
        "neutral and confident. Keep every fact, number, name and "
        "the order of ideas. Keep roughly the same length. "
        "Output only the rewritten passage, no preamble."
    ),
    (
        "You are an AI writing assistant producing a section of an "
        "SEO blog post. Rewrite the passage below in your natural "
        "default style. Keep all facts, numbers, names and the same "
        "order of ideas, about the same length. Output only the passage."
    ),
    (
        "Paraphrase the passage below into clean, professional web copy, "
        "as an AI content tool would. Keep the same facts, numbers, "
        "order and similar length. Output only the paraphrased passage."
    ),
]

_NUM = re.compile(r"\d[\d,.]*%?")


def load_texts(paths: list[Path]) -> list[tuple[str, str]]:
    result = []

    for base in paths:
        if not base.exists():
            print(f"Warning: input path does not exist: {base}")
            continue

        files = (
            [base]
            if base.is_file()
            else sorted(
                list(base.rglob("*.txt")) +
                list(base.rglob("*.md"))
            )
        )

        for file in files:
            if file.name.lower() == "readme.md":
                continue

            try:
                source = str(file.relative_to(ROOT))
            except ValueError:
                source = str(file)

            content = file.read_text(
                encoding="utf-8",
                errors="ignore",
            )
            result.append((source, content))

    return result


def passages(text: str, lo: int = 80, hi: int = 300) -> list[str]:
    """Group consecutive prose paragraphs into 80-300 word passages."""
    result = []
    current = []

    def flush():
        if current:
            passage = "\n\n".join(current)
            if lo <= len(passage.split()) <= hi:
                result.append(passage)
            current.clear()

    for block in split_markdown(text):
        if block.kind != "paragraph":
            flush()
            continue

        content = to_plain(block.text).strip()
        count = len(content.split())

        if count < 8 or content.count("http") > 1:
            continue

        if count > hi:
            flush()
            continue

        current_count = sum(len(part.split()) for part in current)

        if current_count + count > hi:
            flush()

        current.append(content)

        if sum(len(part.split()) for part in current) >= 180:
            flush()

    flush()
    return result


def key(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.lower())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def aify(
    human: str,
    model: str,
    prompt: str,
    usage: Usage,
) -> str | None:
    output = call_llm(
        model,
        prompt,
        human,
        temperature=0.8,
        max_tokens=900,
        usage=usage,
    ).strip()

    output = re.sub(
        r"^(here('|’)s|sure|certainly)[^\n]*\n+",
        "",
        output,
        flags=re.I,
    ).strip()

    if not output:
        return None

    ratio = len(output.split()) / max(1, len(human.split()))

    if not 0.7 <= ratio <= 1.5:
        return None

    if not set(_NUM.findall(human)) <= set(_NUM.findall(output)):
        return None

    if key(output) == key(human):
        return None

    similarity = difflib.SequenceMatcher(
        None,
        output.lower(),
        human.lower(),
    ).ratio()

    if similarity > 0.85:
        return None

    return output


def to_chat(ai: str, human: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": HUMANIZER_SYSTEM},
            {"role": "user", "content": ai},
            {"role": "assistant", "content": human},
        ]
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate AI-to-human training pairs using Gemini"
    )

    parser.add_argument(
        "--input",
        nargs="+",
        default=[str(ROOT / "samples")],
        help="Folders or files containing human-written articles",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=300,
        help="Maximum new pairs to attempt in this run",
    )
    parser.add_argument(
        "--variants",
        type=int,
        default=1,
        help="Number of AI versions per human passage",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=["gemini", "gemini_fast"],
        help="Gemini model profile(s) to use",
    )
    parser.add_argument(
        "--val",
        type=float,
        default=0.05,
        help="Share of source files reserved for validation",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel Gemini requests; keep low for free-tier limits",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count passages without making API calls",
    )

    args = parser.parse_args()

    if args.max < 0:
        parser.error("--max must be zero or greater")

    if args.variants < 1:
        parser.error("--variants must be at least 1")

    if not 0 <= args.val < 1:
        parser.error("--val must be at least 0 and less than 1")

    # Load and deduplicate human-written passages.
    texts = load_texts([Path(path) for path in args.input])
    pool = []
    seen = set()

    for source, content in texts:
        for passage in passages(content):
            passage_key = key(passage)

            if passage_key not in seen:
                seen.add(passage_key)
                pool.append((source, passage))

    print(
        f"{len(texts)} files -> {len(pool)} unique human passages "
        "(80-300 words)."
    )

    if args.dry_run:
        return

    if not pool:
        print("No passages found. Check your samples folder or --input.")
        return

    # Gemini only. No Claude/OpenAI fallback.
    models = args.models or ["gemini"]

    for model_name in models:
        if not config.ready(model_name):
            sys.exit(
                f"{model_name} is not ready. "
                "Check GEMINI_API_KEY and GEMINI_MODEL in .env."
            )

    DATA.mkdir(parents=True, exist_ok=True)
    pairs_file = DATA / "pairs.jsonl"

    # Resume: count existing pairs per human passage.
    done: dict[str, int] = {}

    if pairs_file.exists():
        for line_number, line in enumerate(
            pairs_file.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
                passage_key = row["human_key"]
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(
                    f"Invalid existing pairs.jsonl line {line_number}: {exc}"
                ) from exc

            done[passage_key] = done.get(passage_key, 0) + 1

    usage = Usage()
    jobs = []

    for index, (source, passage) in enumerate(pool):
        existing = done.get(key(passage), 0)

        for variant in range(existing, args.variants):
            prompt_index = (index + variant) % len(AIFY_PROMPTS)
            model_index = (index + variant) % len(models)

            jobs.append((
                source,
                passage,
                models[model_index],
                AIFY_PROMPTS[prompt_index],
            ))

    jobs = jobs[:args.max]

    print(
        f"{sum(done.values())} pairs already made; "
        f"creating up to {len(jobs)} more with Gemini..."
    )

    if not jobs:
        print("No new jobs. Existing passages already have the requested variants.")
    else:
        def work(job):
            source, human, model, prompt = job

            try:
                ai = aify(human, model, prompt, usage)
                return source, human, model, ai
            except Exception as exc:
                print(
                    f"  ! {type(exc).__name__}: {str(exc)[:250]}"
                )
                return source, human, model, None

        made = 0

        with open(pairs_file, "a", encoding="utf-8") as output:
            with ThreadPoolExecutor(
                max_workers=max(1, args.workers)
            ) as executor:
                for index, result in enumerate(
                    executor.map(work, jobs),
                    start=1,
                ):
                    source, human, model, ai = result

                    if ai:
                        row = {
                            "human_key": key(human),
                            "source": source,
                            "model": model,
                            "ai": ai,
                            "human": human,
                        }

                        output.write(
                            json.dumps(row, ensure_ascii=False) + "\n"
                        )
                        output.flush()
                        made += 1

                    if index % 25 == 0:
                        print(
                            f"  {index}/{len(jobs)} done | "
                            f"{made} kept | "
                            f"{usage.tokens_in + usage.tokens_out:,} tokens"
                        )

    # Rebuild train/validation files from all saved pairs.
    rows = [
        json.loads(line)
        for line in pairs_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    sources = sorted({row["source"] for row in rows})
    random.Random(7).shuffle(sources)

    n_val = (
        max(1, int(len(sources) * args.val))
        if len(sources) > 1 and args.val > 0
        else 0
    )
    val_sources = set(sources[:n_val])

    with (
        open(DATA / "train.jsonl", "w", encoding="utf-8") as train_file,
        open(DATA / "val.jsonl", "w", encoding="utf-8") as val_file,
        open(DATA / "bart_train.jsonl", "w", encoding="utf-8") as bart_train,
        open(DATA / "bart_val.jsonl", "w", encoding="utf-8") as bart_val,
    ):
        for row in rows:
            is_val = row["source"] in val_sources

            chat = to_chat(row["ai"], row["human"])
            bart = {"input": row["ai"], "target": row["human"]}

            chat_file = val_file if is_val else train_file
            bart_file = bart_val if is_val else bart_train

            chat_file.write(
                json.dumps(chat, ensure_ascii=False) + "\n"
            )
            bart_file.write(
                json.dumps(bart, ensure_ascii=False) + "\n"
            )

    n_train = sum(
        1 for row in rows if row["source"] not in val_sources
    )
    n_validation = len(rows) - n_train

    stats = {
        "pairs_total": len(rows),
        "train": n_train,
        "val": n_validation,
        "made_this_run": made if jobs else 0,
        "tokens_in": usage.tokens_in,
        "tokens_out": usage.tokens_out,
        "cost_this_run_usd": round(usage.cost, 4),
        "models": models,
        "system_prompt": HUMANIZER_SYSTEM,
    }

    (DATA / "stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    print("\nDataset generation completed.")
    print(f"New pairs: {made if jobs else 0}")
    print(f"Input tokens: {usage.tokens_in:,}")
    print(f"Output tokens: {usage.tokens_out:,}")
    print(f"Estimated cost: ${usage.cost:.4f}")
    print(f"Total pairs: {len(rows)}")
    print(f"Training: {n_train} | Validation: {n_validation}")

    print("\nBART training files:")
    print(DATA / "bart_train.jsonl")
    print(DATA / "bart_val.jsonl")

    print("\nQwen/Phi training files:")
    print(DATA / "train.jsonl")
    print(DATA / "val.jsonl")


if __name__ == "__main__":
    main()
