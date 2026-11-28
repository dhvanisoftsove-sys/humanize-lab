"""Check your training data before uploading it to Colab.

    python finetune/check_data.py

Prints: pairs per source folder, lengths, how different the AI and human sides are, train/val sizes,
and writes finetune/data/preview.md with 10 random pairs side by side so you can read them.
"""
import difflib
import json
import random
import statistics
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def main():
    pairs_file = DATA / "pairs.jsonl"
    if not pairs_file.exists():
        print("No data yet. Run:  python finetune/prepare_pairs.py --max 300")
        return
    rows = [json.loads(l) for l in pairs_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_area = Counter(Path(r["source"]).parent.name or "samples" for r in rows)
    words_h = [len(r["human"].split()) for r in rows]
    words_a = [len(r["ai"].split()) for r in rows]
    sim = [difflib.SequenceMatcher(None, r["ai"].lower(), r["human"].lower()).ratio() for r in rows]
    n_tr = sum(1 for _ in open(DATA / "bart_train.jsonl", encoding="utf-8")) if (DATA / "bart_train.jsonl").exists() else 0
    n_va = sum(1 for _ in open(DATA / "bart_val.jsonl", encoding="utf-8")) if (DATA / "bart_val.jsonl").exists() else 0

    print(f"Pairs: {len(rows)}  (train {n_tr} / val {n_va})")
    print(f"Unique human passages: {len({r['human_key'] for r in rows})}")
    print("By source folder: " + ", ".join(f"{k} {v}" for k, v in by_area.most_common()))
    print(f"Words per passage: human avg {statistics.mean(words_h):.0f}, AI avg {statistics.mean(words_a):.0f}")
    print(f"AI vs human similarity: avg {statistics.mean(sim):.2f} (lower = more for the model to learn; 0.3-0.7 is good)")
    print("Models used: " + ", ".join(f"{k} {v}" for k, v in Counter(r.get('model', '?') for r in rows).items()))

    verdict = ("Too little data: aim for 2,000+ pairs for BART." if len(rows) < 500 else
               "Usable for a first test; 2,000+ pairs is better." if len(rows) < 2000 else "Good amount of data.")
    print("\n" + verdict)
    if max(by_area.values()) / len(rows) > 0.7 and len(by_area) > 1:
        print("One source is over 70% of the data: the model will mostly learn that site's voice. Add other sources.")
    elif len(by_area) == 1:
        print("All data comes from one source: add others (globalvoices, opensource, your own posts) for a broader voice.")

    sample = random.Random(1).sample(rows, min(10, len(rows)))
    with open(DATA / "preview.md", "w", encoding="utf-8") as f:
        for i, r in enumerate(sample, 1):
            f.write(f"## Pair {i}  ({r['source']}, {r.get('model', '?')})\n\n**AI input**\n\n{r['ai']}\n\n"
                    f"**Human target**\n\n{r['human']}\n\n---\n\n")
    print(f"\nRead {DATA / 'preview.md'} to spot bad pairs (garbled text, menus, quotes, non-English).")


if __name__ == "__main__":
    main()
