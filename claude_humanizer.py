"""
claude_humanizer.py - draft -> lint -> targeted rewrite pipeline for SEO articles (Claude API).

Drop this file into the project root (next to .env and samples/).
Reads the API key from .env (ANTHROPIC_API_KEY, or CLAUDE_API_KEY / ANTHROPIC_KEY).
Uses samples/*.txt as voice samples and saves output to runs/.

Usage:
    python claude_humanizer.py "best budget standing desks in India"
    python claude_humanizer.py "topic" --notes notes.txt --out runs/my-article.md
"""
import argparse
import re
import statistics
from pathlib import Path

import os
import time

import anthropic

ROOT = Path(__file__).resolve().parent


def load_env(path=ROOT / ".env"):
    """Load .env with python-dotenv if installed, else a tiny built-in parser."""
    try:
        from dotenv import load_dotenv
        load_dotenv(path)
        return
    except ImportError:
        pass
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
API_KEY = (os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY")
           or os.getenv("ANTHROPIC_KEY"))
if not API_KEY:
    raise SystemExit("No Anthropic key found in .env (expected ANTHROPIC_API_KEY=...)")

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")   # override in .env if you like
client = anthropic.Anthropic(api_key=API_KEY)

# Phrases that scream "LLM". Extend this list as you spot more in your outputs.
BANNED = [
    "delve", "in today's fast-paced", "in today's digital", "ever-evolving", "landscape",
    "navigate the", "it's important to note", "it is worth noting", "in conclusion",
    "unlock", "unleash", "game-changer", "seamless", "robust", "leverage", "elevate",
    "furthermore", "moreover", "additionally", "in summary", "embark", "tapestry",
    "whether you're a", "look no further", "dive into", "let's dive", "crucial",
    "comprehensive guide", "plays a vital role", "a testament to", "realm",
]

SYSTEM = """You are a seasoned blogger writing for real readers, not search engines.
Write like a specific person with opinions, not like an assistant.

Rules:
- Mix sentence lengths hard: some 3-6 word sentences, some long 30+ word ones. Fragments are fine.
- Use contractions. Use "I" and "you". Take sides; say what you'd actually pick and why.
- Use concrete specifics from the notes (numbers, names, prices, mistakes, anecdotes). Never invent stats.
- Do NOT follow the template intro -> H2s with 3 bullets -> "In conclusion". Vary section length.
  Some sections can be one paragraph. Use bullets only where a list is genuinely clearer.
- No summary paragraph at the end. End on a practical point or a personal take.
- Never use these words/phrases: {banned}
- Avoid em dashes; use commas, periods or parentheses.
- Output only the article in Markdown."""


def load_samples(folder=ROOT / "samples", max_chars=6000):
    texts = [p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.txt"))]
    joined = "\n\n---\n\n".join(texts)
    return joined[:max_chars]


def ask(system, user, max_tokens=4000):
    msg = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in msg.content if b.type == "text").strip()


def draft(topic, notes, samples):
    user = f"""Write a ~1200 word blog post on: {topic}

My notes / first-hand info (use these, they are what makes the post worth reading):
{notes or "(none provided - keep claims modest and general, do not invent numbers)"}

Here are samples of MY writing. Match the voice, rhythm, and quirks, not the topic:
<samples>
{samples or "(no samples)"}
</samples>"""
    return ask(SYSTEM.format(banned=", ".join(BANNED)), user)


def lint(text):
    """Cheap, deterministic checks for common AI tells. Returns list of issues."""
    issues = []
    low = text.lower()
    hits = sorted({b for b in BANNED if b in low})
    if hits:
        issues.append(f"Remove these phrases: {', '.join(hits)}")

    prose = re.sub(r"^\s*(#|[-*]|\d+\.).*$", "", text, flags=re.M)  # skip headings/bullets
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", prose) if len(s.split()) > 0]
    lengths = [len(s.split()) for s in sentences]
    if len(lengths) > 5:
        sd = statistics.pstdev(lengths)
        short = sum(1 for n in lengths if n <= 6) / len(lengths)
        if sd < 8:
            issues.append(f"Sentence lengths too uniform (stdev {sd:.1f}). Add very short and very long sentences.")
        if short < 0.10:
            issues.append("Too few short punchy sentences (<=6 words). Add some.")

    bullets = len(re.findall(r"^\s*[-*]\s", text, flags=re.M))
    if bullets > 15:
        issues.append(f"{bullets} bullet points. Convert most into prose.")
    if text.count("—") > 2:
        issues.append("Too many em dashes. Replace with commas or periods.")
    if re.search(r"^#+\s*(conclusion|final thoughts|wrapping up)", low, flags=re.M):
        issues.append("Drop the 'Conclusion' section; end on a concrete takeaway.")
    return issues


def rewrite(text, issues, samples):
    system = SYSTEM.format(banned=", ".join(BANNED))
    user = f"""Revise this article. Fix ONLY these problems, keep facts and structure otherwise:
- """ + "\n- ".join(issues) + f"""

Voice reference:
<samples>
{samples[:3000]}
</samples>

<article>
{text}
</article>"""
    return ask(system, user)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("topic")
    ap.add_argument("--notes", help="path to a text file with your own facts/anecdotes")
    ap.add_argument("--out", help="output path (default: runs/article-<timestamp>.md)")
    ap.add_argument("--max-passes", type=int, default=2)
    args = ap.parse_args()

    notes = ""
    if args.notes:
        np_ = Path(args.notes)
        if np_.exists():
            notes = np_.read_text(encoding="utf-8")
        else:
            print(f"Warning: notes file '{np_}' not found, continuing without notes.")
    samples = load_samples()
    print(f"Model: {MODEL} | voice samples: {len(samples)} chars")
    out = Path(args.out) if args.out else ROOT / "runs" / f"article-{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)

    text = draft(args.topic, notes, samples)
    for i in range(args.max_passes):
        issues = lint(text)
        print(f"Pass {i}: {len(issues)} issue(s)")
        for x in issues:
            print("  -", x)
        if not issues:
            break
        text = rewrite(text, issues, samples)

    remaining = lint(text)
    out.write_text(text, encoding="utf-8")
    print(f"\nSaved {out}. Remaining issues: {remaining or 'none'}")
    print("Final step: spend 10 min adding one real anecdote/opinion before publishing.")


if __name__ == "__main__":
    main()