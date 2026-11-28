"""Article generation and Markdown block handling."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import config
import prompts
from llm import Usage, call_llm


@dataclass
class Block:
    kind: str   # heading | paragraph | list | table | other
    text: str


@dataclass
class ArticleOptions:
    keyword: str
    secondary: str = ""
    audience: str = "small business owners"
    words: int = 1500
    brand: str = ""
    facts: str = ""
    samples: str = ""            # human writing samples for style imitation
    include_faq: bool = False    # FAQ sections read as very AI-like; off by default
    notes: str = ""              # your own rough notes, for approach G
    author_name: str = "Editorial Team"
    author_url: str = ""
    site_name: str = "Example Site"
    site_url: str = "https://example.com"
    logo_url: str = ""
    image_url: str = ""


# ---------------------------------------------------------------- blocks
_LIST_RE = re.compile(r"^\s*([-*+]|\d+[.)])\s+")


def split_markdown(md: str) -> list[Block]:
    blocks: list[Block] = []
    for chunk in re.split(r"\n\s*\n", md.strip()):
        chunk = chunk.strip("\n")
        if not chunk.strip():
            continue
        first = chunk.lstrip()
        if first.startswith("#"):
            # A heading line may be glued to the paragraph after it.
            lines = chunk.split("\n")
            blocks.append(Block("heading", lines[0].strip()))
            rest = "\n".join(lines[1:]).strip()
            if rest:
                blocks.extend(split_markdown(rest))
        elif first.startswith("|"):
            blocks.append(Block("table", chunk))
        elif all(_LIST_RE.match(l) or l.startswith("  ") for l in chunk.split("\n") if l.strip()):
            blocks.append(Block("list", chunk))
        elif first.startswith(("```", ">", "<")):
            blocks.append(Block("other", chunk))
        else:
            blocks.append(Block("paragraph", chunk))
    return blocks


def join_blocks(blocks: list[Block]) -> str:
    return "\n\n".join(b.text for b in blocks) + "\n"


def to_plain(md_text: str) -> str:
    t = re.sub(r"^#+\s*", "", md_text, flags=re.M)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)   # links -> anchor text
    t = re.sub(r"[*_`]{1,3}", "", t)
    t = re.sub(r"^\s*([-*+]|\d+[.)])\s+", "", t, flags=re.M)
    t = re.sub(r"^\|.*\|$", lambda m: m.group(0).replace("|", " "), t, flags=re.M)
    return t.strip()


def plain_with_spans(blocks: list[Block]) -> tuple[str, list[tuple[int, int]]]:
    """Plain text of the whole article plus the (start, end) char span of each block."""
    parts, spans, pos = [], [], 0
    for b in blocks:
        p = to_plain(b.text)
        spans.append((pos, pos + len(p)))
        parts.append(p)
        pos += len(p) + 2
    return "\n\n".join(parts), spans


def word_count(md: str) -> int:
    return len(to_plain(md).split())


def title_of(md: str) -> str:
    m = re.search(r"^#\s+(.+)$", md, flags=re.M)
    return m.group(1).strip() if m else ""


# ---------------------------------------------------------------- generation
def generate_draft(opts: ArticleOptions, *, styled: bool, usage: Usage, drafter: str = "claude") -> str:
    samples_block = ""
    if styled and opts.samples.strip():
        samples_block = prompts.SAMPLES_BLOCK.format(samples=opts.samples.strip()[:12000])
    user = prompts.ARTICLE_USER.format(
        keyword=opts.keyword,
        secondary=opts.secondary or "(none)",
        audience=opts.audience,
        words=opts.words,
        brand=opts.brand or "(none)",
        facts=opts.facts or "(none)",
        format=prompts.ARTICLE_FORMAT.format(faq=prompts.FAQ_LINE if opts.include_faq else ""),
        samples_block=samples_block,
    )
    system = prompts.STYLE_SYSTEM if styled else prompts.BASELINE_SYSTEM
    md = call_llm(drafter, system, user, temperature=1.0 if styled else 0.7, max_tokens=12000, usage=usage)
    # Strip accidental code fences
    md = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", md.strip())
    return md.strip() + "\n"


def generate_meta(md: str, opts: ArticleOptions, usage: Usage) -> dict:
    fallback = {
        "title": title_of(md)[:60] or opts.keyword.title(),
        "meta_description": "",
        "slug": re.sub(r"[^a-z0-9]+", "-", opts.keyword.lower()).strip("-"),
        "excerpt": "",
    }
    try:
        raw = call_llm(config.fast_model(), prompts.META_SYSTEM,
                       prompts.META_USER.format(keyword=opts.keyword, article=md[:8000]),
                       temperature=0.3, max_tokens=600, usage=usage)
        m = re.search(r"\{.*\}", raw, flags=re.S)
        data = json.loads(m.group(0)) if m else {}
        return {**fallback, **{k: v for k, v in data.items() if v}}
    except Exception:
        return fallback


def _clean_md(md: str) -> str:
    return re.sub(r"^```(?:markdown)?\s*|\s*```$", "", md.strip()).strip()


def _format_line(opts: ArticleOptions) -> str:
    return prompts.ARTICLE_FORMAT.format(faq=prompts.FAQ_LINE if opts.include_faq else "")


# ---------------------------------------------------------------- approach G: from your notes
def generate_from_notes(opts: ArticleOptions, *, usage: Usage, drafter: str = "claude") -> str:
    if not opts.notes.strip():
        raise RuntimeError("Approach G needs your notes: type them in the 'Your notes' box.")
    user = prompts.NOTES_USER.format(keyword=opts.keyword, audience=opts.audience, words=opts.words,
                                     format=_format_line(opts), notes=opts.notes.strip())
    md = call_llm(drafter, prompts.NOTES_SYSTEM, user, temperature=0.7, max_tokens=12000, usage=usage)
    return _clean_md(md) + "\n"


def own_words_share(notes: str, md: str) -> float | None:
    """Share of the article's 4-word phrases that come straight from your notes (0-1)."""
    def grams(t):
        w = re.findall(r"[a-z0-9']+", to_plain(t).lower())
        return [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    art, src = grams(md), set(grams(notes))
    if not art or not src:
        return None
    return round(sum(g in src for g in art) / len(art), 2)


# ---------------------------------------------------------------- approach H: section by section
def generate_by_sections(opts: ArticleOptions, *, usage: Usage, drafter: str = "claude") -> str:
    raw = call_llm(drafter, prompts.OUTLINE_SYSTEM, prompts.OUTLINE_USER.format(
        keyword=opts.keyword, secondary=opts.secondary or "(none)", audience=opts.audience, words=opts.words,
        facts=opts.facts or "(none)", faq=prompts.OUTLINE_FAQ if opts.include_faq else ""),
        temperature=0.5, max_tokens=2000, usage=usage)
    m = re.search(r"\{.*\}", raw, flags=re.S)
    plan = json.loads(m.group(0)) if m else {}
    title = (plan.get("title") or opts.keyword.title()).strip()
    sections = [s for s in plan.get("sections", []) if s.get("heading")][:7] or [
        {"heading": opts.keyword.capitalize(), "points": "the main answer, with practical detail"}]

    samples_block = ""
    if opts.samples.strip():
        samples_block = prompts.SAMPLES_BLOCK.format(samples=opts.samples.strip()[:8000])
    per = max(120, int(opts.words / (len(sections) + 1)))
    common = dict(title=title, keyword=opts.keyword, audience=opts.audience, brand=opts.brand or "(none)",
                  facts=opts.facts or "(none)", samples_block=samples_block)

    parts = [_clean_md(call_llm(drafter, prompts.STYLE_SYSTEM, prompts.INTRO_USER.format(
        points=plan.get("intro_points", "what the reader will get and the short answer"), n_words=per, **common),
        temperature=1.0, max_tokens=3000, usage=usage))]
    for i, sec in enumerate(sections, 1):
        prev_tail = to_plain(parts[-1])[-300:].replace('"', "'")
        text = call_llm(drafter, prompts.STYLE_SYSTEM, prompts.SECTION_USER.format(
            i=i, n=len(sections), prev_tail=prev_tail, heading=sec["heading"].strip(),
            points=sec.get("points", ""), n_words=per, **common), temperature=1.0, max_tokens=3000, usage=usage)
        text = _clean_md(text)
        if not text.lstrip().startswith("## "):
            text = f"## {sec['heading'].strip()}\n\n{text}"
        parts.append(text)
    if not parts[0].lstrip().startswith("# "):
        parts[0] = f"# {title}\n\n{parts[0]}"
    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------- approach I: combined pipeline
def _note_lines(notes: str) -> list[str]:
    lines = [re.sub(r"^\s*([-*\u2022]|\d+[.)])\s*", "", l).strip() for l in notes.splitlines()]
    return [l for l in lines if l]


def generate_combined(opts: ArticleOptions, *, usage: Usage, writers: list[str], samples: list[str],
                      shape: str, log=print) -> str:
    """Notes + 2 example articles + outline with a random shape + section-by-section writing,
    alternating between the writer models."""
    notes = _note_lines(opts.notes)
    if not notes:
        raise RuntimeError("Approach I needs your notes: type 10-20 bullet points in the 'Your notes' box.")
    shape_text = prompts.SHAPES[shape]
    numbered = "\n".join(f"{i}. {n}" for i, n in enumerate(notes, 1))
    raw = call_llm(writers[0], prompts.OUTLINE_SYSTEM, prompts.COMBINED_OUTLINE_USER.format(
        keyword=opts.keyword, audience=opts.audience, words=opts.words, shape=shape_text, notes=numbered,
        faq=prompts.OUTLINE_FAQ if opts.include_faq else ""), temperature=0.5, max_tokens=2500, usage=usage)
    m = re.search(r"\{.*\}", raw, flags=re.S)
    plan = json.loads(m.group(0)) if m else {}
    title = (plan.get("title") or opts.keyword.title()).strip()
    sections = [x for x in plan.get("sections", []) if x.get("heading")][:7]

    def pick(nums) -> str:
        chosen = [notes[i - 1] for i in (nums or []) if isinstance(i, int) and 1 <= i <= len(notes)]
        return "\n".join(f"- {c}" for c in chosen) or "(no specific notes: connect the surrounding parts briefly)"

    # Notes the planner forgot go to the section with the fewest notes, so nothing is dropped.
    used = set(plan.get("intro_notes") or []) | {n for x in sections for n in (x.get("notes") or [])}
    leftovers = [i for i in range(1, len(notes) + 1) if i not in used]
    if not sections:
        sections = [{"heading": opts.keyword.capitalize(), "points": "the main points from the notes", "notes": []}]
    for i in leftovers:
        min(sections, key=lambda x: len(x.get("notes") or [])).setdefault("notes", []).append(i)

    samples_block = ""
    if samples:
        samples_block = prompts.SAMPLES_BLOCK.format(samples="\n\n---\n\n".join(t[:5000] for t in samples))
    per = max(120, int(opts.words / (len(sections) + 1)))
    common = dict(title=title, keyword=opts.keyword, audience=opts.audience, shape=shape_text,
                  samples_block=samples_block, n_words=per)

    who = lambda k: writers[k % len(writers)]
    log(f"I: shape '{shape}', {len(sections)} sections, writers: " +
        ", ".join(f"{'intro' if k == 0 else sections[k - 1]['heading'][:30]} → {who(k)}" for k in range(len(sections) + 1)))

    intro = _clean_md(call_llm(who(0), prompts.STYLE_SYSTEM, prompts.COMBINED_PART_USER.format(
        part_instruction=f"Write ONLY: the line '# {title}' and then 2-3 intro paragraphs that: "
                         f"{plan.get('intro_points', 'open the article following the shape')}",
        notes=pick(plan.get("intro_notes")), prev_tail="(this is the start of the article)", **common),
        temperature=1.0, max_tokens=3000, usage=usage))
    if not intro.lstrip().startswith("# "):
        intro = f"# {title}\n\n{intro}"
    parts = [intro]
    for k, sec in enumerate(sections, 1):
        text = _clean_md(call_llm(who(k), prompts.STYLE_SYSTEM, prompts.COMBINED_PART_USER.format(
            part_instruction=f"This is section {k} of {len(sections)}. Write ONLY this section: start with the line "
                             f"'## {sec['heading'].strip()}' and cover: {sec.get('points', '')}",
            notes=pick(sec.get("notes")), prev_tail=to_plain(parts[-1])[-300:].replace('"', "'"), **common),
            temperature=1.0, max_tokens=3000, usage=usage))
        if not text.lstrip().startswith("## "):
            text = f"## {sec['heading'].strip()}\n\n{text}"
        parts.append(text)
    return "\n\n".join(parts) + "\n"