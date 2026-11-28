"""Pattern tweaker: rule-based edits that change the patterns AI detectors look at.
No API calls, no tokens. Each tweak can run on its own (to see which ones move the score)
or all together. Only prose paragraphs (and bullet lists, for the list tweak) are touched;
headings, tables, numbered steps and links stay as they are."""
from __future__ import annotations

import re
import statistics
import zlib
from random import Random

import config
from article import Block, join_blocks, split_markdown

TWEAKS = {
    "fillers": "Remove filler openers (\"It's important to note that…\")",
    "transitions": "Strip stiff transitions (Moreover, Additionally, However → But…)",
    "words": "Swap AI-ish words for plain ones (utilize → use, ensure → make sure…)",
    "punctuation": "Fix AI punctuation (em dashes, semicolons, mid-sentence colons)",
    "lists": "Turn bullet lists into normal sentences",
    "sentences": "Reshape sentence lengths (split long ones, merge flat ones)",
    "contractions": "Use contractions (do not → don't, it is → it's)",
    "paragraphs": "Vary paragraph sizes (split long paragraphs, pull out short punchy lines)",
    "patterns": "Break classifier templates (rule of three, \"not just X, it's Y\", \"While X…\" hedging)",
    "recaps": "Delete recap closers (\"Overall…\", \"In short…\" as a paragraph's last line)",
}
ORDER = ["fillers", "transitions", "words", "punctuation", "patterns", "recaps", "sentences", "contractions",
         "paragraphs", "lists"]

# ---------------------------------------------------------------- helpers
_LINK_RE = re.compile(r"\[[^\]]+\]\([^)]+\)|`[^`]+`|https?://\S+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[⟦*])")


def _protect(text: str) -> tuple[str, list[str]]:
    saved: list[str] = []

    def keep(m):
        saved.append(m.group(0))
        return f"⟦{len(saved) - 1}⟧"
    return _LINK_RE.sub(keep, text), saved


def _restore(text: str, saved: list[str]) -> str:
    return re.sub("⟦(\\d+)⟧", lambda m: saved[int(m.group(1))], text)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]


def _cap(s: str) -> str:
    m = re.search(r"[A-Za-z]", s)
    if not m:
        return s
    i = m.start()
    if s[:i].count("⟦") > s[:i].count("⟧"):   # inside a protected token: leave it
        return s
    return s[:i] + s[i].upper() + s[i + 1:]


def _lower_first(s: str) -> str:
    m = re.match(r"(\W*)([A-Z])([a-z])", s)
    if not m or s.startswith(("I ", "I'")):
        return s
    return m.group(1) + m.group(2).lower() + s[m.end(2):]


def _rng(text: str) -> Random:
    return Random(zlib.crc32(text.encode("utf-8")))


def _on_paragraphs(md: str, fn) -> str:
    blocks = split_markdown(md)
    for i, b in enumerate(blocks):
        if b.kind == "paragraph":
            t, saved = _protect(b.text)
            blocks[i] = Block("paragraph", _restore(fn(t), saved))
    return join_blocks(blocks)


def _match_case(src: str, new: str) -> str:
    if src.isupper() and len(src) > 1:
        return new.upper()
    return new[0].upper() + new[1:] if src[0].isupper() else new


# ---------------------------------------------------------------- 1. fillers
_FILLERS = [
    r"it(?:'s| is) (?:important|worth|crucial|essential) to (?:note|remember|mention|understand) that\s+",
    r"it(?:'s| is) worth noting that\s+", r"it goes without saying that\s+", r"needless to say,\s+",
    r"in today's (?:fast-paced|digital|modern|ever-changing|competitive) (?:world|age|landscape|market),?\s+",
    r"in the ever-evolving (?:world|landscape) of [^,]+,\s+", r"at the end of the day,\s+",
    r"as (?:we've|we have) (?:seen|discussed|mentioned),\s+",
    r"first and foremost,\s+", r"all in all,\s+", r"by and large,\s+",
]


def fillers(text: str) -> str:
    out = []
    for s in _sentences(text):
        s = re.sub(r"^when it comes to ([^,]+),\s+", lambda m: "For " + m.group(1) + ", ", s, flags=re.I)
        for p in _FILLERS:
            s = re.sub(r"^" + p, "", s, flags=re.I)
            s = re.sub(r"(?<=[,;] )" + p, "", s, flags=re.I)
        out.append(_cap(s))
    return " ".join(out)


# ---------------------------------------------------------------- 2. transitions
_DROP = r"(?:Additionally|Moreover|Furthermore|In addition|Consequently|Ultimately|Overall|Importantly|Notably|" \
        r"Essentially|Indeed|Similarly|Likewise|As a result|In conclusion|To sum up|In summary|To conclude|Basically)"
_TO_BUT = r"(?:However|On the other hand|Nevertheless|Nonetheless|Conversely)"
_TO_SO = r"(?:Therefore|Thus|Hence|Accordingly)"


def transitions(text: str) -> str:
    out = []
    for s in _sentences(text):
        s = re.sub(r"^" + _DROP + r",\s+", "", s)
        s = re.sub(r"^" + _TO_BUT + r",\s+", "But ", s)
        s = re.sub(r"^" + _TO_SO + r",\s+", "So ", s)
        s = re.sub(r",\s+however,\s+", ", though, ", s)
        out.append(_cap(s))
    return " ".join(out)


# ---------------------------------------------------------------- 3. words
_WORDS = {
    "utilize": "use", "utilizes": "uses", "utilized": "used", "utilizing": "using", "utilization": "use",
    "leverage": "use", "leverages": "uses", "leveraged": "used", "leveraging": "using",
    "ensure": "make sure", "ensures": "makes sure", "ensuring": "making sure",
    "numerous": "lots of", "a myriad of": "lots of", "myriad": "lots of", "a plethora of": "lots of",
    "plethora": "lots", "a variety of": "different", "various": "different",
    "crucial": "important", "vital": "important", "pivotal": "big", "paramount": "most important",
    "robust": "solid", "seamless": "smooth", "seamlessly": "smoothly", "comprehensive": "full",
    "streamline": "simplify", "streamlines": "simplifies", "streamlined": "simpler", "streamlining": "simplifying",
    "enhance": "improve", "enhances": "improves", "enhanced": "better", "enhancing": "improving",
    "optimize": "improve", "optimizes": "improves", "optimizing": "improving",
    "facilitate": "help", "facilitates": "helps", "facilitating": "helping",
    "foster": "build", "fosters": "builds", "fostering": "building", "empower": "help", "empowers": "helps",
    "harness": "use", "harnessing": "using", "in order to": "to", "delve into": "look at", "delves into": "looks at",
    "dive into": "get into", "embark on": "start", "embarking on": "starting", "cutting-edge": "new",
    "state-of-the-art": "modern", "game-changer": "big deal", "game changer": "big deal", "elevate": "improve",
    "elevates": "improves", "unlock": "open up", "unlocks": "opens up", "invaluable": "really useful",
    "meticulous": "careful", "meticulously": "carefully", "intricate": "complex", "commence": "start",
    "endeavor": "effort", "subsequently": "later", "prior to": "before", "in the event that": "if",
    "a wide range of": "lots of", "a significant number of": "a lot of", "significantly": "a lot",
    "approximately": "about", "individuals": "people", "purchase": "buy", "assist": "help", "assists": "helps",
}
_WORD_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _WORDS), key=len, reverse=True)) + r")\b", re.I)


def words(text: str) -> str:
    return _WORD_RE.sub(lambda m: _match_case(m.group(0), _WORDS[m.group(0).lower()]), text)


# ---------------------------------------------------------------- 4. punctuation
def punctuation(text: str) -> str:
    t = re.sub(r"\s*—\s*", ", ", text)                    # em dash
    t = re.sub(r"\s+–\s+", ", ", t)                       # spaced en dash
    t = re.sub(r";\s+(\S)", lambda m: ". " + m.group(1).upper(), t)
    # mid-sentence colon followed by a lowercase clause -> new sentence (not times like 10:30)
    t = re.sub(r"(?<=[A-Za-z)])\s*:\s+([a-z])", lambda m: ". " + m.group(1).upper(), t)
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r",\s*\.", ".", t)
    return t


# ---------------------------------------------------------------- 5. lists (block-level)
_BULLET = re.compile(r"^\s*[-*+]\s+")


def _clean_item(item: str) -> tuple[str, bool]:
    """Returns (sentence-ready text, had_bold_label)."""
    item = _BULLET.sub("", item).strip()
    m = re.match(r"^\*\*([^*]+?):?\*\*\s*[:\u2014\u2013-]?\s*(.*)$", item)
    if m and m.group(2):
        term, rest = m.group(1).strip().rstrip(":"), m.group(2).strip()
        rest = _cap(rest if rest.endswith((".", "!", "?")) else rest + ".")
        return f"{term}. {rest}", True          # "Price. What each seat costs per month."
    return item, False


def lists(md: str) -> str:
    blocks = split_markdown(md)
    out: list[Block] = []
    for b in blocks:
        lines = [l for l in b.text.split("\n") if l.strip()]
        if b.kind != "list" or not all(_BULLET.match(l) for l in lines):
            out.append(b)          # numbered steps and nested lists stay
            continue
        cleaned = [_clean_item(l) for l in lines]
        items = [c[0] for c in cleaned]
        avg = statistics.mean(len(i.split()) for i in items)
        if any(c[1] for c in cleaned) or avg >= 8 or any(i.endswith((".", "!", "?")) for i in items):
            text = " ".join(_cap(i if i.endswith((".", "!", "?")) else i + ".") for i in items)
        else:
            parts = [i.rstrip(".") for i in items]
            parts = [parts[0]] + [_lower_first(p) for p in parts[1:]]
            text = _cap(", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]) + "."
        if out and out[-1].kind == "paragraph" and out[-1].text.rstrip().endswith(":"):
            prev = out.pop()
            out.append(Block("paragraph", prev.text.rstrip()[:-1].rstrip() + "."))
        out.append(Block("paragraph", text))
    return join_blocks(out)


# ---------------------------------------------------------------- 6. sentences
def _cv(lens: list[int]) -> float:
    return statistics.pstdev(lens) / statistics.mean(lens) if len(lens) > 1 and statistics.mean(lens) else 1.0


def sentences(text: str) -> str:
    """Raise rhythm variety: leave paragraphs that already swing alone; in flat ones, merge two
    mid-length neighbours into one long sentence; split only very long run-ons (40+ words)."""
    out: list[str] = []
    for s in _sentences(text):
        n = len(s.split())
        if n >= 40:
            best = None
            for m in re.finditer(r",\s+(and|but|so)\s+", s):
                left, right = s[:m.start()], s[m.end():]
                if len(left.split()) >= 10 and len(right.split()) >= 8:
                    score = abs(len(left.split()) - n / 2)
                    if best is None or score < best[0]:
                        best = (score, left, m.group(1), right)
            if best:
                _, left, conj, right = best
                out += [left.rstrip(",") + ".", conj.capitalize() + " " + right]
                continue
        out.append(s)
    target = config.BURST_TARGET
    if len(out) < 3 or _cv([len(x.split()) for x in out]) >= target:
        return " ".join(out)
    for _ in range(1):                                   # one merge per paragraph, so it never chains
        lens = [len(x.split()) for x in out]
        if len(out) < 3 or _cv(lens) >= target:
            break
        pairs = [i for i in range(len(out) - 1)
                 if 6 <= lens[i] <= 18 and 6 <= lens[i + 1] <= 18
                 and out[i].endswith(".") and out[i + 1][:1].isupper()
                 and not re.match(r"(And|But|So|Or|Yet|Because|Then|Still|Plus)\b", out[i + 1])]
        if not pairs:
            break
        i = _rng(" ".join(out)).choice(pairs)
        out[i:i + 2] = [out[i][:-1] + ", and " + _lower_first(out[i + 1])]
    return " ".join(out)


# ---------------------------------------------------------------- 7. contractions
_CONTRACTIONS = [
    ("do not", "don't"), ("does not", "doesn't"), ("did not", "didn't"), ("is not", "isn't"),
    ("are not", "aren't"), ("was not", "wasn't"), ("were not", "weren't"), ("cannot", "can't"),
    ("can not", "can't"), ("will not", "won't"), ("would not", "wouldn't"), ("should not", "shouldn't"),
    ("could not", "couldn't"), ("have not", "haven't"), ("has not", "hasn't"), ("it is", "it's"),
    ("that is", "that's"), ("there is", "there's"), ("you are", "you're"), ("we are", "we're"),
    ("they are", "they're"), ("you will", "you'll"), ("we will", "we'll"), ("you have", "you've"),
    ("we have", "we've"), ("I am", "I'm"), ("let us", "let's"), ("what is", "what's"),
]


def contractions(text: str) -> str:
    for full, short in _CONTRACTIONS:
        text = re.sub(r"\b" + full + r"\b(?!-)", lambda m, s=short: _match_case(m.group(0), s), text, flags=re.I)
    return text


# ---------------------------------------------------------------- 8. paragraphs (block-level)
def paragraphs(md: str) -> str:
    blocks = split_markdown(md)
    out: list[Block] = []
    for b in blocks:
        if b.kind != "paragraph":
            out.append(b)
            continue
        t, saved = _protect(b.text)
        sents = _sentences(t)
        rng = _rng(b.text)
        # split points must not separate a short label ("Price.") from what follows it
        ks = [k for k in (2, 3) if len(sents) - k >= 2 and len(sents[k - 1].split()) >= 4]
        if len(sents) >= 5 and ks:                        # long paragraph -> two
            k = rng.choice(ks)
            out += [Block("paragraph", _restore(" ".join(sents[:k]), saved)),
                    Block("paragraph", _restore(" ".join(sents[k:]), saved))]
        elif len(sents) >= 3 and len(sents[-1].split()) <= 8 and rng.random() < 0.5:
            out += [Block("paragraph", _restore(" ".join(sents[:-1]), saved)),   # punchy last line on its own
                    Block("paragraph", _restore(sents[-1], saved))]
        else:
            out.append(b)
    return join_blocks(out)


# ---------------------------------------------------------------- 9. classifier patterns
_THREE = re.compile(r"\b([A-Za-z][\w'-]*(?: [\w'-]+){0,2}), ([\w'-]+(?: [\w'-]+){0,2}),? and ([\w'-]+(?: [\w'-]+){0,2})\b")


def patterns(text: str) -> str:
    out = []
    for s in _sentences(text):
        # "It's not just X, it's Y." -> "X matters. Y matters more."
        m = re.match(r"^(?:It's|It is|This is) not (?:just|only|merely) ([^,;]{2,60})[,;] (?:it's|it is|but) (.+)$", s, re.I)
        if m:
            y = m.group(2).rstrip(".!?")
            s = f"It's more than {m.group(1).strip()}. It's {y}."
        # "While X, Y." -> "X. Still, Y."
        m = re.match(r"^(?:While|Although|Though) ([^,]{8,90}), (.{8,})$", s)
        if m and "⟦" not in m.group(1):
            s = _cap(m.group(1).strip()) + ". Still, " + m.group(2)
        # rule of three -> "A and B, plus C" (one per sentence, keeps every item)
        m = _THREE.search(s)
        if m and "⟦" not in m.group(0):
            a, b, c = m.groups()
            s = s[:m.start()] + f"{a} and {b}, plus {c}" + s[m.end():]
        out.append(_cap(s))
    return " ".join(out)


_RECAP = re.compile(r"^(?:In short|Overall|All in all|Ultimately|In the end|Simply put|The bottom line is|"
                    r"In conclusion|To sum up|In summary|At the end of the day)\b", re.I)


def recaps(text: str) -> str:
    sents = _sentences(text)
    if len(sents) >= 3 and _RECAP.match(sents[-1]):
        sents = sents[:-1]
    return " ".join(sents)


# ---------------------------------------------------------------- run
_PARA_FUNCS = {"fillers": fillers, "transitions": transitions, "words": words, "punctuation": punctuation,
               "sentences": sentences, "contractions": contractions, "patterns": patterns, "recaps": recaps}
_BLOCK_FUNCS = {"lists": lists, "paragraphs": paragraphs}


def apply(md: str, names: list[str]) -> str:
    for name in ORDER:
        if name not in names:
            continue
        md = _BLOCK_FUNCS[name](md) if name in _BLOCK_FUNCS else _on_paragraphs(md, _PARA_FUNCS[name])
    return md
