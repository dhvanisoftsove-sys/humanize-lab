"""Runs the comparison and saves every output. Usable from the Streamlit app or the CLI:

    python runner.py "best crm for small agencies" --approaches A B C D --drafters claude openai
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import config
import random

import prompts
from article import (ArticleOptions, generate_by_sections, generate_combined, generate_draft, generate_from_notes,
                     generate_meta,
                     own_words_share, plain_with_spans, split_markdown, word_count)
from detectors import available_detectors, run_all
from humanize import (APPROACHES, article_stats, fact_guard, find_flagged, fix_flagged, humanizer_available,
                      ollama_humanizer_available, run_deep, run_local_loop, run_humanizer, run_loop, run_multimodel,
                      run_ollama_humanizer, run_tohuman, run_tohuman_sections, tohuman_available, tohuman_paragraphs)
from llm import Usage
from render import render_page

RUNS_DIR = Path(__file__).parent / "runs"
SAMPLES_DIR = Path(__file__).parent / "samples"


@dataclass
class ApproachResult:
    code: str
    name: str
    markdown: str = ""
    html: str = ""
    meta: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)      # detector -> score or error
    words: int = 0
    cost: float = 0.0
    seconds: float = 0.0
    loop_history: list = field(default_factory=list)
    error: str = ""
    variety: float | None = None     # sentence-length variety (higher = more human-like)
    ai_phrases: int | None = None    # stock AI phrases + em dashes + semicolons
    flesch: float | None = None      # reading ease (60-80 easy, under 50 hard to read)
    drafter: str = ""

    @property
    def avg_score(self) -> float | None:
        vals = [v for v in self.scores.values() if isinstance(v, (int, float))]
        return round(sum(vals) / len(vals), 3) if vals else None

    @property
    def passes(self) -> bool | None:
        vals = [v for v in self.scores.values() if isinstance(v, (int, float))]
        return all(v < config.FLAG_THRESHOLD for v in vals) if vals else None


def _read_samples(folder: Path) -> list[str]:
    files = sorted(folder.glob("*.txt")) + sorted(folder.glob("*.md"))
    texts = [p.read_text(encoding="utf-8", errors="ignore").strip() for p in files if p.name.lower() != "readme.md"]
    return [t for t in texts if t]


def sample_areas() -> list[str]:
    """Topic areas = sub-folders of samples/ that contain articles. 'general' = files directly in samples/."""
    areas = ["general"] if _read_samples(SAMPLES_DIR) else []
    areas += sorted(p.name for p in SAMPLES_DIR.iterdir() if p.is_dir() and _read_samples(p)) if SAMPLES_DIR.exists() else []
    return areas


def area_samples(area: str | None) -> list[str]:
    if not area or area == "all":
        pool = _read_samples(SAMPLES_DIR)
        for a in sample_areas():
            if a != "general":
                pool += _read_samples(SAMPLES_DIR / a)
        return pool
    return _read_samples(SAMPLES_DIR if area == "general" else SAMPLES_DIR / area)


def load_samples_folder() -> str:
    texts = [p.read_text(encoding="utf-8", errors="ignore") for p in sorted(SAMPLES_DIR.glob("*.txt"))
             + sorted(SAMPLES_DIR.glob("*.md")) if p.name.lower() != "readme.md"]
    return "\n\n---\n\n".join(t.strip() for t in texts if t.strip())


def _score(md: str, detectors: list) -> dict:
    plain, _ = plain_with_spans(split_markdown(md))
    out = {}
    for r in run_all(plain, detectors):
        out[r.name] = round(r.doc_score, 3) if r.doc_score is not None else (r.error or "no score")
    return out


def run_comparison(opts: ArticleOptions, approaches: list[str], *, drafters: list[str] | None = None,
                   threshold: float | None = None, max_rounds: int | None = None,
                   score_with_api: bool = True, sample_area: str | None = "all", log=print) -> tuple[list[ApproachResult], Path]:
    drafters = [d for d in (drafters or config.default_drafters()) if config.ready(d)]
    if not drafters:
        raise RuntimeError("No drafting model is ready: add ANTHROPIC_API_KEY and/or OPENAI_API_KEY + OPENAI_MODEL to .env")
    if threshold is not None:
        config.FLAG_THRESHOLD = threshold
    detectors = available_detectors()
    if not detectors:
        log("No detector API keys found: articles will be generated but not scored. "
            "Check them in QuillBot's AI Detector and type the scores into each tab.")
        if "D" in approaches:
            log("Skipping D: the detector loop needs a detector API key.")
            approaches = [a for a in approaches if a != "D"]
    if "T" in approaches and not tohuman_available():
        log("Skipping T: TOHUMAN_API_KEY not set in .env.")
        approaches = [a for a in approaches if a != "T"]
    if "X" in approaches and not tohuman_available():
        log("Skipping X: it needs TOHUMAN_API_KEY in .env.")
        approaches = [a for a in approaches if a != "X"]
    if "L" in approaches:
        import localdetect
        if not localdetect.available():
            log(f"Skipping L: local detector not available ({localdetect.why_unavailable()}).")
            approaches = [a for a in approaches if a != "L"]
    if "O" in approaches and not ollama_humanizer_available():
        log("Skipping O: Ollama is not reachable or OLLAMA_HUMANIZER_MODEL is not set.")
        approaches = [a for a in approaches if a != "O"]
    if "E" in approaches and not humanizer_available():
        log("Skipping E: HUMANIZER_URL / HUMANIZER_API_KEY not set.")
        approaches = [a for a in approaches if a != "E"]

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", opts.keyword.lower()).strip("-")[:40]
    out_dir = RUNS_DIR / f"{stamp}-{slug}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[ApproachResult] = []
    for drafter in drafters:
        dlabel = config.MODELS[drafter]["label"]
        rewriter = config.rewriter_for(drafter)
        rlabel = config.MODELS[rewriter]["label"]

        styled_draft, styled_cost, styled_secs, styled_error = None, 0.0, 0.0, ""
        if any(c in approaches for c in "BDETO"):
            # One shared styled draft per drafting model, so B-E/T/O are compared on the same starting text.
            log(f"{dlabel}: writing the styled draft (shared by B–E)…")
            u, t = Usage(), time.time()
            try:
                styled_draft = generate_draft(opts, styled=True, usage=u, drafter=drafter)
            except Exception as e:
                styled_error = f"Styled draft failed: {type(e).__name__}: {e}"
                log(styled_error)
            styled_cost, styled_secs = u.cost, time.time() - t

        for code in approaches:
            if code in ("I", "X"):
                continue                     # run once after this loop, not per model
            if code == "L":
                results.extend(_run_local(opts, drafter, sample_area, detectors, score_with_api, out_dir, log))
                continue
            name = f"{APPROACHES[code]} · {dlabel}"
            if code == "D":
                name += f" (rewrite: {rlabel})"
            res = ApproachResult(f"{code}-{drafter}", name, drafter=drafter)
            usage, t0 = Usage(), time.time()
            try:
                if code == "A":
                    log(f"A · {dlabel}: writing baseline draft…")
                    md = generate_draft(opts, styled=False, usage=usage, drafter=drafter)
                elif code == "G":
                    log(f"G · {dlabel}: turning your notes into an article…")
                    md = generate_from_notes(opts, usage=usage, drafter=drafter)
                    share = own_words_share(opts.notes, md)
                    if share is not None:
                        log(f"G · {dlabel}: about {share:.0%} of the article is your own wording.")
                elif code == "H":
                    log(f"H · {dlabel}: planning, then writing one section at a time…")
                    md = generate_by_sections(opts, usage=usage, drafter=drafter)
                else:
                    if styled_draft is None:
                        raise RuntimeError(styled_error or "Styled draft missing")
                    draft = styled_draft
                    if code == "B":
                        md = draft
                    elif code == "D":
                        log(f"D · {dlabel}: detector loop (rewrites by {rlabel})…")
                        md, res.loop_history = run_loop(draft, opts.keyword, detectors, usage, rewriter,
                                                        max_rounds=max_rounds, log=log)
                    elif code == "E":
                        log(f"E · {dlabel}: sending paragraphs to the humanizer API…")
                        md = run_humanizer(draft, opts.keyword)
                    elif code == "T":
                        log(f"T · {dlabel}: sending the B draft to to/human…")
                        md, _info = run_tohuman(draft, opts.keyword, log=log)
                    elif code == "O":
                        log(f"O · {dlabel}: humanizing the B draft locally with Ollama ({config.OLLAMA_HUMANIZER_MODEL})…")
                        md = run_ollama_humanizer(draft, opts.keyword, log=log)

                res.markdown = md
                res.meta = generate_meta(md, opts, usage)
                res.html = render_page(md, res.meta, opts)
                res.words = word_count(md)
                st = article_stats(md)
                res.variety, res.ai_phrases, res.flesch = st["variety"], st["ai_phrases"], st["flesch"]
                last = res.loop_history[-1] if res.loop_history else None
                if last and last.get("flagged") == 0:
                    # The loop's last round already scored this exact text: reuse it (saves quota).
                    res.scores = {k: v for k, v in last.items() if k not in ("round", "flagged", "rewritten")}
                elif detectors and (score_with_api or code == "D"):
                    log(f"{res.code}: scoring with {', '.join(d.name for d in detectors)}…")
                    res.scores = _score(md, detectors)
            except Exception as e:
                res.error = f"{type(e).__name__}: {e}"
                log(f"{res.code} failed: {res.error}")
            shared = code in ("B", "D", "E", "T", "O")
            res.cost = round(usage.cost + (styled_cost if shared else 0.0), 4)
            res.seconds = round(time.time() - t0 + (styled_secs if shared else 0.0), 1)
            results.append(res)

            if res.markdown:
                (out_dir / f"{res.code}.md").write_text(res.markdown, encoding="utf-8")
                (out_dir / f"{res.code}.html").write_text(res.html, encoding="utf-8")

    if "I" in approaches:
        results.append(_run_combined(opts, drafters, sample_area, detectors, score_with_api, out_dir, log))
    if "X" in approaches:
        results.extend(_run_combo(opts, drafters, sample_area, detectors, score_with_api, out_dir, log))

    save_summary(results, opts, out_dir)
    log(f"Saved to {out_dir}")
    return results, out_dir


def _run_combined(opts, drafters, sample_area, detectors, score_with_api, out_dir, log) -> ApproachResult:
    """Approach I runs once (not per model): sections alternate between the ticked models."""
    writers = [d for d in config.DRAFTERS if d in drafters] or drafters
    tag = "mix" if len(writers) > 1 else writers[0]
    labels = " + ".join(config.MODELS[w]["label"] for w in writers)
    res = ApproachResult(f"I-{tag}", f"{APPROACHES['I']} · {labels}", drafter=writers[0])
    usage, t0 = Usage(), time.time()
    try:
        pool = area_samples(sample_area)
        picked = random.sample(pool, min(2, len(pool)))
        shape = random.choice(list(prompts.SHAPES))
        log(f"I: using {len(picked)} example article(s) from '{sample_area or 'all'}', shape '{shape}'…")
        md = generate_combined(opts, usage=usage, writers=writers, samples=picked, shape=shape, log=log)
        share = own_words_share(opts.notes, md)
        if share is not None:
            log(f"I: about {share:.0%} of the article is your own wording.")
        res.markdown = md
        res.meta = generate_meta(md, opts, usage)
        res.html = render_page(md, res.meta, opts)
        res.words = word_count(md)
        st = article_stats(md)
        res.variety, res.ai_phrases, res.flesch = st["variety"], st["ai_phrases"], st["flesch"]
        res.name += f" · shape: {shape}"
        if detectors and score_with_api:
            res.scores = _score(md, detectors)
    except Exception as e:
        res.error = f"{type(e).__name__}: {e}"
        log(f"I failed: {res.error}")
    res.cost = round(usage.cost, 4)
    res.seconds = round(time.time() - t0, 1)
    if res.markdown:
        (out_dir / f"{res.code}.md").write_text(res.markdown, encoding="utf-8")
        (out_dir / f"{res.code}.html").write_text(res.html, encoding="utf-8")
    return res


def _finish(res: ApproachResult, md: str, opts: ArticleOptions, detectors, score: bool, out_dir: Path) -> ApproachResult:
    res.markdown = md
    res.html = render_page(md, res.meta, opts)
    res.words = word_count(md)
    st = article_stats(md)
    res.variety, res.ai_phrases, res.flesch = st["variety"], st["ai_phrases"], st["flesch"]
    if detectors and score:
        res.scores = _score(md, detectors)
    (out_dir / f"{res.code}.md").write_text(md, encoding="utf-8")
    (out_dir / f"{res.code}.html").write_text(res.html, encoding="utf-8")
    return res


def _run_combo(opts, drafters, sample_area, detectors, score_with_api, out_dir, log,
               writer: str | None = None, shape: str | None = None) -> list[ApproachResult]:
    """Approach X: I with one writer and a fixed shape -> all pattern tweaks -> to/human (heavy) per section
    -> fact guard -> light punctuation/contractions pass. Every step is saved as its own version, plus the
    other order (to/human first, then tweaks), so you can see which step lowers the detector scores."""
    import tweaker

    writer = writer or config.COMBO_WRITER
    if not config.ready(writer):
        writer = next((d for d in drafters if config.ready(d)), drafters[0])
        log(f"X: {config.COMBO_WRITER} is not ready, writing with {writer} instead.")
    shape = shape or config.COMBO_SHAPE
    if shape not in prompts.SHAPES:
        shape = random.choice(list(prompts.SHAPES))
    intensity = config.COMBO_TOHUMAN_INTENSITY
    root = f"X-{writer}"
    base_name = f"X · {config.MODELS[writer]['label']} · shape: {shape}"
    usage, t0 = Usage(), time.time()
    made: list[ApproachResult] = []

    def version(suffix: str, label: str, md: str, meta: dict) -> ApproachResult:
        res = ApproachResult(root + suffix, f"{base_name} · {label}", drafter=writer, meta=dict(meta))
        _finish(res, md, opts, detectors, score_with_api, out_dir)
        made.append(res)
        return res

    try:
        pool = area_samples(sample_area)
        picked = random.sample(pool, min(2, len(pool)))
        log(f"X: writing with {config.MODELS[writer]['label']}, shape '{shape}', {len(picked)} example article(s)…")
        draft = generate_combined(opts, usage=usage, writers=[writer], samples=picked, shape=shape, log=log)
        share = own_words_share(opts.notes, draft)
        if share is not None:
            log(f"X: about {share:.0%} of the article is your own wording.")
        meta = generate_meta(draft, opts, usage)
        version("@draft", "1 draft (I only)", draft, meta)

        tweaked = tweaker.apply(draft, tweaker.ORDER)
        version("@tweaked", "2 + all tweaks", tweaked, meta)

        log(f"X: sending the tweaked version to to/human ({intensity})…")
        human, info = run_tohuman_sections(tweaked, opts.keyword, intensity, log=log)
        human, n = fact_guard(tweaked, human, opts.keyword)
        if n:
            log(f"X: fact guard put back {n} paragraph(s) where to/human lost a number, link or the keyword.")
        version("@tohuman", f"3 + to/human {intensity}", human, meta)

        final = tweaker.apply(human, ["punctuation", "contractions"])
        version("", "4 final (+ punctuation, contractions)", final, meta)

        log(f"X: other order, to/human ({intensity}) on the draft first, then all tweaks…")
        h2, _ = run_tohuman_sections(draft, opts.keyword, intensity, log=log)
        h2, n2 = fact_guard(draft, h2, opts.keyword)
        if n2:
            log(f"X: fact guard put back {n2} paragraph(s) in the other order.")
        version("@tohuman-then-tweaks", f"alt: to/human {intensity}, then all tweaks", tweaker.apply(h2, tweaker.ORDER), meta)
        log(f"X: used about {info['words_sent'] * 2} to/human words in total.")
    except Exception as e:
        err = ApproachResult(root, base_name, drafter=writer, error=f"{type(e).__name__}: {e}")
        log(f"X failed: {err.error}")
        made.append(err)
    cost = round(usage.cost, 4)
    for r in made:
        r.cost, r.seconds = cost, round(time.time() - t0, 1)
    return made


def _run_local(opts, drafter, sample_area, detectors, score_with_api, out_dir, log) -> list[ApproachResult]:
    """Approach L: draft (I when there are notes, else section by section) -> all tweaks -> local score ->
    fix the worst paragraphs (free word swap + targeted rewrite) -> rescore, up to LOCAL_ROUNDS.
    No humanizer or detector API. Every round is saved as a version (L-claude@r0, @r1, ..., final L-claude)."""
    import tweaker

    root = f"L-{drafter}"
    label = config.MODELS[drafter]["label"]
    usage, t0 = Usage(), time.time()
    made: list[ApproachResult] = []
    try:
        if opts.notes.strip():
            pool = area_samples(sample_area)
            picked = random.sample(pool, min(2, len(pool)))
            shape = config.COMBO_SHAPE if config.COMBO_SHAPE in prompts.SHAPES else random.choice(list(prompts.SHAPES))
            log(f"L · {label}: writing from your notes (shape '{shape}')…")
            draft = generate_combined(opts, usage=usage, writers=[drafter], samples=picked, shape=shape, log=log)
        else:
            log(f"L · {label}: no notes, writing section by section…")
            draft = generate_by_sections(opts, usage=usage, drafter=drafter)
        meta = generate_meta(draft, opts, usage)
        md = tweaker.apply(draft, tweaker.ORDER)
        rewriter = config.rewriter_for(drafter)
        snaps: list[tuple[int, str]] = []
        md, history = run_local_loop(md, opts.keyword, usage, rewriter, log=log,
                                     on_round=lambda n, m, d: snaps.append((n, m)))
        md = tweaker.apply(md, ["punctuation", "contractions"])
        versions = [("@draft", "draft", draft)] + [(f"@r{n}", f"round {n}" + (" (after tweaks)" if n == 0 else ""), m)
                                                  for n, m in snaps[:-1]] + [("", "final", md)]
        for suffix, name, text in versions:
            res = ApproachResult(root + suffix, f"L · Local loop · {label} · {name}", drafter=drafter, meta=dict(meta))
            _finish(res, text, opts, detectors, score_with_api or suffix == "", out_dir)
            made.append(res)
        made[-1].loop_history = history
    except Exception as e:
        made.append(ApproachResult(root, f"L · Local loop · {label}", drafter=drafter, error=f"{type(e).__name__}: {e}"))
        log(f"L failed: {made[-1].error}")
    for r in made:
        r.cost, r.seconds = round(usage.cost, 4), round(time.time() - t0, 1)
    return made


def calibration() -> list[dict]:
    """How closely the Local AI score follows each manual detector over all saved runs (Pearson r)."""
    if not SCOREBOARD.exists():
        return []
    with open(SCOREBOARD, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "Local AI" not in rows[0]:
        return []
    out = []
    for col in [c for c in rows[0] if c.endswith("(manual)")]:
        pairs = [(float(r["Local AI"]), float(r[col])) for r in rows if r.get("Local AI") and r.get(col)]
        if len(pairs) < 3:
            out.append({"detector": col, "versions": len(pairs), "correlation": None})
            continue
        xs, ys = zip(*pairs)
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        cov = sum((x - mx) * (y - my) for x, y in pairs)
        sx = sum((x - mx) ** 2 for x in xs) ** 0.5
        sy = sum((y - my) ** 2 for y in ys) ** 0.5
        out.append({"detector": col, "versions": len(pairs),
                    "correlation": round(cov / (sx * sy), 2) if sx and sy else None})
    return out


SCOREBOARD = RUNS_DIR / "scoreboard.csv"


def update_scoreboard(results: list[ApproachResult], opts: ArticleOptions, out_dir: Path) -> None:
    """One row per version across all runs, so you can compare chains over many keywords."""
    rows = []
    if SCOREBOARD.exists():
        with open(SCOREBOARD, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("run") != out_dir.name]
    for r in results:
        if not r.scores:
            continue
        rows.append({"run": out_dir.name, "keyword": opts.keyword, "version": r.code, "name": r.name,
                     **{k: (round(v * 100, 1) if isinstance(v, (int, float)) else "") for k, v in r.scores.items()},
                     "avg_ai_%": round(r.avg_score * 100, 1) if r.avg_score is not None else "",
                     "flesch": r.flesch if r.flesch is not None else ""})
    if not rows:
        return
    fixed = ["run", "keyword", "version", "name"]
    tail = ["avg_ai_%", "flesch"]
    dets = [k for k in dict.fromkeys(k for r in rows for k in r) if k not in fixed + tail]
    with open(SCOREBOARD, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fixed + dets + tail, restval="")
        w.writeheader()
        w.writerows(rows)


MANUAL_QUILLBOT = "QuillBot (manual)"


def add_manual_result(opts: ArticleOptions, md: str, out_dir: Path, results: list[ApproachResult],
                      code: str = "Q", name: str = "Q · QuillBot Humanizer (manual)") -> ApproachResult:
    """Render and score an article you humanized outside the app (e.g. in QuillBot), and add it to the run."""
    detectors = available_detectors()
    usage, t0 = Usage(), time.time()
    res = ApproachResult(code, name, markdown=md)
    try:
        res.meta = generate_meta(md, opts, usage)
        res.html = render_page(md, res.meta, opts)
        res.words = word_count(md)
        st = article_stats(md)
        res.variety, res.ai_phrases, res.flesch = st["variety"], st["ai_phrases"], st["flesch"]
        if detectors:
            res.scores = _score(md, detectors)
    except Exception as e:
        res.error = f"{type(e).__name__}: {e}"
    res.cost = round(usage.cost, 4)
    res.seconds = round(time.time() - t0, 1)
    results[:] = [r for r in results if r.code != code] + [res]
    if res.markdown:
        (out_dir / f"{code}.md").write_text(res.markdown, encoding="utf-8")
        (out_dir / f"{code}.html").write_text(res.html, encoding="utf-8")
    save_summary(results, opts, out_dir)
    return res


def apply_fix(opts: ArticleOptions, base: ApproachResult, flagged: str, out_dir: Path,
              results: list[ApproachResult], method: str = "llm") -> tuple[ApproachResult | None, str]:
    """Rewrite the paragraphs containing sentences a detector flagged; add the result as a new version.
    method "llm" = the drafting/rewrite model, "tohuman" = only those paragraphs go to to/human (heavy)."""
    if method == "tohuman":
        return _apply_fix_tohuman(opts, base, flagged, out_dir, results)
    drafter = base.drafter or base.code.split("+")[0].split("-")[-1]
    if drafter in config.DRAFTERS:
        rewriter = config.rewriter_for(drafter)
    else:
        rewriter = (config.default_drafters() or ["claude"])[0]
    usage, t0 = Usage(), time.time()
    md, n, missing = fix_flagged(base.markdown, flagged, opts.keyword, usage, rewriter)
    if n == 0:
        return None, ("None of the pasted sentences were found in this article. Copy them from QuillBot exactly, "
                      "one per line.")
    root = base.code.split("+fix")[0]
    k = 1 + max([int(re.sub(r"\D.*", "", r.code.split("+fix")[1]) or 0) for r in results
                 if r.code.startswith(root + "+fix")] or [0])
    res = ApproachResult(f"{root}+fix{k}", f"{base.name.split(' · fix')[0]} · fix {k}", markdown=md, drafter=drafter)
    try:
        res.meta = generate_meta(md, opts, usage)
        res.html = render_page(md, res.meta, opts)
        res.words = word_count(md)
        st = article_stats(md)
        res.variety, res.ai_phrases, res.flesch = st["variety"], st["ai_phrases"], st["flesch"]
    except Exception as e:
        res.error = f"{type(e).__name__}: {e}"
    res.cost = round(usage.cost, 4)
    res.seconds = round(time.time() - t0, 1)
    results.append(res)
    (out_dir / f"{res.code}.md").write_text(md, encoding="utf-8")
    (out_dir / f"{res.code}.html").write_text(res.html or "", encoding="utf-8")
    save_summary(results, opts, out_dir)
    msg = f"Rewrote {n} paragraph(s) with {config.MODELS[rewriter]['label']}. Added as {res.code}."
    if missing:
        msg += f" {len(missing)} sentence(s) weren't found (QuillBot may have changed spacing or quotes)."
    return res, msg


def _apply_fix_tohuman(opts, base, flagged, out_dir, results):
    idxs, missing = find_flagged(base.markdown, flagged)
    if not idxs:
        return None, "None of the pasted sentences were found in this article. Copy them exactly, one per line."
    t0 = time.time()
    intensity = config.COMBO_TOHUMAN_INTENSITY
    md, n_words = tohuman_paragraphs(base.markdown, idxs, opts.keyword, intensity)
    md, restored = fact_guard(base.markdown, md, opts.keyword)
    root = base.code.split("+fix")[0]
    k = 1 + max([int(re.sub(r"\D.*", "", r.code.split("+fix")[1]) or 0) for r in results
                 if r.code.startswith(root + "+fix")] or [0])
    res = ApproachResult(f"{root}+fix{k}", f"{base.name.split(' · fix')[0]} · fix {k} (to/human)",
                         drafter=base.drafter, meta=dict(base.meta))
    _finish(res, md, opts, None, False, out_dir)
    res.seconds = round(time.time() - t0, 1)
    results.append(res)
    save_summary(results, opts, out_dir)
    msg = f"Sent {len(idxs)} paragraph(s) ({n_words} words) to to/human {intensity}. Added as {res.code}."
    if restored:
        msg += f" {restored} paragraph(s) were put back because a number, link or the keyword went missing."
    if missing:
        msg += f" {len(missing)} sentence(s) weren't found."
    return res, msg


def apply_tweaks(opts: ArticleOptions, base: ApproachResult, names: list[str], out_dir: Path,
                 results: list[ApproachResult], one_per_tweak: bool = True) -> list[ApproachResult]:
    """Rule-based pattern tweaks (no API calls). Creates one version per tweak and/or one with all of them."""
    import tweaker

    root = base.code.split("~")[0]
    jobs = [([n], f"{root}~{n}", tweaker.TWEAKS[n].split(" (")[0]) for n in names] if one_per_tweak else []
    if len(names) > 1 or not one_per_tweak:
        jobs.append((names, f"{root}~all", "all selected tweaks"))
    made = []
    for tw, code, label in jobs:
        md = tweaker.apply(base.markdown, tw)
        res = ApproachResult(code, f"{base.name.split(' · tweak')[0]} · tweak: {label}", markdown=md,
                             drafter=base.drafter, meta=dict(base.meta))
        try:
            res.html = render_page(md, res.meta, opts)
            res.words = word_count(md)
            st = article_stats(md)
            res.variety, res.ai_phrases, res.flesch = st["variety"], st["ai_phrases"], st["flesch"]
        except Exception as e:
            res.error = f"{type(e).__name__}: {e}"
        results[:] = [r for r in results if r.code != code] + [res]
        (out_dir / f"{code}.md").write_text(md, encoding="utf-8")
        (out_dir / f"{code}.html").write_text(res.html or "", encoding="utf-8")
        made.append(res)
    save_summary(results, opts, out_dir)
    return made


def apply_tohuman(opts: ArticleOptions, base: ApproachResult, intensity: str, out_dir: Path,
                  results: list[ApproachResult], log=print) -> tuple[ApproachResult, str]:
    """Run any existing article through to/human and add it as a new version."""
    t0 = time.time()
    md, info = run_tohuman(base.markdown, opts.keyword, intensity, log=log)
    code = f"{base.code.split('~')[0]}~tohuman-{intensity}"
    res = ApproachResult(code, f"{base.name.split(' · tweak')[0]} · to/human {intensity}", markdown=md,
                         drafter=base.drafter, meta=dict(base.meta))
    res.html = render_page(md, res.meta, opts)
    res.words = word_count(md)
    st = article_stats(md)
    res.variety, res.ai_phrases, res.flesch = st["variety"], st["ai_phrases"], st["flesch"]
    res.seconds = round(time.time() - t0, 1)
    results[:] = [r for r in results if r.code != code] + [res]
    (out_dir / f"{code}.md").write_text(md, encoding="utf-8")
    (out_dir / f"{code}.html").write_text(res.html, encoding="utf-8")
    save_summary(results, opts, out_dir)
    return res, (f"Added {code}. Used {info['words_sent']} to/human words. "
                 f"to/human's own detectability estimate: {info.get('detectability', 'n/a')}.")


def apply_ollama_humanizer(opts: ArticleOptions, base: ApproachResult, out_dir: Path,
                           results: list[ApproachResult], log=print) -> tuple[ApproachResult, str]:
    """Run any existing article through the local Ollama humanizer and add it as a new version."""
    t0 = time.time()
    md = run_ollama_humanizer(base.markdown, opts.keyword, log=log)
    code = f"{base.code.split('~')[0]}~ollama"
    res = ApproachResult(code, f"{base.name.split(' · tweak')[0]} · Ollama humanizer", markdown=md,
                         drafter=base.drafter, meta=dict(base.meta))
    res.html = render_page(md, res.meta, opts)
    res.words = word_count(md)
    st = article_stats(md)
    res.variety, res.ai_phrases, res.flesch = st["variety"], st["ai_phrases"], st["flesch"]
    res.seconds = round(time.time() - t0, 1)
    results[:] = [r for r in results if r.code != code] + [res]
    (out_dir / f"{code}.md").write_text(md, encoding="utf-8")
    (out_dir / f"{code}.html").write_text(res.html, encoding="utf-8")
    save_summary(results, opts, out_dir)
    return res, f"Added {code} using local Ollama model {config.OLLAMA_HUMANIZER_MODEL} ({res.seconds}s)."


def save_summary(results: list[ApproachResult], opts: ArticleOptions, out_dir: Path) -> None:
    det_names = list(dict.fromkeys(k for r in results for k in r.scores))
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["approach", *det_names, "avg_ai_score", "passes", "sentence_variety", "ai_phrases", "flesch", "words",
                    "cost_usd", "seconds", "error"])
        for r in results:
            w.writerow([r.name, *[r.scores.get(n, "") for n in det_names], r.avg_score, r.passes,
                        r.variety, r.ai_phrases, r.flesch, r.words, r.cost, r.seconds, r.error])
    (out_dir / "run.json").write_text(json.dumps({
        "options": {k: v for k, v in asdict(opts).items() if k != "samples"},
        "threshold": config.FLAG_THRESHOLD,
        "results": [{k: v for k, v in asdict(r).items() if k not in ("markdown", "html")} for r in results],
    }, indent=2), encoding="utf-8")
    update_scoreboard(results, opts, out_dir)


def main():
    p = argparse.ArgumentParser(description="Compare humanization approaches")
    p.add_argument("keyword")
    p.add_argument("--approaches", nargs="+", default=["B"], choices=list(APPROACHES))
    p.add_argument("--words", type=int, default=1500)
    p.add_argument("--audience", default="small business owners")
    p.add_argument("--secondary", default="")
    p.add_argument("--rounds", type=int, default=config.MAX_ROUNDS)
    p.add_argument("--drafters", nargs="+", default=["claude"], choices=config.DRAFTERS,
                   help="drafting models to compare (default: every model with a key, Claude first)")
    a = p.parse_args()
    opts = ArticleOptions(keyword=a.keyword, words=a.words, audience=a.audience, secondary=a.secondary,
                          samples=load_samples_folder())
    results, out_dir = run_comparison(opts, a.approaches, drafters=a.drafters, max_rounds=a.rounds)
    print("\nApproach".ljust(80), "avg AI", "pass", "cost", sep="  ")
    for r in results:
        print(r.name.ljust(80), str(r.avg_score), str(r.passes), f"${r.cost}", r.error, sep="  ")


if __name__ == "__main__":
    main()