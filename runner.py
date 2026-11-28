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
from humanize import (APPROACHES, article_stats, fix_flagged, humanizer_available, run_deep, run_humanizer,
                      run_loop, run_multimodel)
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
        if any(c in approaches for c in "BDE"):
            # One shared styled draft per drafting model, so B-E are compared on the same starting text.
            log(f"{dlabel}: writing the styled draft (shared by B–E)…")
            u, t = Usage(), time.time()
            try:
                styled_draft = generate_draft(opts, styled=True, usage=u, drafter=drafter)
            except Exception as e:
                styled_error = f"Styled draft failed: {type(e).__name__}: {e}"
                log(styled_error)
            styled_cost, styled_secs = u.cost, time.time() - t

        for code in approaches:
            if code == "I":
                continue                     # runs once after this loop, alternating models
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

                res.markdown = md
                res.meta = generate_meta(md, opts, usage)
                res.html = render_page(md, res.meta, opts)
                res.words = word_count(md)
                st = article_stats(md)
                res.variety, res.ai_phrases = st["variety"], st["ai_phrases"]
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
            shared = code in ("B", "D", "E")
            res.cost = round(usage.cost + (styled_cost if shared else 0.0), 4)
            res.seconds = round(time.time() - t0 + (styled_secs if shared else 0.0), 1)
            results.append(res)

            if res.markdown:
                (out_dir / f"{res.code}.md").write_text(res.markdown, encoding="utf-8")
                (out_dir / f"{res.code}.html").write_text(res.html, encoding="utf-8")

    if "I" in approaches:
        results.append(_run_combined(opts, drafters, sample_area, detectors, score_with_api, out_dir, log))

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
        res.variety, res.ai_phrases = st["variety"], st["ai_phrases"]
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
        res.variety, res.ai_phrases = st["variety"], st["ai_phrases"]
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
              results: list[ApproachResult]) -> tuple[ApproachResult | None, str]:
    """Rewrite the paragraphs containing sentences QuillBot flagged; add the result as a new version."""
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
    k = 1 + max([int(r.code.split("+fix")[1]) for r in results if r.code.startswith(root + "+fix")] or [0])
    res = ApproachResult(f"{root}+fix{k}", f"{base.name.split(' · fix')[0]} · fix {k}", markdown=md, drafter=drafter)
    try:
        res.meta = generate_meta(md, opts, usage)
        res.html = render_page(md, res.meta, opts)
        res.words = word_count(md)
        st = article_stats(md)
        res.variety, res.ai_phrases = st["variety"], st["ai_phrases"]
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
            res.variety, res.ai_phrases = st["variety"], st["ai_phrases"]
        except Exception as e:
            res.error = f"{type(e).__name__}: {e}"
        results[:] = [r for r in results if r.code != code] + [res]
        (out_dir / f"{code}.md").write_text(md, encoding="utf-8")
        (out_dir / f"{code}.html").write_text(res.html or "", encoding="utf-8")
        made.append(res)
    save_summary(results, opts, out_dir)
    return made


def save_summary(results: list[ApproachResult], opts: ArticleOptions, out_dir: Path) -> None:
    det_names = list(dict.fromkeys(k for r in results for k in r.scores))
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["approach", *det_names, "avg_ai_score", "passes", "sentence_variety", "ai_phrases", "words",
                    "cost_usd", "seconds", "error"])
        for r in results:
            w.writerow([r.name, *[r.scores.get(n, "") for n in det_names], r.avg_score, r.passes,
                        r.variety, r.ai_phrases, r.words, r.cost, r.seconds, r.error])
    (out_dir / "run.json").write_text(json.dumps({
        "options": {k: v for k, v in asdict(opts).items() if k != "samples"},
        "threshold": config.FLAG_THRESHOLD,
        "results": [{k: v for k, v in asdict(r).items() if k not in ("markdown", "html")} for r in results],
    }, indent=2), encoding="utf-8")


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