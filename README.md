# Humanize Lab

A small test project to find out which way of generating articles passes AI detectors best,
before building it into the main product. It writes the same article several ways, scores each
with your detectors, and saves Google-ready HTML (meta tags + Article/BlogPosting JSON-LD).

Every approach runs once per **drafting model**, so you can compare Claude and OpenAI side by
side. Claude is the default primary; pick one or both in the app ("Draft with").

| Code | Approach | What it tests |
| --- | --- | --- |
| A | Baseline | The drafting model with a plain prompt. Your "raw API" reference score |
| B | Style prompt | The drafting model + human style rules + your writing samples |
| D | Detector loop | B's draft, detectors score each paragraph, only flagged ones are rewritten (up to 3 rounds; needs a detector API key) |
| E | Humanizer API | B's draft sent to a third-party humanizer (only if configured) |
| G | From your notes | You type rough notes in your own words; the AI keeps your wording and only adds structure and short connecting sentences. Shows what share of the article is your wording. The most reliable way to get very low scores |
| H | Section by section | Like B, but plans an outline and writes each section in its own call with your samples, so the voice drifts less |
| I | Combined | Your notes (required) + 2 random example articles from a topic-area folder + an outline with a random opening shape (story, mistake, direct answer, reader's question, contrarian) + section-by-section writing where the ticked models take turns. Runs once, not per model |
| T | to/human | B's draft sent to the to/human API |
| L | Local loop | **No humanizer or detector API.** A free local detector (`localdetect.py`: GPT-2 perplexity + burstiness + AI tells, optional open-source classifier) scores every paragraph. The worst 20% get a free word swap (less predictable synonyms, picked by GPT-2) and then a targeted rewrite telling your LLM exactly which words were too predictable and how flat the rhythm is. Repeats up to 3 rounds; every round is saved (`L-claude@r0`, `@r1`, final `L-claude`). Uses your notes if you add them |
| X | Best combo | Approach I with one writer (default OpenAI) and a fixed shape (default "mistake"), then all pattern tweaks, then to/human **heavy** one section at a time, then a fact guard and a light punctuation/contractions pass. Saves every step (`X-openai@draft`, `@tweaked`, `@tohuman`, the final `X-openai`) plus the other order (`@tohuman-then-tweaks`). Needs notes and `TOHUMAN_API_KEY`; uses about 2× the article's words of to/human credit |
| Q | QuillBot Humanizer (manual) | Any draft, humanized in your QuillBot Premium account, pasted back and scored |

Tick the models and approaches you want on the main screen (default: B with Claude only). Results are labelled like `A-claude`, `B-openai`, `Q-B-claude`, `B-claude+fix1`. Titles and meta descriptions are
written by Claude Haiku (or OpenAI if there's no Claude key). Rewrites (fix loop, D) use the same model that wrote the draft; set `REWRITE_MODE=cross` to use the other one.

For each drafting model, B, C, D and E start from the **same** styled draft, so the comparison is fair.

## API keys and budget

| Key | Needed? | Notes |
| --- | --- | --- |
| Anthropic API key | Yes (primary) | One key covers Claude Sonnet (drafts, rewrites) and Haiku (metadata). ~$5–10 of credit |
| OpenAI API key | Yes (to compare) | One key; put the exact model id in `OPENAI_MODEL`. When creating it, set permissions to "All". ~$5–10 of credit |
| Sapling API key | Free | Trial key with no card: 50,000 characters per 24h (~8 scans of a 1,000-word article). Enough to run the loop (D) for one model a day |
| Pangram API credits | Recommended | Pay-as-you-go developer credits (no subscription). Needed for approach D. ~$25 covers a 5-keyword test at ~1,000 words |
| GPTZero API | Optional | API comes with the paid Professional plan |
| Originality.ai API | Optional | API needs the Enterprise plan |
| QuillBot Premium | You have it | No API: used manually for the AI Detector and AI Humanizer (see below) |

API keys are per account, not per model. Make sure each account has credits or a card added, and
copy each key when it's created (it's shown once).

## Getting scores down without a detector API

**Free local route (approach L):** `pip install torch transformers nltk`, then tick L. The "Local AI" column appears
for every version. It measures the same things ZeroGPT/GPTZero do (perplexity and burstiness) plus the pattern tells
classifiers learn. Check a few versions in ZeroGPT/Grammarly/WriteHuman, type the scores in and press *Save scores*:
the **calibration** box shows whether the local score moves with each real detector. Tune `LOCAL_PPL_PIVOT` and
`LOCAL_TARGET` in `.env` if it doesn't. New tweaks: **patterns** (rule of three, "not just X, it's Y", "While X…") and
**recaps** (drops "Overall…" closers).

**Fastest route:** run **X** with your notes, check the five versions in your detectors, type the scores into each tab
(one box per detector, set the list with `MANUAL_DETECTORS` in `.env`) and press *Save scores*. Every saved run is added to
`runs/scoreboard.csv`, so after 3–5 keywords you can see which step actually lowers each detector. If a detector still
highlights sentences, use *Fix flagged sentences* → *to/human* to resend only those paragraphs.
The **Reading ease** column catches versions that pass but read badly (under 50 = check it by eye).

1. **Use G with real notes** (150–400 words in your own words). No prompt beats human wording; this is the closest to 0%.
   For fully automatic runs, fill in **First-hand facts** (Advanced settings) and compare B and H.
2. Run **B** and check it in QuillBot's AI Detector.
3. Open the B tab → **Fix flagged sentences**, paste the sentences QuillBot highlighted (one per line), and
   press *Rewrite flagged*. A new version appears (e.g. `B-claude+fix1`). Check it again and repeat on the new
   version, usually 2–3 rounds.
4. Optional: run the final version through QuillBot's Humanizer (approach Q).

Two built-in checks in the results table help you see *why* a version scores high, without any detector:
**Sentence variety** (how much sentence lengths swing; human writing is usually 0.5+, flat AI text under 0.4)
and **AI phrases** (stock AI words, em dashes and semicolons; aim for 0). FAQ sections are off by default
because they read as very AI-like; turn them on in Advanced settings for the final version.

## Pattern tweaker (rule-based, no tokens)

Every result tab has a **Pattern tweaker**. It edits the patterns detectors look at, with plain rules and no API calls:
filler openers, stiff transitions, AI-ish words, AI punctuation (em dashes, semicolons, mid-sentence colons), bullet
lists turned into sentences, sentence-length rhythm, contractions, and paragraph sizes. Headings, tables, numbered
steps and links are never touched.

Tick the tweaks and press *Create tweaked versions*. You get one version per tweak (e.g. `B-claude~words`) plus one
with all of them (`B-claude~all`). Check each in QuillBot to see which tweaks actually lower the score, then use only
those. Expect the biggest gains when combined with G (your own notes).

## Using QuillBot (manual, no API)

QuillBot doesn't offer an API on Premium, so the app has two manual steps:

- **QuillBot AI Detector as a second detector:** open an approach's tab, choose
  "Plain text (for pasting into detectors)", copy it into QuillBot's AI Detector, and type the
  % AI into the "QuillBot AI Detector score" box. It's added to the results table as
  "QuillBot (manual)". Click "Save scores" to write it to `results.csv`.
- **QuillBot Humanizer as approach Q:** open "Test QuillBot Humanizer". Copy the paragraphs it shows,
  run them through QuillBot's AI Humanizer, and paste the output back. The app puts the
  paragraphs back in place (headings, lists, tables and FAQ questions stay untouched), renders
  the page and scores it.

With no detector API key at all, you can still run A and B and check them in QuillBot.
Approach D needs a detector API key: Sapling's free trial key works. To save its quota, leave
"Also score A and B with the detector API" off (Advanced settings) and run D with one model at a time.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then fill in your keys
```

In `.env`, set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENAI_MODEL` (exact model id from your
OpenAI dashboard) and at least one detector key (`GPTZERO_API_KEY`, `PANGRAM_API_KEY` or
`ORIGINALITY_API_KEY`). Two detectors are better than one: passing only one usually means you
over-fitted to it.

Add 2–5 human-written posts to `samples/` (see `samples/README.md`).

## Run

```bash
streamlit run app.py
```

Or from the terminal:

```bash
python runner.py "how to choose a crm for a small agency" --approaches A B --drafters claude openai --words 1000
```

Each run saves to `runs/<date>-<keyword>/`:
- `A-claude.md`, `A-claude.html`, `A-openai.md`, … the article per approach and model (HTML is a full page with JSON-LD)
- `results.csv` the score table
- `run.json` settings, scores, loop rounds and costs

## How to run a fair test

1. Pick 5 keywords that match real client work (mix "how to", "best X" and "X vs Y").
2. Run all approaches on each keyword with the same settings.
3. Compare the average AI score, pass rate, cost and **read the articles**. An article that
   passes but reads badly is a fail.
4. Re-test the winner with a second detector you didn't tune on.
5. Use the "Score any text" tab to check a few human-written posts too, so you know each
   detector's false-positive level.

## What the Google article format includes

- Semantic HTML: one `<h1>`, `<h2>/<h3>` sections, tables and lists, `<article>` wrapper
- `<title>`, meta description, canonical URL, Open Graph tags
- `BlogPosting` JSON-LD: headline, description, author, publisher and logo, dates, image, word count
- `FAQPage` JSON-LD built from the FAQ section. Google currently shows FAQ rich results mainly
  for authoritative government and health sites, so treat it as optional.

Check the output with Google's Rich Results Test before using it in the main project.

## Notes

- Detector APIs change response formats. Each adapter keeps the raw JSON in `detectors.py`
  results; if a score shows "no score", check the field names against the vendor docs.
- Rewrites that drop a number, a link or the keyword are rejected and the original
  paragraph is kept.
- Costs in the table use the prices in `.env`; update them when vendors change pricing.