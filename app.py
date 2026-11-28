"""Streamlit UI:  streamlit run app.py"""
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from article import ArticleOptions, plain_with_spans, split_markdown
from detectors import ALL_DETECTORS, available_detectors, run_all
from humanize import APPROACHES, humanizer_available, merge_prose, prose_only
import tweaker
from runner import (MANUAL_QUILLBOT, add_manual_result, apply_fix, apply_tweaks, load_samples_folder, run_comparison,
                    sample_areas, save_summary)

st.set_page_config(page_title="Humanize Lab", layout="wide")
st.title("Humanize Lab")
st.caption("Enter a topic, press Run, and see which way of writing passes AI detectors.")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Keys found in .env")
    rows = [(f"{config.MODELS[d]['label']} ({config.MODELS[d]['model'] or 'model not set'})", config.ready(d))
            for d in config.DRAFTERS]
    rows += [(cls.name, cls.available()) for cls in ALL_DETECTORS]
    rows += [("Humanizer API", humanizer_available())]
    for name, ok in rows:
        st.write(("✅ " if ok else "⬜ ") + name)
    st.write("✍️ QuillBot: manual (no API)")
    st.caption(f"Rewrite mode: {config.REWRITE_MODE} (Claude drafts → rewritten by "
               f"{config.MODELS[config.rewriter_for('claude')]['label']}, OpenAI drafts → rewritten by "
               f"{config.MODELS[config.rewriter_for('openai')]['label']}) · Metadata: {config.MODELS[config.fast_model()]['label']}")
    st.divider()
    threshold = st.slider("Pass threshold (AI score must be below)", 0.1, 0.9, config.FLAG_THRESHOLD, 0.05)
    config.FLAG_THRESHOLD = threshold
    rounds = st.number_input("Max loop rounds (approach D)", 1, 6, config.MAX_ROUNDS)

tab_run, tab_score = st.tabs(["Compare approaches", "Score any text"])

# ---------------------------------------------------------------- compare
with tab_run:
    keyword = st.text_input("Topic", placeholder="e.g. how to choose a CRM for a small agency")
    folder_samples = load_samples_folder()
    has_detector = bool(available_detectors())
    ready_drafters = [d for d in config.DRAFTERS if config.ready(d)]
    if not ready_drafters:
        st.error("No model ready: add ANTHROPIC_API_KEY and/or OPENAI_API_KEY + OPENAI_MODEL to .env")
    st.caption(f"Human samples: {'loaded from samples/' if folder_samples else 'none (add .txt files to samples/)'}")

    # Only what you tick runs, so you don't spend tokens on approaches you don't need.
    m_col, a_col = st.columns([1, 3])
    with m_col:
        st.markdown("**Models**")
        drafters = [d for d in config.DRAFTERS
                    if st.checkbox(config.MODELS[d]["label"], value=(d == "claude"), key=f"model-{d}",
                                   disabled=not config.ready(d))]
    with a_col:
        st.markdown("**Approaches**")
        available_codes = [c for c in APPROACHES
                           if (c != "D" or has_detector) and (c != "E" or humanizer_available())]
        chosen = [c for c in available_codes
                  if st.checkbox(APPROACHES[c], value=(c == "B"), key=f"appr-{c}")]
    notes = ""
    sample_area = "all"
    if "I" in chosen:
        areas = sample_areas()
        if areas:
            sample_area = st.selectbox("Example articles for I: topic area (2 are picked at random)",
                                       ["all"] + areas, key="area",
                                       help="Put human-written articles in sub-folders of samples/, "
                                            "e.g. samples/saas/, samples/agency/. 'general' = files directly in samples/.")
        else:
            st.warning("No example articles found. Add .txt files to samples/ (or sub-folders per topic area).")
        st.caption("I alternates section by section between the ticked models "
                   "(tick both Claude and OpenAI for turn-taking).")
    if "G" in chosen or "I" in chosen:
        notes = st.text_area(
            "Your notes for G / I (10-20 bullet points in your own words: opinions, mistakes, real prices, short stories)",
            height=200, key="notes",
            placeholder="- most small agencies pick a CRM way too early, honestly\n"
                        "- we tried 3 tools in 2025, dropped two within a month because nobody updated them\n"
                        "- the one that stuck cost about $12 a seat and had a mobile app the team actually opened\n"
                        "- my rule: if setup takes more than a day, skip it")
        st.caption("The more of your own words here, the lower the AI score. Aim for 150–400 words of notes.")
    n_runs = len(drafters) * len([c for c in chosen if c != "I"]) + (1 if "I" in chosen and drafters else 0)
    if ("G" in chosen or "I" in chosen) and not notes.strip():
        st.info("G and I need your notes before they can run.")
    st.caption(f"{n_runs} article(s) will be written." if n_runs else "Tick at least one model and one approach.")

    # Everything else has sensible defaults; open only if you want to change them.
    with st.expander("Advanced settings (optional)"):
        only_free = [d.name for d in available_detectors()] == ["Sapling"]
        score_with_api = st.checkbox(
            "Also score A and B with the detector API", value=has_detector and not only_free,
            help="Off = the detector API is used only by the loop (D); check A and B in QuillBot. "
                 "Keeps Sapling's free quota (50,000 characters/day) for the loop.")
        c1, c2 = st.columns(2)
        with c1:
            words = st.slider("Target words", 600, 3000, 1000, 100)
            include_faq = st.checkbox("Include FAQ section", value=False,
                                      help="FAQ sections read as very AI-like to detectors. Off while testing.")
            secondary = st.text_input("Secondary keywords (comma separated)", "")
            audience = st.text_input("Target reader", "general readers")
        with c2:
            brand = st.text_area("Brand / voice notes", "", height=80)
            facts = st.text_area("First-hand facts to include (helps a lot with passing)", "", height=80)
        samples = st.text_area("Human writing samples to imitate (approach B and later)", folder_samples, height=120)
        st.markdown("**Article page settings** (for the HTML and JSON-LD)")
        a1, a2 = st.columns(2)
        author_name = a1.text_input("Author name", "Editorial Team")
        author_url = a1.text_input("Author page URL", "")
        site_name = a2.text_input("Site name", "Example Site")
        site_url = a2.text_input("Site URL", "https://example.com")
        logo_url = a1.text_input("Logo URL", "")
        image_url = a2.text_input("Hero image URL", "")

    if st.button("Run", type="primary", disabled=not keyword.strip() or not chosen or not drafters):
        opts = ArticleOptions(keyword=keyword.strip(), secondary=secondary, audience=audience, words=words, brand=brand,
                              facts=facts, samples=samples, author_name=author_name, author_url=author_url,
                              site_name=site_name, site_url=site_url, logo_url=logo_url, image_url=image_url,
                              include_faq=include_faq, notes=notes)
        with st.status("Running…", expanded=True) as status:
            results, out_dir = run_comparison(opts, chosen, drafters=drafters, threshold=threshold,
                                              max_rounds=int(rounds), score_with_api=score_with_api,
                                              sample_area=sample_area, log=st.write)
            status.update(label=f"Done · saved to {out_dir}", state="complete")
        st.session_state.update(results=results, opts=opts, out_dir=out_dir)
        for k in [k for k in st.session_state if str(k).startswith("qb-")]:
            del st.session_state[k]

    results = st.session_state.get("results")
    if results:
        opts, out_dir = st.session_state["opts"], st.session_state["out_dir"]

        # Apply manual QuillBot detector scores typed in the tabs below (stored in session state).
        for r in results:
            v = st.session_state.get(f"qb-{r.code}")
            if v is None:
                r.scores.pop(MANUAL_QUILLBOT, None)
            else:
                r.scores[MANUAL_QUILLBOT] = round(v / 100, 3)

        det_names = list(dict.fromkeys(k for r in results for k in r.scores))
        table = []
        for r in results:
            row = {"Approach": r.name}
            row.update({n: r.scores.get(n) for n in det_names})
            row.update({"Avg AI score": r.avg_score,
                        "Pass": "✅" if r.passes else ("❌" if r.passes is False else "—"),
                        "Sentence variety": r.variety, "AI phrases": r.ai_phrases,
                        "Words": r.words, "Cost $": r.cost, "Seconds": r.seconds, "Error": r.error})
            table.append(row)
        st.subheader("Results")
        st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
        st.caption("Scores are 0 (human) to 1 (AI). **Sentence variety**: how much sentence lengths swing "
                   "(human writing is usually 0.5+, flat AI text under 0.4). **AI phrases**: stock AI words, em dashes "
                   "and semicolons (aim for 0). Run each approach on 3–5 topics before deciding: single runs vary.")
        if st.session_state.get("fix_msg"):
            st.success(st.session_state.pop("fix_msg"))
        if st.button("Save scores (incl. QuillBot) to results.csv"):
            save_summary(results, opts, out_dir)
            st.success(f"Saved to {out_dir / 'results.csv'}")

        # ------------------------------------------------ QuillBot Humanizer (manual approach Q)
        with st.expander("✍️ Test QuillBot Humanizer (manual approach Q)"):
            sources = [r for r in results if r.markdown and not r.code.startswith("Q")]
            if sources:
                src = st.selectbox("Start from", sources, format_func=lambda r: r.name,
                                   index=next((i for i, r in enumerate(sources) if r.code.startswith("B")), 0))
                st.markdown(
                    "1. Copy the paragraphs below (copy icon, top right of the box).\n"
                    "2. Paste them into **QuillBot → AI Humanizer** and run it.\n"
                    "3. Paste QuillBot's output back here. Keep one blank line between paragraphs and "
                    "don't merge or split them, so they go back in the right place. Headings, lists, tables "
                    "and FAQ questions stay as they were.")
                st.code(prose_only(src.markdown), language="text")
                pasted = st.text_area("QuillBot output", height=250, key="qb-pasted")
                if st.button("Add as approach Q", disabled=not pasted.strip()):
                    merged, msg = merge_prose(src.markdown, pasted, opts.keyword)
                    if merged is None:
                        st.error(msg)
                    else:
                        with st.spinner("Rendering and scoring…"):
                            add_manual_result(opts, merged, out_dir, results, code=f"Q-{src.code}",
                                              name=f"Q · QuillBot Humanizer on {src.name}")
                        st.success(msg + f" Added as Q-{src.code}.")
                        st.rerun()

        # ------------------------------------------------ per-approach tabs
        for r, t in zip(results, st.tabs([r.code for r in results])):
            with t:
                st.markdown(f"**{r.name}**")
                if r.error:
                    st.error(r.error)
                if r.markdown:
                    st.number_input(
                        "QuillBot AI Detector score (% AI). Paste the article into QuillBot's AI Detector and type the % here.",
                        min_value=0.0, max_value=100.0, value=None, step=1.0, key=f"qb-{r.code}")
                if r.markdown and "~" not in r.code:
                    with st.expander("🔧 Pattern tweaker (rule-based, no tokens)"):
                        st.caption("Rule-based edits to the patterns detectors look at. Makes one version per tweak "
                                   "(to see which ones lower QuillBot's score) plus one with all ticked tweaks.")
                        picked = [n for n in tweaker.ORDER
                                  if st.checkbox(tweaker.TWEAKS[n], value=True, key=f"tw-{r.code}-{n}")]
                        per = st.checkbox("Also make one version per tweak", value=True, key=f"tw-per-{r.code}")
                        if st.button("Create tweaked versions", key=f"tw-btn-{r.code}", disabled=not picked):
                            made = apply_tweaks(opts, r, picked, out_dir, results, one_per_tweak=per)
                            st.session_state["fix_msg"] = (f"Added {len(made)} tweaked version(s): "
                                                           + ", ".join(m.code for m in made))
                            st.rerun()
                if r.markdown:
                    with st.expander("🔁 Fix flagged sentences (from QuillBot's highlights)"):
                        st.caption("Paste the sentences QuillBot's AI Detector highlighted, one per line. The paragraphs "
                                   "containing them are rebuilt by the other model, and a new version is added "
                                   "(e.g. F-claude+fix1). Check it in QuillBot again and repeat on the new version.")
                        flagged = st.text_area("Flagged sentences", height=150, key=f"fix-text-{r.code}")
                        if st.button("Rewrite flagged", key=f"fix-btn-{r.code}", disabled=not flagged.strip()):
                            with st.spinner("Rewriting flagged paragraphs…"):
                                new, msg = apply_fix(opts, r, flagged, out_dir, results)
                            if new is None:
                                st.error(msg)
                            else:
                                st.session_state["fix_msg"] = msg
                                st.rerun()
                if r.loop_history:
                    st.write("Loop rounds")
                    st.dataframe(pd.DataFrame(r.loop_history), hide_index=True)
                if r.html:
                    view = st.radio("View", ["Page preview", "Plain text (for pasting into detectors)", "Markdown",
                                             "HTML source"], horizontal=True, key=f"view-{r.code}")
                    if view == "Page preview":
                        components.html(r.html, height=900, scrolling=True)
                    elif view.startswith("Plain"):
                        st.code(plain_with_spans(split_markdown(r.markdown))[0], language="text")
                    elif view == "Markdown":
                        st.code(r.markdown, language="markdown")
                    else:
                        st.code(r.html, language="html")
                    st.download_button("Download HTML", r.html, file_name=f"{r.meta.get('slug', r.code)}.html",
                                       mime="text/html", key=f"dl-{r.code}")

# ---------------------------------------------------------------- score any text
with tab_score:
    st.write("Paste any text (your own writing, a competitor post, an edited draft) to see how the API detectors score it.")
    text = st.text_area("Text", height=300)
    if st.button("Score text", disabled=not text.strip()):
        dets = available_detectors()
        if not dets:
            st.warning("Add at least one detector key to .env, or check this text in QuillBot's AI Detector.")
        else:
            plain, _ = plain_with_spans(split_markdown(text))
            for res in run_all(plain, dets):
                if res.error:
                    st.error(f"{res.name}: {res.error}")
                else:
                    st.metric(res.name, f"{res.doc_score:.2f}" if res.doc_score is not None else "n/a", res.label)