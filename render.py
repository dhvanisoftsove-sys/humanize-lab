"""Turn Markdown into a Google-friendly article page: semantic HTML, meta tags and
Article (BlogPosting) structured data as JSON-LD, as described in Google's Article
structured data docs."""
from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone

from article import ArticleOptions, Block, split_markdown, to_plain, word_count

try:
    import markdown as _md
except ImportError:  # pragma: no cover
    _md = None


def md_to_html(md: str) -> str:
    if _md:
        return _md.markdown(md, extensions=["tables", "sane_lists"])
    # Minimal fallback
    out = []
    for b in split_markdown(md):
        if b.kind == "heading":
            level = len(b.text) - len(b.text.lstrip("#"))
            out.append(f"<h{level}>{html.escape(b.text.lstrip('#').strip())}</h{level}>")
        else:
            out.append(f"<p>{html.escape(b.text)}</p>")
    return "\n".join(out)


def extract_faq(md: str) -> list[tuple[str, str]]:
    blocks = split_markdown(md)
    faq, in_faq, q, answer = [], False, None, []
    for b in blocks:
        if b.kind == "heading" and b.text.startswith("## "):
            if in_faq and q:
                faq.append((q, " ".join(answer)))
                q, answer = None, []
            in_faq = bool(re.search(r"faq|frequently asked", b.text, re.I))
            continue
        if not in_faq:
            continue
        if b.kind == "heading" and b.text.startswith("###"):
            if q:
                faq.append((q, " ".join(answer)))
            q, answer = b.text.lstrip("#").strip(), []
        elif q:
            answer.append(to_plain(b.text))
    if in_faq and q:
        faq.append((q, " ".join(answer)))
    return [(q, a) for q, a in faq if a]


def build_jsonld(meta: dict, opts: ArticleOptions, md: str, include_faq: bool = True) -> list[dict]:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    url = f"{opts.site_url.rstrip('/')}/{meta.get('slug', '')}"
    article = {
        "@context": "https://schema.org",
        "@type": "BlogPosting",
        "headline": (meta.get("title") or "")[:110],
        "description": meta.get("meta_description", ""),
        "datePublished": now,
        "dateModified": now,
        "author": [{"@type": "Person", "name": opts.author_name, **({"url": opts.author_url} if opts.author_url else {})}],
        "publisher": {"@type": "Organization", "name": opts.site_name,
                      **({"logo": {"@type": "ImageObject", "url": opts.logo_url}} if opts.logo_url else {})},
        "mainEntityOfPage": {"@type": "WebPage", "@id": url},
        "keywords": ", ".join(k for k in [opts.keyword, *[s.strip() for s in opts.secondary.split(",")]] if k),
        "wordCount": word_count(md),
    }
    if opts.image_url:
        article["image"] = [opts.image_url]
    out = [article]
    faq = extract_faq(md) if include_faq else []
    if faq:
        out.append({
            "@context": "https://schema.org",
            "@type": "FAQPage",
            "mainEntity": [{"@type": "Question", "name": q,
                            "acceptedAnswer": {"@type": "Answer", "text": a}} for q, a in faq],
        })
    return out


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<link rel="canonical" href="{url}">
<meta property="og:type" content="article">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="{url}">
{og_image}
{jsonld}
<style>
 :root{{color-scheme:light}}
 html{{background:#fff}}
 body{{font-family:Georgia,serif;max-width:720px;margin:0 auto;padding:40px 20px;line-height:1.7;color:#222;background:#fff}}
 a{{color:#1a56db}}
 h1,h2,h3{{font-family:system-ui,sans-serif;line-height:1.25}} h1{{font-size:2.1rem}}
 .byline{{color:#666;font-family:system-ui,sans-serif;font-size:.9rem}}
 table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #ddd;padding:6px 10px}}
 img.hero{{width:100%;border-radius:8px}}
</style>
</head>
<body>
<article>
{hero}
<p class="byline">By {author} · {date}</p>
{body}
</article>
</body>
</html>
"""


def render_page(md: str, meta: dict, opts: ArticleOptions) -> str:
    url = f"{opts.site_url.rstrip('/')}/{meta.get('slug', '')}"
    jsonld = "\n".join(
        f'<script type="application/ld+json">\n{json.dumps(obj, indent=2, ensure_ascii=False)}\n</script>'
        for obj in build_jsonld(meta, opts, md))
    esc = lambda s: html.escape(s or "", quote=True)
    return PAGE.format(
        title=esc(meta.get("title")), desc=esc(meta.get("meta_description")), url=esc(url),
        og_image=f'<meta property="og:image" content="{esc(opts.image_url)}">' if opts.image_url else "",
        jsonld=jsonld,
        hero=f'<img class="hero" src="{esc(opts.image_url)}" alt="{esc(meta.get("title"))}">' if opts.image_url else "",
        author=esc(opts.author_name), date=datetime.now().strftime("%d %b %Y"),
        body=md_to_html(md),
    )