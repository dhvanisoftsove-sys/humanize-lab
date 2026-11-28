"""Seed samples/ with real human-written articles.

Default source: the FTC Business Blog (ftc.gov). Posts by US federal government staff are public
domain, and posts from 2017-2021 were written before AI writing tools were common, so they're
reliably human-written.

Examples
    python seed_samples.py                                  # FTC posts 2018-2019, up to 15, into samples/ftc-business
    python seed_samples.py --from 2017-01 --to 2021-12 --max 30
    python seed_samples.py --split-security                 # cybersecurity posts go to samples/security
    python seed_samples.py --urls my_urls.txt --area agency # any other blog you have rights to (one URL per line)
    python seed_samples.py --dry-run                        # just list what it would download

Each article is saved as samples/<area>/<name>.txt. A SOURCES.csv in each folder records where every
file came from (the app only reads .txt/.md files, so the CSV is ignored by the app).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:
    sys.exit("Missing packages. Run:  pip install requests beautifulsoup4")

SAMPLES_DIR = Path(__file__).parent / "samples"
FTC_BASE = "https://www.ftc.gov"
FTC_ARCHIVE = FTC_BASE + "/business-guidance/blog/{y}/{m:02d}"
FTC_POST_RE = re.compile(r"^/business-guidance/blog/(\d{4})/(\d{2})/[a-z0-9-]+/?$")
HEADERS = {"User-Agent": "Mozilla/5.0 (Humanize Lab sample seeder; personal research use)"}
SKIP_TEXT = re.compile(r"^(read more|share this page|tags?:|related|back to top|updated|date|posted by|"
                       r"business blog|this blog post|comments)\b", re.I)


def get(url: str, session: requests.Session) -> str | None:
    try:
        r = session.get(url, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            return r.text
        print(f"  ! {r.status_code} for {url}")
    except requests.RequestException as e:
        print(f"  ! {type(e).__name__} for {url}")
    return None


# ---------------------------------------------------------------- finding FTC posts
def months(start: str, end: str):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        m += 1
        if m > 12:
            y, m = y + 1, 1


def ftc_post_urls(start: str, end: str, session: requests.Session, limit: int) -> list[str]:
    found: list[str] = []
    for y, m in months(start, end):
        for page in range(0, 5):                       # archive months can have a second page
            url = FTC_ARCHIVE.format(y=y, m=m) + (f"?page={page}" if page else "")
            html = get(url, session)
            if not html:
                break
            soup = BeautifulSoup(html, "html.parser")
            new = 0
            for a in soup.find_all("a", href=True):
                href = a["href"].split("?")[0].split("#")[0]
                if href.startswith(FTC_BASE):
                    href = href[len(FTC_BASE):]
                mm = FTC_POST_RE.match(href)
                if mm and (int(mm.group(1)), int(mm.group(2))) == (y, m):
                    full = FTC_BASE + href.rstrip("/")
                    if full not in found:
                        found.append(full)
                        new += 1
            time.sleep(1)                              # be polite to the server
            if new == 0:
                break
        print(f"{y}-{m:02d}: {len(found)} posts found so far")
        if len(found) >= limit * 3:                    # enough candidates (some get filtered out)
            break
    return found


# ---------------------------------------------------------------- extracting article text
def _body_container(soup: BeautifulSoup):
    """The element whose direct <p> children hold the most text = the article body."""
    best, best_len = None, 0
    for el in soup.find_all(["div", "article", "section", "main"]):
        ps = el.find_all("p", recursive=False)
        n = sum(len(p.get_text(" ", strip=True)) for p in ps)
        if n > best_len:
            best, best_len = el, n
    return best


def extract(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else ""
    body = _body_container(soup)
    if body is None:
        return title, ""
    lines: list[str] = []
    for el in body.find_all(["p", "h2", "h3", "ul", "ol", "blockquote"], recursive=False):
        if el.name in ("ul", "ol"):
            for i, li in enumerate(el.find_all("li", recursive=False), 1):
                t = li.get_text(" ", strip=True)
                if t:
                    lines.append(("- " if el.name == "ul" else f"{i}. ") + t)
            lines.append("")
            continue
        t = el.get_text(" ", strip=True)
        if not t or SKIP_TEXT.match(t):
            continue
        if el.name == "h2":
            t = "## " + t
        elif el.name == "h3":
            t = "### " + t
        lines.append(t)
        lines.append("")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return title, text


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "article"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Download human-written sample articles into samples/")
    ap.add_argument("--from", dest="start", default="2018-01", help="first month, YYYY-MM (FTC source)")
    ap.add_argument("--to", dest="end", default="2019-12", help="last month, YYYY-MM (FTC source)")
    ap.add_argument("--max", type=int, default=15, help="max articles to save")
    ap.add_argument("--area", default=None, help="topic-area folder name (default: ftc-business, or 'general' for --urls)")
    ap.add_argument("--split-security", action="store_true", help="put FTC cybersecurity posts in samples/security")
    ap.add_argument("--urls", help="text file with one article URL per line (sites you have rights to use)")
    ap.add_argument("--min-words", type=int, default=350)
    ap.add_argument("--max-words", type=int, default=2500)
    ap.add_argument("--dry-run", action="store_true", help="only list the URLs")
    a = ap.parse_args()

    session = requests.Session()
    if a.urls:
        urls = [u.strip() for u in Path(a.urls).read_text(encoding="utf-8").splitlines()
                if u.strip() and not u.startswith("#")]
        default_area = a.area or "general"
    else:
        if int(a.end[:4]) > 2021:
            print("Note: posts after 2021 may be AI-assisted. 2017-2021 is the safest range.")
        print(f"Finding FTC Business Blog posts {a.start} → {a.end}…")
        urls = ftc_post_urls(a.start, a.end, session, a.max)
        default_area = a.area or "ftc-business"

    if a.dry_run:
        print("\n".join(urls))
        return

    saved = 0
    for url in urls:
        if saved >= a.max:
            break
        html = get(url, session)
        time.sleep(1)
        if not html:
            continue
        title, text = extract(html)
        words = len(text.split())
        if not (a.min_words <= words <= a.max_words):
            print(f"  - skipped ({words} words): {title or url}")
            continue
        area = default_area
        if a.split_security and not a.urls and "cybersecurity" in (title + url).lower():
            area = "security"
        folder = SAMPLES_DIR / area
        folder.mkdir(parents=True, exist_ok=True)
        m = re.search(r"/(\d{4})/(\d{2})/", url)
        name = (f"{m.group(1)}-{m.group(2)}-" if m else "") + slugify(title or url.rsplit("/", 1)[-1])
        path = folder / f"{name}.txt"
        path.write_text((f"# {title}\n\n" if title else "") + text + "\n", encoding="utf-8")
        index = folder / "SOURCES.csv"
        new_index = not index.exists()
        with open(index, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_index:
                w.writerow(["file", "title", "url", "words"])
            w.writerow([path.name, title, url, words])
        saved += 1
        print(f"  ✓ {area}/{path.name} ({words} words)")

    print(f"\nSaved {saved} article(s) into {SAMPLES_DIR}.")
    if saved:
        print("Tip: paste one or two into QuillBot's AI Detector to confirm they score as human.")


if __name__ == "__main__":
    main()
