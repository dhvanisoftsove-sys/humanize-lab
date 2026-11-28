"""Seed samples/ with real human-written articles from openly licensed sources.

Sources (--source):
  ftc           FTC Business Blog. US federal staff work = public domain.          (default)
  globalvoices  Global Voices: citizen-journalism blog posts, CC BY (attribution).
  opensource    Opensource.com: tech how-tos and opinion posts, CC BY-SA (attribution, share-alike).
Posts from 2017-2021 predate common AI writing tools, so they're reliably human-written.

Examples
    python seed_samples.py                                              # FTC 2018-2019, up to 15 posts
    python seed_samples.py --from 2017-01 --to 2021-12 --max 200 --split-security
    python seed_samples.py --source globalvoices --from 2018-01 --to 2021-12 --max 300
    python seed_samples.py --source opensource --from 2016-01 --to 2021-12 --max 300
    python seed_samples.py --source opensource --tags linux python      # pick Opensource.com tags
    python seed_samples.py --urls my_urls.txt --area agency             # sites you have rights to
    python seed_samples.py --dry-run                                    # just list what it would download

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
FTC_LIST = FTC_BASE + "/business-guidance/blog?page={p}"
FTC_POST_RE = re.compile(r"^/business-guidance/blog/(\d{4})/(\d{2})/[a-z0-9-]+/?$")
HEADERS = {"User-Agent": "Mozilla/5.0 (Humanize Lab sample seeder; personal research use)"}
GV_ARCHIVE = "https://globalvoices.org/{y}/{m:02d}/"
GV_POST_RE = re.compile(r"^https://globalvoices\.org/(\d{4})/(\d{2})/(\d{2})/[a-z0-9-]+/?$")
OS_BASE = "https://opensource.com"
OS_TAG = OS_BASE + "/tags/{t}?page={p}"
# posts live under /article/, /business/, /education/, /law/… followed by YY/M/slug
OS_POST_RE = re.compile(r"^/([a-z-]+)/(\d{2})/(\d{1,2})/[a-z0-9-]+/?$")
OS_NOT_POSTS = {"users", "tags", "downloads", "taxonomy", "sites"}
OS_DEFAULT_TAGS = ["linux", "python", "programming", "command-line"]
LICENSES = {"ftc": "Public domain (US federal government work)", "globalvoices": "CC BY (Global Voices)",
            "opensource": "CC BY-SA 4.0 (Opensource.com)", "urls": "Your own / permitted"}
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


def walk_listing(url_for_page, pages, parse, lo, hi, session, limit, label) -> list[str]:
    """Walk a newest-first listing (page 0, 1, 2…). Skip pages newer than the range,
    collect posts inside it, stop once a page is entirely older than the range."""
    found: list[str] = []
    for page in pages:
        html = get(url_for_page(page), session)
        if not html:
            break
        dates, new = [], 0
        for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
            hit = parse(a["href"].split("?")[0].split("#")[0])
            if not hit:
                continue
            full, ym = hit
            dates.append(ym)
            if lo <= ym <= hi and full not in found:
                found.append(full)
                new += 1
        time.sleep(1)                                  # be polite to the server
        if not dates:
            break                                      # past the last page
        newest, oldest = max(dates), min(dates)
        if new or page % 5 == 0:
            print(f"{label} page {page}: posts from {oldest[0]}-{oldest[1]:02d}…{newest[0]}-{newest[1]:02d}, "
                  f"{len(found)} in range so far")
        if newest < lo or len(found) >= limit * 3:
            break
    return found


def _range(start: str, end: str):
    return (int(start[:4]), int(start[5:7])), (int(end[:4]), int(end[5:7]))


def ftc_post_urls(start: str, end: str, session: requests.Session, limit: int) -> list[str]:
    """FTC Business Blog: the month pages are gone, so walk the main listing (?page=0…)."""
    lo, hi = _range(start, end)

    def parse(href):
        if href.startswith(FTC_BASE):
            href = href[len(FTC_BASE):]
        mm = FTC_POST_RE.match(href)
        return (FTC_BASE + href.rstrip("/"), (int(mm.group(1)), int(mm.group(2)))) if mm else None

    return walk_listing(lambda p: FTC_LIST.format(p=p), range(0, 80), parse, lo, hi, session, limit, "FTC")


def gv_post_urls(start: str, end: str, session: requests.Session, limit: int) -> list[str]:
    found: list[str] = []
    for y, m in months(start, end):
        for page in range(1, 6):
            url = GV_ARCHIVE.format(y=y, m=m) + (f"page/{page}/" if page > 1 else "")
            html = get(url, session)
            if not html:
                break
            new = 0
            for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
                href = a["href"].split("?")[0].split("#")[0]
                mm = GV_POST_RE.match(href)
                if mm and (int(mm.group(1)), int(mm.group(2))) == (y, m):
                    full = href if href.endswith("/") else href + "/"
                    if full not in found:
                        found.append(full)
                        new += 1
            time.sleep(1)
            if new == 0:
                break
        print(f"{y}-{m:02d}: {len(found)} posts found so far")
        if len(found) >= limit * 3:
            break
    return found


def os_post_urls(start: str, end: str, tags: list[str], session: requests.Session, limit: int) -> list[str]:
    """Opensource.com: author pages no longer paginate, so walk tag pages (?page=N, newest first)."""
    lo, hi = _range(start, end)
    found: list[str] = []

    def parse(href):
        if href.startswith(OS_BASE):
            href = href[len(OS_BASE):]
        mm = OS_POST_RE.match(href)
        if not mm or mm.group(1) in OS_NOT_POSTS:
            return None
        return OS_BASE + href.rstrip("/"), (2000 + int(mm.group(2)), int(mm.group(3)))

    for tag in tags:
        for url in walk_listing(lambda p, t=tag: OS_TAG.format(t=t, p=p), range(0, 150), parse,
                                lo, hi, session, limit, f"tag {tag}"):
            if url not in found:
                found.append(url)
        print(f"tag {tag}: {len(found)} posts found so far")
        if len(found) >= limit * 3:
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


def extract(html: str, skip_quotes: bool = False) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else ""
    body = _body_container(soup)
    if body is None:
        return title, ""
    lines: list[str] = []
    tags = ["p", "h2", "h3", "ul", "ol"] + ([] if skip_quotes else ["blockquote"])
    for el in body.find_all(tags, recursive=False):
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
    ap.add_argument("--source", choices=["ftc", "globalvoices", "opensource"], default="ftc")
    ap.add_argument("--tags", nargs="+", default=OS_DEFAULT_TAGS, help="Opensource.com tags to walk")
    ap.add_argument("--from", dest="start", default="2018-01", help="first month, YYYY-MM")
    ap.add_argument("--to", dest="end", default="2019-12", help="last month, YYYY-MM")
    ap.add_argument("--max", type=int, default=15, help="max articles to save")
    ap.add_argument("--area", default=None, help="topic-area folder (default: ftc-business / globalvoices / opensource; 'general' for --urls)")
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
        if a.source == "globalvoices":
            print(f"Finding Global Voices posts {a.start} → {a.end}…")
            urls = gv_post_urls(a.start, a.end, session, a.max)
        elif a.source == "opensource":
            print(f"Finding Opensource.com posts {a.start} → {a.end} tagged {', '.join(a.tags)}…")
            urls = os_post_urls(a.start, a.end, a.tags, session, a.max)
        else:
            print(f"Finding FTC Business Blog posts {a.start} → {a.end}…")
            urls = ftc_post_urls(a.start, a.end, session, a.max)
        default_area = a.area or {"ftc": "ftc-business"}.get(a.source, a.source)
    license_text = LICENSES["urls" if a.urls else a.source]
    # Global Voices quotes tweets and other blogs (not always CC BY): leave blockquotes out there.
    skip_quotes = a.source == "globalvoices" and not a.urls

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
        title, text = extract(html, skip_quotes=skip_quotes)
        words = len(text.split())
        if not (a.min_words <= words <= a.max_words):
            print(f"  - skipped ({words} words): {title or url}")
            continue
        area = default_area
        if a.split_security and not a.urls and "cybersecurity" in (title + url).lower():
            area = "security"
        folder = SAMPLES_DIR / area
        folder.mkdir(parents=True, exist_ok=True)
        m = re.search(r"/(\d{4})/(\d{2})/", url) or re.search(r"/article/(\d{2})/(\d{1,2})/", url)
        if m:
            yy = m.group(1) if len(m.group(1)) == 4 else "20" + m.group(1)
            name = f"{yy}-{int(m.group(2)):02d}-" + slugify(title or url.rstrip("/").rsplit("/", 1)[-1])
        else:
            name = slugify(title or url.rstrip("/").rsplit("/", 1)[-1])
        path = folder / f"{name}.txt"
        path.write_text((f"# {title}\n\n" if title else "") + text + "\n", encoding="utf-8")
        index = folder / "SOURCES.csv"
        new_index = not index.exists()
        with open(index, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_index:
                w.writerow(["file", "title", "url", "words", "license"])
            w.writerow([path.name, title, url, words, license_text])
        saved += 1
        print(f"  ✓ {area}/{path.name} ({words} words)")

    print(f"\nSaved {saved} article(s) into {SAMPLES_DIR}.")
    if saved:
        print("Tip: paste one or two into QuillBot's AI Detector to confirm they score as human.")


if __name__ == "__main__":
    main()