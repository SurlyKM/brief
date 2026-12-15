"""Step 1: pull raw items from arXiv (API) and blog feeds (RSS/Atom).

Every source is turned into the same simple dict, so later steps do not care
where an item came from:

    {id, title, url, source, kind, published, text, bonus}
"""
import hashlib
import html
import json
import re
import socket
import sys
import time
import urllib.request
from datetime import datetime, timezone

import feedparser

ARXIV_API = "https://export.arxiv.org/api/query"
USER_AGENT = "personal-brief/1.0 (reading list bot)"
TEXT_LIMIT = 2000          # characters of article text kept per item
ARXIV_DELAY_SECONDS = 3    # arXiv asks for no more than 1 request per 3 seconds

# feedparser has no timeout option of its own, so set one for all sockets.
socket.setdefaulttimeout(60)   # arXiv's API can be slow to answer at busy times


def log(msg):
    print(msg, file=sys.stderr)


def parse_feed(url, name, attempts=3, wait=10):
    """feedparser.parse with retries. A slow or broken source returns None
    instead of crashing the whole run, so one bad feed never costs the day."""
    for n in range(1, attempts + 1):
        try:
            return feedparser.parse(url, agent=USER_AGENT)
        except Exception as exc:          # timeouts, resets, DNS failures
            log(f"[{name}] attempt {n}/{attempts} failed: {exc.__class__.__name__}: {exc}")
            if n < attempts:
                time.sleep(wait * n)      # back off: 10s, then 20s
    log(f"[{name}] giving up for this run")
    return None


def clean(text):
    """Strip HTML tags, decode entities, collapse whitespace."""
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def item_id(url):
    """Stable short id so we can recognise an item we have already handled."""
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def entry_time(entry):
    """Best available timestamp for a feed entry, as an aware UTC datetime."""
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return None
    return datetime(*parsed[:6], tzinfo=timezone.utc)


def canonical_arxiv_url(url):
    """http://arxiv.org/abs/2501.01234v2 -> https://arxiv.org/abs/2501.01234"""
    url = url.replace("http://", "https://")
    return re.sub(r"v\d+$", "", url)


def fetch_arxiv(cfg, cutoff):
    """One API call per category, newest first. Papers in several categories
    are de-duplicated by canonical URL."""
    items = {}
    cats = cfg.get("categories", [])
    for n, cat in enumerate(cats):
        if n:
            time.sleep(ARXIV_DELAY_SECONDS)
        url = (
            f"{ARXIV_API}?search_query=cat:{cat}"
            f"&sortBy=submittedDate&sortOrder=descending"
            f"&max_results={int(cfg.get('max_per_category', 60))}"
        )
        feed = parse_feed(url, "arxiv " + cat)
        if feed is None:
            continue
        if not feed.entries:
            log(f"[arxiv] {cat}: no entries (bozo={feed.get('bozo')})")
            continue
        for e in feed.entries:
            when = entry_time(e)
            if when is None or when < cutoff:
                continue
            link = canonical_arxiv_url(e.get("id") or e.get("link", ""))
            if not link or link in items:
                continue
            items[link] = {
                "id": item_id(link),
                "title": clean(e.get("title")),
                "url": link,
                "source": "arXiv " + cat,
                "kind": "paper",
                "published": when.isoformat(),
                "text": clean(e.get("summary"))[:TEXT_LIMIT],
                "bonus": 0,
            }
        log(f"[arxiv] {cat}: {len(feed.entries)} fetched")
    return list(items.values())


def fetch_feeds(feeds, cutoff):
    """One request per blog feed. A broken feed is logged and skipped."""
    items = []
    for f in feeds:
        feed = parse_feed(f["url"], "feed " + f["name"], attempts=2)
        if feed is None:
            continue
        if not feed.entries:
            log(f"[feed] {f['name']}: no entries (bozo={feed.get('bozo')}), skipped")
            continue
        kept = 0
        undated = 0
        for e in feed.entries:
            when = entry_time(e)
            link = e.get("link")
            if not link:
                continue
            if when is None:
                # No usable date, so we cannot tell new from old. Some feeds
                # (Objective-See) keep years-old posts at the bottom with no
                # date at all, so we skip these rather than pass them off as news.
                undated += 1
                continue
            if when < cutoff:
                continue
            # Prefer full content when the feed includes it, else the summary.
            body = ""
            if e.get("content"):
                body = e["content"][0].get("value", "")
            body = body or e.get("summary", "")
            items.append({
                "id": item_id(link),
                "title": clean(e.get("title")),
                "url": link,
                "source": f["name"],
                "kind": "article",
                "published": (when or datetime.now(timezone.utc)).isoformat(),
                "text": clean(body)[:TEXT_LIMIT],
                "bonus": int(f.get("bonus", 0)),
            })
            kept += 1
        log(f"[feed] {f['name']}: {kept} recent, {undated} undated skipped")
    return items


ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}$")


def parse_time(value):
    """ISO 8601 text such as 2026-12-15T09:00:00.000Z -> aware UTC datetime."""
    if not value:
        return None
    try:
        when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def parse_hf_papers(entries, cutoff, upvotes_per_bonus=10, max_bonus=3):
    """Turn Hugging Face Daily Papers entries into our item dicts.

    The URL is the canonical arXiv link, so the item id matches the one
    fetch_arxiv would give the same paper. Anything without an arXiv id or a
    usable date is skipped. Returns (items, skipped_count).
    """
    items, skipped = [], 0
    for e in entries if isinstance(entries, list) else []:
        if not isinstance(e, dict):
            skipped += 1
            continue
        paper = e.get("paper") if isinstance(e.get("paper"), dict) else e
        pid = str(paper.get("id", "")).strip()
        pid = re.sub(r"v\d+$", "", pid)
        title = clean(paper.get("title") or e.get("title"))
        # When it was featured on Hugging Face, else when it was published.
        when = parse_time(e.get("publishedAt")) or parse_time(paper.get("publishedAt"))
        if not ARXIV_ID.match(pid) or not title or when is None:
            skipped += 1
            continue
        if when < cutoff:
            continue
        try:
            upvotes = int(paper.get("upvotes") or 0)
        except (TypeError, ValueError):
            upvotes = 0
        step = max(1, int(upvotes_per_bonus))
        link = f"https://arxiv.org/abs/{pid}"
        items.append({
            "id": item_id(link),
            "title": title,
            "url": link,
            "source": "Hugging Face Papers",
            "kind": "paper",
            "published": when.isoformat(),
            "text": clean(paper.get("summary") or e.get("summary"))[:TEXT_LIMIT],
            "bonus": min(int(max_bonus), upvotes // step),
        })
    return items, skipped


def fetch_hf_papers(cfg, cutoff):
    """One request to the Hugging Face Daily Papers list. A failure or an
    unexpected format is logged and skipped, never fatal."""
    if not cfg or not cfg.get("enabled", True):
        return []
    url = cfg.get("url", "https://huggingface.co/api/daily_papers")
    url += ("&" if "?" in url else "?") + f"limit={int(cfg.get('limit', 100))}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/json"})
    data = None
    for n in range(1, 3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as exc:          # timeouts, HTTP errors, bad JSON
            log(f"[huggingface] attempt {n}/2 failed: {exc.__class__.__name__}: {exc}")
            if n < 2:
                time.sleep(10)
    if data is None:
        log("[huggingface] giving up for this run")
        return []
    if not isinstance(data, list):
        log(f"[huggingface] unexpected reply format ({type(data).__name__}), skipped")
        return []
    items, skipped = parse_hf_papers(data, cutoff, cfg.get("upvotes_per_bonus", 10),
                                     cfg.get("max_bonus", 3))
    log(f"[huggingface] {len(data)} fetched, {len(items)} recent, {skipped} unreadable skipped")
    return items


def dedupe(items):
    """Keep one copy of each item id. When the same paper comes from arXiv
    and Hugging Face, the copy with the higher bonus (Hugging Face, if it has
    upvotes) wins; on a tie the first one fetched stays."""
    best = {}
    for it in items:
        cur = best.get(it["id"])
        if cur is None or it.get("bonus", 0) > cur.get("bonus", 0):
            best[it["id"]] = it
    return list(best.values())
