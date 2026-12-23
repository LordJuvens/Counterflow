"""Headline collection from public RSS/Atom feeds (no API keys).

Free feeds lag the paid wires that real news-algos read by seconds to
minutes. That lag is why the agent measures how far the price has already
moved before it acts.
"""
from __future__ import annotations

import email.utils
import hashlib
import html
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .market import http_get

GENERAL_FEEDS = [
    ("CNBC Top", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    ("CNBC Earnings", "https://www.cnbc.com/id/15839135/device/rss/rss.html"),
    ("CNBC Markets", "https://www.cnbc.com/id/20910258/device/rss/rss.html"),
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    ("MarketWatch Pulse", "https://feeds.content.dowjones.io/public/rss/mw_marketpulse"),
    ("SeekingAlpha Currents", "https://seekingalpha.com/market_currents.xml"),
    ("Nasdaq Markets", "https://www.nasdaq.com/feed/rssoutbound?category=Markets"),
]

GOOGLE_QUERIES = [
    "stock shares earnings when:1h",
    "analyst upgrade OR downgrade stock when:1h",
    "stock market Fed OR inflation OR tariffs when:2h",
]


@dataclass
class Headline:
    guid: str
    ts_pub: float
    source: str
    title: str
    link: str
    ticker_hint: str | None = None   # the feed was about this ticker


def _norm(title: str) -> str:
    t = re.sub(r"\s+-\s+[^-]{2,40}$", "", title)  # Google News " - Publisher"
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def _guid(title: str) -> str:
    return hashlib.sha1(_norm(title).encode()).hexdigest()[:20]


def _parse_date(s: str | None, fallback: float) -> float:
    if not s:
        return fallback
    try:
        d = email.utils.parsedate_to_datetime(s.strip())
        return d.timestamp()
    except Exception:
        pass
    try:
        import datetime as dt
        return dt.datetime.fromisoformat(s.strip().replace("Z", "+00:00")).timestamp()
    except Exception:
        return fallback


def parse_feed(xml_bytes: bytes, source: str, now: float, ticker_hint: str | None = None) -> list[Headline]:
    out: list[Headline] = []
    root = ET.fromstring(xml_bytes)
    # RSS 2.0
    for item in root.iter("item"):
        title = html.unescape((item.findtext("title") or "").strip())
        if not title:
            continue
        link = (item.findtext("link") or "").strip()
        ts = _parse_date(item.findtext("pubDate"), now)
        src = source
        s_el = item.find("source")
        if s_el is not None and (s_el.text or "").strip():
            src = f"{source} / {s_el.text.strip()}"
        out.append(Headline(_guid(title), min(ts, now), src, title, link, ticker_hint))
    # Atom
    ns = "{http://www.w3.org/2005/Atom}"
    for entry in root.iter(f"{ns}entry"):
        title = html.unescape((entry.findtext(f"{ns}title") or "").strip())
        if not title:
            continue
        link_el = entry.find(f"{ns}link")
        link = link_el.get("href", "") if link_el is not None else ""
        ts = _parse_date(entry.findtext(f"{ns}published") or entry.findtext(f"{ns}updated"), now)
        out.append(Headline(_guid(title), min(ts, now), source, title, link, ticker_hint))
    return out


class NewsCollector:
    def __init__(self, watchlist: list[str], fetch=http_get):
        self.watchlist = [s for s in watchlist if s not in ("SPY", "QQQ")]
        self.fetch = fetch
        self._rot = 0
        self.errors: dict[str, str] = {}

    def _sources(self) -> list[tuple[str, str, str | None]]:
        srcs: list[tuple[str, str, str | None]] = [(n, u, None) for n, u in GENERAL_FEEDS]
        for q in GOOGLE_QUERIES:
            url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
                {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"})
            srcs.append(("Google News", url, None))
        # Per-ticker Yahoo feeds, five per cycle in rotation.
        n = len(self.watchlist)
        for i in range(min(5, n)):
            sym = self.watchlist[(self._rot + i) % n]
            url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region=US&lang=en-US"
            srcs.append(("Yahoo " + sym, url, sym))
        self._rot = (self._rot + 5) % max(n, 1)
        return srcs

    def collect(self, now: float | None = None) -> list[Headline]:
        now = now or time.time()
        seen: dict[str, Headline] = {}
        for name, url, hint in self._sources():
            try:
                for h in parse_feed(self.fetch(url), name, now, hint):
                    seen.setdefault(h.guid, h)
                self.errors.pop(name, None)
            except Exception as e:
                self.errors[name] = str(e)[:120]
        return list(seen.values())
