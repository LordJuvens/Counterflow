"""Offline stand-ins for the live feeds, so the agent's logic can be tested
without the internet (or a trading day)."""
from __future__ import annotations

import datetime as dt
import math
import random
import re
import time

from counterflow.market import Chart
from counterflow.news import Headline, _guid

# Thursday 2026-10-08, regular session in UTC (EDT = UTC-4)
DAY_OPEN = dt.datetime(2026, 10, 8, 13, 30, tzinfo=dt.timezone.utc).timestamp()
DAY_CLOSE = dt.datetime(2026, 10, 8, 20, 0, tzinfo=dt.timezone.utc).timestamp()


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


class FakeProvider:
    """Smooth random walks plus scripted news reactions.

    shocks: {symbol: [(t_start, total_move_pct, minutes_to_peak, revert_frac, revert_minutes)]}
    """

    def __init__(self, clock: Clock, bases: dict[str, float], shocks: dict | None = None, seed: int = 1):
        self.clock = clock
        self.bases = bases
        self.shocks = shocks or {}
        self.noise = {s: random.Random(seed + i) for i, s in enumerate(bases)}
        self._walk: dict[str, dict[int, float]] = {s: {} for s in bases}

    def _price(self, sym: str, t: float) -> float:
        minute = int((t - DAY_OPEN) // 60)
        w = self._walk[sym]
        if minute not in w:
            prev = w.get(minute - 1, 0.0) if minute > -1 else 0.0
            w[minute] = prev + self.noise[sym].gauss(0, 0.02)  # % per minute
        drift = w[minute]
        shock = 0.0
        for t0, move, peak_min, rev_frac, rev_min in self.shocks.get(sym, []):
            if t < t0:
                continue
            m = (t - t0) / 60
            if m <= peak_min:
                shock += move * (m / peak_min)
            else:
                k = min(1.0, (m - peak_min) / rev_min)
                shock += move * (1 - rev_frac * k)
        return self.bases[sym] * (1 + (drift + shock) / 100)

    def get_chart(self, symbol: str, now: float | None = None) -> Chart:
        now = now or self.clock()
        if symbol not in self.bases:
            raise RuntimeError(f"unknown {symbol}")
        end = min(now, DAY_CLOSE - 60)
        bars = [(DAY_OPEN - 86400 + 23340, self.bases[symbol])]  # yesterday's last bar
        t = DAY_OPEN
        while t <= end:
            bars.append((t, self._price(symbol, t)))
            t += 60
        last = bars[-1]
        return Chart(symbol, last[1], max(last[0], min(now, DAY_CLOSE)), self.bases[symbol],
                     DAY_OPEN, DAY_CLOSE, bars, fetched_ts=now)


class FakeNews:
    def __init__(self, clock: Clock, items: list[tuple[float, str, str | None]]):
        self.clock = clock
        self.items = items
        self.errors: dict = {}

    def collect(self, now: float | None = None) -> list[Headline]:
        now = now or self.clock()
        return [Headline(_guid(title), ts, "fake", title, "", hint)
                for ts, title, hint in self.items if ts <= now]


class FakeWeb:
    """Answers Google News searches and Yahoo chart requests with synthetic but consistent data,
    so the whole warm-start pipeline can run offline."""

    def __init__(self, shocks: dict | None = None, headlines: dict | None = None, seed: int = 3):
        import json as _json
        self._json = _json
        self.bases = {"SPY": 600.0, "NVDA": 180.0, "MSFT": 500.0, "AAPL": 230.0, "TSLA": 300.0}
        # shocks: {symbol: (utc_hour, utc_minute, move_pct, revert_frac)} applied every day
        self.shocks = shocks or {}
        # headlines: {query substring: [(utc_hour, utc_minute, title)]}, repeated every day
        self.headlines = headlines or {}
        self.seed = seed
        self.calls = 0
        self.now = time.time()

    def _price(self, sym: str, t: float) -> float:
        import math as _m
        day = int(t // 86400)
        rnd = random.Random(hash((sym, int(t // 60), self.seed)) & 0xffffffff)
        base = self.bases[sym] * (1 + 0.002 * _m.sin(day))
        p = base * (1 + rnd.gauss(0, 0.0004))
        if sym in self.shocks:
            h, mi, move, rev = self.shocks[sym]
            t0 = day * 86400 + h * 3600 + mi * 60
            if t >= t0:
                m = (t - t0) / 60
                frac = min(1.0, m / 3) if m <= 3 else 1 - rev * min(1.0, (m - 3) / 60)
                p *= 1 + move / 100 * frac
        return p

    def _sessions(self, a: float, b: float):
        from counterflow.market import session_for_day
        t = a - (a % 86400) + 17 * 3600
        while t < b + 86400:
            s = session_for_day(t)
            if s:
                yield s
            t += 86400

    def __call__(self, url: str) -> bytes:
        import urllib.parse as up
        self.calls += 1
        u = up.urlparse(url)
        q = dict(up.parse_qsl(u.query))
        if "news.google.com" in u.netloc:
            m = re.search(r"after:(\d{4}-\d\d-\d\d)", q["q"])
            day = dt.date.fromisoformat(m.group(1))
            items = []
            for key, rows in self.headlines.items():
                if key.lower() in q["q"].lower():
                    for h, mi, title in rows:
                        ts = dt.datetime(day.year, day.month, day.day, h, mi, tzinfo=dt.timezone.utc)
                        items.append(f"<item><title>{title} ({day})</title><link>http://x/{day}</link>"
                                     f"<pubDate>{ts.strftime('%a, %d %b %Y %H:%M:%S GMT')}</pubDate></item>")
            return f"<rss><channel>{''.join(items)}</channel></rss>".encode()
        sym = up.unquote(u.path.rsplit("/", 1)[-1])
        if sym not in self.bases:
            raise RuntimeError("404")
        if q.get("interval") == "1d":
            end = float(self.now)
            stamps, o, h, l, c = [], [], [], [], []
            for s0, s1 in self._sessions(end - 90 * 86400, end):
                if s1 > end:
                    break
                px = [self._price(sym, t) for t in range(int(s0), int(s1), 300)]
                stamps.append(s0); o.append(px[0]); h.append(max(px)); l.append(min(px)); c.append(self._price(sym, s1 - 60))
            quote = {"open": o, "high": h, "low": l, "close": c}
        else:
            a, b = float(q["period1"]), float(q["period2"])
            stamps, closes = [], []
            for s0, s1 in self._sessions(a, b):
                for t in range(int(s0), int(s1), 60):
                    if a <= t < b:
                        stamps.append(t); closes.append(self._price(sym, t))
            quote = {"close": closes}
        return self._json.dumps({"chart": {"error": None, "result": [{"meta": {}, "timestamp": stamps,
                                 "indicators": {"quote": [quote]}}]}}).encode()
