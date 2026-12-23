"""Live market data from Yahoo Finance's public chart endpoint (no API key).

Also knows when the US market is open. It trusts Yahoo's own session times
and falls back to a built-in NYSE calendar (no tzdata needed on Windows).
"""
from __future__ import annotations

import bisect
import datetime as dt
import functools
import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")


@dataclass
class Chart:
    symbol: str
    price: float                      # latest regular-market price
    price_ts: float                   # when that price printed (epoch s)
    prev_close: float                 # last close before today's session
    session_start: float | None
    session_end: float | None
    bars: list[tuple[float, float]] = field(default_factory=list)  # (ts, close), 1-minute
    fetched_ts: float = 0.0

    def __post_init__(self):
        self._ts = [b[0] for b in self.bars]

    def price_at(self, ts: float) -> float:
        """Close of the last 1-minute bar at or before ts.

        Regular-hours bars only, so a time after yesterday's close maps to
        yesterday's last bar. That's how an overnight headline gets judged on
        the opening gap.
        """
        i = bisect.bisect_right(self._ts, ts) - 1
        return self.bars[i][1] if i >= 0 else self.prev_close

    def path_after(self, ts: float) -> list[tuple[float, float]]:
        return self.bars[bisect.bisect_right(self._ts, ts):]

    def sigma30(self, before_ts: float, window: int = 390) -> float | None:
        """Typical 30-minute move of this stock, in %, from up to `window` one-minute
        returns before `before_ts` (overnight gaps skipped). None if too little data."""
        i = bisect.bisect_left(self._ts, before_ts)
        seg = self.bars[max(0, i - window - 1):i]
        rets = [math.log(c1 / c0) for (t0, c0), (t1, c1) in zip(seg, seg[1:])
                if c0 > 0 and c1 > 0 and t1 - t0 <= 120]
        if len(rets) < 60:
            return None
        mu = sum(rets) / len(rets)
        sd = math.sqrt(sum((r - mu) ** 2 for r in rets) / (len(rets) - 1))
        return sd * math.sqrt(30) * 100


@dataclass
class DailyBar:
    ts: float          # session date, as midnight UTC of that date
    open: float
    high: float
    low: float
    close: float

    @property
    def date(self) -> str:
        return dt.datetime.fromtimestamp(self.ts, dt.timezone.utc).date().isoformat()


def ny_date(ts: float) -> str:
    off = eastern_offset_hours(ts)
    return dt.datetime.fromtimestamp(ts, dt.timezone(dt.timedelta(hours=off))).date().isoformat()


def parse_daily(payload: dict) -> list[DailyBar]:
    res = payload["chart"]["result"][0]
    q = (res.get("indicators", {}).get("quote") or [{}])[0]
    out = []
    for i, t in enumerate(res.get("timestamp") or []):
        o, h, l, c = (q.get(k, [None] * (i + 1))[i] for k in ("open", "high", "low", "close"))
        if None in (o, h, l, c):
            continue
        d = ny_date(float(t))
        midnight = dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp()
        out.append(DailyBar(midnight, float(o), float(h), float(l), float(c)))
    return out


def parse_bars(payload: dict) -> list[tuple[float, float]]:
    res = payload["chart"]["result"][0]
    closes = (res.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
    return [(float(t), float(c)) for t, c in zip(res.get("timestamp") or [], closes) if c is not None]


def http_get(url: str, timeout: float = 15.0, headers: dict | None = None) -> bytes:
    h = {"User-Agent": UA, "Accept": "*/*"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_chart(symbol: str, payload: dict, now: float) -> Chart:
    res = payload["chart"]["result"][0]
    meta = res["meta"]
    ts_list = res.get("timestamp") or []
    closes = (res.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
    bars = [(float(t), float(c)) for t, c in zip(ts_list, closes) if c is not None]

    period = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    s_start = float(period["start"]) if period.get("start") else None
    s_end = float(period["end"]) if period.get("end") else None

    # Yesterday's close = last bar before today's session started.
    prev_close = None
    if s_start:
        before = [c for t, c in bars if t < s_start]
        if before:
            prev_close = before[-1]
    if prev_close is None:
        prev_close = meta.get("previousClose") or meta.get("chartPreviousClose") or (bars[0][1] if bars else 0.0)

    price = meta.get("regularMarketPrice") or (bars[-1][1] if bars else 0.0)
    price_ts = meta.get("regularMarketTime") or (bars[-1][0] if bars else now)
    return Chart(symbol=symbol, price=float(price), price_ts=float(price_ts),
                 prev_close=float(prev_close), session_start=s_start, session_end=s_end,
                 bars=bars, fetched_ts=now)


class YahooProvider:
    HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")

    def __init__(self, cache_seconds: float = 20.0, fetch=None):
        self.cache_seconds = cache_seconds
        self.fetch = fetch or http_get
        self._cache: dict[str, Chart] = {}
        self._daily: dict[str, tuple[float, list[DailyBar]]] = {}

    def _get(self, symbol: str, params: dict) -> dict:
        q = urllib.parse.urlencode(params)
        last_err: Exception | None = None
        for host in self.HOSTS:
            try:
                payload = json.loads(self.fetch(f"https://{host}/v8/finance/chart/{urllib.parse.quote(symbol)}?{q}"))
                if payload.get("chart", {}).get("error"):
                    raise RuntimeError(str(payload["chart"]["error"]))
                return payload
            except Exception as e:
                last_err = e
        raise RuntimeError(f"price fetch failed for {symbol}: {last_err}")

    def get_daily(self, symbol: str, now: float | None = None) -> list[DailyBar]:
        """Daily OHLC for the last ~3 months (cached 30 min). Used to score multi-day DRIFT holds."""
        now = now or time.time()
        hit = self._daily.get(symbol)
        if hit and now - hit[0] < 1800:
            return hit[1]
        bars = parse_daily(self._get(symbol, {"interval": "1d", "range": "3mo"}))
        self._daily[symbol] = (now, bars)
        return bars

    def get_minutes(self, symbol: str, start: float, end: float) -> list[tuple[float, float]]:
        """Historical 1-minute closes between start and end (Yahoo keeps ~30 days, max 7 per request)."""
        out: list[tuple[float, float]] = []
        t = start
        while t < end:
            t2 = min(end, t + 7 * 86400)
            out += parse_bars(self._get(symbol, {"interval": "1m", "period1": int(t), "period2": int(t2),
                                                 "includePrePost": "false"}))
            t = t2
        seen, uniq = set(), []
        for b in sorted(out):
            if b[0] not in seen:
                seen.add(b[0])
                uniq.append(b)
        return uniq

    def get_chart(self, symbol: str, now: float | None = None) -> Chart:
        now = now or time.time()
        hit = self._cache.get(symbol)
        if hit and now - hit.fetched_ts < self.cache_seconds:
            return hit
        payload = self._get(symbol, {"interval": "1m", "range": "2d", "includePrePost": "false"})
        chart = parse_chart(symbol, payload, now)
        self._cache[symbol] = chart
        return chart


# ── Session calendar (fallback when Yahoo hasn't told us) ─────────────────

NYSE_HOLIDAYS = {
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}


def _nth_sunday(year: int, month: int, n: int) -> dt.date:
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(6 - d.weekday()) % 7)  # first Sunday
    return d + dt.timedelta(weeks=n - 1)


def eastern_offset_hours(utc_ts: float) -> int:
    """-4 during US daylight time, -5 otherwise."""
    return _eastern_offset_hour(int(utc_ts // 3600))


@functools.lru_cache(maxsize=65536)
def _eastern_offset_hour(hour: int) -> int:
    u = dt.datetime.fromtimestamp(hour * 3600, dt.timezone.utc)
    y = u.year
    dst_start = dt.datetime.combine(_nth_sunday(y, 3, 2), dt.time(7), dt.timezone.utc)   # 2am EST
    dst_end = dt.datetime.combine(_nth_sunday(y, 11, 1), dt.time(6), dt.timezone.utc)    # 2am EDT
    return -4 if dst_start <= u < dst_end else -5


def session_for_day(utc_ts: float) -> tuple[float, float] | None:
    """Regular session (open, close) as epoch seconds for the NY date containing utc_ts."""
    off = eastern_offset_hours(utc_ts)
    ny = dt.datetime.fromtimestamp(utc_ts, dt.timezone(dt.timedelta(hours=off)))
    if ny.weekday() >= 5 or ny.date().isoformat() in NYSE_HOLIDAYS:
        return None
    tz = dt.timezone(dt.timedelta(hours=off))
    o = dt.datetime.combine(ny.date(), dt.time(9, 30), tz).timestamp()
    c = dt.datetime.combine(ny.date(), dt.time(16, 0), tz).timestamp()
    return o, c


def next_open(utc_ts: float) -> float:
    """Start of the next regular session strictly after utc_ts."""
    off = eastern_offset_hours(utc_ts)
    day = dt.datetime.fromtimestamp(utc_ts, dt.timezone(dt.timedelta(hours=off))).date()
    for i in range(12):
        d = day + dt.timedelta(days=i)
        noon_utc = dt.datetime.combine(d, dt.time(17), dt.timezone.utc).timestamp()  # ~noon NY
        s = session_for_day(noon_utc)
        if s and s[0] > utc_ts:
            return s[0]
    return utc_ts + 86400


@dataclass
class Session:
    is_open: bool
    open_ts: float | None
    close_ts: float | None
    next_open_ts: float
    source: str


def market_session(now: float, bench: Chart | None) -> Session:
    fresh = bench and bench.fetched_ts and now - bench.fetched_ts < 900
    if fresh and bench.session_start and bench.session_end:
        if bench.session_start <= now < bench.session_end:
            return Session(True, bench.session_start, bench.session_end, bench.session_start, "yahoo")
        # Outside Yahoo's period for today (or the last session): closed.
        nxt = bench.session_start if now < bench.session_start else next_open(max(now, bench.session_end))
        return Session(False, bench.session_start, bench.session_end, nxt, "yahoo")
    s = session_for_day(now)
    if s and s[0] <= now < s[1]:
        return Session(True, s[0], s[1], s[0], "calendar")
    return Session(False, s[0] if s else None, s[1] if s else None, next_open(now), "calendar")


def nth_session_close(ts: float, n: int) -> float:
    """Closing time of the n-th full session after the one containing ts (n=0: today's close)."""
    s = session_for_day(ts)
    if n == 0 and s:
        return s[1]
    t, count = ts, (0 if s else -1)
    while True:
        t = next_open(t)
        count += 1
        sess = session_for_day(t + 60)
        if count >= n and sess:
            return sess[1]
        t = sess[1] if sess else t + 3600
