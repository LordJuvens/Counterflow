"""Warm start: replay the last few weeks so memory starts with hundreds of episodes.

1. Pull dated headlines for each recent trading day from Google News search.
2. Pull 1-minute prices for every company those headlines are about (Yahoo keeps ~30 days).
3. Run the normal engine over that history, minute by minute. It only ever sees prices
   up to the replay clock, and each headline only `warmstart_lag_minutes` after it was
   published, just like live. There's no lookahead; the outcomes play out bar by bar.

History only feeds discovery. A setup found here still has to prove itself on fresh
live episodes before it gets real money (see memory.update_cells).

Two caveats: Google's publication times are approximate, and history is read with the
keyword rules unless you opt into the LLM, which is slower.
"""
from __future__ import annotations

import bisect
import copy
import datetime as dt
import threading
import time
import urllib.parse

from .algo_model import INDEX_ETFS, UNIVERSE, classify_rules
from .engine import Engine
from .market import Chart, DailyBar, YahooProvider, http_get, ny_date, session_for_day
from .news import Headline, parse_feed

GENERIC_QUERIES = [
    "analyst upgrade OR downgrade stock",
    "earnings beat OR miss estimates shares",
    "raises OR cuts guidance outlook shares",
    "shares jump OR plunge OR soar OR tumble",
]


class ReplayClock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


class HistoryProvider:
    """Serves recorded prices as if they were live: only bars that had finished by `now`."""

    def __init__(self, minutes: dict[str, list[tuple[float, float]]], daily: dict[str, list[DailyBar]]):
        self.minutes = minutes
        self.ts = {s: [b[0] for b in bars] for s, bars in minutes.items()}
        self.daily = daily
        self._cache: dict[tuple[str, int], Chart] = {}

    def get_chart(self, symbol: str, now: float | None = None) -> Chart:
        key = (symbol, int(now // 60))
        if key in self._cache:
            return self._cache[key]
        if len(self._cache) > 5000:
            self._cache.clear()
        bars, ts = self.minutes.get(symbol), self.ts.get(symbol)
        if not bars:
            raise RuntimeError(f"no history for {symbol}")
        hi = bisect.bisect_right(ts, now - 60)          # bars that have closed by now
        lo = bisect.bisect_left(ts, now - 3 * 86400)
        seg = bars[lo:hi]
        if not seg:
            raise RuntimeError(f"no history for {symbol} at this time")
        sess = session_for_day(now)
        s_start, s_end = (sess if sess else (None, None))
        before = [c for t, c in seg if s_start and t < s_start]
        prev_close = before[-1] if before else seg[0][1]
        chart = Chart(symbol, seg[-1][1], seg[-1][0] + 60, prev_close, s_start, s_end, seg, fetched_ts=now)
        self._cache[key] = chart
        return chart

    def get_daily(self, symbol: str, now: float | None = None) -> list[DailyBar]:
        return [b for b in self.daily.get(symbol, []) if b.ts + 72000 <= now]


class HistoryNews:
    """Releases each recorded headline `lag` seconds after it was published."""

    def __init__(self, headlines: list[Headline], lag_sec: float):
        self.items = sorted(headlines, key=lambda h: h.ts_pub)
        self.visible = [h.ts_pub + lag_sec for h in self.items]
        self.errors: dict = {}
        self._i = 0

    def collect(self, now: float | None = None) -> list[Headline]:
        j = bisect.bisect_right(self.visible, now)
        out = self.items[self._i:j]
        self._i = max(self._i, j)
        return out


def recent_trading_days(now: float, n: int) -> list[str]:
    """The last n NY trading dates before today, oldest first."""
    days, t = [], now - 86400
    today = ny_date(now)
    while len(days) < n and now - t < 40 * 86400:
        d = ny_date(t)
        noon = dt.datetime.fromisoformat(d).replace(hour=17, tzinfo=dt.timezone.utc).timestamp()
        if d != today and session_for_day(noon) and d not in days:
            days.append(d)
        t -= 86400
    return sorted(days)


class WarmStart:
    def __init__(self, cfg: dict, store, llm=None, fetch=http_get, clock=time.time, sleep=time.sleep):
        self.cfg = cfg
        self.store = store
        self.llm = llm
        self.fetch = fetch
        self.clock = clock
        self.sleep = sleep
        self.lock = threading.Lock()
        self.state = {"running": False, "phase": "", "done": 0, "total": 0,
                      "last": store.kv_get("warmstart"), "error": None}
        store.kv_set("replay_running", False)   # clear a flag left behind if the app closed mid-replay

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.state)

    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def start(self, use_llm: bool = False) -> bool:
        with self.lock:
            if self.state["running"]:
                return False
            self.state.update(running=True, phase="starting…", done=0, total=0, error=None)
        threading.Thread(target=self._run_safe, args=(use_llm,), daemon=True).start()
        return True

    def _run_safe(self, use_llm: bool) -> None:
        try:
            self.run(use_llm)
        except Exception as e:
            self._set(running=False, phase="failed", error=str(e)[:300])
            self.store.kv_set("replay_running", False)
            self.store.log("WARN", f"Warm start failed: {e}", self.clock())

    # ── 1. headlines ───────────────────────────────────────────────────
    def fetch_headlines(self, days: list[str]) -> list[Headline]:
        names = [UNIVERSE[s][0] for s in self.cfg["watchlist"] if s in UNIVERSE and s not in INDEX_ETFS]
        queries = [f"{n} stock" for n in names] + GENERIC_QUERIES
        total = len(days) * len(queries)
        self._set(phase="collecting headlines from Google News", total=total, done=0)
        found: dict[str, Headline] = {}
        fails = 0
        for i, d in enumerate(days):
            nxt = (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat()
            for j, q in enumerate(queries):
                url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
                    {"q": f"{q} after:{d} before:{nxt}", "hl": "en-US", "gl": "US", "ceid": "US:en"})
                try:
                    for h in parse_feed(self.fetch(url), "Google News (history)", self.clock()):
                        found.setdefault(h.guid, h)
                except Exception:
                    fails += 1
                    self.sleep(2.0)
                self._set(done=i * len(queries) + j + 1)
                self.sleep(0.35)
        if fails > total * 0.5:
            raise RuntimeError(f"Google News refused {fails} of {total} searches; try again later")
        return list(found.values())

    # ── 2. prices ──────────────────────────────────────────────────────
    def fetch_prices(self, symbols: list[str], start: float, end: float):
        yp = YahooProvider(fetch=self.fetch)
        minutes, daily, missing = {}, {}, []
        self._set(phase="downloading minute prices from Yahoo", total=len(symbols), done=0)
        for i, sym in enumerate(symbols):
            try:
                minutes[sym] = yp.get_minutes(sym, start, end)
                daily[sym] = yp.get_daily(sym, end)
            except Exception:
                missing.append(sym)
            self._set(done=i + 1)
            self.sleep(0.25)
        return minutes, daily, missing

    # ── 3. replay ──────────────────────────────────────────────────────
    def run(self, use_llm: bool = False) -> dict:
        now = self.clock()
        days = recent_trading_days(now, self.cfg["warmstart_days"])
        if not days:
            raise RuntimeError("no recent trading days found")
        first_noon = dt.datetime.fromisoformat(days[0]).replace(hour=17, tzinfo=dt.timezone.utc).timestamp()
        heads = [h for h in self.fetch_headlines(days)
                 if first_noon - 86400 <= h.ts_pub <= now - 3600]

        # Which companies do we need prices for? (rules are enough to find the names)
        symbols = {self.cfg["benchmark"]}
        for h in heads:
            symbols.update(t for t in classify_rules(h.title).tickers if t in UNIVERSE)
        start = max(first_noon - 4 * 86400, now - 29.5 * 86400)
        minutes, daily, missing = self.fetch_prices(sorted(symbols), start, now)
        if self.cfg["benchmark"] in missing:
            raise RuntimeError("couldn't download benchmark prices from Yahoo")

        cfg = copy.deepcopy(self.cfg)
        clock = ReplayClock(first_noon)
        engine = Engine(cfg, self.store, HistoryProvider(minutes, daily),
                        HistoryNews(heads, cfg["warmstart_lag_minutes"] * 60),
                        self.llm if use_llm else None, clock=clock, origin="history")
        engine.llm_budget = 10 ** 9
        engine._first_news_cycle = False
        before = self.store.one("SELECT COUNT(*) c FROM episodes WHERE origin='history' AND status='DONE'")["c"]
        self.store.kv_set("replay_running", True)
        try:
            self._set(phase="replaying the market minute by minute", total=len(days), done=0)
            for i, d in enumerate(days):
                noon = dt.datetime.fromisoformat(d).replace(hour=17, tzinfo=dt.timezone.utc).timestamp()
                o, c = session_for_day(noon)
                clock.t = o
                while clock.t <= c + 300:
                    engine.tick()
                    clock.t += 60
                self._set(done=i + 1, phase=f"replaying {d}")
        finally:
            self.store.kv_set("replay_running", False)

        n_sig = self.store.one("SELECT COUNT(*) c FROM signals WHERE origin='history'")["c"]
        n_done = self.store.one("SELECT COUNT(*) c FROM episodes WHERE origin='history' AND status='DONE'")["c"]
        self._set(phase="reflecting on what happened")
        notes = engine.memory.reflect(self.clock(), quiet=True)
        summary = {"ts": self.clock(), "days": len(days), "first_day": days[0], "last_day": days[-1],
                   "headlines": len(heads), "symbols": len(minutes), "missing": missing, "signals": n_sig,
                   "episodes": n_done - before, "llm": bool(use_llm and self.llm), "notes": notes[:8]}
        self.store.kv_set("warmstart", summary)
        self.store.log("INFO", f"Warm start: replayed {len(days)} trading days ({days[0]} to {days[-1]}), "
                               f"{len(heads)} headlines, {n_done - before} new episodes scored.", self.clock())
        for t in notes:
            self.store.log("REFLECTION", t, self.clock())
        self._set(running=False, phase="done", last=summary)
        return summary
