"""The agent loop: read news → predict the algo flow → RIDE / FADE / DRIFT →
score ghost trades → reflect → trade real money only where an edge is proven.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
import traceback

from . import algo_model
from .algo_model import DRIFT_EVENTS, REF_SIGMA30
from .broker import OrderRejected, PaperBroker
from .db import Store
from .market import Chart, Session, market_session, ny_date, nth_session_close, session_for_day
from .memory import CONTROL, FADE_LEVELS, Memory


def sign(x: float) -> int:
    return 1 if x > 0 else -1 if x < 0 else 0


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class Engine:
    def __init__(self, cfg: dict, store: Store, provider, collector, llm=None,
                 clock=time.time, rng: random.Random | None = None, origin: str = "live"):
        self.cfg = cfg
        self.store = store
        self.provider = provider
        self.collector = collector
        self.llm = llm
        self.clock = clock
        self.rng = rng or random.Random()
        self.origin = origin                 # "live", or "history" for the warm-start replay
        self.trading = origin == "live"      # the replay never touches the ledger
        self.memory = Memory(store, cfg, self.rng)
        self.session: Session | None = None
        self.broker = PaperBroker(store, provider, cfg, self._is_open)
        self._last_news = 0.0
        self._last_snapshot = 0.0
        self._first_news_cycle = True
        self.llm_budget = 25                 # LLM headline reads per news cycle
        self._last_err: dict[str, str] = {}
        self.status = {"started": clock(), "ticks": 0, "last_tick": None, "last_news": None,
                       "llm": llm.status if llm else "rules only", "feed_errors": {}, "errors": {}}

    # ── helpers ────────────────────────────────────────────────────────
    def _is_open(self, now: float) -> bool:
        return bool(self.session and self.session.is_open and
                    self.session.open_ts <= now < self.session.close_ts)

    def _chart(self, symbol: str, now: float) -> Chart | None:
        try:
            return self.provider.get_chart(symbol, now)
        except Exception as e:
            self._err("prices", f"{symbol}: {e}", now)
            return None

    def _err(self, stage: str, msg: str, now: float) -> None:
        self.status["errors"][stage] = msg[:200]
        if self._last_err.get(stage) != msg:
            self._last_err[stage] = msg
            self.store.log("WARN", f"[{stage}] {msg[:300]}", now)

    def _abnormal(self, symbol: str, chart: Chart, bench: Chart | None, t0: float, t1: float | None) -> float:
        """Move since t0 minus the market's move: the part caused by the news, in %."""
        p0, p1 = chart.price_at(t0), (chart.price if t1 is None else chart.price_at(t1))
        raw = (p1 / p0 - 1) * 100 if p0 else 0.0
        if symbol in algo_model.INDEX_ETFS or not bench:
            return raw
        b0, b1 = bench.price_at(t0), (bench.price if t1 is None else bench.price_at(t1))
        return raw - ((b1 / b0 - 1) * 100 if b0 else 0.0)

    def _intraday_exits(self, sigma30: float, now: float) -> tuple[float, float, float]:
        """Take-profit / stop-loss in %, scaled to the stock's volatility, plus the deadline."""
        hold = self.cfg["max_hold_minutes"]
        sig_hold = sigma30 * math.sqrt(hold / 30)
        cost = 2 * self.cfg["cost_bps_per_side"] / 100
        tp = clamp(self.cfg["tp_sigma"] * sig_hold, max(0.4, 4 * cost), 8.0)
        sl = clamp(self.cfg["sl_sigma"] * sig_hold, max(0.3, 3 * cost), 6.0)
        sess = session_for_day(now)
        close_cut = (sess[1] if sess else now + hold * 60) - self.cfg["flatten_before_close_min"] * 60
        return round(tp, 3), round(sl, 3), min(now + hold * 60, max(close_cut, now + 60))

    def _drift_exits(self, sigma30: float, now: float) -> tuple[float, float, float]:
        sig_day = sigma30 * math.sqrt(13)   # 13 half-hours in a session
        sl = clamp(self.cfg["drift_sl_sigma"] * sig_day, 1.0, 15.0)
        deadline = nth_session_close(now, self.cfg["drift_hold_days"]) - self.cfg["flatten_before_close_min"] * 60
        return 0.0, round(sl, 3), deadline    # tp 0 = no take-profit: let the drift run

    # ── lifecycle ──────────────────────────────────────────────────────
    def start(self) -> None:
        now = self.clock()
        if self.trading:
            self.broker.ensure_deposit(now)
            self.memory.update_cells(now)
        if not self.store.kv_get("started_ts") and self.trading:
            self.store.kv_set("started_ts", now)
            self.store.log("INFO", f"Counterflow started with ${self.cfg['starting_cash']:.2f}. "
                                   f"Headline reader: {self.status['llm']}. Real money is only used for "
                                   f"setups that prove themselves on ghost trades first.", now)

    def tick(self) -> None:
        now = self.clock()
        bench = self._chart(self.cfg["benchmark"], now)
        self.session = market_session(now, bench)
        if self.trading and bench and self.session.is_open and not self.store.kv_get("bench_start"):
            self.store.kv_set("bench_start", {"price": bench.price, "ts": now})

        stages = [("news", self.ingest_news), ("signals", self.process_signals),
                  ("ghosts", self.resolve_episodes)]
        if self.trading:
            stages[1:1] = [("positions", self.manage_positions)]
            stages += [("snapshot", self.snapshot), ("reflect", self.memory.maybe_reflect)]
        for name, fn in stages:
            try:
                fn(now)
                self.status["errors"].pop(name, None)
            except Exception as e:
                self._err(name, f"{e} | {traceback.format_exc(limit=2).splitlines()[-2].strip()}", now)
        self.status["ticks"] += 1
        self.status["last_tick"] = now

    def run_forever(self, stop: threading.Event) -> None:
        self.start()
        while not stop.is_set():
            self.tick()
            wait = self.cfg["price_interval_sec"] if self._is_open(self.clock()) else \
                min(self.cfg["closed_market_sleep_sec"], self.cfg["news_interval_sec"])
            stop.wait(wait)

    # ── 1. news → signals ──────────────────────────────────────────────
    def ingest_news(self, now: float) -> None:
        if now - self._last_news < self.cfg["news_interval_sec"]:
            return
        self._last_news = now
        heads = self.collector.collect(now)
        self.status["feed_errors"] = dict(getattr(self.collector, "errors", {}))
        self.status["last_news"] = now
        backlog = int(self._first_news_cycle)
        self._first_news_cycle = False
        llm_budget = self.llm_budget
        max_age = self.cfg["max_overnight_news_age_hours"] * 3600
        for h in sorted(heads, key=lambda x: x.ts_pub):
            if self.store.one("SELECT id FROM news WHERE guid=?", (h.guid,)):
                continue
            cls = algo_model.classify_rules(h.title, h.ticker_hint)
            fresh = now - h.ts_pub <= max_age
            worth_llm = fresh and (cls.event_type or cls.tickers) and not cls.rationale.startswith("opinion")
            if self.llm and self.llm.enabled and worth_llm and llm_budget > 0:
                llm_budget -= 1
                lc = self.llm.classify(h.title)
                if lc is not None:
                    if lc.event_type is None and "opinion" in lc.rationale:
                        cls = lc
                    elif lc.event_type and lc.direction:
                        cls = lc      # includes "LLM says this isn't about any company we track" (no tickers)
            cur = self.store.execute(
                "INSERT INTO news(guid,ts_pub,ts_seen,source,title,link,tickers,event_type,direction,"
                "impulse,confidence,classifier,rationale,origin,backlog) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (h.guid, h.ts_pub, now, h.source, h.title, h.link, json.dumps(cls.tickers),
                 cls.event_type, cls.direction, None, cls.confidence, cls.classifier, cls.rationale,
                 self.origin, backlog))
            news_id = cur.lastrowid
            if not (fresh and cls.event_type and cls.tickers and cls.direction):
                continue
            impulses = []
            for sym in cls.tickers[: self.cfg["max_tickers_per_headline"]]:
                learned, n = self.memory.learned_impulse(now, cls.event_type)
                imp = algo_model.predicted_impulse(cls.event_type, cls.direction, cls.intensity,
                                                   cls.roles.get(sym), learned, n)
                impulses.append(imp)
                dup = self.store.one(
                    "SELECT id FROM signals WHERE symbol=? AND event_type=? AND created_ts>? AND origin=?",
                    (sym, cls.event_type, now - self.cfg["dedupe_window_minutes"] * 60, self.origin))
                if dup:
                    self.store.execute("UPDATE signals SET sources=sources+1 WHERE id=?", (dup["id"],))
                    continue
                self.store.execute(
                    "INSERT INTO signals(news_id,symbol,event_type,created_ts,impulse_typ,origin) VALUES(?,?,?,?,?,?)",
                    (news_id, sym, cls.event_type, now, imp, self.origin))
            if impulses:
                self.store.execute("UPDATE news SET impulse=? WHERE id=?", (impulses[0], news_id))

    # ── 2. watch signals and decide ────────────────────────────────────
    # From the first look during a session, a signal is watched for `watch_minutes`:
    #   first look      → RIDE? (the algo flow hasn't arrived yet) + RIDE and PLACEBO ghosts
    #   every minute    → has the move overshot the predicted impulse? → FADE ghosts / FADE
    #   end of watching → did the market react clearly to earnings/analyst news? → DRIFT
    def process_signals(self, now: float) -> None:
        if not self._is_open(now):
            return
        sess = self.session
        rows = self.store.query(
            "SELECT s.*, n.ts_pub, n.title FROM signals s JOIN news n ON n.id=s.news_id "
            "WHERE s.status IN ('PENDING','WATCHING') AND s.origin=? ORDER BY s.id", (self.origin,))
        if not rows:
            return
        bench = self._chart(self.cfg["benchmark"], now)
        for s in rows:
            overnight = s["ts_pub"] < sess.open_ts
            if s["status"] == "PENDING":
                limit = self.cfg["max_overnight_news_age_hours" if overnight else "max_news_age_hours"] * 3600
                if now - s["ts_pub"] > limit:
                    self.store.execute("UPDATE signals SET status='EXPIRED', reason=? WHERE id=?",
                                       ("too old by the time the market could act", s["id"]))
                    continue
            chart = self._chart(s["symbol"], now)
            if not chart or not chart.price:
                continue
            self._evaluate(s, chart, bench, now, overnight)

    def _placebo_dir(self, signal_id: int) -> int:
        h = hashlib.sha1(f"{self.origin}:{signal_id}".encode()).digest()[0]
        return 1 if h % 2 else -1

    def _evaluate(self, s: dict, chart: Chart, bench: Chart | None, now: float, overnight: bool) -> None:
        m, ghosts = self.memory, self.cfg["ghost_trades"]
        first = s["status"] == "PENDING"
        if first:
            sig = chart.sigma30(min(s["ts_pub"], now)) or self.cfg["default_sigma30"]
            s["sigma30"] = round(clamp(sig, 0.12, 4.0), 4)
            s["impulse_pred"] = round((s["impulse_typ"] or 0) * s["sigma30"] / REF_SIGMA30, 3)
        sig = s["sigma30"]
        I = s["impulse_pred"] or 0.0
        R = round(self._abnormal(s["symbol"], chart, bench, s["ts_pub"], None), 3)
        ratio = round(R / I, 3) if I else None
        s.update(move_realized=R, ratio=ratio)
        first_seen = now if first else s["first_seen_ts"]
        levels = json.loads(s["fade_levels"] or "[]")
        decision, reason, trade_id = s["decision"] or "SKIP", s["reason"], s["trade_id"]
        word = "gap" if overnight else "move"
        tp, sl, deadline = self._intraday_exits(sig, now)

        def ep(pb, tag, d, real, exits=(tp, sl, deadline)):
            if ghosts or real:
                m.record_episode(s, pb, tag, d, now, chart.price, real, *exits, origin=self.origin)

        # First look: RIDE (get in before the algo flow) + the luck baseline
        if first and ratio is not None:
            real = False
            if abs(I / sig) < m.param("ride_min_impulse_sigma"):
                reason = f"predicted algo move {I:+.2f}% is small for this stock (typical 30-min move {sig:.2f}%)"
            elif ratio >= m.param("ride_max_ratio") or abs(I - R) < sig:
                reason = f"already priced in ({word} {R:+.2f}% vs algo impulse {I:+.2f}%)"
            else:
                ok, why, strength = m.gate(s["event_type"], "RIDE")
                if not ok:
                    reason = f"RIDE setup ({word} {R:+.2f}% vs impulse {I:+.2f}%), but {why}"
                else:
                    trade_id, reason = self._try_trade(s, "RIDE", "first_sight", sign(I), strength, chart, now,
                                                       (tp, sl, deadline), why, reason)
                    real = trade_id is not None
                    decision = "RIDE" if real else decision
            ep("RIDE", "first_sight", sign(I), real)
            ep(CONTROL, "placebo", self._placebo_dir(s["id"]), False)

        # Every look: FADE when the move runs past the predicted impulse
        if ratio is not None and abs(R / sig) >= m.param("fade_min_move_sigma"):
            policy = m.fade_level()
            for lv in FADE_LEVELS:
                if lv in levels or ratio < lv:
                    continue
                levels.append(lv)
                real = False
                if lv == policy and trade_id is None:
                    ok, why, strength = m.gate(s["event_type"], "FADE")
                    setup = f"{word} {R:+.2f}% overshot algo impulse {I:+.2f}% ({ratio:.1f}x)"
                    if not ok:
                        reason = f"FADE setup ({setup}), but {why}"
                    else:
                        trade_id, reason = self._try_trade(s, "FADE", f"cross_{lv}", -sign(R), strength, chart,
                                                           now, (tp, sl, deadline), why, reason, setup)
                        real = trade_id is not None
                        decision = "FADE" if real else decision
                ep("FADE", f"cross_{lv}", -sign(R), real)

        # End of watching: DRIFT after a clear reaction to earnings / analyst news
        done = now - first_seen >= self.cfg["watch_minutes"] * 60
        if done and s["event_type"] in DRIFT_EVENTS and abs(R / sig) >= m.param("drift_min_move_sigma"):
            exits = self._drift_exits(sig, now)
            real = False
            if trade_id is None:
                ok, why, strength = m.gate(s["event_type"], "DRIFT")
                setup = f"clear {R:+.2f}% reaction to {s['event_type'].replace('_', ' ')}"
                if ok:
                    trade_id, reason = self._try_trade(s, "DRIFT", "drift", sign(R), strength, chart, now,
                                                       exits, why, reason, setup)
                    real = trade_id is not None
                    decision = "DRIFT" if real else decision
                elif decision == "SKIP":
                    reason = f"DRIFT setup ({setup}), but {why}"
            ep("DRIFT", "drift", sign(R), real, exits)

        self.store.execute(
            "UPDATE signals SET status=?, impulse_pred=?, sigma30=?, move_realized=?, ratio=?, ref_price=?, "
            "first_seen_ts=?, fade_levels=?, decided_ts=?, decision=?, reason=?, trade_id=? WHERE id=?",
            ("DECIDED" if done else "WATCHING", I, sig, R, ratio, chart.price_at(s["ts_pub"]), first_seen,
             json.dumps(levels), now if done else None, decision, reason, trade_id, s["id"]))

    def _try_trade(self, s, pb, tag, d, strength, chart, now, exits, why, reason, setup=None):
        if not self.trading:
            return None, f"{pb} setup ({setup or 'first look'}); replay, so ghost only"
        blocked = self._risk_block(s["symbol"], d, now, pb)
        if blocked:
            return None, f"{pb} is proven ({why}) but blocked: {blocked}"
        try:
            tid = self._open_trade(s, pb, tag, d, strength, chart, now, exits)
            return tid, f"{pb}: {setup or 'setup'}; {why}"
        except OrderRejected as e:
            return None, f"{pb} order rejected: {e}"

    def _risk_block(self, symbol: str, direction: int, now: float, playbook: str) -> str | None:
        open_trades = self.store.query("SELECT symbol FROM trades WHERE status='OPEN'")
        if len(open_trades) >= self.cfg["max_positions"]:
            return "max positions open"
        if any(t["symbol"] == symbol for t in open_trades):
            return "already holding this symbol"
        if direction < 0 and not self.cfg["allow_short"]:
            return "shorting disabled"
        if playbook != "DRIFT" and self.session.close_ts - now < (self.cfg["flatten_before_close_min"] + 15) * 60:
            return "too close to the closing bell"
        return None

    def _open_trade(self, s: dict, pb: str, tag: str, d: int, strength: float, chart: Chart, now: float,
                    exits: tuple[float, float, float]) -> int:
        tp_pct, sl_pct, deadline = exits
        prices = {sym: (self._chart(sym, now) or chart).price for sym in self.broker.positions()}
        equity = self.broker.equity(prices)
        # Size by how strong the proof is: t=2 → base size, t=4+ → 1.5x base.
        frac = min(self.cfg["max_position_frac"], self.cfg["base_position_frac"] * clamp(strength / 2, 0.5, 1.5))
        notional = equity * frac
        if d > 0:
            notional = min(notional, self.broker.cash())
        notional = max(notional, self.cfg["min_order_usd"])
        qty = d * notional / chart.price
        tid = self.store.execute(
            "INSERT INTO trades(signal_id,symbol,side,playbook,qty,entry_price,entry_ts,take_profit,stop_loss,"
            "deadline_ts,status) VALUES(?,?,?,?,0,0,?,0,0,?,'PENDING')",
            (s["id"], s["symbol"], "LONG" if d > 0 else "SHORT", pb, now, deadline)).lastrowid
        try:
            fill = self.broker.place_order(s["symbol"], qty, now, tid)
        except OrderRejected:
            self.store.execute("DELETE FROM trades WHERE id=?", (tid,))
            raise
        entry = fill["price"]
        tp_px = entry * (1 + d * tp_pct / 100) if tp_pct else 0.0
        self.store.execute(
            "UPDATE trades SET qty=?, entry_price=?, take_profit=?, stop_loss=?, status='OPEN' WHERE id=?",
            (fill["qty"], entry, tp_px, entry * (1 - d * sl_pct / 100), tid))
        self.memory.record_episode(s, pb, tag, d, now, chart.price, True, tp_pct, sl_pct, deadline, self.origin)
        self.store.log("TRADE", f"OPEN {pb} {'LONG' if d > 0 else 'SHORT'} {abs(fill['qty']):.6f} {s['symbol']} "
                                f"@ ${entry:.2f} (${abs(fill['qty']) * entry:.2f}) | {s['title'][:90]}", now)
        return tid

    # ── 3. manage open positions ───────────────────────────────────────
    def manage_positions(self, now: float) -> None:
        if not self._is_open(now):
            return
        bench = self._chart(self.cfg["benchmark"], now)
        flat_time = self.session.close_ts - self.cfg["flatten_before_close_min"] * 60
        for t in self.store.query("SELECT * FROM trades WHERE status='OPEN'"):
            chart = self._chart(t["symbol"], now)
            if not chart:
                continue
            px, long_ = chart.price, t["side"] == "LONG"
            reason = None
            if t["take_profit"] and ((long_ and px >= t["take_profit"]) or (not long_ and px <= t["take_profit"])):
                reason = "take profit"
            elif (long_ and px <= t["stop_loss"]) or (not long_ and px >= t["stop_loss"]):
                reason = "stop loss"
            elif now >= t["deadline_ts"]:
                reason = "time stop"
            elif t["playbook"] != "DRIFT" and now >= flat_time:
                reason = "flat before close"
            if reason:
                self._close_trade(t, reason, chart, bench, now)

    def _close_trade(self, t: dict, reason: str, chart: Chart, bench: Chart | None, now: float) -> None:
        try:
            fill = self.broker.place_order(t["symbol"], -t["qty"], now, t["id"])
        except OrderRejected as e:
            self._err("close", f"could not close trade {t['id']}: {e}", now)
            return
        pnl = (fill["price"] - t["entry_price"]) * t["qty"]
        ret = pnl / (t["entry_price"] * abs(t["qty"])) * 100
        self.store.execute("UPDATE trades SET status='CLOSED', exit_price=?, exit_ts=?, exit_reason=?, pnl=?, ret_pct=? WHERE id=?",
                           (fill["price"], now, reason, pnl, ret, t["id"]))
        sig = self.store.one("SELECT s.*, n.ts_pub FROM signals s JOIN news n ON n.id=s.news_id WHERE s.id=?", (t["signal_id"],))
        abn = self._followup(sig, chart, bench, t["entry_ts"]) if sig else None
        self.store.execute(
            "UPDATE episodes SET status='DONE', exit_ts=?, exit_price=?, ret_pct=?, exit_reason=?, followup_abn=? "
            "WHERE signal_id=? AND playbook=? AND real=1 AND status='OPEN'",
            (now, chart.price, ret, reason, abn, t["signal_id"], t["playbook"]))
        self.store.log("TRADE", f"CLOSE {t['playbook']} {t['symbol']} @ ${fill['price']:.2f}: {reason}, "
                                f"P&L ${pnl:+.4f} ({ret:+.2f}%)", now)

    def _followup(self, sig: dict, chart: Chart, bench: Chart | None, entry_ts: float) -> float | None:
        """Abnormal move from the headline to 30 min after we saw it: what the algos really did."""
        if not chart.bars or sig["ts_pub"] < chart.bars[0][0]:
            return None      # headline older than the price history we hold
        t1 = min(entry_ts + 1800, chart.bars[-1][0])
        return round(self._abnormal(sig["symbol"], chart, bench, sig["ts_pub"], t1), 3)

    # ── 4. score ghost trades ──────────────────────────────────────────
    def resolve_episodes(self, now: float) -> None:
        cost = 2 * self.cfg["cost_bps_per_side"] / 100       # round trip, in %
        origins = [self.origin]
        if self.origin == "live" and not self.store.kv_get("replay_running"):
            origins.append("history")    # finish multi-day warm-start episodes with live data
        bench = None
        rows = self.store.query(
            f"SELECT * FROM episodes WHERE status='OPEN' AND real=0 AND origin IN ({','.join('?' * len(origins))}) "
            "ORDER BY entry_ts LIMIT 400", tuple(origins))
        for e in rows:
            tp = e["tp_pct"] if e["tp_pct"] is not None else 1.5
            sl = e["sl_pct"] if e["sl_pct"] is not None else 1.0
            deadline = e["deadline_ts"] or (e["entry_ts"] + self.cfg["max_hold_minutes"] * 60)
            chart = self._chart(e["symbol"], now)
            if not chart:
                continue
            if e["playbook"] == "DRIFT" and ny_date(deadline) != ny_date(e["entry_ts"]):
                exit_ = self._drift_outcome(e, chart, sl, deadline, now)
            else:
                exit_ = self._intraday_outcome(e, chart, tp, sl, deadline, now)
            if exit_ == "VOID":
                self.store.execute("UPDATE episodes SET status='VOID', exit_reason='no price data' WHERE id=?", (e["id"],))
                continue
            if not exit_:
                continue
            t, c, why = exit_
            ret = e["direction"] * (c / e["entry_price"] - 1) * 100 - cost
            if bench is None:
                bench = self._chart(self.cfg["benchmark"], now)
            sig = self.store.one("SELECT s.*, n.ts_pub FROM signals s JOIN news n ON n.id=s.news_id WHERE s.id=?", (e["signal_id"],))
            abn = self._followup(sig, chart, bench, e["entry_ts"]) if sig and e["playbook"] != "DRIFT" else None
            self.store.execute(
                "UPDATE episodes SET status='DONE', exit_ts=?, exit_price=?, ret_pct=?, exit_reason=?, followup_abn=? WHERE id=?",
                (t, c, round(ret, 4), why, abn, e["id"]))

    def _intraday_outcome(self, e, chart, tp, sl, deadline, now):
        path = [(t, c) for t, c in chart.path_after(e["entry_ts"]) if t <= deadline]
        for t, c in path:
            r = e["direction"] * (c / e["entry_price"] - 1) * 100
            if tp and r >= tp:
                return t, c, "take profit"
            if r <= -sl:
                return t, c, "stop loss"
        if now >= deadline + 120:
            if path:
                return path[-1][0], path[-1][1], "time stop"
            if now - e["entry_ts"] > 3 * 86400:
                return "VOID"
        return None

    def _drift_outcome(self, e, chart, sl, deadline, now):
        """Multi-day hold: stop-loss checked on daily highs/lows, exit at the deadline day's close."""
        if now < deadline + 120:
            # Early stop-out on the entry day, from minute bars (later days use daily highs/lows)
            sess = session_for_day(e["entry_ts"])
            entry_close = sess[1] if sess else e["entry_ts"]
            if now > entry_close + 900:
                return None
            for t, c in chart.path_after(e["entry_ts"]):
                if t >= entry_close:
                    break
                if e["direction"] * (c / e["entry_price"] - 1) * 100 <= -sl:
                    return t, c, "stop loss"
            return None
        try:
            daily = self.provider.get_daily(e["symbol"], now)
        except Exception as ex:
            self._err("prices", f"daily {e['symbol']}: {ex}", now)
            return None
        start_day, end_day = ny_date(e["entry_ts"]), ny_date(deadline)
        stop_px = e["entry_price"] * (1 - e["direction"] * sl / 100)
        for b in daily:
            if b.date <= start_day or b.date > end_day:
                continue
            hit = b.low <= stop_px if e["direction"] > 0 else b.high >= stop_px
            if hit:
                return b.ts + 72000, stop_px, "stop loss"
            if b.date == end_day:
                return deadline, b.close, "held to deadline"
        if now - deadline > 4 * 86400:
            return "VOID"
        return None

    # ── 5. bookkeeping ─────────────────────────────────────────────────
    def snapshot(self, now: float) -> None:
        every = 60 if self._is_open(now) else 900
        if now - self._last_snapshot < every:
            return
        self._last_snapshot = now
        positions = self.broker.positions()
        prices = {}
        for sym in positions:
            c = self._chart(sym, now)
            if c:
                prices[sym] = c.price
        if any(p.qty < 0 for p in positions.values()):
            self.broker.accrue_borrow_fees(now, prices)
        eq = self.broker.equity(prices)
        bstart = self.store.kv_get("bench_start")
        bval = None
        if bstart:
            b = self._chart(self.cfg["benchmark"], now)
            if b:
                bval = self.cfg["starting_cash"] * b.price / bstart["price"]
        self.store.execute("INSERT OR REPLACE INTO equity(ts,equity,cash,benchmark) VALUES(?,?,?,?)",
                           (now, eq, self.broker.cash(), bval))
