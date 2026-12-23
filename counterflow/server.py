"""Tiny local web server: serves the dashboard and one JSON endpoint."""
from __future__ import annotations

import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import RESOURCES
from .memory import CONTROL, PLAYBOOKS, summarize

UI_FILE = os.path.join(RESOURCES, "ui", "index.html")


PB_LABEL = {"RIDE": "get in before the algo flow", "FADE": "bet against the overshoot",
            "DRIFT": "ride the multi-day drift after earnings / analyst news",
            CONTROL: "random direction: what luck looks like after costs"}


def edge_state(engine, now: float) -> dict:
    """Is there an edge? Per playbook: return per trade after costs with a 95% range,
    split by where the evidence came from, plus the proof-gate status."""
    m, st = engine.memory, engine.store
    rows_out = []
    for pb in PLAYBOOKS + (CONTROL,):
        rows = m.policy_rows(pb)
        cell = m.cell("*", pb) if pb != CONTROL else None
        rows_out.append({
            "playbook": pb, "label": PB_LABEL[pb], "all": m.stats(now, None, pb, rows),
            "live": summarize([r for r in rows if r["origin"] == "live"]),
            "history": summarize([r for r in rows if r["origin"] == "history"]),
            "status": cell["status"] if cell else ("CONTROL" if pb == CONTROL else "COLLECTING"),
            "note": cell["note"] if cell else ""})
    cells = []
    for c in st.query("SELECT * FROM cells WHERE event_type != '*'"):
        s = json.loads(c["stats"])
        if s.get("n", 0) >= 5 or c["status"] in ("TESTING", "PROMOTED"):
            cells.append({"event": c["event_type"], "playbook": c["playbook"], "status": c["status"],
                          "note": c["note"], **{k: s.get(k) for k in ("n", "mean", "lo", "hi", "t", "win_rate", "oos_n", "oos_mean")}})
    order = {"PROMOTED": 0, "TESTING": 1, "NO_EDGE": 2, "COLLECTING": 3}
    cells.sort(key=lambda c: (order.get(c["status"], 9), -(c["t"] or -99)))
    promoted = [r for r in rows_out if r["status"] == "PROMOTED"] + [c for c in cells if c["status"] == "PROMOTED"]
    testing = [r for r in rows_out if r["status"] == "TESTING"] + [c for c in cells if c["status"] == "TESTING"]
    counts = st.one("SELECT SUM(origin='history' AND status='DONE') history, SUM(origin='live' AND status='DONE') live, "
                    "SUM(status='OPEN') open FROM episodes")
    return {"playbooks": rows_out, "cells": cells[:24], "counts": counts,
            "promoted": len(promoted), "testing": len(testing),
            "confirm_n": engine.cfg["confirm_n"], "discovery_min_n": engine.cfg["discovery_min_n"]}


def feed_lags(st) -> list[dict]:
    """How late each news source reaches us, from headlines that appeared while the app was running."""
    rows = st.query("SELECT source, ts_seen - ts_pub AS lag FROM news WHERE origin='live' AND backlog=0 "
                    "AND ts_seen - ts_pub BETWEEN 0 AND 86400")
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault((r["source"] or "?").split(" / ")[0], []).append(r["lag"] / 60)
    out = []
    for src, lags in by.items():
        lags.sort()
        out.append({"source": src, "n": len(lags), "median_min": round(lags[len(lags) // 2], 1),
                    "best_min": round(lags[0], 1)})
    return sorted(out, key=lambda x: x["median_min"])


def build_state(engine, warm=None) -> dict:
    st, cfg, br = engine.store, engine.cfg, engine.broker
    now = engine.clock()
    positions = br.positions()
    open_trades = {t["symbol"]: t for t in st.query("SELECT * FROM trades WHERE status='OPEN'")}
    prices, pos_out = {}, []
    for sym, p in positions.items():
        c = None
        try:
            c = engine.provider.get_chart(sym, now)
        except Exception:
            pass
        px = c.price if c else p.avg_price
        prices[sym] = px
        t = open_trades.get(sym) or {}
        pos_out.append({"symbol": sym, "qty": p.qty, "avg": p.avg_price, "price": px,
                        "value": p.qty * px, "upl": (px - p.avg_price) * p.qty,
                        "upl_pct": (px / p.avg_price - 1) * 100 * (1 if p.qty > 0 else -1) if p.avg_price else 0,
                        "playbook": t.get("playbook"), "tp": t.get("take_profit"), "sl": t.get("stop_loss"),
                        "deadline": t.get("deadline_ts"), "entry_ts": t.get("entry_ts")})
    cash = br.cash()
    equity = cash + sum(p["value"] for p in pos_out)
    start = cfg["starting_cash"]

    eq_rows = st.query("SELECT ts,equity,benchmark FROM equity ORDER BY ts")
    step = max(1, len(eq_rows) // 600)
    curve = [[r["ts"], round(r["equity"], 5), r["benchmark"] and round(r["benchmark"], 5)]
             for r in eq_rows[::step]]
    if eq_rows and curve[-1][0] != eq_rows[-1]["ts"]:
        r = eq_rows[-1]
        curve.append([r["ts"], round(r["equity"], 5), r["benchmark"] and round(r["benchmark"], 5)])

    closed = st.query("SELECT * FROM trades WHERE status='CLOSED' ORDER BY exit_ts DESC LIMIT 60")
    all_closed = st.query("SELECT pnl, ret_pct FROM trades WHERE status='CLOSED'")
    wins = sum(1 for t in all_closed if t["pnl"] > 0)

    edge = getattr(engine, "_edge_cache", None)
    if not edge or now - edge[0] > 20:
        edge = (now, edge_state(engine, now))
        engine._edge_cache = edge
    ep_counts = st.one("SELECT SUM(status='OPEN') open, SUM(status='DONE') done, "
                       "SUM(status='DONE' AND real=0) ghosts, SUM(status='DONE' AND real=1) real FROM episodes")

    verify = getattr(engine, "_verify_cache", None)
    if not verify or now - verify[0] > 30:
        verify = (now, br.verify())
        engine._verify_cache = verify

    sess = engine.session
    return {
        "now": now,
        "session": sess and {"is_open": sess.is_open, "open_ts": sess.open_ts, "close_ts": sess.close_ts,
                             "next_open_ts": sess.next_open_ts, "source": sess.source},
        "status": engine.status,
        "config": {k: cfg[k] for k in ("starting_cash", "cost_bps_per_side", "tp_sigma", "sl_sigma", "drift_hold_days",
                                       "real_money_requires_proof", "confirm_n", "discovery_min_n", "warmstart_days",
                                       "max_hold_minutes", "allow_short", "benchmark", "max_positions",
                                       "reflect_every_episodes", "memory_half_life_days")},
        "account": {"start": start, "cash": cash, "equity": equity, "pnl": equity - start,
                    "pnl_pct": (equity / start - 1) * 100, "positions": pos_out,
                    "trades_closed": len(all_closed), "wins": wins,
                    "realized": sum(t["pnl"] for t in all_closed)},
        "bench_start": st.kv_get("bench_start"),
        "verify": verify[1],
        "equity": curve,
        "trades": closed,
        "signals": st.query(
            "SELECT s.id,s.symbol,s.event_type,s.created_ts,s.decided_ts,s.status,s.sources,"
            "COALESCE(s.impulse_pred, s.impulse_typ) AS impulse_pred,"
            "s.move_realized,s.ratio,s.decision,s.reason,n.title,n.link,n.source,n.ts_pub,n.classifier "
            "FROM signals s JOIN news n ON n.id=s.news_id WHERE s.origin='live' ORDER BY s.id DESC LIMIT 80"),
        "news": st.query("SELECT ts_pub,source,title,link,tickers,event_type,direction,impulse,classifier,rationale "
                         "FROM news WHERE origin='live' ORDER BY ts_pub DESC LIMIT 100"),
        "feeds": feed_lags(st),
        "edge": edge[1],
        "warmstart": warm.snapshot() if warm else None,
        "memory": {
            "beliefs": st.query("SELECT * FROM beliefs ORDER BY kind, confidence DESC"),
            "procedural": st.query("SELECT * FROM procedural ORDER BY key"),
            "episodes": ep_counts,
            "recent_episodes": st.query(
                "SELECT symbol,event_type,playbook,direction,real,ret_pct,exit_reason,exit_ts,ratio,origin,tag "
                "FROM episodes WHERE status='DONE' ORDER BY exit_ts DESC LIMIT 40"),
        },
        "journal": st.query("SELECT ts,kind,text FROM journal ORDER BY id DESC LIMIT 80"),
        "ledger": st.query("SELECT id,ts,kind,symbol,qty,price,cash_delta,hash FROM ledger ORDER BY id DESC LIMIT 25"),
    }


def llm_state(engine, bench) -> dict:
    from .llm import list_ollama_models
    cfg = engine.cfg["llm"]
    try:
        models, running = list_ollama_models(cfg["ollama_url"]), True
    except Exception:
        models, running = [], False
    from .bench import ALL, HARD_CASES
    return {"current": engine.status.get("llm"), "configured": cfg.get("ollama_model") or "",
            "cases": {"total": len(ALL), "hard": len(HARD_CASES)},
            "ollama_running": running, "models": models, "bench": bench.snapshot() if bench else None}


def use_model(engine, model: str) -> dict:
    """Switch the live headline reader and remember the choice in config.json."""
    from . import config
    from .llm import LLMReader
    if model == "rules":
        engine.llm = None
        engine.status["llm"] = "rules only"
        engine.cfg["llm"]["provider"] = "none"
        config.save_override({"llm": {"provider": "none", "ollama_model": ""}})
    else:
        engine.cfg["llm"].update(provider="ollama", ollama_model=model)
        engine.llm = LLMReader.for_model(engine.cfg["llm"], model)
        engine.status["llm"] = engine.llm.status
        config.save_override({"llm": {"provider": "auto", "ollama_model": model}})
    engine.store.log("INFO", f"Headline reader switched to {engine.status['llm']}.", engine.clock())
    return {"ok": True, "current": engine.status["llm"]}


def make_handler(engine, bench=None, on_shutdown=None, warm=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the console quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj, default=str).encode(), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(UI_FILE, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            try:
                if self.path.startswith("/api/state"):
                    return self._json(build_state(engine, warm))
                if self.path.startswith("/api/llm"):
                    return self._json(llm_state(engine, bench))
                if self.path.startswith("/api/ping"):
                    return self._json({"app": "counterflow"})
            except Exception as e:
                return self._json({"error": str(e)}, 500)
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            # A custom header can't be sent cross-site without a CORS preflight, which we never
            # answer, so other websites can't poke these endpoints.
            if self.headers.get("X-Counterflow") != "1":
                return self._json({"error": "forbidden"}, 403)
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            try:
                if self.path == "/api/bench" and bench:
                    return self._json({"started": bench.start()})
                if self.path == "/api/warmstart" and warm:
                    warm.llm = engine.llm
                    return self._json({"started": warm.start(bool(body.get("use_llm")))})
                if self.path == "/api/llm/use":
                    return self._json(use_model(engine, str(body.get("model", ""))))
                if self.path == "/api/shutdown" and on_shutdown:
                    self._json({"ok": True})
                    on_shutdown()
                    return
            except Exception as e:
                return self._json({"error": str(e)}, 500)
            self._json({"error": "unknown"}, 404)

    return Handler


def serve(engine, host: str, port: int, bench=None, on_shutdown=None, warm=None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(engine, bench, on_shutdown, warm))
