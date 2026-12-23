"""Settings. Defaults live here; config.json in the project root overrides them.

Only edit config.json, never this file, so updates don't clobber your tweaks.
"""
from __future__ import annotations

import copy
import json
import os
import sys

FROZEN = getattr(sys, "frozen", False)          # running as Counterflow.exe
# User files (data/, config.json) live next to the exe or the source tree.
ROOT = os.path.dirname(sys.executable) if FROZEN else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Bundled read-only files (the dashboard) live inside the exe when frozen.
RESOURCES = getattr(sys, "_MEIPASS", ROOT)
DATA_DIR = os.path.join(ROOT, "data")
DB_PATH = os.path.join(DATA_DIR, "counterflow.db")
CONFIG_PATH = os.path.join(ROOT, "config.json")

DEFAULTS: dict = {
    # ── Money ────────────────────────────────────────────────────────────
    "starting_cash": 5.00,           # one-time deposit; the ledger refuses any other
    "cost_bps_per_side": 5.0,        # spread + slippage per fill, in basis points (0.05%)
    "min_order_usd": 1.00,           # typical broker minimum for fractional orders
    "allow_short": True,             # FADE on a pumped stock needs a short. See README.
    "short_borrow_apr": 0.03,        # annual borrow fee charged on short value
    "max_gross_exposure": 1.0,       # gross positions <= 1.0 x equity (no leverage)

    # ── Risk / position management ───────────────────────────────────────
    "max_positions": 3,
    "base_position_frac": 0.30,      # fraction of equity per trade before confidence scaling
    "max_position_frac": 0.45,
    "max_hold_minutes": 120,
    # Exits scale with each stock's volatility (sigma30 = its typical 30-min move, %):
    # take-profit / stop-loss = these multiples of the move expected over the holding period.
    "tp_sigma": 1.2,
    "sl_sigma": 0.8,
    "default_sigma30": 0.5,          # used when there isn't enough price history yet
    "drift_hold_days": 3,            # DRIFT holds up to this many sessions after entry
    "drift_sl_sigma": 2.0,           # DRIFT stop-loss in daily-volatility units
    "flatten_before_close_min": 10,  # day-trade only: flat before the closing bell
    "stale_quote_seconds": 300,      # refuse to trade on a quote older than this

    # ── Signals ──────────────────────────────────────────────────────────
    "watchlist": ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA",
                  "AMD", "AVGO", "NFLX", "JPM", "SPY", "QQQ"],
    "benchmark": "SPY",
    "max_news_age_hours": 2,         # during the session; older news is already priced in
    "max_overnight_news_age_hours": 18,  # news from before the open, judged on the gap
    "max_tickers_per_headline": 3,
    "dedupe_window_minutes": 180,
    "watch_minutes": 30,             # keep watching a headline this long for an overshoot to FADE

    # ── Engine timing ────────────────────────────────────────────────────
    "price_interval_sec": 60,
    "news_interval_sec": 120,
    "closed_market_sleep_sec": 300,

    # ── Learning ─────────────────────────────────────────────────────────
    "memory_half_life_days": 30,     # Ebbinghaus-style evidence decay
    "reflect_every_episodes": 20,    # run a reflection pass after this many resolved episodes
    "min_samples_for_tuning": 15,
    "ghost_trades": True,            # score every playbook on every signal, traded or not

    # ── Proof gate: real money only for setups that earned it ───────────
    "real_money_requires_proof": True,
    "discovery_min_n": 20,           # episodes before a setup can become a hypothesis
    "discovery_min_t": 1.5,          # ...and it must be clearly above zero after costs
    "confirm_n": 10,                 # fresh live episodes the hypothesis must then survive
    "promote_min_t": 2.0,            # overall evidence needed to promote

    # ── Warm start: learn from recent history on day one ────────────────
    "warmstart_days": 18,            # trading days to replay (Yahoo keeps ~30 days of minute data)
    "warmstart_lag_minutes": 10,     # assume we'd have seen each headline this late (measured live: 7-30+)

    # ── Optional LLM for headline reading (rules always work without it) ─
    # provider: "auto" (Ollama if running, else rules), "ollama", "anthropic", "none"
    "llm": {
        "provider": "auto",
        "ollama_url": "http://localhost:11434",
        "ollama_model": "",          # empty = pick the first installed chat model
        "anthropic_model": "claude-haiku-5-5",
        "timeout_sec": 45,
    },

    # ── UI ───────────────────────────────────────────────────────────────
    "ui_host": "127.0.0.1",
    "ui_port": 8765,
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path: str | None = None) -> dict:
    path = path or CONFIG_PATH
    cfg = copy.deepcopy(DEFAULTS)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = _merge(cfg, json.load(f))
    return cfg


def save_override(update: dict, path: str | None = None) -> None:
    """Merge `update` into config.json (creating it if needed), keeping the user's other settings."""
    path = path or CONFIG_PATH
    current = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            current = json.load(f)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_merge(current, update), f, indent=2)
