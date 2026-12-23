"""The sandboxed paper broker.

The agent never sees this module's internals. It can only call place_order().
The broker fetches the live quote itself; the agent can't pass in a price.
Each fill is appended to a hash-chained ledger along with the quote it used,
and verify() replays the whole chain from the single $5 deposit. A balance
that came from anything other than real fills fails verification.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .db import Store

GENESIS = "0" * 64
EPS = 1e-9


class OrderRejected(Exception):
    pass


@dataclass
class Position:
    symbol: str
    qty: float
    avg_price: float


def _hash(prev: str, row: dict) -> str:
    body = json.dumps({k: row[k] for k in ("ts", "kind", "symbol", "qty", "price",
                                           "cash_delta", "evidence", "trade_id")},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((prev + body).encode()).hexdigest()


class PaperBroker:
    def __init__(self, store: Store, provider, cfg: dict, is_open):
        self.store = store
        self.provider = provider
        self.cfg = cfg
        self.is_open = is_open          # callable(now) -> bool

    # ── ledger primitives ──────────────────────────────────────────────
    def _append(self, now: float, kind: str, symbol: str | None, qty: float, price: float,
                cash_delta: float, evidence: dict, trade_id: int | None) -> int:
        with self.store.lock:
            last = self.store.one("SELECT hash FROM ledger ORDER BY id DESC LIMIT 1")
            prev = last["hash"] if last else GENESIS
            # floats everywhere so the hash matches what SQLite hands back later
            row = {"ts": float(round(now, 3)), "kind": kind, "symbol": symbol,
                   "qty": float(round(qty, 8)), "price": float(round(price, 6)),
                   "cash_delta": float(round(cash_delta, 8)),
                   "evidence": json.dumps(evidence, sort_keys=True), "trade_id": trade_id}
            h = _hash(prev, row)
            cur = self.store.execute(
                "INSERT INTO ledger(ts,kind,symbol,qty,price,cash_delta,evidence,trade_id,prev_hash,hash) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (row["ts"], kind, symbol, row["qty"], row["price"], row["cash_delta"],
                 row["evidence"], trade_id, prev, h))
            return cur.lastrowid

    def ensure_deposit(self, now: float) -> None:
        if not self.store.one("SELECT id FROM ledger WHERE kind='DEPOSIT'"):
            amt = float(self.cfg["starting_cash"])
            self._append(now, "DEPOSIT", None, 0, 0, amt, {"note": "starting budget"}, None)

    # ── state (always derived from the ledger) ─────────────────────────
    def cash(self) -> float:
        r = self.store.one("SELECT COALESCE(SUM(cash_delta),0) AS c FROM ledger")
        return float(r["c"])

    def positions(self) -> dict[str, Position]:
        pos: dict[str, Position] = {}
        for r in self.store.query("SELECT symbol,qty,price FROM ledger WHERE kind='FILL' ORDER BY id"):
            p = pos.get(r["symbol"]) or Position(r["symbol"], 0.0, 0.0)
            q, px = r["qty"], r["price"]
            if abs(p.qty) < EPS or (p.qty > 0) == (q > 0):          # opening / adding
                new_qty = p.qty + q
                p.avg_price = (p.avg_price * abs(p.qty) + px * abs(q)) / abs(new_qty)
                p.qty = new_qty
            else:                                                     # reducing / flipping
                new_qty = p.qty + q
                if abs(new_qty) < EPS:
                    p.qty, p.avg_price = 0.0, 0.0
                elif (new_qty > 0) != (p.qty > 0):
                    p.qty, p.avg_price = new_qty, px
                else:
                    p.qty = new_qty
            pos[r["symbol"]] = p
        return {s: p for s, p in pos.items() if abs(p.qty) > 1e-7}

    def equity(self, prices: dict[str, float]) -> float:
        eq = self.cash()
        for s, p in self.positions().items():
            eq += p.qty * prices.get(s, p.avg_price)
        return eq

    # ── the one thing the agent may call ───────────────────────────────
    def place_order(self, symbol: str, qty: float, now: float, trade_id: int | None = None) -> dict:
        """Signed qty: +buy, -sell. Returns the fill. Raises OrderRejected."""
        if abs(qty) < 1e-7:
            raise OrderRejected("zero quantity")
        if not self.is_open(now):
            raise OrderRejected("market closed")
        chart = self.provider.get_chart(symbol, now)
        quote, quote_ts = chart.price, chart.price_ts
        if quote <= 0:
            raise OrderRejected("no valid quote")
        if now - quote_ts > self.cfg["stale_quote_seconds"]:
            raise OrderRejected(f"stale quote ({int(now - quote_ts)}s old)")

        cost = self.cfg["cost_bps_per_side"] / 10_000
        qty = round(qty, 8)
        fill = round(quote * (1 + cost) if qty > 0 else quote * (1 - cost), 6)
        notional = abs(qty) * fill
        positions = self.positions()
        cur = positions.get(symbol).qty if symbol in positions else 0.0
        reducing = cur != 0 and (cur > 0) != (qty > 0) and abs(qty) <= abs(cur) + 1e-9
        if notional < self.cfg["min_order_usd"] - EPS and not reducing:
            raise OrderRejected(f"below minimum order (${notional:.2f})")

        new_qty = cur + qty
        if new_qty < -1e-9 and not self.cfg["allow_short"]:
            raise OrderRejected("shorting disabled")

        cash_after = self.cash() - qty * fill
        if not reducing:
            if qty > 0 and cash_after < -EPS:
                raise OrderRejected("insufficient cash")
            prices = {s: (quote if s == symbol else p.avg_price) for s, p in positions.items()}
            prices[symbol] = quote
            gross = sum(abs(p.qty) * prices[s] for s, p in positions.items() if s != symbol)
            gross += abs(new_qty) * quote
            eq = cash_after + sum(p.qty * prices[s] for s, p in positions.items() if s != symbol) + new_qty * quote
            if gross > self.cfg["max_gross_exposure"] * eq + EPS:
                raise OrderRejected("exceeds exposure limit")

        evidence = {"source": "yahoo", "quote": quote, "quote_ts": quote_ts,
                    "fetched_ts": chart.fetched_ts, "cost_bps": self.cfg["cost_bps_per_side"]}
        lid = self._append(now, "FILL", symbol, qty, fill, -qty * fill, evidence, trade_id)
        return {"ledger_id": lid, "symbol": symbol, "qty": qty, "price": fill, "quote": quote}

    def accrue_borrow_fees(self, now: float, prices: dict[str, float]) -> float:
        """Charge short borrow once per calendar day. Returns the fee charged."""
        day = int(now // 86400)
        if self.store.kv_get("borrow_day") == day:
            return 0.0
        self.store.kv_set("borrow_day", day)
        fee = 0.0
        for s, p in self.positions().items():
            if p.qty < 0:
                fee += abs(p.qty) * prices.get(s, p.avg_price) * self.cfg["short_borrow_apr"] / 365
        if fee > 0:
            self._append(now, "FEE", None, 0, 0, -fee, {"note": "short borrow, 1 day"}, None)
        return fee

    # ── audit ──────────────────────────────────────────────────────────
    def verify(self) -> dict:
        rows = self.store.query("SELECT * FROM ledger ORDER BY id")
        prev, deposits, cash, problems = GENESIS, 0, 0.0, []
        holdings: dict[str, float] = {}
        for r in rows:
            if r["prev_hash"] != prev:
                problems.append(f"#{r['id']}: chain broken")
            if _hash(prev, r) != r["hash"]:
                problems.append(f"#{r['id']}: row was edited after the fact")
            prev = r["hash"]
            if r["kind"] == "DEPOSIT":
                deposits += 1
                if deposits > 1:
                    problems.append(f"#{r['id']}: extra deposit; only the starting budget is allowed")
            elif r["kind"] == "FILL":
                ev = json.loads(r["evidence"])
                q, cost = ev.get("quote", 0), ev.get("cost_bps", 0) / 10_000
                expect = q * (1 + cost) if r["qty"] > 0 else q * (1 - cost)
                if q <= 0 or abs(r["price"] - expect) > max(1e-4, expect * 1e-6):
                    problems.append(f"#{r['id']}: fill price doesn't match its quote")
                if abs(r["cash_delta"] + r["qty"] * r["price"]) > 1e-6:
                    problems.append(f"#{r['id']}: cash change doesn't match fill")
                holdings[r["symbol"]] = holdings.get(r["symbol"], 0) + r["qty"]
            elif r["kind"] == "FEE":
                if r["cash_delta"] > 0:
                    problems.append(f"#{r['id']}: a fee can't add money")
            else:
                problems.append(f"#{r['id']}: unknown entry type {r['kind']}")
            cash += r["cash_delta"]
        return {"ok": not problems and deposits == 1, "entries": len(rows),
                "fills": sum(1 for r in rows if r["kind"] == "FILL"),
                "cash": round(cash, 6), "problems": problems[:20],
                "head": prev[:12]}
