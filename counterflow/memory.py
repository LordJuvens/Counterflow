"""MIND-style memory for the trader, plus the proof gate that guards real money.

Same taxonomy as MIND, scaled down to what a trading agent needs:

  EPISODIC       episodes table: every (signal, playbook) and its outcome. Most are
                 "ghost" trades scored on real prices; a few are real trades.
  SEMANTIC       beliefs, kind=BELIEF: "FADE after downgrades: +0.31% per trade (n=42)"
  PATTERN        beliefs, kind=PATTERN: how far stocks really move after each kind of news
  CONTRADICTION  beliefs, kind=CONTRADICTION: a hypothesis that stopped holding up
  PROCEDURAL     procedural table: entry thresholds, tuned during reflection

Evidence decays with a half-life, so stale lessons fade.

The proof gate (cells table) is the scientific part. A playbook, overall or for one
kind of news, has to:
  1. look profitable after costs on all data so far        → TESTING
  2. stay profitable on fresh live episodes it hasn't seen   → PROMOTED (real money)
  3. keep earning, or it loses the money again               → back to NO_EDGE
Ghost trades do the exploring for free, so real money never has to.
"""
from __future__ import annotations

import json
import math

from .algo_model import DRIFT_EVENTS, PRIOR_MOVE, REF_SIGMA30
from .db import Store

PLAYBOOKS = ("RIDE", "FADE", "DRIFT")
CONTROL = "PLACEBO"   # random-direction trades: what pure luck looks like after costs

PROCEDURAL_DEFAULTS = {
    "ride_max_ratio": 0.5,          # RIDE only if the stock has moved < 50% of the predicted algo impulse
    "fade_min_ratio": 1.5,          # FADE once the move exceeds 150% of it (an overshoot)
    "ride_min_impulse_sigma": 1.5,  # predicted move must be >= 1.5x the stock's typical 30-min move
    "fade_min_move_sigma": 1.5,     # actual move must be >= 1.5x it before fading
    "drift_min_move_sigma": 1.5,    # DRIFT only after a clear reaction
}
RIDE_GRID = [0.2, 0.35, 0.5, 0.7, 0.9]
# FADE ghosts are recorded the first time a move crosses each of these multiples of the
# predicted impulse, so reflection can compare "fade at 1.3x" against "fade at 2x" on the
# same signals.
FADE_LEVELS = [1.1, 1.3, 1.5, 2.0, 2.5, 3.0]


def t_crit(df: float) -> float:
    """Approximate two-sided 95% Student-t critical value."""
    return 1.96 + 2.5 / max(df, 1.0)


def summarize(rows: list[dict], weights: list[float] | None = None) -> dict:
    """Mean return per trade (after costs) with a 95% confidence interval, decay-weighted."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "n_eff": 0, "mean": None, "lo": None, "hi": None, "t": None, "win_rate": None}
    w = weights or [1.0] * n
    sw = sum(w)
    x = [r["ret_pct"] for r in rows]
    mean = sum(wi * xi for wi, xi in zip(w, x)) / sw
    n_eff = sw * sw / sum(wi * wi for wi in w)
    se = None
    if n >= 2 and n_eff > 1.0:
        var = sum(wi * (xi - mean) ** 2 for wi, xi in zip(w, x)) / sw * n_eff / (n_eff - 1)
        se = math.sqrt(var / n_eff) if var > 0 else None
    win = sum(wi for wi, xi in zip(w, x) if xi > 0) / sw
    out = {"n": n, "n_eff": round(n_eff, 1), "mean": round(mean, 4), "win_rate": round(win, 3)}
    if se:
        h = t_crit(n_eff - 1) * se
        out.update(lo=round(mean - h, 4), hi=round(mean + h, 4), t=round(mean / se, 2))
    else:
        out.update(lo=None, hi=None, t=None)
    return out


class Memory:
    def __init__(self, store: Store, cfg: dict, rng=None):
        self.store = store
        self.cfg = cfg
        for k, v in PROCEDURAL_DEFAULTS.items():
            if not self.store.one("SELECT key FROM procedural WHERE key=?", (k,)):
                self.store.execute("INSERT INTO procedural(key,value,updated_ts,reason) VALUES(?,?,?,?)",
                                   (k, v, 0, "default"))

    # ── procedural ─────────────────────────────────────────────────────
    def param(self, key: str) -> float:
        r = self.store.one("SELECT value FROM procedural WHERE key=?", (key,))
        return float(r["value"]) if r else PROCEDURAL_DEFAULTS[key]

    def set_param(self, key: str, value: float, now: float, reason: str) -> None:
        self.store.execute("UPDATE procedural SET value=?, updated_ts=?, reason=? WHERE key=?",
                           (value, now, reason, key))

    # ── episodic ───────────────────────────────────────────────────────
    def record_episode(self, signal: dict, playbook: str, tag: str, direction: int, entry_ts: float,
                       entry_price: float, real: bool, tp_pct: float, sl_pct: float, deadline_ts: float,
                       origin: str = "live") -> int:
        sig = signal.get("sigma30") or REF_SIGMA30
        cur = self.store.execute(
            "INSERT INTO episodes(signal_id,symbol,event_type,playbook,tag,direction,entry_ts,entry_price,"
            "impulse_pred,move_at_entry,ratio,impulse_sigma,move_sigma,tp_pct,sl_pct,deadline_ts,origin,real) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (signal["id"], signal["symbol"], signal["event_type"], playbook, tag, direction, entry_ts, entry_price,
             signal["impulse_pred"], signal["move_realized"], signal["ratio"],
             round((signal["impulse_pred"] or 0) / sig, 3), round((signal["move_realized"] or 0) / sig, 3),
             tp_pct, sl_pct, deadline_ts, origin, int(real)))
        return cur.lastrowid

    def _weight(self, ts: float, now: float) -> float:
        hl = self.cfg["memory_half_life_days"] * 86400
        return 0.5 ** (max(0.0, now - ts) / hl)

    def _resolved(self, where: str = "", params: tuple = ()) -> list[dict]:
        return self.store.query("SELECT * FROM episodes WHERE status='DONE' " + where, params)

    def fade_level(self) -> float:
        """The overshoot level the current FADE policy trades at (snapped to the grid)."""
        t = self.param("fade_min_ratio")
        return next((lv for lv in FADE_LEVELS if lv >= t - 1e-9), FADE_LEVELS[-1])

    def policy_rows(self, playbook: str, event_type: str | None = None) -> list[dict]:
        """Resolved episodes the *current* rules would have traded: one per signal, so samples stay independent."""
        ev_sql, ev_p = ("AND event_type=? ", (event_type,)) if event_type else ("", ())
        if playbook == "RIDE":
            rows = self._resolved("AND playbook='RIDE' AND tag='first_sight' " + ev_sql, ev_p)
            t, mi = self.param("ride_max_ratio"), self.param("ride_min_impulse_sigma")
            return [r for r in rows if r["ratio"] is not None and r["ratio"] < t
                    and abs(r["impulse_sigma"] or 0) >= mi]
        if playbook == "FADE":
            rows = self._resolved("AND playbook='FADE' AND tag=? " + ev_sql, (f"cross_{self.fade_level()}",) + ev_p)
            mm = self.param("fade_min_move_sigma")
            return [r for r in rows if abs(r["move_sigma"] or 0) >= mm]
        if playbook == "DRIFT":
            rows = self._resolved("AND playbook='DRIFT' " + ev_sql, ev_p)
            mm = self.param("drift_min_move_sigma")
            return [r for r in rows if abs(r["move_sigma"] or 0) >= mm]
        return self._resolved("AND playbook=? " + ev_sql, (playbook,) + ev_p)

    def stats(self, now: float, event_type: str | None, playbook: str, rows: list[dict] | None = None) -> dict:
        rows = self.policy_rows(playbook, event_type) if rows is None else rows
        return summarize(rows, [self._weight(r["exit_ts"], now) for r in rows])

    # ── pattern: how far stocks really move after each kind of news ────
    def learned_impulse(self, now: float, event_type: str) -> tuple[float | None, int]:
        """Average abnormal move in the event's direction, in % for a *typical* stock
        (each observation normalised by its own stock's volatility)."""
        rows = self.store.query(
            "SELECT e.signal_id, MAX(e.exit_ts) ts, MAX(e.followup_abn) abn, s.impulse_typ ip, s.sigma30 sg "
            "FROM episodes e JOIN signals s ON s.id=e.signal_id "
            "WHERE e.status='DONE' AND e.event_type=? AND e.followup_abn IS NOT NULL "
            "GROUP BY e.signal_id", (event_type,))
        if not rows:
            return None, 0
        sw = sm = 0.0
        for r in rows:
            sign = 1 if (r["ip"] or 0) >= 0 else -1
            wt = self._weight(r["ts"], now)
            sw += wt
            sm += wt * sign * r["abn"] / (r["sg"] or REF_SIGMA30) * REF_SIGMA30
        return (sm / sw if sw else None), len(rows)

    # ── the proof gate ─────────────────────────────────────────────────
    def cell(self, event_type: str, playbook: str) -> dict | None:
        return self.store.one("SELECT * FROM cells WHERE key=?", (f"{event_type}:{playbook}",))

    def gate(self, event_type: str, playbook: str) -> tuple[bool, str, float]:
        """May this setup use real money? Returns (allowed, explanation, strength = t-stat)."""
        if not self.cfg.get("real_money_requires_proof", True):
            return True, "proof gate switched off in config", 2.0
        ev, allp = self.cell(event_type, playbook), self.cell("*", playbook)
        ev_stats = json.loads(ev["stats"]) if ev else {}
        evn = event_type.replace("_", " ")
        if ev and ev["status"] == "PROMOTED":
            return True, f"{playbook} after {evn} is proven", max(ev_stats.get("t") or 2.0, 2.0)
        if allp and allp["status"] == "PROMOTED":
            if ev_stats.get("n", 0) >= 10 and (ev_stats.get("mean") or 0) < 0:
                return False, f"{playbook} is proven overall but loses money on {evn} news; ghost only", 0.0
            st = json.loads(allp["stats"])
            return True, f"{playbook} is proven across all news", max(st.get("t") or 2.0, 2.0)
        for c, label in ((ev, evn), (allp, "all news")):
            if c and c["status"] == "TESTING":
                fresh = json.loads(c["stats"]).get("oos_n", 0)
                return False, (f"{playbook} on {label} looks promising and is being tested on fresh data "
                               f"({fresh}/{self.cfg['confirm_n']}); ghost only until it passes"), 0.0
        st = json.loads(allp["stats"]) if allp else {}
        mean = st.get("mean")
        return False, (f"{playbook} not proven yet (n={st.get('n', 0)}"
                       + (f", {mean:+.2f}%/trade so far" if mean is not None else "") + "); ghost only"), 0.0

    def update_cells(self, now: float) -> list[str]:
        """Run discovery → fresh-data test → promotion (or demotion) for every hypothesis."""
        notes: list[str] = []
        c = self.cfg
        events = [r["event_type"] for r in self.store.query(
            "SELECT DISTINCT event_type FROM episodes WHERE status='DONE'")]
        for pb in PLAYBOOKS:
            for ev in ["*"] + [e for e in events if pb != "DRIFT" or e in DRIFT_EVENTS]:
                rows = self.policy_rows(pb, None if ev == "*" else ev)
                if not rows and ev != "*":
                    continue
                st = self.stats(now, None, pb, rows)
                key = f"{ev}:{pb}"
                cell = self.cell(ev, pb)
                old = cell["status"] if cell else "COLLECTING"
                status, checkpoint = old, (cell["checkpoint_ts"] if cell else None)
                promoted, note = (cell["promoted_ts"] if cell else None), (cell["note"] if cell else "")
                label = f"{pb} after {'any news' if ev == '*' else ev.replace('_', ' ')}"
                # Only live episodes that *entered* after the hypothesis was formed count as the test.
                oos = [r for r in rows if checkpoint and r["entry_ts"] > checkpoint and r["origin"] == "live"]
                oos_st = summarize(oos)
                st.update(oos_n=oos_st["n"], oos_mean=oos_st["mean"])

                discovered = (st["n"] >= c["discovery_min_n"] and (st["mean"] or 0) > 0
                              and (st["t"] or 0) >= c["discovery_min_t"])
                if status in ("COLLECTING", "NO_EDGE"):
                    if discovered:
                        status, checkpoint = "TESTING", now
                        note = f"in-sample {st['mean']:+.2f}%/trade, t={st['t']} (n={st['n']})"
                        notes.append(f"New hypothesis: {label} looks profitable ({note}). Testing it on "
                                     f"{c['confirm_n']} fresh live episodes before any real money.")
                    else:
                        status = "COLLECTING" if st["n"] < c["discovery_min_n"] else "NO_EDGE"
                elif status == "TESTING" and oos_st["n"] >= c["confirm_n"]:
                    if (oos_st["mean"] or 0) > 0 and (st["t"] or 0) >= c["promote_min_t"]:
                        status, promoted = "PROMOTED", now
                        note = f"held up on fresh data: {oos_st['mean']:+.2f}%/trade over {oos_st['n']} new episodes"
                        notes.append(f"PROMOTED: {label} {note}. It may now trade real money.")
                    else:
                        status, checkpoint = "NO_EDGE", None
                        note = f"failed the fresh-data test ({(oos_st['mean'] or 0):+.2f}%/trade over {oos_st['n']})"
                        notes.append(f"Rejected: {label} {note}. The first result was probably luck.")
                elif status == "PROMOTED":
                    recent = sorted([r for r in rows if r["entry_ts"] > (promoted or 0)],
                                    key=lambda r: r["exit_ts"])[-12:]
                    rs = summarize(recent)
                    if (st["mean"] or 0) <= 0 or (rs["n"] >= 8 and (rs["mean"] or 0) < 0 and (rs["t"] or 0) <= -1.0):
                        status, checkpoint, promoted = "NO_EDGE", None, None
                        note = f"stopped working (recent {(rs['mean'] or 0):+.2f}%/trade over {rs['n']})"
                        notes.append(f"Demoted: {label} {note}. Real money pulled.")
                self.store.execute(
                    "INSERT INTO cells(key,event_type,playbook,status,checkpoint_ts,promoted_ts,stats,note,updated_ts) "
                    "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET status=excluded.status, "
                    "checkpoint_ts=excluded.checkpoint_ts, promoted_ts=excluded.promoted_ts, stats=excluded.stats, "
                    "note=excluded.note, updated_ts=excluded.updated_ts",
                    (key, ev, pb, status, checkpoint, promoted, json.dumps(st), note, now))
                if status == "NO_EDGE" and old in ("TESTING", "PROMOTED"):
                    self._upsert(f"contra:{key}", "CONTRADICTION", f"{label}: {note}", st, 0.6, now)
        return notes

    # ── reflection ─────────────────────────────────────────────────────
    def resolved_count(self) -> int:
        return self.store.one("SELECT COUNT(*) c FROM episodes WHERE status='DONE'")["c"]

    def maybe_reflect(self, now: float) -> list[str]:
        done = self.resolved_count()
        last = self.store.kv_get("last_reflect_count", 0)
        if done - last < self.cfg["reflect_every_episodes"]:
            return []
        self.store.kv_set("last_reflect_count", done)
        return self.reflect(now)

    def reflect(self, now: float, quiet: bool = False) -> list[str]:
        notes: list[str] = []
        events = [r["event_type"] for r in self.store.query(
            "SELECT DISTINCT event_type FROM episodes WHERE status='DONE'")]

        # 1. Semantic beliefs per (event, playbook), one per playbook overall, and the luck baseline
        for ev in [None] + events:
            for pb in PLAYBOOKS + (CONTROL,):
                if pb == CONTROL and ev:
                    continue
                s = self.stats(now, ev, pb)
                if s["n"] < 5:
                    continue
                what = ev.replace('_', ' ') if ev else "any news"
                ci = f", 95% range {s['lo']:+.2f}…{s['hi']:+.2f}" if s["lo"] is not None else ""
                text = (f"{pb} after {what}: {s['mean']:+.2f}% per trade after costs{ci}; "
                        f"wins {s['win_rate']*100:.0f}% (n={s['n']})")
                if pb == CONTROL:
                    text = f"Luck baseline (random direction): {s['mean']:+.2f}% per trade{ci} (n={s['n']})"
                conf = min(1.0, s["n_eff"] / 40) * min(1.0, abs(s["t"] or 0) / 3 + 0.2)
                self._upsert(f"belief:{ev or '*'}:{pb}", "BELIEF", text, s, conf, now)

        # 2. Pattern: how far stocks really move vs the prior guess
        for ev in events:
            m, n = self.learned_impulse(now, ev)
            if m is None or n < 3:
                continue
            prior = PRIOR_MOVE.get(ev, 1.0)
            text = (f"After '{ev.replace('_', ' ')}' headlines, a typical stock moved {m:+.2f}% vs the market "
                    f"(in the news' direction, within 30 min), against a prior guess of {prior:.1f}% (n={n}).")
            self._upsert(f"pattern:{ev}", "PATTERN", text, {"learned": m, "prior": prior, "n": n},
                         min(1.0, n / 20), now)

        # 3. Procedural tuning, then 4. the proof gate
        notes += self._tune(now)
        notes += self.update_cells(now)
        if not quiet:
            for t in notes:
                self.store.log("REFLECTION", t, now)
            if not notes:
                self.store.log("REFLECTION", f"Reviewed {self.resolved_count()} episodes; "
                                             f"nothing new proven or disproven.", now)
        return notes

    def _score(self, rows: list[dict], now: float) -> float | None:
        if len(rows) < self.cfg["min_samples_for_tuning"]:
            return None
        w = [self._weight(r["exit_ts"], now) for r in rows]
        mean = sum(wi * r["ret_pct"] for wi, r in zip(w, rows)) / sum(w)
        return mean * math.sqrt(len(rows))      # favour choices backed by more data

    def _tune(self, now: float) -> list[str]:
        notes = []
        ride = [r for r in self._resolved("AND playbook='RIDE' AND tag='first_sight'") if r["ratio"] is not None]
        mi = self.param("ride_min_impulse_sigma")
        ride = [r for r in ride if abs(r["impulse_sigma"] or 0) >= mi]
        notes += self._nudge("ride_max_ratio", [(self._score([r for r in ride if r["ratio"] < t], now), t)
                                                for t in RIDE_GRID], now, "RIDE")
        mm = self.param("fade_min_move_sigma")
        scored = [(self._score([r for r in self._resolved("AND playbook='FADE' AND tag=?", (f"cross_{lv}",))
                                if abs(r["move_sigma"] or 0) >= mm], now), lv) for lv in FADE_LEVELS]
        notes += self._nudge("fade_min_ratio", scored, now, "FADE")
        return notes

    def _nudge(self, key: str, scored: list, now: float, pb: str) -> list[str]:
        scored = [x for x in scored if x[0] is not None]
        if not scored:
            return []
        _best_score, best_t = max(scored)
        old = self.param(key)
        new = round(0.7 * old + 0.3 * best_t, 3)    # move part-way: one lucky day shouldn't rewrite the rules
        if abs(new - old) < 0.02:
            return []
        self.set_param(key, new, now, f"reflection: {pb} history did best at {best_t}")
        return [f"Tuned {key} {old:.2f} → {new:.2f} ({pb} history did best at {best_t})."]

    def _upsert(self, key: str, kind: str, text: str, stats: dict, conf: float, now: float) -> None:
        self.store.execute(
            "INSERT INTO beliefs(key,kind,text,stats,confidence,updated_ts) VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET kind=excluded.kind, text=excluded.text, stats=excluded.stats, "
            "confidence=excluded.confidence, updated_ts=excluded.updated_ts",
            (key, kind, text, json.dumps(stats), round(conf, 3), now))
