"""Offline tests. Run:  python -m unittest discover tests  (from the project root)."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from counterflow import algo_model, config, market  # noqa: E402
from counterflow.broker import OrderRejected, PaperBroker  # noqa: E402
from counterflow.db import Store  # noqa: E402
from counterflow.engine import Engine  # noqa: E402
from counterflow.news import parse_feed  # noqa: E402
from fakes import DAY_CLOSE, DAY_OPEN, Clock, FakeNews, FakeProvider  # noqa: E402

BASES = {"SPY": 600.0, "QQQ": 520.0, "NVDA": 180.0, "AAPL": 230.0, "MSFT": 500.0, "TSLA": 300.0}


def cfg(**over):
    c = config.load(path="__none__")
    c.update(over)
    return c


class TestBroker(unittest.TestCase):
    def setUp(self):
        self.clock = Clock(DAY_OPEN + 3600)
        self.store = Store(":memory:")
        self.prov = FakeProvider(self.clock, BASES)
        self.open = True
        self.br = PaperBroker(self.store, self.prov, cfg(), lambda now: self.open)
        self.br.ensure_deposit(self.clock())

    def test_single_deposit(self):
        self.br.ensure_deposit(self.clock())
        self.assertAlmostEqual(self.br.cash(), 5.0)
        self.assertTrue(self.br.verify()["ok"])

    def test_round_trip_costs_money(self):
        q = 2.0 / BASES["NVDA"]
        self.br.place_order("NVDA", q, self.clock())
        self.br.place_order("NVDA", -q, self.clock())
        self.assertLess(self.br.cash(), 5.0)          # spread + slippage both ways
        self.assertGreater(self.br.cash(), 4.99)
        self.assertEqual(self.br.positions(), {})
        self.assertTrue(self.br.verify()["ok"])

    def test_cannot_overspend_or_trade_closed(self):
        with self.assertRaises(OrderRejected):
            self.br.place_order("NVDA", 10 / BASES["NVDA"], self.clock())
        with self.assertRaises(OrderRejected):
            self.br.place_order("NVDA", 0.2 / BASES["NVDA"], self.clock())   # below $1 minimum
        self.open = False
        with self.assertRaises(OrderRejected):
            self.br.place_order("NVDA", 2 / BASES["NVDA"], self.clock())

    def test_short_respects_exposure(self):
        self.br.place_order("TSLA", -2.0 / BASES["TSLA"], self.clock())
        self.assertGreater(self.br.cash(), 6.9)
        with self.assertRaises(OrderRejected):
            self.br.place_order("NVDA", -4.0 / BASES["NVDA"], self.clock())   # gross would exceed 1x equity

    def test_tampering_is_detected(self):
        self.br.place_order("NVDA", 2.0 / BASES["NVDA"], self.clock())
        self.store.execute("UPDATE ledger SET cash_delta=cash_delta+100 WHERE kind='FILL'")
        v = self.br.verify()
        self.assertFalse(v["ok"])
        self.store.execute("UPDATE ledger SET cash_delta=cash_delta-100 WHERE kind='FILL'")
        self.br._append(self.clock(), "DEPOSIT", None, 0, 0, 50, {}, None)   # sneaky top-up
        self.assertFalse(self.br.verify()["ok"])


class TestClassifier(unittest.TestCase):
    def c(self, t, hint=None):
        return algo_model.classify_rules(t, hint)

    def test_events(self):
        cases = {
            "Nvidia shares jump after Morgan Stanley upgrade": ("upgrade", +1, "NVDA"),
            "Apple beats on revenue and EPS, iPhone sales top estimates": ("earnings_beat", +1, "AAPL"),
            "Tesla cuts full-year delivery outlook": ("guidance_cut", -1, "TSLA"),
            "Microsoft downgraded to neutral at Goldman": ("downgrade", -1, "MSFT"),
            "U.S. weighs new chip export curbs on China": ("export_curbs", -1, "NVDA"),
            "Inflation runs hotter than expected in September": ("macro_hot", -1, "SPY"),
            "Netflix stock plunges as subscriber growth stalls": ("move_down", -1, "NFLX"),
        }
        for title, (ev, d, sym) in cases.items():
            r = self.c(title)
            self.assertEqual(r.event_type, ev, title)
            self.assertEqual(r.direction, d, title)
            self.assertIn(sym, r.tickers, title)

    def test_ignores_opinion(self):
        for t in ("Is Nvidia stock a buy right now?", "3 Top AI Stocks to Buy in October",
                  "Why Apple shares could double"):
            self.assertIsNone(self.c(t).event_type, t)

    def test_acquisition_roles(self):
        r = self.c("Microsoft to acquire Adobe in $90 billion deal")
        self.assertEqual(r.roles.get("MSFT"), "acquirer")
        self.assertEqual(r.roles.get("ADBE"), "target")
        self.assertLess(algo_model.predicted_impulse("acquisition", 1, 1, "acquirer"), 0)
        self.assertGreater(algo_model.predicted_impulse("acquisition", 1, 1, "target"), 5)

    def test_no_false_ticker_inside_words(self):
        self.assertNotIn("META", algo_model.find_tickers("Metaverse hype fades"))
        self.assertNotIn("F", algo_model.find_tickers("Investors can't afford to wait"))


class TestMarket(unittest.TestCase):
    def test_dst(self):
        summer = dt.datetime(2026, 7, 1, 15, tzinfo=dt.timezone.utc).timestamp()
        winter = dt.datetime(2026, 12, 1, 15, tzinfo=dt.timezone.utc).timestamp()
        self.assertEqual(market.eastern_offset_hours(summer), -4)
        self.assertEqual(market.eastern_offset_hours(winter), -5)

    def test_calendar(self):
        sat = dt.datetime(2026, 10, 10, 15, tzinfo=dt.timezone.utc).timestamp()
        self.assertIsNone(market.session_for_day(sat))
        nxt = market.next_open(sat)
        self.assertEqual(dt.datetime.fromtimestamp(nxt, dt.timezone.utc),
                         dt.datetime(2026, 10, 12, 13, 30, tzinfo=dt.timezone.utc))
        thanks = dt.datetime(2026, 11, 26, 16, tzinfo=dt.timezone.utc).timestamp()
        self.assertIsNone(market.session_for_day(thanks))

    def test_parse_yahoo_chart(self):
        payload = {"chart": {"error": None, "result": [{
            "meta": {"regularMarketPrice": 101.0, "regularMarketTime": 1000,
                     "currentTradingPeriod": {"regular": {"start": 500, "end": 2000}}},
            "timestamp": [100, 200, 500, 560], "indicators": {"quote": [{"close": [98, 99, 100, None]}]}}]}}
        c = market.parse_chart("X", payload, 1000)
        self.assertEqual(c.prev_close, 99)
        self.assertEqual(c.price_at(520), 100)
        self.assertEqual(c.price_at(300), 99)

    def test_parse_rss(self):
        xml = b"""<rss><channel><item><title>Nvidia beats estimates &amp; raises outlook</title>
        <link>http://x</link><pubDate>Thu, 08 Oct 2026 14:00:00 GMT</pubDate></item></channel></rss>"""
        h = parse_feed(xml, "t", 2e9)
        self.assertEqual(h[0].title, "Nvidia beats estimates & raises outlook")
        self.assertEqual(h[0].ts_pub, dt.datetime(2026, 10, 8, 14, tzinfo=dt.timezone.utc).timestamp())


class TestReplayDay(unittest.TestCase):
    """A whole simulated session: news hits, the fake market reacts, the agent decides."""

    def run_day(self, seed=7, reflect_every=6, **over):
        clock = Clock(DAY_OPEN - 1800)
        t = lambda h, m: dt.datetime(2026, 10, 8, h, m, tzinfo=dt.timezone.utc).timestamp()
        shocks = {
            # Upgrade: algos overshoot +3.5% in 2 min, then give back 60% over an hour → FADE should win
            "NVDA": [(t(14, 0), 3.5, 2, 0.6, 60)],
            # Earnings beat: tiny initial pop, then slow drift up 3% → RIDE should win
            "AAPL": [(t(15, 0), 3.0, 90, 0.0, 1)],
            # Downgrade: sharp -4% overshoot, half reverts
            "MSFT": [(t(16, 0), -4.0, 3, 0.5, 45)],
        }
        prov = FakeProvider(clock, BASES, shocks, seed=seed)
        news = FakeNews(clock, [
            (t(13, 0), "Tesla cuts delivery outlook as demand cools", None),   # pre-market → judged on gap
            (t(14, 0), "Nvidia upgraded to buy at Morgan Stanley", None),
            (t(15, 0), "Apple beats estimates on record iPhone revenue", None),
            (t(16, 0), "Microsoft downgraded at Goldman on cloud slowdown", None),
            (t(17, 0), "Is Nvidia a buy before earnings?", None),
        ])
        c = cfg(reflect_every_episodes=reflect_every, min_samples_for_tuning=2,
                news_interval_sec=120, max_positions=3, **over)
        store = Store(":memory:")
        eng = Engine(c, store, prov, news, None, clock=clock, rng=random.Random(seed))
        eng.start()
        while clock.t < DAY_CLOSE + 3600:
            eng.tick()
            clock.t += 60
        return eng

    def test_day(self):
        eng = self.run_day()
        st = eng.store
        self.assertEqual(st.one("SELECT COUNT(*) c FROM news")["c"], 5)
        sigs = st.query("SELECT * FROM signals")
        self.assertGreaterEqual(len(sigs), 4)                 # opinion headline produced no signal
        self.assertTrue(all(s["status"] != "PENDING" for s in sigs))
        self.assertFalse(st.query("SELECT * FROM trades WHERE status='OPEN'"))   # flat after close
        self.assertEqual(eng.broker.positions(), {})
        v = eng.broker.verify()
        self.assertTrue(v["ok"], v["problems"])
        done = st.one("SELECT COUNT(*) c FROM episodes WHERE status='DONE'")["c"]
        self.assertGreaterEqual(done, 6)                      # ghosts + real were scored
        self.assertTrue(st.query("SELECT * FROM journal WHERE kind='REFLECTION'"))
        self.assertTrue(st.query("SELECT * FROM equity"))
        # The FADE ghost on the NVDA overshoot should have made money
        nv = st.query("SELECT * FROM episodes WHERE symbol='NVDA' AND playbook='FADE' AND tag='cross_1.5' AND status='DONE'")
        self.assertTrue(nv and nv[0]["ret_pct"] > 0, nv)
        ap = st.query("SELECT * FROM episodes WHERE symbol='AAPL' AND playbook='RIDE' AND tag='first_sight' AND status='DONE'")
        self.assertTrue(ap and ap[0]["ret_pct"] > 0, ap)

    def test_real_trading_path(self):
        # With the proof gate off, the agent must open, manage and close real (paper) positions,
        # keep the ledger valid, and flatten everything except multi-day DRIFT holds at the close.
        eng = self.run_day(seed=8, real_money_requires_proof=False)
        st = eng.store
        trades = st.query("SELECT * FROM trades")
        self.assertTrue(trades, "expected some trades with the gate off")
        still_open = st.query("SELECT * FROM trades WHERE status='OPEN'")
        self.assertTrue(all(t["playbook"] == "DRIFT" for t in still_open), still_open)
        v = eng.broker.verify()
        self.assertTrue(v["ok"], v["problems"])
        for t in st.query("SELECT * FROM trades WHERE status='CLOSED'"):
            ep = st.one("SELECT * FROM episodes WHERE signal_id=? AND playbook=? AND real=1", (t["signal_id"], t["playbook"]))
            self.assertEqual(ep["status"], "DONE")

    def test_gate_blocks_real_money_by_default(self):
        eng = self.run_day(seed=8)
        self.assertFalse(eng.store.query("SELECT * FROM trades"))
        self.assertAlmostEqual(eng.broker.cash(), 5.0)
        self.assertTrue(eng.store.query("SELECT * FROM episodes WHERE playbook='PLACEBO'"))

    def test_dashboard_state_builds(self):
        from counterflow.server import build_state
        eng = self.run_day()
        s = build_state(eng)
        json.dumps(s, default=str)
        self.assertIn("equity", s)
        self.assertTrue(s["verify"]["ok"])


if __name__ == "__main__":
    unittest.main()


class TestWarmStart(unittest.TestCase):
    """The full warm-start pipeline against fake Google News + Yahoo: headlines → prices → replay."""

    def test_pipeline(self):
        from fakes import FakeWeb
        from counterflow.warmstart import WarmStart, recent_trading_days
        now = dt.datetime(2026, 10, 9, 18, 0, tzinfo=dt.timezone.utc).timestamp()
        web = FakeWeb(
            shocks={"NVDA": (14, 0, 3.0, 0.6), "MSFT": (15, 0, -2.5, 0.5)},
            headlines={"Nvidia stock": [(14, 0, "Nvidia shares jump after Morgan Stanley upgrade")],
                       "upgrade OR downgrade": [(15, 0, "Microsoft downgraded at Goldman on cloud slowdown")],
                       "Apple stock": [(16, 0, "Is Apple a buy before its event?")]})
        web.now = now
        days = recent_trading_days(now, 4)
        self.assertEqual(days, ["2026-10-05", "2026-10-06", "2026-10-07", "2026-10-08"])
        store = Store(":memory:")
        c = cfg(warmstart_days=4, warmstart_lag_minutes=10)
        ws = WarmStart(c, store, fetch=web, clock=lambda: now, sleep=lambda s: None)
        summary = ws.run()
        self.assertEqual(summary["days"], 4)
        self.assertGreaterEqual(summary["headlines"], 8)
        sigs = store.query("SELECT * FROM signals")
        self.assertTrue(sigs and all(s["origin"] == "history" for s in sigs))
        self.assertEqual({s["symbol"] for s in sigs}, {"NVDA", "MSFT"})      # the opinion piece made no signal
        eps = store.query("SELECT * FROM episodes WHERE status='DONE'")
        self.assertGreater(len(eps), 10)
        self.assertTrue(all(e["origin"] == "history" and not e["real"] for e in eps))
        pbs = {e["playbook"] for e in eps}
        self.assertTrue({"RIDE", "FADE", "PLACEBO"} <= pbs, pbs)
        # No lookahead: every scored exit happens after its entry
        self.assertTrue(all(e["exit_ts"] > e["entry_ts"] for e in eps))
        self.assertFalse(store.query("SELECT * FROM ledger"))                 # replay never touches money
        self.assertFalse(store.kv_get("replay_running"))
        self.assertTrue(store.query("SELECT * FROM cells"))


class TestProofGate(unittest.TestCase):
    def _store_with(self, rets, playbook="FADE", origin="history", start=1e9):
        from counterflow.memory import Memory
        store = Store(":memory:")
        c = cfg(discovery_min_n=20, discovery_min_t=1.5, confirm_n=10, promote_min_t=2.0)
        m = Memory(store, c)
        lv = m.fade_level()
        store.execute("INSERT INTO news(guid,ts_pub,ts_seen,title) VALUES('g',0,0,'t')")
        for i, r in enumerate(rets):
            store.execute("INSERT INTO signals(news_id,symbol,event_type,created_ts) VALUES(1,'X','downgrade',0)")
            store.execute(
                "INSERT INTO episodes(signal_id,symbol,event_type,playbook,tag,direction,entry_ts,entry_price,"
                "ratio,impulse_sigma,move_sigma,origin,status,exit_ts,ret_pct) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,'DONE',?,?)",
                (i + 1, "X", "downgrade", playbook, f"cross_{lv}", -1, start + i * 600, 100, 2.0, -3, -3, origin,
                 start + i * 600 + 300, r))
        return store, m, c

    def test_lifecycle(self):
        rnd = random.Random(1)
        good = [0.4 + rnd.gauss(0, 0.5) for _ in range(30)]
        store, m, c = self._store_with(good)
        now = 1e9 + 40 * 600
        notes = m.update_cells(now)
        self.assertEqual(m.cell("*", "FADE")["status"], "TESTING", notes)
        ok, why, _ = m.gate("downgrade", "FADE")
        self.assertFalse(ok)                                   # history alone never unlocks money
        self.assertIn("fresh data", why)
        # Fresh live episodes that keep winning → promoted
        for i in range(12):
            sid = store.execute("INSERT INTO signals(news_id,symbol,event_type,created_ts) VALUES(1,'X','downgrade',0)").lastrowid
            store.execute(
                "INSERT INTO episodes(signal_id,symbol,event_type,playbook,tag,direction,entry_ts,entry_price,ratio,"
                "impulse_sigma,move_sigma,origin,status,exit_ts,ret_pct) VALUES(?,?,?,?,?,?,?,?,?,?,?,'live','DONE',?,?)",
                (sid, "X", "downgrade", "FADE", f"cross_{m.fade_level()}", -1, now + 100 + i, 100, 2.0, -3, -3,
                 now + 400 + i, 0.5 + rnd.gauss(0, 0.3)))
        m.update_cells(now + 10_000)
        self.assertEqual(m.cell("*", "FADE")["status"], "PROMOTED")
        ok, why, strength = m.gate("downgrade", "FADE")
        self.assertTrue(ok, why)
        self.assertGreaterEqual(strength, 2.0)

    def test_noise_is_not_promoted(self):
        rnd = random.Random(7)
        noise = [rnd.gauss(-0.1, 0.8) for _ in range(60)]
        store, m, c = self._store_with(noise)
        m.update_cells(1e9 + 70 * 600)
        self.assertIn(m.cell("*", "FADE")["status"], ("NO_EDGE", "COLLECTING"))
        self.assertFalse(m.gate("downgrade", "FADE")[0])

    def test_failed_confirmation_is_rejected(self):
        rnd = random.Random(2)
        store, m, c = self._store_with([0.5 + rnd.gauss(0, 0.4) for _ in range(25)])
        now = 1e9 + 30 * 600
        m.update_cells(now)
        self.assertEqual(m.cell("*", "FADE")["status"], "TESTING")
        for i in range(10):
            sid = store.execute("INSERT INTO signals(news_id,symbol,event_type,created_ts) VALUES(1,'X','downgrade',0)").lastrowid
            store.execute(
                "INSERT INTO episodes(signal_id,symbol,event_type,playbook,tag,direction,entry_ts,entry_price,ratio,"
                "impulse_sigma,move_sigma,origin,status,exit_ts,ret_pct) VALUES(?,?,?,?,?,?,?,?,?,?,?,'live','DONE',?,?)",
                (sid, "X", "downgrade", "FADE", f"cross_{m.fade_level()}", -1, now + 100 + i, 100, 2.0, -3, -3,
                 now + 400 + i, -0.6 + rnd.gauss(0, 0.3)))
        notes = m.update_cells(now + 10_000)
        self.assertEqual(m.cell("*", "FADE")["status"], "NO_EDGE")
        self.assertTrue(any("Rejected" in n for n in notes))
        self.assertTrue(store.query("SELECT * FROM beliefs WHERE kind='CONTRADICTION'"))


class TestSubjects(unittest.TestCase):
    """Real headlines from the first live run that the old parser got wrong."""

    def test_mentions_are_not_subjects(self):
        c = algo_model.classify_rules
        self.assertEqual(c("Nepra Foods Launches Flagship PROPASTA Brand on Amazon").tickers, [])
        self.assertEqual(c("Delta Air Lines Slashes Outlook Amid Fuel Prices; Starlink Spat Grows", "AMZN").tickers, [])
        self.assertIsNone(c("North Carolina woman loses $22,500 after fake Microsoft pop-up let scammers "
                            "gain access to her bank accounts").event_type)
        r = c("SpaceX deal to acquire spectrum license hammers shares of AT&T, Verizon and T-Mobile")
        self.assertEqual((r.event_type, r.direction), ("move_down", -1))
        self.assertEqual(r.roles, {})
        self.assertEqual(c("Cboe Global double upgraded at Morgan Stanley; Gemini Space Station downgraded").tickers, [])
        self.assertIsNone(c("1 Growth Stock Down 36% in 2026 to Buy and Hold").event_type)
        self.assertIsNone(c("Microsoft (MSFT): Accelerating Azure Revenue Growth Drives Quarterly Gains").event_type)
        self.assertEqual(c("Apple Drops 3% on Reported iPhone 18 Pro Component Order Cuts; Skyworks Slips, "
                           "Qualcomm Treads Water").tickers, ["AAPL"])

    def test_sigma(self):
        bars = [(1000 + 60 * i, 100 * (1.001 if i % 2 else 0.999)) for i in range(400)]
        ch = market.Chart("X", 100, 0, 100, None, None, bars)
        s = ch.sigma30(1000 + 60 * 400)
        self.assertAlmostEqual(s, 0.2 * math.sqrt(30) * 100 / 100, delta=0.15)
        self.assertIsNone(ch.sigma30(1000 + 60 * 30))     # too little history
