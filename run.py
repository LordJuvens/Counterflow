"""Counterflow launcher (this is also the entry point of Counterflow.exe).

    Counterflow.exe / python run.py   start the agent in its own window
    python run.py --browser          use your browser instead of the app window
    python run.py --verify           audit the ledger: replay every fill from the $5 deposit
    python run.py --reset            archive the current run and start fresh with $5
    python run.py --once             run a single cycle and print what happened (debugging)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser

if not getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from counterflow import config  # noqa: E402


def _setup_logging() -> None:
    """A windowed exe has no console, so send output to data/counterflow.log."""
    os.makedirs(config.DATA_DIR, exist_ok=True)
    if config.FROZEN or sys.stdout is None:
        log = open(os.path.join(config.DATA_DIR, "counterflow.log"), "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log
    print(f"\n=== Counterflow start {time.strftime('%Y-%m-%d %H:%M:%S')} ===")


def _already_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/ping", timeout=1.5) as r:
            return json.loads(r.read()).get("app") == "counterflow"
    except Exception:
        return False


def _open_window(url: str, on_closed) -> bool:
    """Native app window via pywebview. Returns False if it isn't available."""
    try:
        import webview
    except Exception:
        return False
    try:
        win = webview.create_window("Counterflow", url, width=1380, height=920, min_size=(420, 600),
                                    confirm_close=True, text_select=True)
        win.events.closed += on_closed
        webview.start()
        return True
    except Exception:
        traceback.print_exc()
        return False


def build(cfg: dict):
    from counterflow.db import open_store
    from counterflow.engine import Engine
    from counterflow.llm import LLMReader
    from counterflow.market import YahooProvider
    from counterflow.news import NewsCollector
    store = open_store(config.DB_PATH)
    llm = LLMReader(cfg["llm"])
    return Engine(cfg, store, YahooProvider(), NewsCollector(cfg["watchlist"]), llm)


def run_app(cfg: dict, browser: bool) -> None:
    from counterflow.bench import Benchmark
    from counterflow.server import serve
    from counterflow.warmstart import WarmStart

    url = f"http://{cfg['ui_host']}:{cfg['ui_port']}"
    if _already_running(url):              # second launch: just show the running one
        if browser or not _open_window(url, lambda: None):
            webbrowser.open(url)
        return

    engine = build(cfg)
    stop = threading.Event()
    bench = Benchmark(cfg["llm"], engine.store)
    warm = WarmStart(cfg, engine.store, llm=engine.llm)
    httpd = serve(engine, cfg["ui_host"], cfg["ui_port"], bench, on_shutdown=lambda: stop.set(), warm=warm)
    threading.Thread(target=engine.run_forever, args=(stop,), daemon=True).start()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"Dashboard: {url} | headline reader: {engine.status['llm']}")

    def shutdown_watch():
        stop.wait()
        try:
            import webview
            for w in list(webview.windows):
                w.destroy()
        except Exception:
            pass
    threading.Thread(target=shutdown_watch, daemon=True).start()

    windowed = False if browser else _open_window(url, lambda: stop.set())
    if not windowed:
        webbrowser.open(url)
        print("Running in your browser. Use the Stop button on the dashboard (or Ctrl+C here) to quit.")
        try:
            while not stop.wait(1):
                pass
        except KeyboardInterrupt:
            pass
    stop.set()
    httpd.shutdown()
    print("Stopped. The run resumes where it left off next time.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Counterflow paper-trading agent")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--browser", action="store_true")
    args = ap.parse_args()
    _setup_logging()
    cfg = config.load()

    if args.reset:
        if os.path.exists(config.DB_PATH):
            stamp = time.strftime("%Y%m%d-%H%M%S")
            dest = os.path.join(config.DATA_DIR, f"archive-{stamp}.db")
            for ext in ("", "-wal", "-shm"):
                if os.path.exists(config.DB_PATH + ext):
                    shutil.move(config.DB_PATH + ext, dest + ext)
            print(f"Archived old run to {dest}. Next start begins with ${cfg['starting_cash']:.2f}.")
        else:
            print("Nothing to reset.")
        return

    if args.verify:
        engine = build(cfg)
        engine.broker.ensure_deposit(time.time())
        v = engine.broker.verify()
        print("LEDGER OK" if v["ok"] else "LEDGER FAILED")
        print(f"  entries: {v['entries']}  fills: {v['fills']}  cash replayed: ${v['cash']:.6f}  head: {v['head']}")
        for p in v["problems"]:
            print("  !", p)
        return

    if args.once:
        engine = build(cfg)
        engine.start()
        engine.tick()
        s = engine.session
        print(f"market open: {s.is_open} ({s.source})  headline reader: {engine.status['llm']}")
        print(f"news stored: {engine.store.one('SELECT COUNT(*) c FROM news')['c']}  "
              f"signals: {engine.store.one('SELECT COUNT(*) c FROM signals')['c']}")
        for k, v in {**engine.status['feed_errors'], **engine.status['errors']}.items():
            print(f"  ! {k}: {v}")
        return

    try:
        run_app(cfg, args.browser)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
