# Counterflow

A paper-trading agent that tries to **predict what automated news-traders will do**, then either gets in ahead of them or bets against their overshoot. It uses real prices and real headlines, starts with $5, and keeps a hash-chained ledger, so the balance can only change through fills that actually happened.

## Run it

**First time:** double-click **`build.bat`**. It sets up a private Python environment, builds `Counterflow.exe` in this folder, and puts a **Counterflow** shortcut on your Desktop and in the Start menu. This takes a few minutes, once.

**After that:** use the Desktop shortcut. Counterflow opens in its own window. Closing the window, or pressing **Stop**, ends the run; the next start picks up where it left off. Launching it again while it's already running just reopens the window. All data stays in `data\` next to the exe.

Re-run `build.bat` after changing the code. Without building, `start.bat` runs it from source in the same way.

- `verify.bat` replays the entire ledger from the $5 deposit and reports whether every number checks out.
- `python run.py --once` runs one cycle and prints any feed errors. A crash in the exe is logged to `data\counterflow.log`.
- `python run.py --reset` archives the current run into `data\` and starts fresh with $5.

## Picking the Ollama model

The **Headline reader** panel at the bottom of the dashboard has a **Test my models** button. Every model installed in Ollama labels about 40 headlines with known answers, and **Use** switches the live reader to whichever you pick. The test includes tricky headlines (paraphrases, negations, good news that sounds bad, companies that are only *mentioned*) and one prompt-injection attempt. The keyword rules run alongside as the baseline to beat.

## First thing to do: learn from history

The **Is there an edge?** panel has a **Learn from the last 18 trading days** button. It downloads the real headlines (Google News) and minute prices (Yahoo) for those days, then replays the market minute by minute through the normal engine. That takes a few minutes, mostly downloading.

The replay is strict. The agent sees each headline only 10 minutes after publication, which is the delay measured live. It sees prices only up to the replay clock, and outcomes play out bar by bar. History never touches the ledger and only counts as *discovery*: anything it finds still has to prove itself on fresh live data (see the proof gate below).

## The idea

```
headline ──► shadow-algo model ──► "algos will push NVDA +1.1%"  (scaled to NVDA's own volatility)
                                          │
          live price since the headline ──┤
                                          ▼
    first look: moved < 0.5× of that?           ──► RIDE   (get in before the flow; rarely possible on free feeds)
    any time:   moved > 1.5× of that?           ──► FADE   (bet the overshoot snaps back)
    after 30 min: clear reaction to earnings /
                  analyst news?                 ──► DRIFT  (hold up to 3 days in the reaction's direction)
    every signal, random direction              ──► PLACEBO (the luck baseline)
                                          │
              proof gate: is this setup proven on fresh data?  no → ghost only · yes → real money
```

**The shadow algo** (`algo_model.py`) imitates a simple news-trading bot: tag the company the headline is about (not every company it mentions), tag the event type, and look up how far that kind of news usually moves a stock. Memory replaces those starting guesses with observed moves. Everything is measured against each stock's own volatility: a 2% move is noise for Tesla and huge for Coca-Cola. That includes the predicted move, the overshoot threshold, and the take-profit and stop-loss.

**What the first live run showed:** the free feeds deliver headlines at best 7–12 minutes after publication, often 30+. The real algos react within a second, so RIDE almost never has room. FADE and DRIFT are the realistic bets. The Raw news tab shows each feed's measured delay.

## The proof gate (why $5 stays $5 until something works)

Ghost trades explore for free, so real money doesn't have to. A setup is a playbook, overall or for one kind of news. It earns real money in three steps:

1. **Discovery:** 20+ episodes with an average after costs clearly above zero (t ≥ 1.5). It becomes a hypothesis and is marked TESTING.
2. **Fresh-data test:** it must stay profitable on the next 10 *live* episodes it has never seen. Those episodes can't come from history, and can't be from before the hypothesis was formed. Pass → PROMOTED. Fail → rejected and logged as a contradiction ("probably luck").
3. **Keep earning:** a promoted setup that starts losing gets demoted again, and real money is pulled.

The **PLACEBO** row trades a random direction on the same headlines. Its average should sit near the cost of trading (about −0.1%). A playbook that can't beat it has no edge.

## Memory (MIND-style)

| Layer | What it holds |
|---|---|
| **Episodic** | Every signal, scored for every playbook: real trades, ghost trades and history-replay trades, each tagged with where it came from. FADE ghosts are recorded each time a move first crosses 1.1×, 1.3×, 1.5×, 2×… the predicted impulse, so reflection can compare "fade early" with "fade late". |
| **Semantic** | Beliefs such as "FADE after downgrades: +0.31% per trade after costs, 95% range −0.05…+0.67 (n=42)". Evidence decays with a 30-day half-life. |
| **Pattern** | How far stocks *actually* move after each event type, normalised for volatility. This feeds back into the shadow-algo predictions. |
| **Contradiction** | Hypotheses that failed their fresh-data test or stopped working. |
| **Procedural** | The entry thresholds. Every 20 resolved episodes, reflection re-tests them and moves each one 30% toward whatever would have paid best. |

## Why the money can't be faked

- The agent can only call `place_order(symbol, qty)`. The **broker** (`broker.py`) fetches the live quote itself, applies 5 bps of spread and slippage per side, and checks cash, the $1 minimum, market hours and quote freshness.
- Every fill is written to an append-only ledger together with the quote it used. Each row is hashed together with the one before it.
- `verify` replays the whole chain. It fails on any edited row, any fill priced off its quote, any fee that adds money, or any second deposit.
- The LLM (if used) has no tools. It reads one headline and returns a JSON label that the code validates.

## Realism notes

- **$5 is tiny.** Real brokers allow fractional shares from about $1, which is modelled here. Fees are modelled as spread and slippage.
- **Short selling** (FADE on a spike, DRIFT after bad news) is allowed in config, with no leverage and a daily borrow fee. Few real brokers let a $5 account short fractional shares. Set `"allow_short": false` for strict realism.
- RIDE and FADE close before the bell. DRIFT holds overnight for up to 3 sessions, so it carries gap risk.
- Upgrading from the first version archives the old database as `data/archive-v1-….db` and starts a fresh $5 run, because its data was read with the old, buggy headline parser.
- Yahoo's data is unofficial and can change. If prices stop arriving, `run.py --once` will show the error.

## Tweaking

Copy `config.example.json` to `config.json` and change what you like. Every setting and its default is listed in `counterflow/config.py`. Tests: `python -m unittest discover tests`.

## Next steps (batch 2 and 3)

- Mid-cap universe: news spreads more slowly where fewer professionals are watching.
- Primary news sources: press-release wires and SEC 8-K filings, with per-feed delay tracking deciding which to trust.
- Volume as evidence that the algo flow has (or hasn't) arrived.
- The "misread" signal: when the keyword rules and the LLM disagree about a headline, keyword-driven bots probably push the wrong way. Fade that.
- MIND-style recall of similar past headlines (embeddings), and keeping the PC awake during market hours.
