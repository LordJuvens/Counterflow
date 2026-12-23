"""The "shadow algo": a model of how a typical automated news-trader reacts.

Most simple news-algos read a headline, tag the company and event type, look
up how that kind of event usually moves a stock, and fire. This module does
the same, which lets us predict their impulse.

    impulse = learned_or_prior_move(event_type) x intensity x direction

The prior moves below are rough starting guesses. Memory replaces them with
moves actually observed after each event type (see memory.learned_impulse).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── Universe: tickers we can trade, with the names headlines use ─────────
UNIVERSE: dict[str, list[str]] = {
    "NVDA": ["nvidia"], "AAPL": ["apple", "iphone"], "MSFT": ["microsoft"],
    "AMZN": ["amazon", "aws"], "GOOGL": ["alphabet", "google"], "META": ["meta platforms", "meta", "facebook", "instagram"],
    "TSLA": ["tesla"], "AMD": ["amd", "advanced micro devices"], "AVGO": ["broadcom"],
    "NFLX": ["netflix"], "JPM": ["jpmorgan", "jp morgan"], "INTC": ["intel"],
    "QCOM": ["qualcomm"], "MU": ["micron"], "TSM": ["tsmc", "taiwan semiconductor"],
    "ARM": ["arm holdings"], "SMCI": ["super micro", "supermicro"], "ORCL": ["oracle"],
    "CRM": ["salesforce"], "ADBE": ["adobe"], "PLTR": ["palantir"], "SNOW": ["snowflake"],
    "UBER": ["uber"], "ABNB": ["airbnb"], "SHOP": ["shopify"], "PYPL": ["paypal"],
    "COIN": ["coinbase"], "MSTR": ["microstrategy", "strategy inc"], "DIS": ["disney"],
    "BA": ["boeing"], "LMT": ["lockheed"], "GE": ["general electric", "ge aerospace"],
    "CAT": ["caterpillar"], "XOM": ["exxon"], "CVX": ["chevron"], "WMT": ["walmart"],
    "COST": ["costco"], "TGT": ["target corp"], "HD": ["home depot"], "NKE": ["nike"],
    "SBUX": ["starbucks"], "MCD": ["mcdonald"], "KO": ["coca-cola", "coca cola"],
    "PEP": ["pepsico"], "PFE": ["pfizer"], "MRNA": ["moderna"], "LLY": ["eli lilly", "lilly"],
    "NVO": ["novo nordisk"], "JNJ": ["johnson & johnson", "j&j"], "UNH": ["unitedhealth"],
    "GS": ["goldman sachs", "goldman"], "MS": ["morgan stanley"], "BAC": ["bank of america"],
    "WFC": ["wells fargo"], "C": ["citigroup", "citi "], "V": ["visa"], "MA": ["mastercard"],
    "F": ["ford motor", "ford"], "GM": ["general motors"], "RIVN": ["rivian"],
    "T": ["at&t"], "VZ": ["verizon"], "IBM": ["ibm"], "CSCO": ["cisco"],
    "SPY": ["s&p 500", "wall street", "stocks", "dow"], "QQQ": ["nasdaq composite", "nasdaq 100", "tech stocks"],
}
INDEX_ETFS = {"SPY", "QQQ"}
BANKS = {"GS", "MS", "JPM", "BAC", "C", "WFC"}   # often the analyst, not the subject
ANALYST_EVENTS = {"upgrade", "downgrade", "pt_raise", "pt_cut"}
CHIP_NAMES = ["NVDA", "AMD", "AVGO", "TSM", "MU", "QCOM", "INTC", "ARM", "SMCI"]

# ── Event table: pattern, direction, prior move % ────────────────────────
# Order matters: the first match wins, so specific beats generic.
EVENTS: list[tuple[str, str, int, float]] = [
    ("guidance_raise",   r"\b(raises?|lifts?|boosts?|hikes?|ups)\b.{0,30}\b(guidance|outlook|forecast)|\b(guidance|outlook|forecast)\b.{0,20}\b(above|tops|beats)", +1, 4.0),
    ("guidance_cut",     r"\b(cuts?|lowers?|slashes|trims?|withdraws?|reduces?)\b.{0,30}\b(guidance|outlook|forecast)|\b(guidance|outlook|forecast)\b.{0,25}\b(below|misses|disappoints|weak)", -1, 5.0),
    ("earnings_beat",    r"\b(beats?|tops?|surpass(es)?|exceeds?|crush(es)?)\b.{0,40}\b(estimates?|expectations?|forecasts?|views?|consensus|eps|profit|revenue|sales)", +1, 3.0),
    ("earnings_miss",    r"\b(miss(es)?|falls? short|below|disappoint(s|ing)?|lags?)\b.{0,40}\b(estimates?|expectations?|forecasts?|views?|consensus|eps|profit|revenue|sales)", -1, 4.0),
    ("upgrade",          r"\bupgrade[sd]?\b", +1, 1.8),
    ("downgrade",        r"\bdowngrade[sd]?\b", -1, 2.2),
    ("pt_raise",         r"\b(raises?|lifts?|boosts?|hikes?)\b.{0,25}\bprice target|\bprice target\b.{0,20}\b(raised|lifted|boosted|to \$\d+.*from \$)", +1, 1.0),
    ("pt_cut",           r"\b(cuts?|lowers?|slashes|trims?)\b.{0,25}\bprice target|\bprice target\b.{0,20}\b(cut|lowered|slashed|trimmed)", -1, 1.0),
    ("acquisition",      r"\b(to acquire|to buy(?! back)|acquires|agrees to buy|buyout|takeover|merger|to merge)\b", +1, 2.0),
    ("buyback",          r"\b(buyback|share repurchase|repurchase program)\b", +1, 1.5),
    ("dividend_raise",   r"\b(raises?|hikes?|boosts?|increases?)\b.{0,15}\bdividend", +1, 0.7),
    ("offering",         r"\b(stock offering|share offering|secondary offering|dilut\w+|convertible notes?)\b", -1, 3.0),
    ("contract_win",     r"\b(wins?|awarded|lands?|secures?)\b.{0,30}\b(contract|deal|order)\b", +1, 2.0),
    ("partnership",      r"\b(partners? with|partnership|teams up|collaborat\w+|strategic alliance)\b", +1, 1.5),
    ("approval",         r"\b(fda approv\w+|approval|cleared|authoriz\w+|greenlight)\b", +1, 3.0),
    ("probe",            r"\b(probe|investigation|subpoena|antitrust|sec charges|doj|ftc sues|raid)\b", -1, 2.5),
    ("lawsuit",          r"\b(lawsuit|sued|sues|class action|verdict against)\b", -1, 1.5),
    ("recall",           r"\brecalls?\b", -1, 2.0),
    ("export_curbs",     r"\b(export (curbs?|controls?|restrictions?|ban)|chip (curbs?|ban|restrictions?))\b", -1, 2.5),
    ("tariffs",          r"\btariffs?\b", -1, 0.8),
    ("exec_exit",        r"\b(ceo|cfo|chief executive|founder)\b.{0,30}\b(resigns?|steps? down|departs?|exits?|ousted|fired|leaves)\b", -1, 2.0),
    ("layoffs",          r"\b(layoffs?|job cuts|cuts? \d[\d,]* jobs|to cut jobs)\b", +1, 0.6),
    ("breach",           r"\b(data breach|hack(ed)?|cyberattack|outage)\b", -1, 1.8),
    ("stock_split",      r"\bstock split\b", +1, 1.5),
    ("product_launch",   r"\b(unveils?|launch(es)?|introduces?|debuts?|announces new)\b", +1, 0.8),
    ("ai_deal",          r"\b(ai|artificial intelligence|data center|gpu)\b.{0,40}\b(deal|order|spending|demand|investment)\b", +1, 1.5),
    ("macro_hot",        r"\b(inflation|cpi|pce|prices)\b.{0,30}\b(hotter|accelerat\w+|jumps?|rises? more|higher than expected|surges?)\b", -1, 0.8),
    ("macro_cool",       r"\b(inflation|cpi|pce)\b.{0,30}\b(cools?|eases?|slows?|lower than expected|softer)\b", +1, 0.8),
    ("fed_cut",          r"\b(fed|federal reserve|powell)\b.{0,40}\b(cuts?|lowers?)\b.{0,10}\brates?", +1, 0.7),
    ("fed_hike",         r"\b(fed|federal reserve|powell)\b.{0,40}\b(hikes?|raises?)\b.{0,10}\brates?", -1, 0.8),
    # Reports of a move that already happened. The flow already fired, so these are classic FADE material.
    ("move_up",          r"\b(soars?|surges?|jumps?|rall(y|ies)|skyrockets?|spikes?|rockets?|pops?(?!-)|climbs?|gains?)\b", +1, 2.0),
    ("move_down",        r"\b(plunges?|plummets?|tumbles?|sinks?|slumps?|craters?|tanks?|drops?|falls?|slides?|sell-?off|hammer(s|ed)?|weighs? on)\b", -1, 2.0),
    # Catch-alls only the LLM can assign (a failed drug trial, a settlement...). The regex never matches.
    ("other_positive",   r"(?!x)x", +1, 1.2),
    ("other_negative",   r"(?!x)x", -1, 1.5),
]
EVENT_TYPES = [e[0] for e in EVENTS]
MACRO_EVENTS = {"macro_hot", "macro_cool", "fed_cut", "fed_hike", "tariffs"}
MOVE_EVENTS = {"move_up", "move_down"}
# Events where post-news drift over several days is documented (earnings) or plausible (analyst calls).
DRIFT_EVENTS = {"earnings_beat", "earnings_miss", "guidance_raise", "guidance_cut", "upgrade", "downgrade"}
PRIOR_MOVE = {e[0]: e[3] for e in EVENTS}
DIRECTION = {e[0]: e[2] for e in EVENTS}
# The prior moves above are for a "typical" large stock whose 30-minute volatility is about
# this many percent. Impulses are rescaled to each stock's own volatility.
REF_SIGMA30 = 0.5

_COMPILED = [(n, re.compile(p, re.I), d, m) for n, p, d, m in EVENTS]
_STRONG = re.compile(r"\b(record|massive|huge|sharply|steep(ly)?|slashes|soars|plunges|skyrockets|craters|blowout|biggest)\b", re.I)
_WEAK = re.compile(r"\b(slightly|modestly|edges?|inches|marginally|reportedly|considering|could|may|might|weighs?|mulls?|rumou?r)\b", re.I)
_OPINION = re.compile(
    r"(\?\s*$"
    r"|^(is|are|should|why|what|how|here'?s|these|this|\d+ (best|top|stocks))\b"
    r"|^\d+\s+(\w+\s+){0,3}stocks?\b"                       # "1 Growth Stock Down 36% to Buy"
    r"|^[^:]{2,60}\([A-Z.]{1,6}\):"                          # "Microsoft (MSFT): Azure Drives Gains" thesis pieces
    r"|\b(stocks? to (buy|own|hold)|to buy and hold|buy now|to watch|prediction|forecast for 20\d\d"
    r"|motley|zacks rank|i'm buying|my top|what .{1,60} means?\b|here'?s (why|how|what))"
    r")", re.I)
_CASHTAG = re.compile(r"(?:\$|\b(?:nasdaq|nyse|amex)\s*:\s*)([A-Z]{1,5})\b")
# A company right after one of these words is usually an object, not the subject:
# "launches brand on Amazon", "upgraded at Morgan Stanley", "partners with Nvidia".
_OBJECT_BEFORE = re.compile(
    r"\b(on|with|at|by|from|for|to|via|against|like|than|over|about|into|onto|versus|vs\.?|rival|"
    r"including|beyond|unlike|amid|after|before|through|across|inside|outside)\s+(the\s+)?$", re.I)
_SHARE_WORDS = re.compile(r"\b(shares?|stocks?|ADRs?|equity|market cap|valuation)\b", re.I)


@dataclass
class Classification:
    tickers: list[str]
    event_type: str | None
    direction: int
    intensity: float
    confidence: float
    rationale: str
    classifier: str = "rules"
    roles: dict = field(default_factory=dict)   # e.g. M&A target vs acquirer


@dataclass
class Mention:
    symbol: str
    start: int
    end: int
    is_object: bool    # preceded by "on/with/at/by..." → probably not what the news is about


_NAME_RX = {
    sym: [re.compile(r"(?<![a-z0-9])" + re.escape(n.strip()) + r"(?:'s|’s)?(?![a-z0-9])") for n in names]
    for sym, names in UNIVERSE.items() if sym not in INDEX_ETFS
}


def find_mentions(title: str) -> list[Mention]:
    low = title.lower()
    hits: dict[str, Mention] = {}

    def add(sym: str, a: int, b: int):
        obj = bool(_OBJECT_BEFORE.search(low[max(0, a - 25):a]))
        if sym not in hits or a < hits[sym].start:
            hits[sym] = Mention(sym, a, b, obj)

    for m in _CASHTAG.finditer(title):
        if m.group(1) in UNIVERSE:
            add(m.group(1), m.start(), m.end())
    for sym, rxs in _NAME_RX.items():
        for rx in rxs:
            m = rx.search(low)
            if m:
                add(sym, m.start(), m.end())
                break
        i = title.find(f"({sym})")          # "Nvidia (NVDA)"
        if i >= 0 and sym not in hits:
            add(sym, i, i + len(sym) + 2)
    return sorted(hits.values(), key=lambda x: x.start)


def find_tickers(title: str, hint: str | None = None) -> list[str]:
    """Tracked companies the headline is *about*: mentioned, and not just as an object.

    `hint` (the per-ticker feed a headline came from) is deliberately NOT used as a
    fallback: Yahoo's ticker feeds carry loosely related stories, which is how a
    Delta Air Lines headline ended up tagged as Amazon in the first live run.
    """
    return [m.symbol for m in find_mentions(title) if not m.is_object]


def _move_subjects(title: str, m: re.Match, mentions: list[Mention]) -> list[str]:
    """Who moved? 'Apple drops 3%' → Apple (verb right after the name). 'hammers shares of
    AT&T, Verizon' → the companies, because share words are present. 'fake Microsoft pop-up
    let scammers gain access' → nobody: no share words and the verb isn't next to the name."""
    subj = [x for x in mentions if not x.is_object]
    near = [x.symbol for x in subj if 0 <= m.start() - x.end <= 12]
    if near:
        return near
    return [x.symbol for x in subj] if _SHARE_WORDS.search(title) else []


def _acquisition_roles(m: re.Match, mentions: list[Mention]) -> dict | None:
    """'A to acquire B' → {A: acquirer, B: target}. None if no tracked company is a party."""
    roles = {}
    for x in mentions:
        if x.end <= m.start() and m.start() - x.end <= 40 and not x.is_object:
            roles[x.symbol] = "acquirer"
        elif x.start >= m.end() and x.start - m.end() <= 25:
            roles[x.symbol] = "target"
    return roles or None


def classify_rules(title: str, hint: str | None = None) -> Classification:
    t = title.strip()
    if _OPINION.search(t):
        return Classification([], None, 0, 0, 0.0, "opinion/listicle; news-algos ignore these")
    mentions = find_mentions(t)
    subjects = [x.symbol for x in mentions if not x.is_object]
    event, direction, roles, movers = None, 0, {}, None
    for name, rx, d, _m in _COMPILED:
        mt = rx.search(t)
        if not mt:
            continue
        if name in MOVE_EVENTS:
            movers = _move_subjects(t, mt, mentions)
            if not movers:
                continue
        if name == "acquisition":
            r = _acquisition_roles(mt, mentions)
            if not r:
                continue              # "SpaceX deal to acquire spectrum ... hammers AT&T": not M&A for AT&T
            roles = r
        event, direction = name, d
        break
    if event is None:
        return Classification(subjects, None, 0, 0, 0.0, "no tradable event pattern")

    tickers = list(roles) if roles else (movers if event in MOVE_EVENTS else subjects)
    if event in ANALYST_EVENTS and len(tickers) > 1 and any(x not in BANKS for x in tickers):
        tickers = [x for x in tickers if x not in BANKS]   # "Nvidia upgraded, Goldman says"
    if event in MACRO_EVENTS and not [x for x in tickers if x not in INDEX_ETFS]:
        tickers = ["SPY", "QQQ"]
    if event == "export_curbs":
        tickers = [x for x in tickers if x in CHIP_NAMES] or ["NVDA", "AMD"]
    if not tickers:
        return Classification([], event, direction, 0, 0.0, f"{event}, but not about a company we track")

    intensity = 1.0
    if _STRONG.search(t):
        intensity *= 1.35
    if _WEAK.search(t):
        intensity *= 0.6
    conf = 0.55 + (0.15 if _CASHTAG.search(t) or (hint and hint in tickers) else 0) \
        - (0.2 if _WEAK.search(t) else 0)
    return Classification(tickers, event, direction, intensity, round(conf, 2),
                          f"matched '{event}'" + (" (strong wording)" if intensity > 1 else "")
                          + (" (hedged wording)" if intensity < 1 else ""), roles=roles)


def predicted_impulse(event_type: str, direction: int, intensity: float, role: str | None,
                      learned_move: float | None = None, learned_n: int = 0) -> float:
    """Signed % move a news-algo would push on a *typical* stock (30-min volatility = REF_SIGMA30),
    blending the prior with what memory has observed. The engine rescales it per stock."""
    prior = PRIOR_MOVE.get(event_type, 1.0)
    k = 10.0  # observations needed before learned data outweighs the prior
    base = prior if learned_move is None else (prior * k + learned_move * learned_n) / (k + learned_n)
    d = direction
    if role == "target":
        base, d = max(base, 8.0), +1
    elif role == "acquirer":
        base, d = 1.5, -1
    return round(d * base * intensity, 3)
