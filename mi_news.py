"""Market news: fetch headlines from public RSS feeds and tag them (positive / negative / neutral, affected sectors, macro topics).

The classification is a transparent keyword rule applied to the HEADLINE only. It is a rough aid for reading the news
flow, not a trading signal: headlines are noisy, often already priced in, and the rules can be wrong. Every item keeps its
source, publication time and link so you can read the story yourself.
"""
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import numpy as np

from mi_data import IST, Fetched, _fail, now_ist
from mi_http import SourceError, get_text

FEEDS = [
    ("Economic Times - Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("Economic Times - Stocks", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms"),
    ("Mint - Markets", "https://www.livemint.com/rss/markets"),
    ("Business Standard - Markets", "https://www.business-standard.com/rss/markets-106.rss"),
    ("Google News - Nifty / Sensex", "https://news.google.com/rss/search?q=" + quote_plus("Nifty OR Sensex when:2d") + "&hl=en-IN&gl=IN&ceid=IN:en"),
    ("Google News - RBI / Fed / inflation", "https://news.google.com/rss/search?q=" + quote_plus('RBI OR "Federal Reserve" OR inflation OR crude when:2d') + "&hl=en-IN&gl=IN&ceid=IN:en"),
]

POSITIVE = {"surge", "surges", "surged", "rally", "rallies", "rallied", "gain", "gains", "gained", "jump", "jumps", "jumped", "soar", "soars", "rise", "rises",
            "rose", "climb", "climbs", "higher", "record", "bullish", "upgrade", "upgrades", "outperform", "strong", "boost", "boosts", "rebound", "rebounds",
            "recover", "recovers", "recovery", "optimism", "optimistic", "cheer", "cheers", "inflows", "easing", "upbeat", "positive", "advance", "advances",
            "reclaims", "reclaim", "tops", "beats", "beat", "rate cut", "cuts rates", "growth", "buying", "eases", "relief", "up"}
NEGATIVE = {"fall", "falls", "fell", "slump", "slumps", "plunge", "plunges", "tumble", "tumbles", "crash", "crashes", "drop", "drops", "dropped", "decline",
            "declines", "lower", "selloff", "sell-off", "bearish", "downgrade", "downgrades", "weak", "weakness", "concern", "concerns", "fears", "fear", "worry",
            "worries", "outflows", "outflow", "hike", "hikes", "tighten", "tightening", "war", "tension", "tensions", "crisis", "default", "loss", "losses",
            "misses", "miss", "slide", "slides", "sinks", "sink", "dips", "dip", "erodes", "wipes", "recession", "tariff", "tariffs", "volatile", "volatility",
            "pressure", "slowdown", "down", "warns", "warning", "risk", "risks"}
NEGATORS = {"not", "no", "fails", "without", "unlikely", "ends", "stops"}

SECTOR_KEYS = {
    "Banks & financials": ["bank", "hdfc", "icici", "sbi ", "axis", "kotak", "nbfc", "bajaj finance", "financial"],
    "IT": ["infosys", "tcs", "wipro", "hcl", "tech mahindra", "it stocks", "software", "nasscom"],
    "Auto": ["auto", "maruti", "tata motors", "mahindra", "bajaj auto", "hero moto", "eicher", "ev "],
    "FMCG": ["fmcg", "hindustan unilever", "hul", "itc", "nestle", "britannia", "dabur"],
    "Pharma & healthcare": ["pharma", "sun pharma", "cipla", "dr reddy", "healthcare", "hospital"],
    "Metals": ["metal", "steel", "hindalco", "vedanta", "jsw", "coal", "aluminium", "copper"],
    "Energy / oil & gas": ["oil", "crude", "ongc", "reliance", "bpcl", "ioc", "gas", "petrol", "energy", "power"],
    "Realty / infra": ["realty", "real estate", "dlf", "housing", "infra", "cement", "l&t", "larsen"],
}
MACRO_KEYS = {
    "RBI": ["rbi", "reserve bank", "repo", "mpc"], "US Fed": ["fed ", "federal reserve", "fomc", "powell"],
    "Inflation": ["inflation", "cpi", "wpi", "prices"], "GDP / PMI": ["gdp", "pmi", "iip", "industrial output"],
    "Rupee": ["rupee", "usd/inr", "dollar"], "Crude": ["crude", "brent", "oil prices", "opec"],
    "FII / DII flows": ["fii", "fpi", "dii", "foreign investors", "institutional"], "Global": ["wall street", "asian markets", "global", "nasdaq", "dow", "s&p"],
}
INDEX_KEYS = ["nifty", "sensex", "benchmark", "indices", "dalal street", "stock market", "market"]


@dataclass
class NewsItem:
    title: str
    source: str
    published: datetime
    link: str
    label: str = "neutral"
    score: float = 0.0
    sectors: list[str] = field(default_factory=list)
    macro: list[str] = field(default_factory=list)
    affects_index: bool = False


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z\-']*", text.lower())


def classify(title: str) -> tuple[str, float]:
    """Keyword rule on the headline -> (positive|negative|neutral, score in [-1, 1])."""
    w = _words(title)
    low = title.lower()
    pos = sum(1 for k in ("rate cut", "cuts rates", "record high") if k in low)
    neg = sum(1 for k in ("rate hike", "hikes rates", "sell-off") if k in low)
    for i, x in enumerate(w):
        flip = any(p in NEGATORS for p in w[max(0, i - 2):i])
        if x in POSITIVE:
            pos, neg = (pos, neg + 1) if flip else (pos + 1, neg)
        elif x in NEGATIVE:
            pos, neg = (pos + 1, neg) if flip else (pos, neg + 1)
    score = (pos - neg) / (pos + neg + 1)
    return ("positive" if score >= 0.25 else "negative" if score <= -0.25 else "neutral"), float(score)


def tag(title: str) -> tuple[list[str], list[str], bool]:
    low = " " + title.lower() + " "
    sectors = [s for s, ks in SECTOR_KEYS.items() if any(k in low for k in ks)]
    macro = [m for m, ks in MACRO_KEYS.items() if any(k in low for k in ks)]
    return sectors, macro, any(k in low for k in INDEX_KEYS)


def _parse_feed(name: str, xml_text: str) -> list[NewsItem]:
    root = ET.fromstring(xml_text)
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        pub = (it.findtext("pubDate") or "").strip()
        if not title or not pub:
            continue
        try:
            when = parsedate_to_datetime(pub).astimezone(IST)
        except (TypeError, ValueError):
            continue
        src = name
        s = it.find("source")                                   # Google News names the real publisher
        if s is not None and (s.text or "").strip():
            src = f"{s.text.strip()} (via Google News)"
            title = re.sub(r"\s+-\s+" + re.escape(s.text.strip()) + r"$", "", title)
        out.append(NewsItem(title, src, when, link))
    return out


def fetch_news(max_age_hours: float = 48.0, limit: int = 80) -> Fetched:
    def one(feed):
        try:
            return feed[0], _parse_feed(feed[0], get_text(feed[1], timeout=15)), ""
        except (SourceError, ET.ParseError) as exc:
            return feed[0], [], str(exc)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(one, FEEDS))
    cutoff = now_ist() - timedelta(hours=max_age_hours)
    seen, items = set(), []
    for _, lst, _ in results:
        for n in lst:
            key = re.sub(r"[^a-z0-9]", "", n.title.lower())[:70]
            if n.published < cutoff or n.published > now_ist() + timedelta(hours=1) or key in seen:
                continue
            seen.add(key)
            n.label, n.score = classify(n.title)
            n.sectors, n.macro, n.affects_index = tag(n.title)
            items.append(n)
    if not items:
        errs = "; ".join(f"{n}: {e}" for n, _, e in results if e) or "no recent headlines"
        return _fail("RSS feeds", errs)
    items.sort(key=lambda n: n.published, reverse=True)
    read = [n for n, lst, e in results if lst and not e]
    failed = [n for n, _, e in results if e]
    note = f"{len(items)} headlines from {len(read)} feed(s)" + (f"; unavailable: {', '.join(failed)}" if failed else "")
    return Fetched(True, items[:limit], "RSS (" + ", ".join(sorted({n.split(' - ')[0] for n in read})) + ")", items[0].published, note=note)


def summarize(items: list[NewsItem], half_life_hours: float = 12.0) -> dict:
    """Recency-weighted net sentiment (-1..1) overall and per sector, plus counts. Needs a handful of non-neutral headlines."""
    now = now_ist()
    w = np.array([0.5 ** (max((now - n.published).total_seconds() / 3600, 0) / half_life_hours) for n in items])
    sc = np.array([n.score for n in items])
    counts = {k: sum(1 for n in items if n.label == k) for k in ("positive", "negative", "neutral")}
    opinionated = counts["positive"] + counts["negative"]
    net = float((w * sc).sum() / w.sum()) if len(items) else 0.0
    sector = {}
    for s in SECTOR_KEYS:
        sel = [(wi, n.score) for wi, n in zip(w, items) if s in n.sectors]
        if sel:
            sector[s] = {"n": len(sel), "net": float(sum(a * b for a, b in sel) / sum(a for a, _ in sel))}
    return {"net": net, "counts": counts, "enough": opinionated >= 5, "sectors": sector, "n": len(items)}
