"""Economic calendar: upcoming announcements that can move the market.

Sources (all real, each event keeps its source):
  * FairEconomy weekly calendar - scheduled releases with impact rating, forecast and previous value (USD, EUR, GBP, JPY, CNY);
  * Federal Reserve website - FOMC meeting dates (rate decision at 2pm New York time);
  * "Your events" - dates YOU enter (RBI MPC, India CPI / WPI / GDP / PMI) because no free official calendar API exists for them.
Nothing is invented: if a source is unreachable it is reported as unavailable.
"""
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from mi_data import IST, Fetched, _fail, _STORE, now_ist
from mi_http import SourceError, get_json, get_text

NY = ZoneInfo("America/New_York")
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
_KEY_WORDS = ("cpi", "ppi", "fomc", "rate decision", "non-farm", "nonfarm", "employment", "pmi", "gdp", "retail sales", "interest rate", "powell",
              "unemployment", "jobless", "inflation", "pce", "rbi", "repo", "mpc", "wpi")


@dataclass
class Event:
    title: str
    when: datetime                  # tz-aware, IST
    country: str
    impact: str                     # High | Medium | Low
    forecast: str = ""
    previous: str = ""
    actual: str = ""
    source: str = ""
    kind: str = ""                  # macro | central_bank | user

    @property
    def high(self) -> bool:
        return self.impact == "High"


def _faireconomy() -> list[Event]:
    rows = get_json("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=20)
    out = []
    for r in rows:
        if r.get("impact") not in ("High", "Medium") or r.get("country") not in ("USD", "EUR", "GBP", "JPY", "CNY", "INR"):
            continue
        try:
            when = datetime.fromisoformat(r["date"]).astimezone(IST)
        except (KeyError, ValueError):
            continue
        out.append(Event(r.get("title", "").replace("\\/", "/"), when, r["country"], r["impact"], r.get("forecast", ""), r.get("previous", ""),
                         r.get("actual", ""), "FairEconomy calendar", "central_bank" if any(k in r.get("title", "").lower() for k in ("rate", "fomc", "speaks")) else "macro"))
    return out


def fomc_dates(years: tuple[int, ...] | None = None) -> list[Event]:
    """FOMC rate-decision times parsed from the Federal Reserve's calendar page."""
    txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", get_text("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", timeout=20)))
    year0 = now_ist().year
    out = []
    for y in years or (year0, year0 + 1):
        m = re.search(rf"{y} FOMC Meetings(.*?)(?:{y + 1} FOMC Meetings|{y - 1} FOMC Meetings|$)", txt)
        if not m:
            continue
        for mo, d1, d2 in re.findall(r"(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:\s*-\s*(\d{1,2}))?\*?\s+Statement", m.group(1)):
            day = int(d2 or d1)
            try:
                when = datetime(y, _MONTHS.index(mo) + 1, day, 14, 0, tzinfo=NY).astimezone(IST)
            except ValueError:
                continue
            out.append(Event("FOMC interest rate decision", when, "USD", "High", source="Federal Reserve calendar", kind="central_bank"))
    seen, uniq = set(), []
    for e in sorted(out, key=lambda e: e.when):
        if e.when not in seen:
            seen.add(e.when)
            uniq.append(e)
    return uniq


# ----------------------------------------------------------------------------- events you maintain
def load_user_events() -> list[Event]:
    p = _STORE / "user_events.json"
    try:
        raw = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    except (OSError, ValueError):
        raw = []
    out = []
    for r in raw:
        try:
            out.append(Event(r["title"], datetime.fromisoformat(r["when"]).astimezone(IST), r.get("country", "INR"), r.get("impact", "High"),
                             r.get("forecast", ""), r.get("previous", ""), "", "Entered by you", "user"))
        except (KeyError, ValueError):
            continue
    return sorted(out, key=lambda e: e.when)


def save_user_events(events: list[Event]) -> None:
    _STORE.mkdir(parents=True, exist_ok=True)
    (_STORE / "user_events.json").write_text(json.dumps(
        [{"title": e.title, "when": e.when.isoformat(), "country": e.country, "impact": e.impact, "forecast": e.forecast, "previous": e.previous}
         for e in events], indent=1), encoding="utf-8")


def add_user_event(title: str, when: datetime, impact: str = "High", country: str = "INR") -> None:
    ev = load_user_events()
    ev.append(Event(title.strip(), when.astimezone(IST) if when.tzinfo else when.replace(tzinfo=IST), country, impact, source="Entered by you", kind="user"))
    save_user_events(ev)


def delete_user_event(i: int) -> None:
    ev = load_user_events()
    if 0 <= i < len(ev):
        ev.pop(i)
        save_user_events(ev)


# ----------------------------------------------------------------------------- public
def calendar(days_ahead: int = 14) -> Fetched:
    """Upcoming + just-released events (last 12h to `days_ahead`), soonest first."""
    events, notes = [], []
    for name, fn in (("economic releases", _faireconomy), ("FOMC dates", fomc_dates)):
        try:
            events += fn()
        except (SourceError, ValueError) as exc:
            notes.append(f"{name} unavailable ({exc})")
    events += load_user_events()
    lo, hi = now_ist() - timedelta(hours=12), now_ist() + timedelta(days=days_ahead)
    events = sorted((e for e in events if lo <= e.when <= hi), key=lambda e: e.when)
    if not events and notes:
        return _fail("FairEconomy / Federal Reserve", "; ".join(notes))
    return Fetched(True, events, "FairEconomy calendar, Federal Reserve, your events", now_ist(), note="; ".join(notes))


def high_impact_soon(events: list[Event], hours: float = 24.0) -> list[Event]:
    now = now_ist()
    return [e for e in events if e.high and now - timedelta(hours=1) <= e.when <= now + timedelta(hours=hours)]


def next_fomc() -> Fetched:
    """The next scheduled FOMC rate decision, however far away."""
    try:
        up = [e for e in fomc_dates() if e.when > now_ist()]
    except SourceError as exc:
        return _fail("Federal Reserve calendar", exc)
    return Fetched(True, up[0], "Federal Reserve calendar", now_ist()) if up else _fail("Federal Reserve calendar", "no upcoming meeting found")
