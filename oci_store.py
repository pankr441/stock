"""Historical option-chain snapshots (SQLite): one row per snapshot plus one row per strike, and the signal log.

Timestamps are exchange-local ISO strings, so text order is chronological. Connections are opened per call, so the page thread and the
background recorder can both use the store safely. The signal log has a unique key, which is what prevents duplicate signals.
"""
import json
import sqlite3
import threading
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from oci_analysis import FIELDS, SIDES

DB_FILE = Path(__file__).parent / "data" / "oci_history.sqlite"
_STRIKE_COLS = [f"{s}_{f}" for s in SIDES for f in FIELDS]

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, underlying TEXT NOT NULL, expiry TEXT NOT NULL,
    spot REAL NOT NULL, atm REAL, step REAL, pcr_oi REAL, max_pain REAL, source TEXT, delayed INTEGER, tech TEXT,
    UNIQUE (underlying, expiry, ts));
CREATE INDEX IF NOT EXISTS ix_snapshots_ts ON snapshots (ts);
CREATE TABLE IF NOT EXISTS strikes (snapshot_id INTEGER NOT NULL, strike REAL NOT NULL, {', '.join(f'{c} REAL' for c in _STRIKE_COLS)},
    PRIMARY KEY (snapshot_id, strike));
CREATE TABLE IF NOT EXISTS signals (key TEXT PRIMARY KEY, ts TEXT NOT NULL, action TEXT NOT NULL, payload TEXT);
"""


class OciStore:
    def __init__(self, path: Path | str = DB_FILE):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._conn()) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(_SCHEMA)
            c.commit()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    # ------------------------------------------------------------------ snapshots
    def add_snapshot(self, ts: datetime, underlying: str, expiry: date, spot: float, chain: pd.DataFrame, meta: dict, tech: dict | None) -> int | None:
        """Store one snapshot. Returns its id, or None when a snapshot with this timestamp already exists."""
        with self._lock, closing(self._conn()) as c:
            cur = c.execute("INSERT OR IGNORE INTO snapshots (ts, underlying, expiry, spot, atm, step, pcr_oi, max_pain, source, delayed, tech) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (ts.isoformat(timespec="seconds"), underlying, expiry.isoformat(), float(spot), meta.get("atm"), meta.get("step"), meta.get("pcr_oi"),
                             meta.get("max_pain"), meta.get("source"), int(bool(meta.get("delayed"))), json.dumps(tech) if tech else None))
            if cur.rowcount == 0:
                return None
            sid = cur.lastrowid
            rows = chain.reindex(columns=_STRIKE_COLS)
            c.executemany(f"INSERT INTO strikes (snapshot_id, strike, {', '.join(_STRIKE_COLS)}) VALUES ({','.join('?' * (len(_STRIKE_COLS) + 2))})",
                          [(sid, float(k), *[None if v != v else float(v) for v in vals]) for k, vals in zip(rows.index, rows.to_numpy())])
            c.commit()
            return sid

    def snapshots(self, since: datetime | None = None, until: datetime | None = None, underlying: str | None = None,
                  expiry: date | None = None) -> pd.DataFrame:
        """Snapshot metadata in time order (columns: id, ts, expiry, spot, atm, step, pcr_oi, max_pain, source, delayed, tech)."""
        q, args = "SELECT * FROM snapshots WHERE 1=1", []
        for cond, v in (("ts >= ?", since.isoformat() if since else None), ("ts <= ?", until.isoformat() if until else None),
                        ("underlying = ?", underlying), ("expiry = ?", expiry.isoformat() if expiry else None)):
            if v is not None:
                q += f" AND {cond}"
                args.append(v)
        with closing(self._conn()) as c:
            df = pd.read_sql_query(q + " ORDER BY ts", c, params=args)
        df["ts"] = pd.to_datetime(df["ts"])
        df["delayed"] = df["delayed"].astype(bool)
        return df

    def count(self) -> int:
        with closing(self._conn()) as c:
            return int(c.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0])

    def stats(self) -> dict:
        """Size of the stored history: snapshots, trading days, first and last timestamp."""
        with closing(self._conn()) as c:
            n, first, last, days = c.execute("SELECT COUNT(*), MIN(ts), MAX(ts), COUNT(DISTINCT substr(ts, 1, 10)) FROM snapshots").fetchone()
        return {"snapshots": int(n), "first": first, "last": last, "days": int(days)}

    def chain(self, snapshot_id: int) -> pd.DataFrame:
        with closing(self._conn()) as c:
            df = pd.read_sql_query("SELECT * FROM strikes WHERE snapshot_id = ?", c, params=[int(snapshot_id)])
        return df.drop(columns="snapshot_id").set_index("strike").sort_index()

    def strikes_bulk(self, snapshot_ids: list[int]) -> pd.DataFrame:
        """All strike rows of the given snapshots (columns: snapshot_id, strike, ...)."""
        if not snapshot_ids:
            return pd.DataFrame(columns=["snapshot_id", "strike", *_STRIKE_COLS])
        frames = []
        with closing(self._conn()) as c:
            for i in range(0, len(snapshot_ids), 500):               # stay below SQLite's variable limit
                part = snapshot_ids[i:i + 500]
                frames.append(pd.read_sql_query(f"SELECT * FROM strikes WHERE snapshot_id IN ({','.join('?' * len(part))})", c, params=part))
        return pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------------ signal log
    def add_signal(self, key: str, ts: datetime, action: str, payload: dict) -> bool:
        """True when the signal is new; False when this key was already logged (duplicate)."""
        with self._lock, closing(self._conn()) as c:
            cur = c.execute("INSERT OR IGNORE INTO signals (key, ts, action, payload) VALUES (?,?,?,?)",
                            (key, ts.isoformat(timespec="seconds"), action, json.dumps(payload, default=str)))
            c.commit()
            return cur.rowcount > 0

    def signals(self, limit: int = 100) -> list[dict]:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT key, ts, action, payload FROM signals ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [{"key": k, "ts": ts, "action": a, **(json.loads(p) if p else {})} for k, ts, a, p in rows]
