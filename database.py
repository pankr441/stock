"""Persistence for signals and paper trades.

MongoDB when MONGODB_URI is set and reachable; otherwise append-only JSON-lines files, so paper
trading works with zero setup. Both back-ends expose the same small interface.
"""
import json
import threading
from pathlib import Path

import pandas as pd
import streamlit as st

from config import DatabaseConfig


def _plain(rec: dict) -> dict:
    """JSON/BSON-safe copy (timestamps -> ISO strings, numpy scalars -> python)."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, (pd.Timestamp,)) or hasattr(v, "isoformat"):
            out[k] = v.isoformat()
        elif hasattr(v, "item"):
            out[k] = v.item()
        else:
            out[k] = v
    return out


class JsonlStore:
    backend = "Local JSON files"

    def __init__(self, folder: str):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _read(self, name: str) -> list[dict]:
        p = self.dir / name
        if not p.exists():
            return []
        with p.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _write(self, name: str, rows: list[dict]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{name}.tmp"
        with tmp.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        tmp.replace(self.dir / name)

    def add_signal(self, rec: dict) -> bool:
        """Store a signal once per (interval, candle time, direction). True if it was new."""
        rec = _plain(rec)
        key = (rec["interval"], rec["signal_time"], rec["direction"])
        with self._lock:
            rows = self._read("signals.jsonl")
            if any((r["interval"], r["signal_time"], r["direction"]) == key for r in rows):
                return False
            rows.append(rec)
            self._write("signals.jsonl", rows)
        return True

    def signals(self, limit: int = 200) -> list[dict]:
        return sorted(self._read("signals.jsonl"), key=lambda r: r["signal_time"], reverse=True)[:limit]

    def upsert_trade(self, rec: dict) -> None:
        rec = _plain(rec)
        with self._lock:
            rows = [r for r in self._read("trades.jsonl") if r["id"] != rec["id"]]
            rows.append(rec)
            self._write("trades.jsonl", rows)

    def trades(self, status: str | None = None) -> list[dict]:
        rows = self._read("trades.jsonl")
        rows = [r for r in rows if status is None or r.get("status") == status]
        return sorted(rows, key=lambda r: r["created_at"], reverse=True)


class MongoStore:
    backend = "MongoDB"

    def __init__(self, uri: str, db: str):
        from pymongo import ASCENDING, MongoClient

        self.client = MongoClient(uri, serverSelectionTimeoutMS=2500)
        self.client.admin.command("ping")
        self.db = self.client[db]
        self.db.signals.create_index([("interval", ASCENDING), ("signal_time", ASCENDING), ("direction", ASCENDING)], unique=True)
        self.db.trades.create_index("id", unique=True)

    def add_signal(self, rec: dict) -> bool:
        from pymongo.errors import DuplicateKeyError

        try:
            self.db.signals.insert_one(_plain(rec))
            return True
        except DuplicateKeyError:
            return False

    def signals(self, limit: int = 200) -> list[dict]:
        return list(self.db.signals.find({}, {"_id": 0}).sort("signal_time", -1).limit(limit))

    def upsert_trade(self, rec: dict) -> None:
        self.db.trades.replace_one({"id": rec["id"]}, _plain(rec), upsert=True)

    def trades(self, status: str | None = None) -> list[dict]:
        q = {} if status is None else {"status": status}
        return list(self.db.trades.find(q, {"_id": 0}).sort("created_at", -1))


@st.cache_resource(show_spinner=False)
def get_store(cfg: DatabaseConfig) -> tuple[object, str]:
    """(store, warning). Falls back to local files if MongoDB is unset or unreachable."""
    if cfg.mongo_uri:
        try:
            return MongoStore(cfg.mongo_uri, cfg.mongo_db), ""
        except Exception as exc:
            return JsonlStore(cfg.local_dir), f"MongoDB unavailable ({exc.__class__.__name__}); using local files instead."
    return JsonlStore(cfg.local_dir), ""
