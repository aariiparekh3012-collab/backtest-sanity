"""Read a vectorbt trade export as a backtest-sanity trade list.

Accepted input: a CSV of pf.trades.records_readable, written with .to_csv(). Column names are those of vectorbt 1.2.2.
vectorbt itself is not imported.

Only trades with Status "Closed" are used. A trade still open at the end of the backtest has an exit time and price in
the export too (the last bar), so Status is what tells them apart. Column becomes symbol, unless every trade has the
value 0, which is what an unnamed single series gets. Times without a time zone are read as UTC.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import pandas as pd

COLUMNS = {"Entry Timestamp": "entry_time", "Exit Timestamp": "exit_time", "Direction": "side",
           "Avg Entry Price": "entry_price", "Avg Exit Price": "exit_price"}


@dataclass(frozen=True)
class VectorbtTrades:
    trades: pd.DataFrame            # entry_time, exit_time, side, entry_price, exit_price, and symbol if there is one
    source: str                     # the file read
    skipped_open: int               # trades still open at the end of the backtest, left out


def load_vectorbt(path: Union[str, Path]) -> VectorbtTrades:
    """Closed trades from a vectorbt records_readable CSV, in backtest-sanity's trade columns."""
    f = Path(path)
    raw = pd.read_csv(f)
    missing = [c for c in (*COLUMNS, "Status") if c not in raw.columns]
    if missing:
        raise ValueError(f"{f.name} is not a vectorbt trade export (records_readable); missing: {', '.join(missing)}")
    status = raw["Status"].astype(str).str.strip().str.lower()
    if not status.isin(["open", "closed"]).all():
        raise ValueError(f"{f.name}: Status must be Open or Closed")
    closed = raw[status == "closed"]
    if closed.empty:
        raise ValueError(f"no closed trades in {f.name}")
    for col in ("Entry Timestamp", "Exit Timestamp"):
        if pd.api.types.is_numeric_dtype(closed[col]):
            raise ValueError(f"{col} holds numbers, not dates: run the backtest on data with a datetime index")
    trades = closed[list(COLUMNS)].rename(columns=COLUMNS)
    for col in ("entry_time", "exit_time"):
        trades[col] = pd.to_datetime(trades[col], utc=True)
    if "Column" in raw.columns:
        symbol = raw["Column"].astype(str)
        if not (symbol == "0").all():
            trades["symbol"] = symbol[closed.index]
    return VectorbtTrades(trades=trades.reset_index(drop=True), source=str(f), skipped_open=len(raw) - len(closed))
