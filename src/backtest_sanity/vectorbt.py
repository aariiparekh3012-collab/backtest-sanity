"""Read a vectorbt trade export as a backtest-sanity trade list.

Accepted input: a CSV of pf.trades.records_readable, written with .to_csv(). Column names are those of vectorbt 1.2.2.
vectorbt itself is not imported.

Only trades with Status "Closed" are used. A trade still open at the end of the backtest has an exit time and price in
the export too (the last bar), so Status is what tells them apart. Column becomes symbol, unless every trade has the
value 0, which is what an unnamed single series gets. Times without a time zone are read as UTC.

vectorbt writes one row per exit. Closed rows of one position (same Column and Position Id) are combined into one trade:
prices weighted by Size, from the first entry to the last exit. Rows from several columns are refused unless
pool_columns is set, because they may be parameter combinations of one strategy rather than separate trades.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

COLUMNS = {"Entry Timestamp": "entry_time", "Exit Timestamp": "exit_time", "Direction": "side",
           "Avg Entry Price": "entry_price", "Avg Exit Price": "exit_price"}


@dataclass(frozen=True)
class VectorbtTrades:
    trades: pd.DataFrame            # entry_time, exit_time, side, entry_price, exit_price, and symbol if there is one
    source: str                     # the file read
    skipped_open: int               # trades still open at the end of the backtest, left out


def _utc(value: object) -> pd.Timestamp:
    """One time at a time: pandas writes whole and fractional seconds differently in the same column."""
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def read_as_text(path: Union[str, Path], column: str) -> pd.Series:
    """One CSV column exactly as written: "001" stays "001" and "NA" is a name, not a missing value."""
    return pd.read_csv(path, usecols=[column], dtype=str, keep_default_na=False)[column]


def load_vectorbt(path: Union[str, Path], pool_columns: bool = False) -> VectorbtTrades:
    """Closed trades from a vectorbt records_readable CSV, in backtest-sanity's trade columns."""
    f = Path(path)
    raw = pd.read_csv(f)
    if "Column" in raw.columns:
        raw["Column"] = read_as_text(f, "Column")
    missing = [c for c in (*COLUMNS, "Status", "Size", "Position Id") if c not in raw.columns]
    if missing:
        raise ValueError(f"{f.name} is not a vectorbt trade export (records_readable); missing: {', '.join(missing)}")
    status = raw["Status"].astype(str).str.strip().str.lower()
    if not status.isin(["open", "closed"]).all():
        raise ValueError(f"{f.name}: Status must be Open or Closed")
    closed = raw[status == "closed"]
    if closed.empty:
        raise ValueError(f"no closed trades in {f.name}")
    for col in ("Entry Timestamp", "Exit Timestamp"):
        if closed[col].isna().any():
            raise ValueError(f"{f.name}: a closed trade has no {col}")
        if pd.to_numeric(closed[col], errors="coerce").notna().any():      # value by value: open rows may be text
            raise ValueError(f"{col} holds numbers, not dates: run the backtest on data with a datetime index")
    trades = closed[list(COLUMNS)].rename(columns=COLUMNS)
    for col in ("entry_time", "exit_time"):
        trades[col] = pd.to_datetime(trades[col].map(_utc), utc=True)
    # every row is checked here: once a position's rows are combined, a bad one can no longer be seen
    if (trades["exit_time"] < trades["entry_time"]).any():
        raise ValueError(f"{f.name}: a trade exits before it enters")
    if closed["Position Id"].isna().any():
        raise ValueError(f"{f.name}: a closed trade has no Position Id")
    size = pd.to_numeric(closed["Size"], errors="raise").astype(float)
    if not (np.isfinite(size) & (size > 0)).all():
        raise ValueError(f"{f.name}: Size must be a positive, finite number")
    for col in ("entry_price", "exit_price"):
        price = pd.to_numeric(trades[col], errors="raise").astype(float)
        if not (np.isfinite(price) & (price > 0)).all():
            raise ValueError(f"{f.name}: {col} must be a positive, finite number")
        trades[col] = price * size
    trades["size"] = size
    column = closed["Column"].astype(str) if "Column" in closed.columns else pd.Series("0", index=closed.index)
    names = list(column.unique())
    if len(names) > 1 and not pool_columns:
        shown = ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")
        raise ValueError(f"{f.name} holds trades from {len(names)} columns ({shown}): export one column, or pool "
                         "them with --pool-columns (not for parameter combinations of one strategy)")
    trades["symbol"] = column
    sides = closed["Direction"].astype(str).str.strip().str.lower()
    if (sides.groupby([column, closed["Position Id"]]).nunique() > 1).any():
        raise ValueError(f"{f.name}: the rows of one position have different directions")
    trades = trades.groupby([column, closed["Position Id"]], sort=False, dropna=False).agg(
        {"entry_time": "min", "exit_time": "max", "side": "first", "entry_price": "sum", "exit_price": "sum",
         "size": "sum", "symbol": "first"}).reset_index(drop=True)
    for col in ("entry_price", "exit_price"):
        trades[col] = trades[col] / trades["size"]
    trades = trades.drop(columns="size")
    if names == ["0"]:
        trades = trades.drop(columns="symbol")
    return VectorbtTrades(trades=trades, source=str(f), skipped_open=len(raw) - len(closed))


def match_funding(trades: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """The funding table with symbols as text, after checking that no trade would be charged nothing or everything."""
    if "symbol" not in funding.columns:
        return funding
    funding = funding.assign(symbol=funding["symbol"].astype(str))
    if "symbol" in trades.columns:
        missing = sorted(set(trades["symbol"]) - set(funding["symbol"]))
        if missing:
            raise ValueError(f"the funding CSV has no rates for: {', '.join(missing)} (its symbols: "
                             f"{', '.join(sorted(set(funding['symbol'])))}); names must equal the export's Column")
    elif funding["symbol"].nunique() > 1:
        raise ValueError("the export has no symbol (Column is 0) but the funding CSV holds several: keep one")
    return funding
