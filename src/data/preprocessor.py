"""Cleaning utilities for SET order-book snapshots.

Mirrors the steps worked out in ``notebooks/01_eda.ipynb``:

    1. drop ATO/ATC auction rows (keep the NORMAL continuous session)
    2. parse the timestamp to a tz-aware datetime and sort
    3. restrict to SET's continuous trading hours
    4. add derived columns: mid, tick size, spread (in ticks)
    5. tag the trading session (morning / afternoon)
    6. add ΔMid in ticks, differenced within each session (no cross-session moves)
"""

import glob
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

# Trading-hours windows kept (matches notebooks/01_eda.ipynb §6):
# includes the 09:55 pre-open and the 12:30/16:30 boundary minutes.
MORNING = (time(9, 55), time(12, 31))
AFTERNOON = (time(14, 30), time(16, 31))


def set_tick_size(price: pd.Series) -> pd.Series:
    """Return SET's tiered tick size (baht) for each price.

    The tick size depends on the price band, so it is applied row by row —
    a stock that crosses a threshold mid-session changes tick size.
    """
    return pd.cut(
        price,
        bins=[0, 2, 5, 10, 25, 100, 200, 400, np.inf],
        labels=[0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00],
        right=False,
    ).astype(float)


def clean_day(df: pd.DataFrame) -> pd.DataFrame:
    """Clean one day of raw order-book snapshots for a single symbol.

    Parameters
    ----------
    df : raw DataFrame as loaded from a ``data/raw/<SYMBOL>/<date>.parquet``
         file (44 columns: flags, 10 bid/ask price & volume levels, timestamp).

    Returns
    -------
    A cleaned copy with auction rows and non-trading-hours rows removed, the
    timestamp parsed and sorted, and four added columns: ``mid``, ``tick``,
    ``spread_ticks`` and ``session``.
    """
    df = df.copy()

    # 1. Keep only NORMAL continuous-session rows (drop ATO/ATC auctions).
    df = df[(df["bid_flag"] == "NORMAL") & (df["ask_flag"] == "NORMAL")].copy()

    # 2. Parse the timestamp to tz-aware datetime and put rows in time order.
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # 3. Restrict to SET's continuous trading hours (drops pre-open, lunch, close).
    t = df["timestamp"].dt.time
    in_hours = (
        ((t >= MORNING[0]) & (t < MORNING[1]))
        | ((t >= AFTERNOON[0]) & (t < AFTERNOON[1]))
    )
    df = df[in_hours].copy()

    # 4. Derived price columns.
    df["mid"] = (df["bid_price1"] + df["ask_price1"]) / 2
    df["tick"] = set_tick_size(df["mid"])
    df["spread_ticks"] = ((df["ask_price1"] - df["bid_price1"]) / df["tick"]).round(1)

    # 5. Tag the trading session (the hour<13 cutoff is safe: nothing trades 12:30–14:30).
    df["session"] = np.where(df["timestamp"].dt.hour < 13, "morning", "afternoon")

    # 6. Change in mid-price, in ticks, differenced *within* each session so it
    #    never spans the lunch break (first row of each session is NaN).
    df["dmid_ticks"] = (df.groupby("session")["mid"].diff() / df["tick"]).round(1)

    return df


def load_day(path: str) -> pd.DataFrame:
    """Read one raw parquet file and return the cleaned DataFrame."""
    return clean_day(pd.read_parquet(path))


def load_symbol(
    symbol: str, data_dir: str = "data/raw", min_rows: int = 100, verbose: bool = True
) -> pd.DataFrame:
    """Load and clean every real trading day for one symbol, combined into one frame.

    Daily files are named ``<data_dir>/<symbol>/<YYYY_MM_DD>.parquet``. Each day
    is cleaned independently with :func:`clean_day` and gets a ``date`` column
    (parsed from the filename). Because each day is cleaned and ΔMid-differenced
    on its own *before* concatenation, no calculation ever spans a day boundary —
    the within-session diff resets to NaN at the start of every session of every day.

    Days with fewer than ``min_rows`` cleaned rows are skipped: the data set
    contains holiday/weekend files with only a stray snapshot or two, which are
    not real trading sessions.

    Parameters
    ----------
    symbol   : ticker, e.g. ``"KBANK"``.
    data_dir : path to the folder containing per-symbol subfolders.
    min_rows : minimum cleaned rows for a day to count as a real trading day.
    verbose  : print how many days were kept vs skipped.

    Returns
    -------
    One DataFrame for all kept days, with ``date`` as the first column.
    """
    files = sorted(glob.glob(f"{data_dir}/{symbol}/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files for {symbol!r} under {data_dir!r}")

    days, skipped = [], []
    for f in files:
        date = pd.to_datetime(Path(f).stem, format="%Y_%m_%d").date()
        day = clean_day(pd.read_parquet(f))
        if len(day) < min_rows:
            skipped.append((date, len(day)))
            continue
        day.insert(0, "date", date)
        days.append(day)

    if verbose:
        print(f"{symbol}: kept {len(days)} trading days, skipped {len(skipped)} "
              f"(< {min_rows} rows: {[str(d) for d, _ in skipped]})")

    if not days:
        raise ValueError(f"No trading days with >= {min_rows} rows for {symbol!r}")

    return pd.concat(days, ignore_index=True)
