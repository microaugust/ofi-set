"""Order Flow Imbalance (OFI) features — Cont, Kukanov & Stoikov (2014).

Three steps:
    compute_ofi       : tick-level best-level (L1) OFI from consecutive book changes
    compute_ofi_multi : per-level OFI across all 10 depths + a weighted composite
    aggregate_ofi     : sum OFI column(s) into fixed clock-time windows, with ΔMid

Everything is session- and day-aware: OFI is never differenced across a session or
a day boundary, and aggregation windows never span them either.
"""

import numpy as np
import pandas as pd


def _group_keys(df: pd.DataFrame) -> list[str]:
    """Boundary keys present on the frame — ``date`` only exists on multi-day frames."""
    return [k for k in ("date", "session") if k in df.columns]


def _boundary_mask(df: pd.DataFrame, prev: pd.DataFrame) -> np.ndarray:
    """True on the first tick of every session/day (no valid previous book to diff)."""
    boundary = np.zeros(len(df), dtype=bool)
    for k in _group_keys(df):
        boundary |= df[k].values != prev[k].values
    return boundary


def _level_ofi(df: pd.DataFrame, prev: pd.DataFrame, level: int) -> np.ndarray:
    """Cont-Kukanov-Stoikov OFI for a single book level (1-indexed).

    Applies the standard L1 definition to level ``level``'s own price/volume::

        delta_bid =  q_bid            if bid price rose
                  =  q_bid - q_bid'   if bid price unchanged
                  = -q_bid'           if bid price fell
        delta_ask = -q_ask            if ask price fell
                  =  q_ask - q_ask'   if ask price unchanged
                  =  q_ask'           if ask price rose
        ofi_i = delta_bid - delta_ask
    """
    bp, bv = f"bid_price{level}", f"bid_volume{level}"
    ap, av = f"ask_price{level}", f"ask_volume{level}"

    delta_bid = np.where(
        df[bp] > prev[bp], df[bv],
        np.where(df[bp] == prev[bp], df[bv] - prev[bv], -prev[bv]),
    )
    delta_ask = np.where(
        df[ap] < prev[ap], -df[av],
        np.where(df[ap] == prev[ap], df[av] - prev[av], prev[av]),
    )
    return delta_bid - delta_ask


def compute_ofi(df: pd.DataFrame) -> pd.DataFrame:
    """Add a tick-level best-level ``ofi`` column to a cleaned frame.

    OFI uses the Cont-Kukanov-Stoikov definition on the best bid/ask (see
    :func:`_level_ofi`). The first tick of each session (and each day, if a
    ``date`` column is present) is set to NaN — there is no prior book state
    to diff against.

    Requires columns: bid_price1, bid_volume1, ask_price1, ask_volume1, session
    (and optionally date). Returns a copy.
    """
    df = df.copy()
    prev = df.shift(1)

    df["ofi"] = _level_ofi(df, prev, 1)
    df.loc[_boundary_mask(df, prev), "ofi"] = np.nan
    return df


def multi_level_weights(n_levels: int = 10, decay: float = 0.5) -> np.ndarray:
    """Exponential-decay depth weights ``w_i = decay**(i-1)``, normalised to sum to 1.

    With ``decay=0.5`` the top of book carries ~50% of the weight and each deeper
    level half the previous one. Normalising makes the composite a weighted average,
    so its scale is comparable to a single-level OFI (the regression β is scale-free,
    so this matters only for interpretability, not for R²/significance).
    """
    w = decay ** np.arange(n_levels)
    return w / w.sum()


def compute_ofi_multi(
    df: pd.DataFrame, n_levels: int = 10, decay: float = 0.5
) -> pd.DataFrame:
    """Add per-level OFI columns and a weighted-composite ``ofi_multi`` column.

    For each depth ``i = 1..n_levels`` a column ``ofi_l{i}`` holds that level's
    OFI (``ofi_l1`` is identical to the ``ofi`` of :func:`compute_ofi`). The
    composite::

        ofi_multi = Σ_i  w_i · ofi_l{i},   w_i = decay**(i-1) (normalised)

    is the multi-level extension of the paper's top-of-book OFI. As in
    :func:`compute_ofi`, the first tick of every session/day is NaN across all
    added columns.

    Requires bid_price{1..n}, bid_volume{1..n}, ask_price{1..n}, ask_volume{1..n},
    session (and optionally date). Returns a copy.
    """
    df = df.copy()
    prev = df.shift(1)
    boundary = _boundary_mask(df, prev)
    weights = multi_level_weights(n_levels, decay)

    composite = np.zeros(len(df), dtype=float)
    for i in range(1, n_levels + 1):
        col = _level_ofi(df, prev, i).astype(float)
        df[f"ofi_l{i}"] = col
        composite += weights[i - 1] * col

    df["ofi_multi"] = composite

    ofi_cols = [f"ofi_l{i}" for i in range(1, n_levels + 1)] + ["ofi_multi"]
    df.loc[boundary, ofi_cols] = np.nan
    return df


def aggregate_ofi(
    df: pd.DataFrame, interval: str = "1min", ofi_cols=("ofi",)
) -> pd.DataFrame:
    """Aggregate tick-level OFI column(s) into fixed windows within each session/day.

    Parameters
    ----------
    df       : output of :func:`compute_ofi` / :func:`compute_ofi_multi` (needs the
               requested ofi columns plus mid, timestamp, session, and optionally date).
    interval : pandas offset string, e.g. ``"30s"``, ``"1min"``, ``"5min"``.
    ofi_cols : OFI column(s) to sum per window. Default ``("ofi",)`` reproduces the
               original behaviour; pass e.g. ``("ofi_l1", "ofi_multi")`` to aggregate
               several measures side by side for comparison.

    Returns
    -------
    One row per non-empty window with columns: date (if present), session,
    timestamp (window left edge), one summed column per entry in ``ofi_cols``,
    mid_open, mid_close, delta_mid (= mid_close - mid_open), and n (count of
    valid ticks in the window, from the first ofi column — all share the same
    session/day boundary NaNs).
    """
    if isinstance(ofi_cols, str):
        ofi_cols = (ofi_cols,)
    keys = _group_keys(df)
    out = []
    for key, g in df.groupby(keys, sort=False):
        g = g.set_index("timestamp")
        spec = {c: (c, "sum") for c in ofi_cols}        # sum skips NaN by default
        spec["mid_open"] = ("mid", "first")
        spec["mid_close"] = ("mid", "last")
        spec["n"] = (ofi_cols[0], "count")              # non-NaN ticks in window
        agg = g.resample(interval).agg(**spec)
        agg = agg[agg["n"] > 0].copy()
        agg["delta_mid"] = agg["mid_close"] - agg["mid_open"]
        for k, v in zip(keys, key if isinstance(key, tuple) else (key,)):
            agg[k] = v
        out.append(agg)

    return pd.concat(out).reset_index()
