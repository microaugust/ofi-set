"""Baseline contemporaneous price-impact regression — ΔMid ~ OFI.

The unit of analysis is the **stock-day** (Cont-Kukanov-Stoikov, 2014): one
regression per (stock, date), studying the *distribution* of the estimates across
the panel rather than a single pooled fit (which intraday autocorrelation would
make spuriously significant).

``fit_stock_day`` handles both the univariate baseline (``x="ofi"``) and the
multi-level extensions (``x=["ofi_l1", ..., "ofi_l10"]``), so the same harness
drives RQ1 (L1), RQ2 (multi-level) and the per-regime fits in RQ3.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit_stock_day(day: pd.DataFrame, x="ofi", y: str = "delta_mid") -> pd.Series:
    """Fit ``y ~ x`` for one stock-day; return n, R², adj-R², and first-term β / t.

    Parameters
    ----------
    day : aggregated windows for a single stock-day (output of ``aggregate_ofi``).
    x   : regressor column name, or a list of names for a multivariate fit.
    y   : target column (default the window ΔMid).

    Returns
    -------
    Series with ``n`` (windows used), ``beta`` and ``t`` (the first/only regressor),
    ``r2`` and ``r2_adj``. If the target never moved in the window the regression
    is undefined and the estimates are NaN.
    """
    cols = [x] if isinstance(x, str) else list(x)
    a = day.dropna(subset=cols + [y])
    if a[y].nunique() < 2:           # price never moved -> regression undefined
        return pd.Series({"n": len(a), "beta": np.nan, "t": np.nan,
                          "r2": np.nan, "r2_adj": np.nan})
    m = sm.OLS(a[y], sm.add_constant(a[cols])).fit()
    return pd.Series({
        "n": len(a),
        "beta": m.params.iloc[1],          # first regressor (index 0 is const)
        "t": m.tvalues.iloc[1],
        "r2": m.rsquared,
        "r2_adj": m.rsquared_adj,
    })


def panel_fit(agg: pd.DataFrame, x="ofi", y: str = "delta_mid",
              by: str = "date") -> pd.DataFrame:
    """Apply :func:`fit_stock_day` to every group of one stock's aggregated frame.

    ``agg`` is the output of ``aggregate_ofi`` for a single symbol; groups by
    ``by`` (the date) and returns one row of estimates per stock-day.
    """
    return (agg.groupby(by)
               .apply(lambda g: fit_stock_day(g, x=x, y=y))
               .reset_index())
