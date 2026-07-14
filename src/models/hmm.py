"""Regime detection on order-book activity via a 2-state Gaussian HMM.

RQ3a (the Kalman filter) showed the impact coefficient β is statistically *not* constant
yet drifts as noise — continuous time-variation is not exploitable. RQ3b asks the discrete
counterpart: does β switch between a few persistent market *regimes*? We fit a Gaussian HMM
(Hamilton 1989) on smoothed activity features and label each window calm or turbulent, then
test whether the contemporaneous OFI→ΔMid relationship differs across regimes.

The features are deliberately *smoothed* over a ~30-window horizon so the HMM picks up
sustained market states (a volatile stretch vs a quiet one), not the instantaneous
"did this single window move" flicker — the latter just re-discovers the zero-inflation of
short-horizon SET data and produces a degenerate calm regime where price never moves.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

REGIME_FEATURES = ["rv", "ofi_intensity", "upd"]


def add_regime_features(agg: pd.DataFrame, window: int = 30):
    """Add smoothed activity features and return ``(frame, lengths)``.

    Computes, within each (date, session) so nothing crosses a boundary:
      ``rv``            rolling std of ΔMid (realised volatility),
      ``ofi_intensity`` rolling mean of |OFI| (order-flow magnitude),
      ``upd``           rolling mean of the per-window tick count (book activity).

    ``lengths`` is the per-session row count that ``hmmlearn`` needs so the Markov chain
    never transitions across a session or day break. Rows without a full warm-up are dropped.
    """
    parts, lengths = [], []
    for _, g in agg.groupby(["date", "session"]):
        g = g.sort_values("timestamp").copy()
        g["rv"] = g["delta_mid"].rolling(window, min_periods=window // 2).std()
        g["ofi_intensity"] = g["ofi"].abs().rolling(window, min_periods=window // 2).mean()
        g["upd"] = g["n"].rolling(window, min_periods=window // 2).mean()
        g = g.dropna(subset=REGIME_FEATURES)
        if len(g) < 5:
            continue
        parts.append(g)
        lengths.append(len(g))
    return pd.concat(parts).reset_index(drop=True), lengths


def fit_two_state(frame: pd.DataFrame, lengths, features=REGIME_FEATURES, seed: int = 0):
    """Fit a 2-state diagonal Gaussian HMM and tag each row calm vs turbulent.

    Features are standardised before fitting. The state with the higher mean realised
    volatility is labelled ``turbulent`` (``turb = 1``); the other is ``calm``.

    Returns ``(frame_with_labels, model)`` where the frame gains an integer ``regime``
    column and a 0/1 ``turb`` column.
    """
    X = frame[features].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    model = GaussianHMM(n_components=2, covariance_type="diag",
                        n_iter=200, random_state=seed)
    model.fit(X, lengths)
    out = frame.copy()
    out["regime"] = model.predict(X, lengths)
    turb_state = out.groupby("regime")["rv"].mean().idxmax()
    out["turb"] = (out["regime"] == turb_state).astype(int)
    return out, model
