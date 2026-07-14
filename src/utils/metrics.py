"""Evaluation helpers for the predictive study (RQ4) and its economics.

``directional_report`` scores a directional classifier against the right null (a
majority-class / random baseline, not raw accuracy, which is meaningless under the
~98% "flat" class imbalance of short-horizon SET windows). ``break_even_hit_rate``
turns a directional hit-rate into the economics question that actually matters: given
SET transaction costs and discrete ticks, how often must you be right to profit?
"""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score


def directional_report(y_true, y_pred) -> dict:
    """Score a {-1, 0, +1} (or {-1, +1}) directional prediction.

    Returns accuracy alongside the metrics that survive heavy class imbalance:
    balanced accuracy (chance = 1/#classes) and per-direction precision/recall.
    Under SET's ~98% flat windows, plain accuracy is dominated by the flat class and
    looks high even for a useless model — balanced accuracy is the honest summary.
    """
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    classes = sorted(set(np.unique(y_true)) | set(np.unique(y_pred)))
    out = {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "chance": 1.0 / len(classes),
        "n": int(len(y_true)),
    }
    for c in (-1, 1):
        if c in classes:
            out[f"precision_{c:+d}"] = float(
                precision_score(y_true, y_pred, labels=[c], average="micro", zero_division=0))
            out[f"recall_{c:+d}"] = float(
                recall_score(y_true, y_pred, labels=[c], average="micro", zero_division=0))
    return out


def break_even_hit_rate(cost_roundtrip: float, tick: float, price: float,
                        n_ticks: float = 1.0) -> float:
    """Directional hit-rate needed to break even on a symmetric ±n_ticks bet.

    A win captures ``n_ticks`` of price, a loss gives up the same, and every round trip
    pays ``cost_roundtrip`` (as a fraction of notional, e.g. 0.0007 for 7 bps all-in).
    Expected P&L is zero when::

        p* = 0.5 + cost_roundtrip / (2 · n_ticks · tick / price)

    i.e. the edge you need over a coin-flip equals half the cost-to-capture ratio. With
    SET's wide ticks relative to a 1-tick capture, p* sits far above any hit-rate the
    OFI features achieve — the core economic finding of RQ4.
    """
    capture_frac = n_ticks * tick / price
    return 0.5 + cost_roundtrip / (2.0 * capture_frac)
