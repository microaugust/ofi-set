"""Time-varying price-impact coefficient via a scalar Kalman filter.

The baseline fits one static β per stock-day (``ΔMid = β·OFI + ε``). The 30-minute
re-estimation in ``02_baseline_ofi`` showed β genuinely drifts intraday but that short
windows estimate it too noisily. A Kalman filter resolves that tension: treat β as a
latent state evolving as a random walk and update it window-by-window, so each estimate
borrows strength from its neighbours.

State-space model (local-level on the regression coefficient; Durbin & Koopman 2012):

    state       β_t = β_{t-1} + η_t,        η_t ~ N(0, Q)      (β drifts slowly)
    observation y_t = H_t·β_t + ε_t,        ε_t ~ N(0, R)      (H_t = OFI_t, y_t = ΔMid_t)

Standard scalar filter recursions (predict then update):

    β⁻ = β,                 P⁻ = P + Q
    e  = y − H·β⁻           (innovation)        S = H²·P⁻ + R
    K  = P⁻·H / S
    β  = β⁻ + K·e           P = (1 − K·H)·P⁻

This is the *correct* observation-equation form. A naive ``implied_beta = y/H`` update is
the same recursion only when H is constant and non-zero; here OFI is near zero constantly,
so y/H is unstable and is avoided.

Q and R are hyperparameters: R is the observation-noise variance (well estimated by the
static-regression residual variance) and Q sets how fast β is allowed to move. ``fit_q_mle``
profiles Q by maximising the filter's one-step prediction (innovation) likelihood.
"""

import numpy as np


def kalman_beta(ofi, dmid, Q, R, beta0=0.0, P0=None):
    """Filter a time-varying impact coefficient β_t over one ordered series.

    Parameters
    ----------
    ofi, dmid : 1-D arrays of equal length — the window OFI (H_t) and ΔMid (y_t),
                already restricted to a single session/day and in time order.
    Q, R      : state-evolution and observation-noise variances.
    beta0     : initial β (default 0 — no prior impact).
    P0        : initial state variance (default ``1e6·Q`` — a diffuse prior so the
                first observations dominate; falls back to ``R`` if Q is 0).

    Returns
    -------
    dict with arrays:
      ``beta``       filtered β_t (β_{t|t}),
      ``beta_pred``  one-step-ahead β_{t|t-1} (= previous β, the *causal* estimate
                     usable to predict y_t without seeing it),
      ``P``          filtered state variance,
      ``innov``      one-step prediction errors  y_t − H_t·β_{t|t-1},
      ``S``          innovation variances,
      ``loglik``     Gaussian log-likelihood of the innovations (for Q selection).
    """
    ofi = np.asarray(ofi, float)
    dmid = np.asarray(dmid, float)
    n = len(ofi)
    beta = float(beta0)
    P = float(P0) if P0 is not None else (1e6 * Q if Q > 0 else R)

    b_filt = np.empty(n); b_pred = np.empty(n)
    P_arr = np.empty(n); innov = np.empty(n); S_arr = np.empty(n)
    loglik = 0.0
    for t in range(n):
        # predict
        b_minus = beta
        P_minus = P + Q
        H = ofi[t]
        # one-step prediction of y_t uses only info through t-1
        b_pred[t] = b_minus
        e = dmid[t] - H * b_minus
        S = H * H * P_minus + R
        innov[t] = e; S_arr[t] = S
        loglik += -0.5 * (np.log(2 * np.pi * S) + e * e / S)
        # update
        K = P_minus * H / S
        beta = b_minus + K * e
        P = (1 - K * H) * P_minus
        b_filt[t] = beta; P_arr[t] = P
    return {"beta": b_filt, "beta_pred": b_pred, "P": P_arr,
            "innov": innov, "S": S_arr, "loglik": loglik}


def fit_q_mle(ofi, dmid, R, q_grid=None, beta0=0.0):
    """Pick Q by maximising the filter's innovation log-likelihood, R held fixed.

    Returns ``(q_hat, loglik)``. ``q_grid`` defaults to a log-spaced grid scaled to
    R and the OFI magnitude so it spans "β essentially frozen" to "β very mobile".
    """
    if q_grid is None:
        h2 = np.nanmean(np.asarray(ofi, float) ** 2)
        scale = R / h2 if h2 > 0 else R          # Q units that move β by ~O(1 obs)
        q_grid = np.concatenate([[0.0], scale * np.logspace(-6, 1, 24)])
    best_q, best_ll = 0.0, -np.inf
    for q in q_grid:
        ll = kalman_beta(ofi, dmid, q, R, beta0=beta0)["loglik"]
        if ll > best_ll:
            best_ll, best_q = ll, q
    return best_q, best_ll
