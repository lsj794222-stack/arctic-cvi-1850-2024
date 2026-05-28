"""trend_utils.py

Shared helper functions for sea-ice trend and change-point analysis.

Functions
---------
compute_trend_stats(values)
    Mann-Kendall + Sen's slope statistics for a 1D time series.
pettitt_test(values)
    Non-parametric single-change-point detection (Pettitt 1979).
ar1_monte_carlo_pettitt(values, n_sim=10000, seed=42)
    Empirical false-alarm rate of the Pettitt test under an AR(1) null model.
"""
from __future__ import annotations
import numpy as np
import pymannkendall as mk


def compute_trend_stats(values, min_n: int = 10) -> dict | None:
    """Mann-Kendall trend test + Sen's slope on a 1D series."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < min_n:
        return None
    result = mk.original_test(arr)
    return {
        'n':            len(arr),
        'trend':        result.trend,
        'p_value':      result.p,
        'tau':          result.Tau,
        'sen_slope':    result.slope,
        'intercept':    result.intercept,
        'significant':  result.p < 0.05,
        'mean':         float(np.mean(arr)),
        'first_decade': float(np.mean(arr[:10])),
        'last_decade':  float(np.mean(arr[-10:])),
    }


def pettitt_test(values, min_n: int = 10):
    """Pettitt single-change-point test.

    Returns
    -------
    (change_point_index, p_value) or (None, None) if series too short.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < min_n:
        return None, None
    # Vectorised U_k via rank statistic (equivalent to the double loop)
    ranks = np.argsort(np.argsort(arr)) + 1
    U = 2 * np.cumsum(ranks) - np.arange(1, n + 1) * (n + 1)
    K = float(np.max(np.abs(U)))
    change_idx = int(np.argmax(np.abs(U)))
    p = 2.0 * np.exp(-6.0 * K ** 2 / (n ** 3 + n ** 2))
    return change_idx, min(p, 1.0)


def ar1_monte_carlo_pettitt(values, n_sim: int = 10000, seed: int = 42):
    """Empirical Pettitt false-alarm rate under an AR(1) null model.

    Generates ``n_sim`` synthetic AR(1) series with the same length,
    lag-1 autocorrelation, and variance as ``values``, then computes the
    fraction whose Pettitt p-value falls below the observed series'
    Pettitt p-value.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < 20:
        return np.nan

    # Lag-1 autocorrelation and innovation variance
    x = arr - np.mean(arr)
    r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    sigma_eps = np.std(x) * np.sqrt(max(1.0 - r1 ** 2, 1e-6))

    # Observed Pettitt p-value
    _, p_obs = pettitt_test(arr)
    if p_obs is None:
        return np.nan

    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_sim):
        eps = rng.normal(0.0, sigma_eps, size=n)
        y = np.empty(n)
        y[0] = eps[0]
        for t in range(1, n):
            y[t] = r1 * y[t - 1] + eps[t]
        _, p_sim = pettitt_test(y)
        if p_sim is not None and p_sim <= p_obs:
            count += 1
    return count / n_sim
