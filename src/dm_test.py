from __future__ import annotations
import numpy as np
from typing import Dict
from scipy.stats import t as t_dist, norm

_EPS = np.finfo(float).eps

def _mse_loss(y, yhat):
    e = y - yhat
    return e * e

def _mae_loss(y, yhat):
    return np.abs(y - yhat)

def _smape_loss(y, yhat):
    return 200.0 * np.abs(y - yhat) / (np.abs(y) + np.abs(yhat) + _EPS)

def _nw_long_run_var(d: np.ndarray, lag: int) -> float:
    d = np.asarray(d, dtype=float)
    n = d.size
    if n <= 1:
        return 0.0
    d_c = d - d.mean()
    gamma0 = np.dot(d_c, d_c) / n
    if lag <= 0:
        return float(gamma0)

    S = float(gamma0)
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        cov = float(np.dot(d_c[k:], d_c[:-k]) / n)
        S += 2.0 * w * cov
    return S

def _dm_from_diff(d: np.ndarray, h: int, lag: int | None = None) -> Dict[str, float]:
    n = int(len(d))
    if n < 3:
        return {"n": n, "h": h, "lag_used": 0, "stat": np.nan, "p_t": np.nan, "p_norm": np.nan}

    d = np.asarray(d, dtype=float)
    dbar = float(np.mean(d))
    if lag is None:
        lag = max(int(h) - 1, 0)

    S = _nw_long_run_var(d, lag)
    var_mean = S / n if S > _EPS else (np.var(d, ddof=1) / n)
    se = float(np.sqrt(max(var_mean, _EPS)))
    stat = dbar / se

    p_t = float(2.0 * (1.0 - t_dist.cdf(abs(stat), df=n - 1)))
    p_norm = float(2.0 * (1.0 - norm.cdf(abs(stat))))
    return {"n": n, "h": h, "lag_used": lag, "stat": stat, "p_t": p_t, "p_norm": p_norm}

def _winner(mean_diff: float, name_a: str, name_b: str) -> str:
    if not np.isfinite(mean_diff) or abs(mean_diff) < 1e-12:
        return "Tie"
    return name_b if mean_diff > 0 else name_a

def dm_suite(y_true: np.ndarray,
             yhat_a: np.ndarray,
             yhat_b: np.ndarray,
             h: int = 1,
             name_a: str = "Hybrid",
             name_b: str = "ARIMA") -> Dict[str, dict]:
    y = np.asarray(y_true, dtype=float)
    a = np.asarray(yhat_a, dtype=float)
    b = np.asarray(yhat_b, dtype=float)

    losses = {
        "MSE": (_mse_loss(y, a), _mse_loss(y, b)),
        "MAE": (_mae_loss(y, a), _mae_loss(y, b)),
        "sMAPE": (_smape_loss(y, a), _smape_loss(y, b)),
    }

    out = {"compare": f"{name_a} vs {name_b}", "h": int(h), "results": {}}
    for key, (la, lb) in losses.items():
        d = la - lb
        dm = _dm_from_diff(d, h=h, lag=None)
        out["results"][key] = {
            "mean_loss_" + name_a: float(np.mean(la)),
            "mean_loss_" + name_b: float(np.mean(lb)),
            "mean_diff": float(np.mean(d)),
            "dm_stat": dm["stat"],
            "pvalue_t": dm["p_t"],
            "pvalue_norm": dm["p_norm"],
            "n": dm["n"],
            "lag_used": dm["lag_used"],
            "winner": _winner(float(np.mean(d)), name_a, name_b),
        }
    return out
