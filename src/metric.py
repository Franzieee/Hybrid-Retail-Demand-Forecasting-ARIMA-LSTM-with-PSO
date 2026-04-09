from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict

def seasonal_naive_forecast(train: pd.Series, test_index: pd.DatetimeIndex, m: int) -> pd.Series:
    last_season = train.iloc[-m:].values
    reps = int(np.ceil(len(test_index) / m))
    yhat = np.tile(last_season, reps)[:len(test_index)]
    return pd.Series(yhat, index=test_index)

def mase(y_true: np.ndarray, y_pred: np.ndarray, train: pd.Series, m: int) -> float:
    if train is None or len(train) <= m:
        return float("nan")
    denom = np.mean(np.abs(train.values[m:] - train.values[:-m]))
    if not np.isfinite(denom) or denom == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)) / denom)

def compute_metrics(y_true_s, y_pred_s, train: pd.Series, m: int) -> Dict[str, float]:
    if isinstance(y_true_s, (pd.Series, pd.DataFrame)): y_true = np.asarray(y_true_s).ravel()
    else: y_true = np.asarray(y_true_s).ravel()
    if isinstance(y_pred_s, (pd.Series, pd.DataFrame)): y_pred = np.asarray(y_pred_s).ravel()
    else: y_pred = np.asarray(y_pred_s).ravel()

    n = min(len(y_true), len(y_pred))
    y_true, y_pred = y_true[:n], y_pred[:n]

    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    smape = float(np.mean(200.0 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)))

    with np.errstate(divide="ignore", invalid="ignore"):
        ape = np.abs((y_true - y_pred) / y_true)
        ape = ape[np.isfinite(ape)]
    mape = float(np.mean(ape)) if ape.size else float("nan")

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    mase_v = mase(y_true, y_pred, train=train, m=m)

    return {"RMSE": rmse, "MAE": mae, "sMAPE": smape, "MAPE": mape, "R2": r2, "MASE": mase_v}

def format_metrics_for_json(raw: Dict[str, float]) -> Dict[str, str]:
    def _fmt_num(v: float, as_percent: bool = False) -> str:
        if v is None or not np.isfinite(v):
            return "—"
        if as_percent:
            return f"{v:.2f}%"
        return f"{v:.2f}"

    return {
        "sMAPE": _fmt_num(raw.get('sMAPE'), as_percent=True),
        "RMSE": _fmt_num(raw.get("RMSE")),
        "MASE": _fmt_num(raw.get("MASE")),
        "R2": _fmt_num(raw.get("R2")),
    }

    return out
