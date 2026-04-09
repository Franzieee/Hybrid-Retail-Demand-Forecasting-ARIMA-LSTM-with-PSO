from __future__ import annotations
import json, os, random
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, Dict, Any
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.metric import compute_metrics, seasonal_naive_forecast
from src.plot import plot_boxplot, plot_decomp, plot_actual_vs_pred
from src.paths import ensure as ensure_dirs
from src.run_manifest import mark_stage

def _ts() -> str: return datetime.now().strftime("%H:%M:%S")
def log(msg: str) -> None: print(f"[{_ts()}] {msg}", flush=True)

def _atomic_write_json(path: str, obj: dict) -> None:
    import tempfile, json, os
    pdir = os.path.dirname(path)
    os.makedirs(pdir, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=pdir) as tmp:
        json.dump(obj, tmp, indent=2, ensure_ascii=False, default=_json_default)
        tpath = tmp.name
    os.replace(tpath, path)

def _json_default(o):
    from pathlib import Path
    if isinstance(o, range): return list(o)
    if isinstance(o, set): return list(o)
    if isinstance(o, Path): return str(o)
    try:
        import numpy as np
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.ndarray,)): return o.tolist()
    except Exception:
        pass
    try:
        import pandas as pd
        if isinstance(o, (pd.Timestamp, pd.Period)): return o.isoformat()
    except Exception:
        pass
    return str(o)

@dataclass
class Config:
    csv_path: str = "data/transactions.csv"
    output_dir: str = "outputs/run_xxx"
    date_col: str = "transaction_date"
    target_metric: str = "quantity"
    filter_store_id: Optional[int] = None
    filter_product_id: Optional[int] = None
    filter_category_id: Optional[int] = None
    resample_freq: str = "D"
    seasonal_period: int = 7
    seed: int = 42
    arima_mode: str = "sarima"
    arima_p_range: range = range(0, 4)
    arima_d_candidates: Tuple[int, ...] = (1,)
    arima_q_range: range = range(0, 4)
    seasonal_P_range: range = range(0, 2)
    seasonal_D_candidates: Tuple[int, ...] = (0, 1)
    seasonal_Q_range: range = range(0, 2)
    dow_baseline: int = 6

def _apply_filters(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if cfg.filter_store_id is not None and "store_id" in df.columns:
        df = df[df["store_id"] == cfg.filter_store_id]
    if cfg.filter_product_id is not None and "product_id" in df.columns:
        df = df[df["product_id"] == cfg.filter_product_id]
    if cfg.filter_category_id is not None and "category_id" in df.columns:
        df = df[df["category_id"] == cfg.filter_category_id]
    return df

def _one_step_forecast_test(fitted_res, test_index, y_test: pd.Series,
                            exog_test: Optional[pd.DataFrame] = None) -> pd.Series:
    res = fitted_res
    preds = []
    for t in test_index:
        x_t = exog_test.loc[[t]] if exog_test is not None else None
        fc = res.get_forecast(steps=1, exog=x_t)
        yhat_t = float(fc.predicted_mean.iloc[0])
        preds.append(yhat_t)
        y_t = float(y_test.loc[t])
        try:
            res = res.append(endog=[y_t], exog=x_t, refit=False)
        except Exception:
            res = res.append(endog=[yhat_t], exog=x_t, refit=False)
    return pd.Series(preds, index=test_index, name="yhat_arima")

def _build_exog_dow(df: pd.DataFrame, date_col: str, dow_baseline: int) -> pd.DataFrame:
    if "dow" not in df.columns:
        raise KeyError("Expected 'dow' in prepared CSV. (Run prepare_instacart.py / cleaning first.)")
    idx = pd.to_datetime(df[date_col])
    dummies = pd.get_dummies(df["dow"].astype(int), prefix="dow", drop_first=False)
    for k in range(7):
        col = f"dow_{k}"
        if col not in dummies.columns:
            dummies[col] = 0
    dummies = dummies[[f"dow_{k}" for k in range(7)]]
    base_col = f"dow_{int(dow_baseline)}"
    if base_col in dummies.columns:
        dummies = dummies.drop(columns=[base_col])
    dummies.index = idx
    return dummies.sort_index()

def load_series_and_exog(cfg: Config) -> Tuple[pd.Series, Optional[pd.DataFrame]]:
    df = pd.read_csv(cfg.csv_path)
    date_col = cfg.date_col if cfg.date_col in df.columns else ("date" if "date" in df.columns else None)
    if date_col is None:
        raise KeyError(f"No date column found. Expected '{cfg.date_col}' or 'date' in {cfg.csv_path}")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    df = _apply_filters(df, cfg)

    if cfg.target_metric.lower() == "quantity":
        if "quantity_sold" in df.columns:
            df["value"] = pd.to_numeric(df["quantity_sold"], errors="coerce")
        elif "quantity" in df.columns:
            df["value"] = pd.to_numeric(df["quantity"], errors="coerce")
        else:
            raise KeyError("For target_metric='quantity', expected 'quantity_sold' (or 'quantity').")
    elif cfg.target_metric.lower() == "revenue":
        for col in ("unit_price", "quantity_sold"):
            if col not in df.columns:
                raise KeyError(f"For 'revenue', missing required column '{col}'.")
        disc = (df.get("discount_percentage", 0.0)).fillna(0).astype(float) / 100.0
        eff_price = df["unit_price"].astype(float) * (1.0 - disc)
        df["value"] = eff_price * df["quantity_sold"].astype(float)
    else:
        raise ValueError("target_metric must be 'quantity' or 'revenue'.")

    s = (
        df.set_index(df[date_col])
          .groupby(pd.Grouper(freq=cfg.resample_freq))["value"]
          .sum()
          .astype(float)
          .sort_index()
    )
    idx = pd.date_range(s.index.min(), s.index.max(), freq=cfg.resample_freq)
    s = s.reindex(idx, fill_value=0.0)
    s.index.name = date_col
    s.name = cfg.target_metric

    X: Optional[pd.DataFrame] = None
    if cfg.arima_mode.lower() == "arimax_dow":
        df_daily = (
            df.set_index(df[date_col])
              .groupby(pd.Grouper(freq=cfg.resample_freq))
              .agg({"dow": "first"})
              .reindex(idx)
              .reset_index()
              .rename(columns={"index": date_col})
        )
        X = _build_exog_dow(df_daily, date_col=date_col, dow_baseline=cfg.dow_baseline)
        X = X.reindex(s.index)
    return s, X

def chronological_split(y: pd.Series, X: Optional[pd.DataFrame], train_ratio=0.70, test_ratio=0.20):
    n = len(y)
    n_train = int(n * train_ratio)
    n_test = int(n * test_ratio)
    train_y = y.iloc[:n_train]
    test_y  = y.iloc[n_train:n_train + n_test]
    val_y   = y.iloc[n_train + n_test:]
    if X is None:
        return (train_y, test_y, val_y, None, None, None)
    train_X = X.iloc[:n_train, :]
    test_X  = X.iloc[n_train:n_train + n_test, :]
    val_X   = X.iloc[n_train + n_test:, :]
    return train_y, test_y, val_y, train_X, test_X, val_X

CONVERGENCE_PENALTY = 25.0

def stl_decompose(train: pd.Series, period: int):
    stl = STL(train, period=period, robust=True)
    res = stl.fit()
    return res.trend, res.seasonal, res.resid

def adf_summary(x: pd.Series) -> dict:
    x = x.dropna()
    stat, pvalue, _, _, crit, _ = adfuller(x, autolag="AIC")
    return {"stat": stat, "pvalue": pvalue, "crit": crit}

def _fit_sarimax(endog: pd.Series,
                 order: Tuple[int,int,int],
                 seasonal_order: Tuple[int,int,int,int],
                 exog: Optional[pd.DataFrame],
                 maxiter: int = 500):
    model = SARIMAX(endog, order=order, seasonal_order=seasonal_order,
                    exog=exog, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False, maxiter=maxiter)
    return res

def _aicc(llf: float, nobs: int, k_params: int) -> float:
    aic = 2 * k_params - 2 * llf
    adj = (2 * k_params * (k_params + 1)) / max(nobs - k_params - 1, 1)
    return aic + adj

def grid_search(y: pd.Series,
                X: Optional[pd.DataFrame],
                cfg: Config) -> Dict[str, Any]:
    best = {"crit": np.inf, "order": None, "seasonal_order": None, "model": None}
    n = len(y); mode = cfg.arima_mode.lower()

    for d in cfg.arima_d_candidates:
        for p in cfg.arima_p_range:
            for q in cfg.arima_q_range:
                if mode == "sarima":
                    for D in cfg.seasonal_D_candidates:
                        for P in cfg.seasonal_P_range:
                            for Q in cfg.seasonal_Q_range:
                                try:
                                    res = _fit_sarimax(y, (p,d,q), (P,D,Q,cfg.seasonal_period), None)
                                    k = res.params.size
                                    crit = _aicc(res.llf, n, k)
                                    if not bool(getattr(res, "mle_retvals", {}).get("converged", True)):
                                        crit += 25.0
                                    if crit < best["crit"]:
                                        best = {"crit": crit, "order": (p,d,q), "seasonal_order": (P,D,Q,cfg.seasonal_period), "model": res}
                                except Exception:
                                    continue
                else:
                    try:
                        res = _fit_sarimax(y, (p,d,q), (0,0,0,0), X)
                        k = res.params.size
                        crit = _aicc(res.llf, n, k)
                        if not bool(getattr(res, "mle_retvals", {}).get("converged", True)):
                            crit += CONVERGENCE_PENALTY
                        if crit < best["crit"]:
                            best = {"crit": crit, "order": (p,d,q), "seasonal_order": (0,0,0,0), "model": res}
                    except Exception:
                        continue
    if best["model"] is None:
        raise RuntimeError("No model could be fit; adjust p/q/d (and P/D/Q for SARIMA) or transform the series.")
    return best

def main(cfg: Config):
    np.random.seed(cfg.seed); random.seed(cfg.seed)
    D = ensure_dirs(cfg.output_dir)

    _atomic_write_json(str(D.cfg / "00_cfg_snapshot.json"), asdict(cfg))

    y, X = load_series_and_exog(cfg)
    plot_boxplot(y, str(D.figs / "01_boxplot_raw_full.png"))

    train, test, val, Xtr, Xte, Xva = chronological_split(y, X, 0.70, 0.20)
    log(f"[Split] train={len(train)}, test={len(test)}, val={len(val)}")

    q1, q3 = train.quantile(0.25), train.quantile(0.75)
    iqr = q3 - q1; lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    log(f"[Outliers] train whiskers: lower={lower:.4f}, upper={upper:.4f}")

    cap = lambda s: s.clip(lower, upper)
    train_c, test_c, val_c = cap(train), cap(test), cap(val)

    pd.Series(train_c, name="y_train").to_csv(D.data / "03_train_series.csv")
    pd.Series(test_c,  name="y_test").to_csv( D.data / "03b_test_series.csv")
    pd.Series(val_c,   name="y_val").to_csv(  D.data / "03c_val_series.csv")

    trend, seas, resid = stl_decompose(train_c, cfg.seasonal_period)
    plot_decomp(train_c.index, trend, seas, resid, str(D.figs / "04_stl_train.png"))
    pd.Series(resid, index=train_c.index, name="stl_residual_train").dropna().to_csv(D.data / "05b_residuals_train_stl_for_lstm.csv")

    ts_train = (trend + seas).dropna()
    ts_train_diff = ts_train.diff().dropna()
    adf = adf_summary(ts_train_diff)
    log(f"[ADF] 1st-diff(Trend+Seasonality) p={adf['pvalue']:.4f} (p<0.05 => stationary)")

    log(f"[Search] Mode={cfg.arima_mode.upper()} -- scanning orders...")
    best = grid_search(train_c, Xtr, cfg)
    model = best["model"]
    converged = bool(getattr(model, "mle_retvals", {}).get("converged", True))
    log(f"[Best] order={best['order']} seasonal={best['seasonal_order']} AICc={best['crit']:.2f} converged={converged}")

    h_val = len(val_c)
    exog_test = Xte if Xte is not None else None
    exog_val  = Xva if Xva is not None else None

    arima_fc_test = _one_step_forecast_test(model, test_c.index, test_c, exog_test)
    arima_fc_val = pd.Series(dtype=float, index=val_c.index, name="yhat_arima")
    if h_val > 0:
        fc_val = model.get_forecast(steps=h_val, exog=exog_val)
        arima_fc_val = pd.Series(fc_val.predicted_mean.values, index=val_c.index, name="yhat_arima")

    test_results = pd.DataFrame({"y_true": test_c.values, "yhat_arima": arima_fc_test.values}, index=test_c.index)
    test_results["arima_residuals"] = test_results["y_true"] - test_results["yhat_arima"]
    (D.tests / "12_arima_test_predictions.csv").write_text(test_results.to_csv())

    plot_actual_vs_pred(
        test_results.index, test_results["y_true"], test_results["yhat_arima"],
        f"{cfg.arima_mode.upper()} Test Forecast ({cfg.target_metric})",
        str(D.figs / "06_test_actual_vs_pred.png"),
    )

    if h_val > 0:
        val_results = pd.DataFrame({"y_true": val_c.values, "yhat_arima": arima_fc_val.values}, index=val_c.index)
        val_results["arima_residuals"] = val_results["y_true"] - val_results["yhat_arima"]
        (D.data / "04b_arima_val_predictions.csv").write_text(val_results.to_csv())

    m = cfg.seasonal_period
    yhat_naive_test = seasonal_naive_forecast(train_c, test_c.index, m)
    arima_test = compute_metrics(test_results["y_true"], test_results["yhat_arima"], train_c, m)
    naive_test = compute_metrics(test_results["y_true"], yhat_naive_test,              train_c, m)

    train_in_sample_resid = pd.Series(model.resid, index=train_c.index[-len(model.resid):], name="arima_residual_train")
    train_in_sample_resid.to_csv(D.arima / "residuals_train.csv")

    plt.figure(); plt.plot(train_in_sample_resid.index, train_in_sample_resid.values)
    plt.title("ARIMA Training Residuals")
    plt.savefig(D.figs / "08_residuals_train.png", bbox_inches="tight"); plt.close()

    plt.figure(); plot_acf(train_in_sample_resid.dropna(), lags=40); plt.title("ACF of Training Residuals")
    plt.savefig(D.figs / "09_residual_acf.png", bbox_inches="tight"); plt.close()

    lb = acorr_ljungbox(train_in_sample_resid.dropna(), lags=[10, 20], return_df=True)
    lb.to_csv(D.data / "10_ljungbox.csv")

    per = pd.DataFrame([{
        "series_id": "global",
        "split": "test",
        "smape": arima_test["sMAPE"],
        "r2": arima_test["R2"],
        "mode": cfg.arima_mode.lower(),
        "order": str(best["order"]),
        "seasonal_order": str(best["seasonal_order"]),
    }])
    (D.metrics / "arima_per_series.csv").write_text(per.to_csv(index=False))

    arima_summary = {
        "mode": cfg.arima_mode.lower(),
        "order": list(best["order"]),
        "seasonal_order": list(best["seasonal_order"]),
        "aicc": float(best["crit"]),
        "converged": bool(converged),
        "adf_p": float(adf["pvalue"]),
        "split_sizes": {"train": int(len(train_c)), "test": int(len(test_c)), "val": int(len(val_c))},
        "metrics_test": {"sMAPE": float(arima_test["sMAPE"]), "R2": float(arima_test["R2"])},
        "baseline_test": {"sMAPE": float(naive_test["sMAPE"]), "R2": float(naive_test["R2"])},
    }
    _atomic_write_json(str(D.arima / "arima_summary.json"), arima_summary)

    log("=" * 70)
    log("ARIMA PHASE SUMMARY (TEST)")
    log(f"- Mode: {cfg.arima_mode.upper()}")
    log(f"- Split sizes: train={len(train_c)}, test={len(test_c)}, val={len(val_c)}")
    log(f"- Best order: {best['order']}  seasonal: {best['seasonal_order']}  | AICc: {best['crit']:.2f} | converged={converged}")
    log(f"- Metrics (Model): sMAPE={arima_test['sMAPE']:.3f}, R²={arima_test['R2']:.3f}")
    log(f"- Baseline (Seasonal Naive): sMAPE={naive_test['sMAPE']:.3f}, R²={naive_test['R2']:.3f}")
    log(f"- Outputs dir: {D.root}")
    log("=" * 70)

    try:
        mark_stage(cfg.output_dir, "arima", "done")
    except Exception:
        pass

def run(cfg: Config):
    try:
        return main(cfg)
    except Exception:
        try:
            mark_stage(cfg.output_dir, "arima", "failed")
        except Exception:
            pass
        raise