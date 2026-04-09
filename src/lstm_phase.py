from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Optional
import os, json, random, logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from datetime import datetime
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers
from src.metric import compute_metrics, seasonal_naive_forecast
from src.paths import ensure as ensure_dirs
from src.run_manifest import mark_stage

def _ts() -> str: return datetime.now().strftime("%H:%M:%S")

def log(msg: str) -> None: 
    print(f"[{_ts()}] {msg}", flush=True)

@dataclass
class Config:
    arima_dir: str
    csv_path: str = "data/transactions.csv"
    out_dir: str = "outputs/hybrid_sarima_lstm"
    seasonal_period: int = 7
    lookback: int = 28
    units: int = 16
    dropout: float = 0.2
    learning_rate: float = 1e-3
    batch_size: int = 64
    epochs: int = 100
    patience: int = 12
    hybrid_mode: str = "additive"
    seed: int = 1337

def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)):  return int(o)
        if isinstance(o, (np.ndarray,)):  return o.tolist()
    except Exception:
        pass
    try:
        import pandas as pd
        if isinstance(o, (pd.Timestamp, pd.Period)): return o.isoformat()
    except Exception:
        pass
    return str(o)

def _read_series(path: str, colname: str) -> pd.Series:
    s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    s.name = colname
    return s

def _first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of these files exist: {paths}")

def _load_arima_artifacts(arima_dir: str) -> Dict[str, pd.Series | pd.DataFrame]:
    D_data  = os.path.join(arima_dir, "01_data")
    D_tests = os.path.join(arima_dir, "07_test")
    D_arima = os.path.join(arima_dir, "02_arima")

    try:
        train = _read_series(os.path.join(D_data, "03_train_series.csv"), "y_train")
        test  = _read_series(os.path.join(D_data, "03b_test_series.csv"),  "y_test")
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Required ARIMA train/test splits not found in {D_data}. Ensure ARIMA phase completed successfully.") from e

    val_p = os.path.join(D_data, "03c_val_series.csv")
    val   = _read_series(val_p, "y_val") if os.path.exists(val_p) else pd.Series(dtype=float, name="y_val")

    try:
        test_pred_path = _first_existing(
            os.path.join(D_tests, "12_arima_test_predictions.csv"),
            os.path.join(D_data,  "04_arima_test_predictions.csv"),
        )
        test_pred = pd.read_csv(test_pred_path, index_col=0, parse_dates=True)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"ARIMA test predictions not found. Expected in {D_tests}/ or {D_data}/") from e

    val_pred = pd.DataFrame({"y_true": [], "yhat_arima": [], "arima_residuals": []})
    cand_val = (
        os.path.join(D_data, "04b_arima_val_predictions.csv"),
        os.path.join(D_tests, "04b_arima_val_predictions.csv"),
    )
    for p in cand_val:
        if os.path.exists(p):
            val_pred = pd.read_csv(p, index_col=0, parse_dates=True)
            log(f"[I/O] Found VAL predictions: {os.path.basename(p)}")
            break

    try:
        resid_train_path = _first_existing(
            os.path.join(D_arima, "residuals_train.csv"),
            os.path.join(D_data,  "05_residuals_train_for_lstm.csv"),
            os.path.join(D_data,  "05b_residuals_train_stl_for_lstm.csv"),
        )
        resid_train = _read_series(resid_train_path, "arima_resid_train")
    except FileNotFoundError as e:
        raise FileNotFoundError(f"ARIMA training residuals not found. Expected in {D_arima}/ or {D_data}/") from e

    return dict(train=train, test=test, val=val,
                test_pred=test_pred, val_pred=val_pred, resid_train=resid_train)

def _make_supervised(target: pd.Series, exog: pd.DataFrame, lookback: int):
    if target.index.duplicated().any():
        dup_count = target.index.duplicated().sum()
        log(f"   ⚠️  Target has {dup_count} duplicate indices - aggregating with mean")
        target = target.groupby(level=0).mean()
    
    if exog.index.duplicated().any():
        dup_count = exog.index.duplicated().sum()
        log(f"   ⚠️  Exog has {dup_count} duplicate indices - aggregating with mean")
        exog = exog.groupby(level=0).mean()
    
    df = pd.concat([target.rename("resid"), exog], axis=1).dropna()
    
    resid = df["resid"].astype(float).values
    dowsc = df[["dow_sin", "dow_cos"]].astype(float).values
    dates = df.index

    X_list, y_list, idx_list = [], [], []
    L = int(lookback)
    
    for t in range(L, len(resid)):
        hist = resid[t-L:t]
        dow_t = dowsc[t:t+1, :]
        
        hist_seq = hist.reshape(L, 1)
        dow_seq = np.repeat(dow_t, repeats=L, axis=0)
        
        X_list.append(np.concatenate([hist_seq, dow_seq], axis=1))
        y_list.append(resid[t])
        idx_list.append(dates[t])

    X = np.stack(X_list, axis=0) if X_list else np.zeros((0, L, 3), dtype=float)
    y = np.array(y_list, dtype=float)
    idx = pd.DatetimeIndex(idx_list)
    
    return X, y, idx

def load_dow_features(csvpath: str) -> pd.DataFrame:
    df = pd.read_csv(csvpath, parse_dates=["date"])
    needed = {"date", "dow_sin", "dow_cos"}
    
    if not needed.issubset(df.columns):
        df["dow"] = df["date"].dt.dayofweek
        df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7.0)
    
    feat = df[["date", "dow_sin", "dow_cos"]].copy()
    feat.set_index("date", inplace=True)
    feat.sort_index(inplace=True)
    
    full_range = pd.date_range(start=feat.index.min(), end=feat.index.max(), freq='D')
    feat = feat.reindex(full_range)
    
    missing_mask = feat["dow_sin"].isna()
    if missing_mask.any():
        feat.loc[missing_mask, "dow_sin"] = np.sin(2 * np.pi * feat.index[missing_mask].dayofweek / 7.0)
        feat.loc[missing_mask, "dow_cos"] = np.cos(2 * np.pi * feat.index[missing_mask].dayofweek / 7.0)
    
    return feat

def _build_model(L: int, n_feat: int, units: int, dropout: float, lr: float):
    inp = tf.keras.Input(shape=(L, n_feat))
    x = layers.LSTM(units, return_sequences=False)(inp)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(max(units // 2, 2), activation="relu")(x)
    out = layers.Dense(1, activation="linear")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model

def _evaluate_and_plots(out_root, seasonal_period, test_df: pd.DataFrame, train_series: pd.Series):
    dirs = ensure_dirs(out_root)
    figs = str(dirs.figs); mets = str(dirs.metrics)

    m = seasonal_period
    y_true = pd.Series(test_df["y_true"].values, index=test_df.index)
    yhat_arima  = pd.Series(test_df["yhat_arima"].values, index=test_df.index)
    yhat_hybrid = pd.Series(test_df["yhat_hybrid"].values, index=test_df.index)

    plt.figure()
    plt.plot(y_true.index, y_true.values, label="Actual")
    plt.plot(yhat_hybrid.index, yhat_hybrid.values, label="Hybrid")
    plt.title("TEST: Actual vs Hybrid")
    plt.xlabel("Date"); plt.ylabel("Quantity per day")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(figs, "11_test_actual_vs_pred.png"), bbox_inches="tight"); plt.close()

    tmp = test_df.copy()
    tmp["dow_name"] = tmp.index.day_name()
    grp = tmp.groupby("dow_name")[["y_true", "yhat_hybrid"]].mean()
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    grp = grp.reindex(order)
    plt.figure()
    w = 0.35; x = np.arange(len(grp.index))
    plt.bar(x - w/2, grp["y_true"].values, w, label="Actual")
    plt.bar(x + w/2, grp["yhat_hybrid"].values, w, label="Hybrid")
    plt.xticks(x, grp.index, rotation=30)
    plt.title("TEST: Mean Quantity by Day-of-Week")
    plt.ylabel("Mean quantity"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(figs, "12_dow_mean_actual_vs_pred.png"), bbox_inches="tight"); plt.close()

    arima_metrics  = compute_metrics(y_true.values, yhat_arima.values,  train_series, m)
    hybrid_metrics = compute_metrics(y_true.values, yhat_hybrid.values, train_series, m)
    pd.DataFrame([
        {"model":"ARIMA","sMAPE":arima_metrics["sMAPE"],"RMSE":arima_metrics["RMSE"],"R2":arima_metrics["R2"]},
        {"model":"Hybrid","sMAPE":hybrid_metrics["sMAPE"],"RMSE":hybrid_metrics["RMSE"],"R2":hybrid_metrics["R2"]},
    ]).to_csv(os.path.join(mets, "hybrid_vs_arima_test.csv"), index=False)

    arima_resid  = y_true - yhat_arima
    hybrid_resid = y_true - yhat_hybrid
    plt.figure(); plot_acf(arima_resid.dropna(), lags=40); plt.title("TEST Residual ACF - ARIMA")
    plt.savefig(os.path.join(figs, "15_resid_acf_test_arima.png"), bbox_inches="tight"); plt.close()
    plt.figure(); plot_acf(hybrid_resid.dropna(), lags=40); plt.title("TEST Residual ACF - Hybrid")
    plt.savefig(os.path.join(figs, "16_resid_acf_test_hybrid.png"), bbox_inches="tight"); plt.close()

    return arima_metrics, hybrid_metrics, arima_resid, hybrid_resid

def _dm_test(e1: np.ndarray, e2: np.ndarray, h: int = 1) -> tuple[float, float]:
    e1 = np.asarray(e1); e2 = np.asarray(e2)
    d = (e1**2 - e2**2); d = d - np.nanmean(d)
    n = len(d); L = max(h - 1, 0)
    gamma0 = np.nansum((d - np.nanmean(d))**2) / n
    var = gamma0
    if L > 0:
        for ell in range(1, L+1):
            w = 1 - ell/(L+1)
            cov = np.nansum((d[ell:] - np.nanmean(d)) * (d[:-ell] - np.nanmean(d))) / n
            var += 2 * w * cov
    dm_stat = np.nanmean(d) / np.sqrt(var / n + 1e-12)
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(dm_stat)/sqrt(2))))
    return float(dm_stat), float(p)

def run(cfg: Config):
    np.random.seed(cfg.seed); random.seed(cfg.seed)
    D = ensure_dirs(cfg.out_dir)
    os.makedirs(D.cfg, exist_ok=True)
    os.makedirs(D.lstm, exist_ok=True)
    os.makedirs(D.hybrid, exist_ok=True)

    with open(os.path.join(D.cfg, "00_cfg_lstm.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, default=_json_default)

    log("[I/O] Loading ARIMA artifacts...")
    try:
        A = _load_arima_artifacts(cfg.arima_dir)
    except FileNotFoundError as e:
        log(f"[ERROR] {e}")
        raise

    train_y, test_y, val_y = A["train"], A["test"], A["val"]
    test_pred_df, val_pred_df = A["test_pred"], A["val_pred"]
    resid_train = A["resid_train"]

    try:
        os.makedirs(D.data, exist_ok=True)
        train_copy = pd.Series(pd.to_numeric(train_y, errors="coerce")).dropna()
        train_copy.to_frame("quantity_sold").to_csv(
            os.path.join(D.data, "03_train_series.csv"), index=True
        )
        log("[I/O] Snapshot saved: 01_data/03_train_series.csv")
    except Exception as e:
        log(f"[WARN] Could not snapshot train series for MASE: {e}")

    log("[I/O] Loading DOW sin/cos features...")
    dow_feat = load_dow_features(cfg.csv_path)

    resid_val = None
    if len(val_y) and not val_pred_df.empty:
        resid_val = pd.Series(val_pred_df["y_true"].values - val_pred_df["yhat_arima"].values,
                              index=val_pred_df.index, name="arima_resid_val")

    log("[Prep] Windowizing TRAIN residuals...")
    Xtr, ytr, _ = _make_supervised(resid_train, dow_feat, cfg.lookback)

    Xva = yva = None
    if resid_val is not None and len(resid_val) > cfg.lookback + 1:
        log("[Prep] Windowizing VAL residuals...")
        Xva, yva, _ = _make_supervised(resid_val, dow_feat, cfg.lookback)

    log("[Prep] Preparing TEST feature windows...")
    hist_resid = pd.concat([resid_train, resid_val if resid_val is not None else pd.Series(dtype=float)], axis=0)
    full_dates = pd.date_range(hist_resid.index.min(), test_y.index.max(), freq="D")
    hist_resid = hist_resid.reindex(full_dates)
    test_dates = test_y.index
    L = cfg.lookback

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    if Xtr.shape[0] == 0:
        raise ValueError("Not enough data to build train sequences. Reduce lookback or check residuals length.")
    scaler_x.fit(Xtr[:, :, 0].reshape((-1,1)))
    Xtr_scaled = Xtr.copy()
    Xtr_scaled[:, :, 0] = scaler_x.transform(Xtr[:, :, 0].reshape((-1,1))).reshape(Xtr[:, :, 0].shape)
    ytr_scaled = scaler_y.fit_transform(ytr.reshape(-1,1)).ravel()

    if Xva is not None:
        Xva_scaled = Xva.copy()
        Xva_scaled[:, :, 0] = scaler_x.transform(Xva[:, :, 0].reshape((-1,1))).reshape(Xva[:, :, 0].shape)
        yva_scaled = scaler_y.transform(yva.reshape(-1,1)).ravel()
    else:
        Xva_scaled = None
        yva_scaled = None

    log("[Model] Building LSTM...")
    model = _build_model(cfg.lookback, 3, cfg.units, cfg.dropout, cfg.learning_rate)
    callbacks = []
    if Xva_scaled is not None:
        callbacks.append(tf.keras.callbacks.EarlyStopping(patience=cfg.patience, restore_best_weights=True))
        history = model.fit(Xtr_scaled, ytr_scaled, validation_data=(Xva_scaled, yva_scaled),
                            batch_size=cfg.batch_size, epochs=cfg.epochs, verbose=0, callbacks=callbacks)
    else:
        history = model.fit(Xtr_scaled, ytr_scaled, batch_size=cfg.batch_size,
                            epochs=max(10, cfg.patience*2), verbose=0)

    plt.figure()
    plt.plot(history.history["loss"], label="train_loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="val_loss")
    plt.title("Residual LSTM Training (MSE)")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(D.figs, "14_residual_lstm_training.png"), bbox_inches="tight"); plt.close()

    log("[Predict] Rolling residual forecasts over TEST...")
    yhat_resid_test = []

    for t_date in test_dates:
        window_end = t_date - pd.Timedelta(days=1)
        hist_slice = hist_resid.loc[hist_resid.index <= window_end].dropna()
        
        if len(hist_slice) < L:
            pad = np.zeros(L - len(hist_slice), dtype=float)
            hist_vals = np.concatenate([pad, hist_slice.values.astype(float)], axis=0)
        else:
            hist_vals = hist_slice.values.astype(float)[-L:]
        
        hist_seq = hist_vals.reshape(L, 1)

        if t_date not in dow_feat.index:
            raise KeyError(f"DOW features missing for {t_date}. Check prepared CSV alignment.")
        
        dow_result = dow_feat.loc[t_date, ["dow_sin", "dow_cos"]]
        
        if isinstance(dow_result, pd.DataFrame):
            dow_vec = dow_result.mean(axis=0).values.reshape(1, 2)
        else:
            dow_vec = dow_result.values.reshape(1, 2)
        
        dow_seq = np.repeat(dow_vec, repeats=L, axis=0)

        X_seq = np.concatenate([hist_seq, dow_seq], axis=1).reshape(1, L, 3)
        X_seq_scaled = X_seq.copy()
        X_seq_scaled[:, :, 0] = scaler_x.transform(X_seq[:, :, 0].reshape((-1,1))).reshape(1, L)

        yhat_scaled = model.predict(X_seq_scaled, verbose=0).ravel()[0]
        yhat = scaler_y.inverse_transform([[yhat_scaled]]).ravel()[0]
        yhat_resid_test.append(yhat)
        
        hist_resid.loc[t_date] = yhat

    yhat_resid_test = pd.Series(yhat_resid_test, index=test_dates, name="yhat_lstm_resid")

    yhat_arima_test = pd.Series(test_pred_df["yhat_arima"].values, index=test_pred_df.index, name="yhat_arima")
    y_true_test     = pd.Series(test_pred_df["y_true"].values,       index=test_pred_df.index, name="y_true")

    eps = 1e-8
    if cfg.hybrid_mode.lower() == "multiplicative":
        ratio = yhat_resid_test / np.maximum(np.abs(yhat_arima_test), eps)
        yhat_hybrid = (yhat_arima_test * (1.0 + ratio)).rename("yhat_hybrid")
    else:
        yhat_hybrid = (yhat_arima_test + yhat_resid_test).rename("yhat_hybrid")

    test_out = pd.DataFrame({
        "y_true": y_true_test,
        "yhat_arima": yhat_arima_test,
        "yhat_lstm_resid": yhat_resid_test,
        "yhat_hybrid": yhat_hybrid,
    }, index=test_dates)
    test_out.to_csv(os.path.join(D.tests, "12_hybrid_test_predictions.csv"))

    arima_metrics, hybrid_metrics, arima_resid, hybrid_resid = _evaluate_and_plots(cfg.out_dir, cfg.seasonal_period, test_out, train_y)

    dm_stat, dm_p = _dm_test((y_true_test - yhat_arima_test).values, (y_true_test - yhat_hybrid).values, h=1)
    pd.DataFrame([{"dm_stat": dm_stat, "p_value": dm_p, "loss": "squared_error", "h": 1}]).to_csv(
        os.path.join(D.dm, "13_dm_test_hybrid_vs_arima.csv"), index=False
    )

    lstm_summary = {
        "phase": "LSTM_RESID",
        "lookback": cfg.lookback,
        "units": cfg.units,
        "dropout": cfg.dropout,
        "learning_rate": cfg.learning_rate,
        "batch_size": cfg.batch_size,
        "epochs_trained": int(len(history.history["loss"])),
        "seed": cfg.seed,
        "has_val": bool("val_loss" in history.history),
        "final_loss": float(history.history["loss"][-1]) if history.history["loss"] else None,
        "final_val_loss": float(history.history["val_loss"][-1]) if "val_loss" in history.history and history.history["val_loss"] else None,
    }
    with open(os.path.join(D.lstm, "lstm_summary.json"), "w", encoding="utf-8") as f:
        json.dump(lstm_summary, f, indent=2, default=_json_default)

    hybrid_summary = {
        "hybrid_mode": cfg.hybrid_mode.lower(),
        "metrics_test": {"ARIMA": arima_metrics, "Hybrid": hybrid_metrics},
        "dm_test": {"stat": dm_stat, "p_value": dm_p, "loss": "MSE", "h": 1}
    }
    with open(os.path.join(D.hybrid, "hybrid_summary.json"), "w", encoding="utf-8") as f:
        json.dump(hybrid_summary, f, indent=2, default=_json_default)

    with open(os.path.join(D.cfg, "00_manifest_lstm.json"), "w", encoding="utf-8") as f:
        json.dump({
            "phase": "LSTM_RESID",
            "config": asdict(cfg),
            "lstm_summary_path": str((D.lstm / "lstm_summary.json").as_posix()),
            "hybrid_summary_path": str((D.hybrid / "hybrid_summary.json").as_posix())
        }, f, indent=2, default=_json_default)

    try:
        mark_stage(cfg.out_dir, "lstm", "done")
        mark_stage(cfg.out_dir, "hybrid", "done")
    except Exception:
        pass

    log("=" * 70)
    log(f"LSTM RESIDUAL PHASE (TEST) - METRICS  |  mode={cfg.hybrid_mode.upper()}")
    log(f"- ARIMA  : sMAPE={arima_metrics['sMAPE']:.3f}, RMSE={arima_metrics['RMSE']:.3f}, R²={arima_metrics['R2']:.3f}")
    log(f"- HYBRID : sMAPE={hybrid_metrics['sMAPE']:.3f}, RMSE={hybrid_metrics['RMSE']:.3f}, R²={hybrid_metrics['R2']:.3f}")
    log(f"- DM(Hybrid vs ARIMA, h=1, MSE): stat={dm_stat:.3f}, p={dm_p:.3f}")
    log(f"- Outputs dir: {cfg.out_dir}")
    log("=" * 70)