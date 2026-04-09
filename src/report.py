# src/report.py
from __future__ import annotations
import os, json, tempfile
from typing import Optional, Tuple, Dict, List
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.metric import compute_metrics, format_metrics_for_json
from src.dm_test import dm_suite

def _atomic_write_text(path: str, text: str) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=str(p.parent)) as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    tmp_path.replace(p)

def _atomic_write_json(path: str, obj: dict) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False))

def _ensure(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)

def _atomic_savefig(fig: plt.Figure, out_path: str, dpi: int = 200) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False, dir=str(out.parent)) as tmp:
        fig.savefig(tmp.name, bbox_inches="tight", dpi=dpi)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    tmp_path.replace(out)
    plt.close(fig)

def _first_existing(path: Optional[str]) -> Optional[str]:
    return path if (path and os.path.exists(path)) else None

def _find_csv(run_dir: str, kind: str) -> str:
    cand_dirs = [os.path.join(run_dir, "07_test"), os.path.join(run_dir, "01_data")]
    found: List[str] = []
    for d in cand_dirs:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            lf = f.lower()
            if not lf.endswith(".csv"): 
                continue
            if "test" in lf and ("pred" in lf or "yhat" in lf or "forecast" in lf):
                if kind == "hybrid" and "hybrid" in lf:
                    found.append(os.path.join(d, f))
                elif kind == "arima" and "arima" in lf:
                    found.append(os.path.join(d, f))
    if not found:
        raise FileNotFoundError(f"Could not find a {kind} test predictions CSV in {cand_dirs}.")
    found.sort()
    return found[0]

def _detect_cols(df: pd.DataFrame, for_kind: str = "hybrid") -> Tuple[Optional[str], str, str]:
    date_candidates = ["ds", "date", "timestamp", "time", "day", "dt"]
    truth_candidates = ["y", "y_true", "actual", "target"]
    if for_kind == "hybrid":
        pred_candidates  = ["yhat_hybrid", "hybrid", "yhat", "pred_hybrid", "y_pred"]
    else:  # arima
        pred_candidates  = ["yhat_arima", "arima", "yhat", "pred_arima", "y_pred"]
    dcol = next((c for c in date_candidates if c in df.columns), None)
    ycol = next((c for c in truth_candidates if c in df.columns), None)
    pcol = next((c for c in pred_candidates  if c in df.columns),  None)
    if ycol is None or pcol is None:
        raise ValueError(f"[{for_kind}] Could not find truth/pred columns. Columns: {list(df.columns)}")
    return dcol, ycol, pcol

def _load_train_series(primary_dir: str, baseline_hybrid_csv: Optional[str] = None) -> Optional[pd.Series]:
    cand = os.path.join(primary_dir, "01_data", "03_train_series.csv")
    if os.path.exists(cand):
        try:
            s = pd.read_csv(cand, index_col=0, parse_dates=True).iloc[:, 0]
            return pd.to_numeric(s, errors="coerce").dropna()
        except Exception:
            pass
    if baseline_hybrid_csv:
        base_run_dir = os.path.dirname(os.path.dirname(baseline_hybrid_csv))
        cand2 = os.path.join(base_run_dir, "01_data", "03_train_series.csv")
        if os.path.exists(cand2):
            try:
                s = pd.read_csv(cand2, index_col=0, parse_dates=True).iloc[:, 0]
                return pd.to_numeric(s, errors="coerce").dropna()
            except Exception:
                pass
    return None

def _give_headroom(ax, y):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return
    ymax = y.max()
    ax.set_ylim(top=ymax * 1.18)

def _metric_bars_figure(title: str, labels: List[str], vals: List[float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, [float(v) if np.isfinite(v) else 0.0 for v in vals])
    ax.set_title(title); ax.set_ylabel("Value")
    ymax = max([float(v) if np.isfinite(v) else 0.0 for v in vals]) if vals else 1.0
    ax.set_ylim(0, ymax * 1.18)
    for b, v in zip(bars, vals):
        txt = f"{v:.3f}" if np.isfinite(v) else "—"
        ax.text(b.get_x() + b.get_width()/2., (float(v) if np.isfinite(v) else 0.0) * 1.04, txt,
                ha="center", va="bottom", fontsize=11)
    return fig

def _actual_vs_hybrid_figure(dates, y_true, y_pred) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dates, y_true, label="Actual")
    ax.plot(dates, y_pred, label="Hybrid")
    ax.set_title("Actual vs Hybrid (Test)")
    ax.legend()
    _give_headroom(ax, np.r_[y_true, y_pred])
    fig.tight_layout()
    return fig

def generate_reports(
    run_dir: str,
    seasonal_period: int,
    arima_csv: Optional[str] = None,
    hybrid_csv: Optional[str] = None,
    baseline_hybrid_csv: Optional[str] = None,
    enforce_metrics_gate: bool = True,
) -> Dict[str, object]:
    fig_dir  = os.path.join(run_dir, "08_figures")
    met_dir  = os.path.join(run_dir, "06_metrics")
    _ensure(fig_dir); _ensure(met_dir)

    hyb_csv = _first_existing(hybrid_csv)
    ari_csv = _first_existing(arima_csv)
    if hyb_csv is None:
        hyb_csv = _find_csv(run_dir, "hybrid")
    if ari_csv is None:
        ari_csv = _find_csv(run_dir, "arima")

    df_h = pd.read_csv(hyb_csv)
    dcol_h, ycol_h, pcol_h = _detect_cols(df_h, for_kind="hybrid")
    s_h = df_h[[ycol_h, pcol_h]].replace([np.inf, -np.inf], np.nan).dropna()
    y_true_h = s_h[ycol_h].to_numpy()
    y_pred_h = s_h[pcol_h].to_numpy()

    min_needed = max(3, int(seasonal_period) + 1)
    if len(s_h) < min_needed:
        _atomic_write_text(os.path.join(fig_dir, "blocked.txt"),
                           f"Figures suppressed: too few test rows ({len(s_h)} < {min_needed}).\n")
        for name in ("test_rmse.txt", "test_smape.txt", "test_mase.txt", "test_r2.txt"):
            _atomic_write_text(os.path.join(met_dir, name), "nan\n")
        return {"has_metrics": False, "figures": []}

    if dcol_h and dcol_h in df_h.columns:
        dates_h = pd.to_datetime(df_h[dcol_h]).iloc[-len(s_h):].to_numpy()
    else:
        dates_h = np.arange(len(s_h))

    train_s: Optional[pd.Series] = _load_train_series(run_dir, baseline_hybrid_csv=None)

    met = compute_metrics(y_true_h, y_pred_h, train=train_s, m=int(seasonal_period))
    txts = {
        "test_rmse.txt":  met.get("RMSE", float("nan")),
        "test_smape.txt": met.get("sMAPE", float("nan")),
        "test_mase.txt":  met.get("MASE", float("nan")),
        "test_r2.txt":    met.get("R2",   float("nan")),
    }
    for name, val in txts.items():
        _atomic_write_text(os.path.join(met_dir, name), f"{val}\n")

    has_metrics = all(np.isfinite(v) for v in (met.get("RMSE"), met.get("sMAPE"), met.get("R2"), met.get("MASE")))
    if enforce_metrics_gate and not has_metrics:
        _atomic_write_text(os.path.join(fig_dir, "blocked.txt"),
                           "Figures suppressed: required metrics missing or non-finite.\n")
        return {"has_metrics": False, "figures": []}

    want_06 = os.path.join(fig_dir, "06_test_actual_vs_pred.png")
    want_12 = os.path.join(fig_dir, "12_dow_mean_actual_vs_pred.png")

    if not os.path.exists(want_06):
        df_a = pd.read_csv(ari_csv)
        dcol_a, ya, pa = _detect_cols(df_a, for_kind="arima")
        sub_a = df_a[[ya, pa]].replace([np.inf, -np.inf], np.nan).dropna()
        if dcol_a and dcol_a in df_a.columns:
            dates_a = pd.to_datetime(df_a[dcol_a]).iloc[-len(sub_a):].to_numpy()
        else:
            dates_a = np.arange(len(sub_a))
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(dates_a, sub_a[ya].to_numpy(), label="Actual")
        ax.plot(dates_a, sub_a[pa].to_numpy(), label="ARIMA")
        ax.set_title("TEST: Actual vs ARIMA")
        ax.legend(); fig.tight_layout()
        _atomic_savefig(fig, want_06)

    if not os.path.exists(want_12):
        tmp = df_h.copy()
        if dcol_h and dcol_h in df_h.columns:
            tmp = tmp.iloc[-len(s_h):].copy()
            tmp["__date__"] = pd.to_datetime(tmp[dcol_h])
            tmp["__dow__"] = tmp["__date__"].dt.day_name()
        else:
            dow_names = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            tmp = tmp.iloc[-len(s_h):].copy()
            tmp["__dow__"] = [dow_names[i % 7] for i in range(len(tmp))]
        grp = (tmp[[ycol_h, pcol_h, "__dow__"]]
               .rename(columns={ycol_h:"y_true", pcol_h:"yhat_hybrid"})
               .groupby("__dow__")[["y_true","yhat_hybrid"]].mean())
        order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        grp = grp.reindex(order)
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(grp.index)); w = 0.35
        ax.bar(x - w/2, grp["y_true"].values,  w, label="Actual")
        ax.bar(x + w/2, grp["yhat_hybrid"].values, w, label="Hybrid")
        ax.set_xticks(x); ax.set_xticklabels(grp.index, rotation=30)
        ax.set_title("TEST: Mean Quantity by Day-of-Week")
        ax.set_ylabel("Mean quantity"); ax.legend(); fig.tight_layout()
        _atomic_savefig(fig, want_12)

    fig_index = {"figures_for_ui": [
        os.path.relpath(want_06, run_dir).replace("\\", "/"),
        os.path.relpath(want_12, run_dir).replace("\\", "/"),
    ]}
    _atomic_write_json(os.path.join(fig_dir, "figures_for_ui.json"), fig_index)

    return {"has_metrics": True, "figures": [want_06, want_12]}


def write_metrics_status(run_dir: str) -> Dict[str, object]:
    met_dir = os.path.join(run_dir, "06_metrics")
    Path(met_dir).mkdir(parents=True, exist_ok=True)

    key_map = {"rmse": "RMSE", "smape": "sMAPE", "mase": "MASE", "r2": "R2"}

    raw: Dict[str, float] = {}
    missing: List[str] = []
    for k, canonical in key_map.items():
        p = os.path.join(met_dir, f"test_{k}.txt")
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    raw[canonical] = float(f.read().strip())
            except Exception:
                missing.append(k)
        else:
            missing.append(k)

    has_metrics = all(c in raw and np.isfinite(raw[c]) for c in ("RMSE","sMAPE","R2","MASE"))
    reason = None if has_metrics else ("Missing or non-finite: " + ", ".join(sorted(set(missing))))

    display = (format_metrics_for_json({
        "RMSE": raw.get("RMSE", float("nan")),
        "sMAPE": raw.get("sMAPE", float("nan")),
        "MASE": raw.get("MASE", float("nan")),
        "R2": raw.get("R2", float("nan")),
    }) if has_metrics else {"RMSE":"—","sMAPE":"—","MASE":"—","R2":"—"})

    _atomic_write_json(os.path.join(met_dir, "metrics.json"), {"raw": raw, "display": display})
    status_obj = {"has_metrics": bool(has_metrics), "reason": reason, "required": ["RMSE","sMAPE","MASE","R2"]}
    _atomic_write_json(os.path.join(met_dir, "status.json"), status_obj)
    return status_obj

def generate_dmtest(
    run_dir: str,
    seasonal_period: int,
    arima_csv: Optional[str] = None,
    hybrid_csv: Optional[str] = None,
    h: int = 1,
) -> bool:
    dm_dir = os.path.join(run_dir, "05_dmtest")
    fig_dir = os.path.join(dm_dir, "dm_figs")
    _ensure(dm_dir); _ensure(fig_dir)

    hyb_csv = _first_existing(hybrid_csv)
    ari_csv = _first_existing(arima_csv)
    if hyb_csv is None:
        try: hyb_csv = _find_csv(run_dir, "hybrid")
        except Exception: hyb_csv = None
    if ari_csv is None:
        try: ari_csv = _find_csv(run_dir, "arima")
        except Exception: ari_csv = None

    skip_note = os.path.join(dm_dir, "skipped.txt")
    if os.path.exists(skip_note):
        try: os.remove(skip_note)
        except Exception: pass

    df_h = pd.read_csv(hyb_csv)
    df_a = pd.read_csv(ari_csv)
    _, yh, ph = _detect_cols(df_h, for_kind="hybrid")
    _, ya, pa = _detect_cols(df_a, for_kind="arima")

    def _prep(df, ycol, pcol):
        sub = df[[ycol, pcol]].copy()
        sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
        sub.columns = ["y", "yhat"]
        return sub

    H = _prep(df_h, yh, ph)
    A = _prep(df_a, ya, pa)

    n = min(len(H), len(A))
    H = H.iloc[-n:]
    A = A.iloc[-n:]

    y_true = H["y"].to_numpy()
    yhat_h = H["yhat"].to_numpy()
    yhat_a = A["yhat"].to_numpy()

    out = dm_suite(y_true, yhat_h, yhat_a, h=int(h), name_a="Hybrid", name_b="ARIMA")
    _atomic_write_json(os.path.join(dm_dir, "dm_test.json"), out)

    mse_a = out["results"]["MSE"]["mean_loss_ARIMA"]
    mse_h = out["results"]["MSE"]["mean_loss_Hybrid"]
    p_mse = out["results"]["MSE"]["pvalue_t"]
    winner = out["results"]["MSE"]["winner"]

    fig, ax = plt.subplots(figsize=(9, 6))
    labels = ["ARIMA (MSE)", "Hybrid (MSE)"]
    vals = [mse_a, mse_h]
    bars = ax.bar(labels, [v if np.isfinite(v) else 0.0 for v in vals])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2., (v if np.isfinite(v) else 0.0) * 1.03,
                f"{v:.4f}" if np.isfinite(v) else "—", ha="center", va="bottom")
    ax.set_title("DM Test Summary (loss = MSE)")
    ax.set_ylabel("Mean Loss")
    subtitle = f"h={h}, n={out['results']['MSE']['n']}, p_t={p_mse:.4f}, winner={winner}"
    ax.set_xlabel(subtitle)
    _atomic_savefig(fig, os.path.join(fig_dir, "dm_test_summary.png"))

    return True
