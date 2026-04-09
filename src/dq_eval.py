from __future__ import annotations
import argparse, json, os
import numpy as np, pandas as pd

def compute(original: str, recovered: str, tolerance: float = 0.5) -> dict:
    if tolerance <= 0:
        raise ValueError(f"Tolerance must be positive, got {tolerance}")
     
    a = pd.read_csv(original, parse_dates=["date"])[["date","quantity_sold"]].rename(columns={"quantity_sold":"q"})
    b = pd.read_csv(recovered, parse_dates=["date"])[["date","quantity_sold"]].rename(columns={"quantity_sold":"q"})
    m = a.merge(b, on="date", how="inner", suffixes=("_orig","_rec"))
    y_true = pd.to_numeric(m["q_orig"], errors="coerce").values
    y_rec  = pd.to_numeric(m["q_rec"], errors="coerce").values
    mask = ~np.isnan(y_true) & ~np.isnan(y_rec)

    data_scale = a["q"].mean()
    if data_scale > 1000 and tolerance < 1:
        suggested = data_scale * 0.01  # 1% of mean
        print(f"[WARN] Tolerance {tolerance} may be too small for data scale {data_scale:.0f}. Consider ~{suggested:.1f}")

    if mask.sum() == 0:
        return {"DQ_MAE": None, "DQ_RMSE": None, "DQ_ACC": None, "n": 0}
    y_true = y_true[mask]; y_rec = y_rec[mask]
    mae = float(np.mean(np.abs(y_rec - y_true)))
    rmse = float(np.sqrt(np.mean((y_rec - y_true)**2)))
    acc = float(np.mean(np.abs(y_rec - y_true) <= tolerance))
    return {"DQ_MAE": mae, "DQ_RMSE": rmse, "DQ_ACC": acc, "n": int(mask.sum()), "tolerance": tolerance}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--recovered", required=True)
    ap.add_argument("--out", required=True, help="Path to metrics.json")
    ap.add_argument("--tolerance", type=float, default=0.5)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    m = compute(args.original, args.recovered, args.tolerance)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    print(f"Wrote DQ metrics → {args.out}")
    print(m)

if __name__ == "__main__":
    main()
