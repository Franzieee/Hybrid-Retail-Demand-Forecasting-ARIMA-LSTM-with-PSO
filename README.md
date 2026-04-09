# Hybrid Retail Demand Forecasting (ARIMA + LSTM with PSO)

This repository implements a hybrid demand forecasting pipeline that combines:
- **SARIMA** for capturing linear trend + seasonality,
- **LSTM** for modeling nonlinear residuals,
- **PSO** (Particle Swarm Optimization) for tuning hyperparameters.

Final results show **incremental but consistent improvements** of the hybrid (additive mode) over ARIMA-only on the held-out test set.

---

## Project Layout

├─ data/
│ ├─ orders.csv
│ ├─ order_products_prior.csv # single or double underscore supported
│ ├─ order_products_train.csv # single or double underscore supported
│ ├─ products.csv
│ ├─ departments.csv
│ └─ transactions.csv # produced by prepare_instacart.py
├─ outputs/ # all figures/metrics/predictions land here (git-ignored)
├─ scripts/
│ ├─ clean_outputs.py # remove generated artifacts
│ ├─ print_metrics.py # summarize metrics JSONs
│ └─ quick_dm.py # quick Diebold–Mariano test helper
├─ src/
│ ├─ init.py
│ ├─ prepare_instacart.py # build transactions.csv (multi-year window + DOW features)
│ ├─ arima_phase.py # STL, ADF, ARIMA grid search, diagnostics
│ ├─ lstm_phase.py # LSTM on ARIMA residuals + hybrid fusion
│ ├─ lstm_only.py # direct LSTM baseline on original series
│ ├─ pso_tuner.py # lightweight PSO for hyperparameter tuning
│ ├─ metric.py, plot.py # helpers
│ ├─ main.py # CLI entrypoint
│ └─ run_manifest.py # batch runner for saved configs
├─ requirements.txt
└─ README.md


> **Note:** Code-only repo. No raw Instacart data or outputs are tracked. `outputs/` is created at runtime and ignored by Git.

---

## Prerequisites

- Python 3.9+ (3.10–3.12 recommended)
- A C/C++ build toolchain if required (Windows: Build Tools for Visual Studio)

---

## Setup

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

If activation fails:

> **Note:** Code-only repo. No raw Instacart data or outputs are tracked. `outputs/` is created at runtime and ignored by Git.

---

## Prerequisites

- Python 3.9+ (3.10–3.12 recommended)
- A C/C++ build toolchain if required (Windows: Build Tools for Visual Studio)

---

## Setup

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

==========================================================================

USAGE

# ========= 0) Fast API =========
python -m src.server_fastapi

# ========= 1)(Optional) Rebuild CSV =========
python -m src.prepare_instacart --data_dir data --out_csv data\transactions.csv

# ========= 2) Run ARIMA Phase =========
python -m src.main arima `
  --csv_path data\transactions.csv `
  --output_dir final_outputs\sarima `
  --seasonal_period 7

# ========= 3) Run LSTM Residual + Hybrid (Final Additive) =========
python -m src.main lstm_resid `
  --arima_dir final_outputs\sarima `
  --csv_path data\transactions.csv `
  --out_dir final_outputs\hyb_lstm_final `
  --lookback 28 `
  --units 16 `
  --dropout 0.2 `
  --learning_rate 0.001 `
  --hybrid_mode additive `
  --epochs 120 `
  --patience 15

# ========= 4) (Optional) PSO Hyperparameter Tuning =========
python -m src.main pso_search `
  --arima_dir outputs\sarima `
  --csv_path data\transactions.csv `
  --out_dir outputs\pso_search

# ========= 5) TLSTM-only Baseline =========
python -m src.main lstm_only --output_dir outputs\lstm_only

USAGE SEQUENCE TO OUTPUT IMAGES
python -m src.main arima --csv_path data\transactions.csv --output_dir final_outputs\sarima --seasonal_period 7 --arima_mode sarima

python -m src.main lstm_resid --arima_dir final_outputs\sarima --csv_path data\transactions.csv --out_dir final_outputs\hyb_lstm_final --seasonal_period 7 --lookback 28 --units 16 --dropout 0.2 --learning_rate 0.001 --batch_size 64 --epochs 120 --patience 15 --hybrid_mode additive --seed 1337

python -m src.main report --run_dir final_outputs\hyb_lstm_final --seasonal_period 7

----------------------------------------

Artifacts:

08_figures/11_test_actual_vs_pred.png → Line plot (actual vs forecast)
08_figures/12_dow_mean_actual_vs_pred.png → Bar chart by day-of-week
08_figures/15_resid_acf_test_arima.png vs 08_figures/16_resid_acf_test_hybrid.png → Residual ACF
06_metrics/hybrid_vs_arima_test.csv → Final metrics table
01_data/13_dm_test_hybrid_vs_arima.csv → DM test output

----------------------------------------

Batch runs (manifest)
To replay a saved configuration (paths/params) without retyping CLI flags:

python src/run_manifest.py --manifest path/to/manifest.json

=
Example structure:

{
  "task": "lstm_resid",
  "csv_path": "data/transactions.csv",
  "arima_dir": "outputs/sarima",
  "out_dir": "outputs/hyb_lstm_final",
  "lookback": 28,
  "units": 16,
  "dropout": 0.2,
  "learning_rate": 0.001,
  "hybrid_mode": "additive"
}

----------------------------------------

Notes & tips:

- Gate: If ARIMA residuals pass Ljung–Box (p > 0.05), LSTM is skipped.
- PSO runtime: Scales with particles × iters × folds × epochs.
- Encoding: If λ or UTF-8 symbols fail on Windows console, use chcp 65001 or set $env:PYTHONIOENCODING="utf-8".
- Reproducibility: All runs timestamped under outputs/; artifacts are not tracked by Git.
- Dataset not included due to size/privacy

----------------------------------------

CLI help:

python src/main.py --help
python src/main.py arima --help
python src/main.py lstm_resid --help
python src/main.py lstm_only --help

==========================================================================
