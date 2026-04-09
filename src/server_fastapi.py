
import asyncio
import json
import uuid
import sys
import shutil
import random
import time
import pandas as pd
import numpy as np
import os
import signal
from __future__ import annotations
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime, timedelta
from typing import List
from fastapi import HTTPException
from pydantic import BaseModel, Field, field_validator
from fastapi import FastAPI, UploadFile, File, Form, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from threading import Lock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from src.arima_phase import Config as ArimaConfig, run as run_arima
from src.lstm_phase import Config as LstmConfig, run as run_lstm_resid
from src.report import generate_reports, write_metrics_status
from src.run_manifest import record_run, mark_stage, finalize_run

class PipelineConfig(BaseModel):
    seasonal_period: int = Field(7, ge=2, le=365)
    seed: int = Field(1337, ge=0)
    date_col: str = Field("transaction_date", min_length=1)
    arima_mode: str = Field("sarima", pattern="^(sarima|arimax_dow)$")
    lookback: int = Field(28, ge=7, le=365)
    units: int = Field(16, ge=8, le=512)
    dropout: float = Field(0.2, ge=0.0, le=0.8)
    learning_rate: float = Field(1e-3, gt=0.0, le=1.0)
    batch_size: int = Field(64, ge=16, le=256)
    epochs: int = Field(100, ge=10, le=500)
    patience: int = Field(15, ge=5, le=100)
    hybrid_mode: str = Field("additive", pattern="^(additive|multiplicative)$")
    
    @field_validator('seasonal_period')
    @classmethod
    def validate_seasonal(cls, v):
        if v not in [7, 12, 24, 30, 52, 365]:
            raise ValueError(f"seasonal_period {v} not in common values")
        return v

app = FastAPI(
    title="Hybrid Forecast API",
    description="ARIMA + LSTM Hybrid Forecasting Pipeline",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUTS_DIR = (REPO_ROOT / "outputs").resolve()
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = (REPO_ROOT / "data").resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

FINAL_OUTPUTS_DIR = (REPO_ROOT / "final_outputs").resolve()
if FINAL_OUTPUTS_DIR.exists():
    app.mount("/runs", StaticFiles(directory=str(FINAL_OUTPUTS_DIR)), name="runs")

RUN_LOGS: Dict[str, list[str]] = {}
RUN_TASKS: Dict[str, asyncio.Task] = {}
RUN_RESULTS: Dict[str, Dict[str, Any]] = {}
_STATE_LOCK = Lock()

def log_to_run(run_id: str, msg: str):
    with _STATE_LOCK:
        if run_id not in RUN_LOGS:
            RUN_LOGS[run_id] = []
        RUN_LOGS[run_id].append(msg)
    print(f"[{run_id[:8]}] {msg}")

def create_run_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:6]
    run_dir = OUTPUTS_DIR / f"run_{timestamp}_{short}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir

async def save_uploaded_csv(run_dir: Path, csv: UploadFile) -> Path:
    data_dir = run_dir / "01_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = data_dir / csv.filename
    
    with open(csv_path, "wb") as f:
        await asyncio.to_thread(shutil.copyfileobj, csv.file, f)
    
    return csv_path

def find_columns_flexible(df: pd.DataFrame) -> tuple[str, str]:
    columns_lower = {col.lower(): col for col in df.columns}
    
    date_col = None
    for candidate in ['date', 'transaction_date', 'order_date', 'timestamp', 'datetime']:
        if candidate in columns_lower:
            date_col = columns_lower[candidate]
            break
    
    if not date_col:
        raise ValueError(f"No date column found. Available: {list(df.columns)}")
    
    qty_col = None
    for candidate in ['quantity_sold', 'quantity', 'qty', 'units', 'amount']:
        if candidate in columns_lower:
            qty_col = columns_lower[candidate]
            break
    
    if not qty_col:
        raise ValueError(f"No quantity column found. Available: {list(df.columns)}")
    
    return date_col, qty_col

def aggregate_product_to_daily(product_csv_path: Path, output_path: Path) -> Path:
    try:
        df = pd.read_csv(product_csv_path)
        
        date_col, qty_col = find_columns_flexible(df)
        
        print(f"[AGGREGATE] Using date_col={date_col}, qty_col={qty_col}")
        
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.dropna(subset=[date_col])
        
        df[qty_col] = pd.to_numeric(df[qty_col], errors='coerce')
        df = df.dropna(subset=[qty_col])
        
        daily = df.groupby(date_col)[qty_col].sum().reset_index()
        daily.columns = ['date', 'quantity_sold']
        
        daily = daily.sort_values('date')
        
        daily.to_csv(output_path, index=False)
        
        print(f"[AGGREGATE] Created {len(daily)} daily records from {len(df)} product transactions")
        print(f"[AGGREGATE] Date range: {daily['date'].min()} to {daily['date'].max()}")
        
        return output_path
        
    except Exception as e:
        raise ValueError(f"Failed to aggregate product data: {e}")

def update_latest_pointer(run_dir: Path):
    latest_file = OUTPUTS_DIR / "latest"
    with open(latest_file, "w", encoding="utf-8") as f:
        f.write(run_dir.name)

def to_url(path: Optional[Path]) -> Optional[str]:
    if not path or not path.exists():
        return None
    try:
        rel = path.resolve().relative_to(OUTPUTS_DIR)
        return "/outputs/" + str(rel).replace("\\", "/")
    except ValueError:
        return None

def validate_csv(csv_path: Path, date_col: str) -> str:
    try:
        df = pd.read_csv(csv_path, nrows=200)
        headers_lower = [str(c).strip().lower() for c in df.columns]
        headers_map = {str(c).strip().lower(): c for c in df.columns}

        aliases = ["date", "order_date", "ds", "timestamp", "datetime", "transaction_date"]
        chosen_date_col = None

        if date_col:
            if date_col.lower() in headers_lower:
                chosen_date_col = headers_map[date_col.lower()]

        if not chosen_date_col:
            for a in aliases:
                if a in headers_lower:
                    chosen_date_col = headers_map[a]
                    break

        if not chosen_date_col:
            raise ValueError(
                f"CSV must have a date column (provided date_col='{date_col}' not found). "
                f"Tried common aliases: {aliases}"
            )

        sample = df[chosen_date_col].dropna().astype(str).head(20)
        valid_dates = pd.to_datetime(sample, errors='coerce').notna().sum()
        
        if valid_dates < 5:
            raise ValueError(f"Column '{chosen_date_col}' has too few valid dates ({valid_dates}/20 sample)")
        
        return chosen_date_col  # Return the actual column name

    except Exception as e:
        raise ValueError(f"Invalid CSV: {str(e)}")

def find_latest_run() -> Optional[Path]:
    if not OUTPUTS_DIR.exists():
        return None

    latest_file = OUTPUTS_DIR / "latest"
    if latest_file.exists():
        try:
            run_name = latest_file.read_text().strip()
            run_dir = OUTPUTS_DIR / run_name
            if run_dir.exists():
                return run_dir
        except Exception:
            pass

    runs = [d for d in OUTPUTS_DIR.iterdir() if d.is_dir() and d.name.startswith("run_")]
    if not runs:
        return None
    return max(runs, key=lambda d: d.stat().st_mtime)

async def cleanup_old_runs():
    while True:
        await asyncio.sleep(300)
        
        now = time.time()
        to_remove = []
        
        with _STATE_LOCK:
            for run_id, task in list(RUN_TASKS.items()):
                if task.done():
                    logs = RUN_LOGS.get(run_id, [])
                    if logs and "done" in logs[-1].lower():
                        to_remove.append(run_id)
            
            for run_id in to_remove:
                RUN_TASKS.pop(run_id, None)
                if len(RUN_LOGS.get(run_id, [])) > 1000:
                    RUN_LOGS.pop(run_id, None)

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(cleanup_old_runs())
    print("[OK] Started background cleanup task")

async def run_pipeline_real(run_id: str, run_dir: Path, config: PipelineConfig, csv_path: Optional[Path]):
    try:
        log_to_run(run_id, ">> Starting hybrid forecasting pipeline...")

        if csv_path:
            input_csv = str(csv_path)
            log_to_run(run_id, f"[FILE] Using uploaded CSV: {Path(csv_path).name}")
        else:
            input_csv = str(DATA_DIR / "transactions.csv")
            if not Path(input_csv).exists():
                raise FileNotFoundError(f"No CSV provided and default not found: {input_csv}")
            log_to_run(run_id, "[FILE] Using default CSV: transactions.csv")

        seasonal_period = config.seasonal_period
        seed = config.seed
        
        log_to_run(run_id, "")
        log_to_run(run_id, "=== DATA PREPROCESSING ===")
        log_to_run(run_id, "[CLEAN] Loading and cleaning corrupted data...")
        
        try:
            df_raw = pd.read_csv(input_csv)
            log_to_run(run_id, f"[CLEAN] Loaded {len(df_raw)} rows")
            
            actual_date_col, actual_qty_col = find_columns_flexible(df_raw)
            log_to_run(run_id, f"[CLEAN] Detected columns: date={actual_date_col}, qty={actual_qty_col}")
            
            original_len = len(df_raw)
            
            df_raw[actual_date_col] = pd.to_datetime(df_raw[actual_date_col], errors='coerce')
            date_removed = df_raw[actual_date_col].isna().sum()
            if date_removed > 0:
                log_to_run(run_id, f"[CLEAN] Removing {date_removed} rows with invalid dates")
                df_raw = df_raw.dropna(subset=[actual_date_col])
            
            df_raw[actual_qty_col] = pd.to_numeric(df_raw[actual_qty_col], errors='coerce')
            qty_removed = df_raw[actual_qty_col].isna().sum()
            if qty_removed > 0:
                log_to_run(run_id, f"[CLEAN] Removing {qty_removed} rows with invalid quantities")
                df_raw = df_raw.dropna(subset=[actual_qty_col])
            
            neg_count = (df_raw[actual_qty_col] < 0).sum()
            if neg_count > 0:
                log_to_run(run_id, f"[CLEAN] Converting {neg_count} negative values to absolute")
                df_raw[actual_qty_col] = df_raw[actual_qty_col].abs()
            
            if len(df_raw) > 10:
                mean_val = df_raw[actual_qty_col].mean()
                std_val = df_raw[actual_qty_col].std()
                
                if std_val > 0:
                    outlier_threshold = mean_val + (5 * std_val)
                    outlier_mask = df_raw[actual_qty_col] > outlier_threshold
                    outlier_count = outlier_mask.sum()
                    
                    if outlier_count > 0:
                        log_to_run(run_id, f"[CLEAN] Capping {outlier_count} outliers at {outlier_threshold:.0f}")
                        df_raw.loc[outlier_mask, actual_qty_col] = outlier_threshold
            
            dup_count = df_raw.duplicated(subset=[actual_date_col]).sum()
            if dup_count > 0:
                log_to_run(run_id, f"[CLEAN] Removing {dup_count} duplicate dates")
                df_raw = df_raw.drop_duplicates(subset=[actual_date_col], keep='first')
            
            max_valid_date = pd.Timestamp('2025-12-31')
            min_valid_date = pd.Timestamp('2010-01-01')
            
            future_mask = (df_raw[actual_date_col] > max_valid_date) | (df_raw[actual_date_col] < min_valid_date)
            future_count = future_mask.sum()
            
            if future_count > 0:
                log_to_run(run_id, f"[CLEAN] Removing {future_count} dates outside valid range ({min_valid_date.date()} to {max_valid_date.date()})")
                df_raw = df_raw[~future_mask]
            
            if len(df_raw) < 30:
                raise ValueError(f"Insufficient data after date filtering: {len(df_raw)} rows")
            
            df_raw = df_raw.sort_values(actual_date_col).reset_index(drop=True)
            
            qty_std = df_raw[actual_qty_col].std()
            if qty_std < 1e-6:
                log_to_run(run_id, f"[CLEAN] ⚠️ Series is constant (std={qty_std:.8f}), adding noise")
                noise_level = max(abs(df_raw[actual_qty_col].mean()) * 0.01, 1.0)
                noise = np.random.normal(0, noise_level, size=len(df_raw))
                df_raw[actual_qty_col] = df_raw[actual_qty_col] + noise
                log_to_run(run_id, f"[CLEAN] New std: {df_raw[actual_qty_col].std():.6f}")
            
            zero_pct = (df_raw[actual_qty_col] == 0).sum() / len(df_raw)
            if zero_pct > 0.3:
                log_to_run(run_id, f"[CLEAN] ⚠️ {zero_pct*100:.1f}% zeros, replacing with small values")
                min_nonzero = df_raw[df_raw[actual_qty_col] > 0][actual_qty_col].min() if (df_raw[actual_qty_col] > 0).any() else 1.0
                df_raw.loc[df_raw[actual_qty_col] == 0, actual_qty_col] = min_nonzero * 0.1
            
            if len(df_raw) < 30:
                raise ValueError(f"Insufficient data after cleaning: {len(df_raw)} rows (need at least 30)")
            
            df_clean = df_raw[[actual_date_col, actual_qty_col]].copy()
            df_clean.columns = ['date', 'quantity_sold']
            
            log_to_run(run_id, "[CLEAN] Adding DOW (Day of Week) features for LSTM...")
            
            df_clean['dow'] = df_clean['date'].dt.dayofweek
            
            dow_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            df_clean['dow_name'] = df_clean['dow'].apply(lambda x: dow_names[x])
            
            df_clean['dow_sin'] = np.sin(2 * np.pi * df_clean['dow'] / 7)
            df_clean['dow_cos'] = np.cos(2 * np.pi * df_clean['dow'] / 7)
            
            log_to_run(run_id, f"[CLEAN] ✓ Added DOW features (dow, dow_name, dow_sin, dow_cos)")
            
            preprocessed_path = run_dir / "01_data" / "preprocessed_cleaned.csv"
            df_clean.to_csv(preprocessed_path, index=False)
            
            input_csv = str(preprocessed_path)
            
            removed_count = original_len - len(df_clean)
            log_to_run(run_id, f"[CLEAN] ✓ Cleaning complete:")
            log_to_run(run_id, f"[CLEAN]   Original: {original_len} rows")
            log_to_run(run_id, f"[CLEAN]   Cleaned:  {len(df_clean)} rows")
            log_to_run(run_id, f"[CLEAN]   Removed:  {removed_count} rows ({removed_count/original_len*100:.1f}%)")
            log_to_run(run_id, f"[CLEAN]   Date range: {df_clean['date'].min()} to {df_clean['date'].max()}")
            log_to_run(run_id, f"[CLEAN]   Qty range: [{df_clean['quantity_sold'].min():.1f}, {df_clean['quantity_sold'].max():.1f}]")
            log_to_run(run_id, f"[CLEAN]   Mean: {df_clean['quantity_sold'].mean():.1f}, Std: {df_clean['quantity_sold'].std():.1f}")
            
        except Exception as e:
            log_to_run(run_id, f"[ERROR] Preprocessing failed: {str(e)}")
            raise

        log_to_run(run_id, "")
        log_to_run(run_id, "=== PHASE 1: ARIMA/SARIMA ===")
        log_to_run(run_id, "Data prep: loading, splitting...")

        record_run(str(run_dir), "arima", config.model_dump())

        try:
            arima_cfg = ArimaConfig(
                csv_path=input_csv,
                output_dir=str(run_dir),
                seasonal_period=seasonal_period,
                arima_mode=config.arima_mode,
                date_col='date',
                seed=seed,
            )
        except TypeError:
            arima_cfg = ArimaConfig(
                csv_path=input_csv,
                output_dir=str(run_dir),
                seasonal_period=seasonal_period,
                arima_mode=config.arima_mode,
                seed=seed,
            )

        log_to_run(run_id, "STL decomposition: extracting trend/seasonal components...")
        log_to_run(run_id, "Stationarity checks: ADF test on differenced series...")
        log_to_run(run_id, "ARIMA search: grid search over p,d,q orders (AICc selection)...")

        await asyncio.to_thread(run_arima, arima_cfg)

        mark_stage(str(run_dir), "arima", "done")
        log_to_run(run_id, "[OK] ARIMA phase complete!")

        log_to_run(run_id, "")
        log_to_run(run_id, "=== PHASE 2: LSTM Residual Model ===")
        log_to_run(run_id, "LSTM on residuals: preparing sequences with DOW features...")

        record_run(str(run_dir), "lstm_resid", config.model_dump())

        lstm_cfg = LstmConfig(
            arima_dir=str(run_dir),
            csv_path=input_csv,
            out_dir=str(run_dir),
            seasonal_period=seasonal_period,
            lookback=config.lookback,
            units=config.units,
            dropout=config.dropout,
            learning_rate=config.learning_rate,
            batch_size=config.batch_size,
            epochs=config.epochs,
            patience=config.patience,
            hybrid_mode=config.hybrid_mode,
            seed=seed,
        )

        log_to_run(run_id, "Training LSTM with early stopping on validation set...")

        await asyncio.to_thread(run_lstm_resid, lstm_cfg)

        mark_stage(str(run_dir), "lstm", "done")
        mark_stage(str(run_dir), "hybrid", "done")
        log_to_run(run_id, "[OK] LSTM phase complete!")

        log_to_run(run_id, "")
        log_to_run(run_id, "=== PHASE 3: Evaluation & Reporting ===")
        log_to_run(run_id, "Computing test metrics (sMAPE, RMSE, MASE, R²)...")

        record_run(str(run_dir), "report", {"seasonal_period": seasonal_period})

        test_dir = run_dir / "07_test"
        arima_csv = None
        hybrid_csv = None

        if test_dir.exists():
            for f in test_dir.iterdir():
                if f.suffix.lower() == ".csv":
                    name_lower = f.name.lower()
                    if "arima" in name_lower and "hybrid" not in name_lower:
                        arima_csv = str(f)
                    elif "hybrid" in name_lower:
                        hybrid_csv = str(f)

        log_to_run(run_id, "Generating figures and reports...")

        await asyncio.to_thread(
            generate_reports,
            run_dir=str(run_dir),
            seasonal_period=seasonal_period,
            arima_csv=arima_csv,
            hybrid_csv=hybrid_csv,
        )

        await asyncio.to_thread(write_metrics_status, str(run_dir))

        mark_stage(str(run_dir), "metrics", "done")
        mark_stage(str(run_dir), "figures", "done")
        mark_stage(str(run_dir), "report", "done")

        log_to_run(run_id, "[OK] Reports generated!")

        finalize_run(str(run_dir), status="success")
        update_latest_pointer(run_dir)

        log_to_run(run_id, "")
        log_to_run(run_id, "[DONE] Pipeline complete! Results ready.")
        log_to_run(run_id, f"[OUTPUT] {run_dir.name}")
        log_to_run(run_id, "done")

    except Exception as e:
        log_to_run(run_id, "")
        log_to_run(run_id, f"[ERROR] {str(e)}")
        try:
            finalize_run(str(run_dir), status="failed")
            mark_stage(str(run_dir), "pipeline", "failed")
        except Exception:
            pass
        log_to_run(run_id, "done")
        import traceback
        print(traceback.format_exc())

@app.get("/")
async def serve_index():
    html_path = REPO_ROOT / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return {"error": "Frontend not found", "looking_for": str(html_path)}

@app.get("/style.css")
async def serve_css():
    css_path = REPO_ROOT / "style.css"
    if css_path.exists():
        return FileResponse(css_path, media_type="text/css")
    return JSONResponse({"error": "CSS not found"}, status_code=404)

@app.get("/script.js")
async def serve_js():
    js_path = REPO_ROOT / "script.js"
    if js_path.exists():
        return FileResponse(js_path, media_type="application/javascript")
    return JSONResponse({"error": "JS not found"}, status_code=404)

@app.get("/health")
def health():
    return {
        "ok": True,
        "outputs_dir": str(OUTPUTS_DIR),
        "mode": "LIVE"
    }

@app.post("/api/run/start")
async def start_run(
    config: str = Form(...),
    csv: List[UploadFile] = File(...)
):
    try:
        cfg_dict = json.loads(config)
        cfg = PipelineConfig(**cfg_dict)
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid config JSON"}, status_code=400)
    except ValueError as e:
        return JSONResponse({"error": f"Config validation failed: {str(e)}"}, status_code=400)

    run_id = uuid.uuid4().hex[:8]
    RUN_LOGS[run_id] = []
    
    with _STATE_LOCK:
        RUN_RESULTS[run_id] = {}

    run_dir = create_run_dir()
    log_to_run(run_id, f"[DIR] Created run directory: {run_dir.name}")

    training_csv: Optional[Path] = None
    product_csv: Optional[Path] = None

    if csv:
        try:
            saved_files = []
            for uploaded_file in csv:
                saved_path = await save_uploaded_csv(run_dir, uploaded_file)
                saved_files.append(saved_path)
                log_to_run(run_id, f"[UPLOAD] Saved: {uploaded_file.filename}")

            for saved_path in saved_files:
                name_lower = saved_path.name.lower()

                if 'product' in name_lower and 'transaction' in name_lower:
                    product_csv = saved_path
                    log_to_run(run_id, f"[PRODUCT] Found product-level data: {saved_path.name}")
                
                elif 'transaction' in name_lower and 'product' not in name_lower:
                    training_csv = saved_path
                    log_to_run(run_id, f"[TRAINING] Found daily transactions: {saved_path.name}")
            
            if training_csv:
                log_to_run(run_id, f"[STRATEGY] Training on daily data: {training_csv.name}")
                if product_csv:
                    log_to_run(run_id, f"[STRATEGY] Product forecasts will use: {product_csv.name}")
            elif product_csv:
                log_to_run(run_id, f"[STRATEGY] Aggregating {product_csv.name} to daily for training...")
                aggregated_path = product_csv.parent / "transactions_daily_aggregated.csv"
                
                training_csv = aggregate_product_to_daily(product_csv, aggregated_path)
                log_to_run(run_id, f"[STRATEGY] Created daily aggregate: {aggregated_path.name}")
            else:
                raise ValueError("No transactions CSV file found in uploaded files")
            
            actual_date_col = validate_csv(training_csv, cfg.date_col)
            log_to_run(run_id, f"[OK] Validated training data: {training_csv.name}")
            log_to_run(run_id, f"[OK] Detected date column: {actual_date_col}")
            
        except ValueError as ve:
            log_to_run(run_id, f"[ERROR] Validation failed: {ve}")
            return JSONResponse({"error": str(ve)}, status_code=400)
        except Exception as e:
            log_to_run(run_id, f"[ERROR] Upload error: {e}")
            return JSONResponse({"error": f"File processing failed: {str(e)}"}, status_code=500)

    task = asyncio.create_task(run_pipeline_real(run_id, run_dir, cfg, training_csv))
    with _STATE_LOCK:
        RUN_TASKS[run_id] = task

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "mode": "live",
        "training_file": training_csv.name if training_csv else None,
        "product_file": product_csv.name if product_csv else None
    }

class StopRequest(BaseModel):
    run_id: str

@app.post("/api/run/stop")
async def stop_run(request: StopRequest):
    run_id = request.run_id
    task = RUN_TASKS.get(run_id)
    if not task:
        return JSONResponse({"error": "Run ID not found or task not running"}, status_code=404)

    if task.done():
        return JSONResponse({"message": "Task already completed"}, status_code=200)

    task.cancel()

    try:
        await task
    except asyncio.CancelledError:
        log_to_run(run_id, "[CANCEL] Run cancelled by user.")
        run_dir = None
        for d in OUTPUTS_DIR.iterdir():
            if d.is_dir() and run_id in d.name:
                run_dir = d
                break
        if run_dir:
            finalize_run(str(run_dir), status="cancelled")
            mark_stage(str(run_dir), "pipeline", "cancelled")

    return {"message": "Run cancellation requested"}

@app.get("/api/run/logs")
async def stream_logs(run_id: str, request: Request):
    async def event_gen():
        pos = 0
        timeout = 0
        max_timeout = 1200

        while timeout < max_timeout:
            await asyncio.sleep(0.5)

            if await request.is_disconnected():
                break

            logs = RUN_LOGS.get(run_id, [])

            if pos < len(logs):
                while pos < len(logs):
                    line = logs[pos]
                    pos += 1
                    yield f"data: {line}\n\n"
                timeout = 0
            else:
                timeout += 1

            if logs and "done" in logs[-1].lower():
                yield "data: done\n\n"
                break

        if timeout >= max_timeout:
            yield "data: [WARN] Log stream timeout\n\n"
            yield "data: done\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")

@app.get("/api/run/result")
async def get_result(run_id: str):
    run_dir: Optional[Path] = None

    for d in OUTPUTS_DIR.iterdir():
        if d.is_dir() and run_id in d.name:
            run_dir = d
            break

    if not run_dir:
        run_dir = find_latest_run()

    if not run_dir or not run_dir.exists():
        return JSONResponse(
            {"error": "Run directory not found", "run_id": run_id},
            status_code=404
        )

    manifest_path = run_dir / "run_manifest.json"
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    
    metrics_path = run_dir / "06_metrics" / "metrics.json"
    if not metrics_path.exists():
        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "run_name": run_dir.name,
            "manifest": manifest,
            "metrics": None,
            "figures": {"actual_vs_hybrid": None, "metrics_bar": None},
            "config": manifest.get("config", {}),
            "status": "running"
        }

    metrics = None
    if metrics_path.exists():
        try:
            metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
            raw = metrics_data.get("raw", metrics_data)

            metrics = {
                "smape": raw.get("sMAPE") or raw.get("smape"),
                "rmse": raw.get("RMSE") or raw.get("rmse"),
                "mase": raw.get("MASE") or raw.get("mase"),
                "r2": raw.get("R2") or raw.get("r2"),
            }
        except Exception as e:
            print(f"Error loading metrics: {e}")

    figs_dir = run_dir / "08_figures"
    figures = {"actual_vs_hybrid": None, "metrics_bar": None}

    if figs_dir.exists():
        idx_path = figs_dir / "figures_for_ui.json"
        if idx_path.exists():
            try:
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                for rel_path in idx_data.get("figures_for_ui", []):
                    fig_path = (run_dir / rel_path).resolve()
                    if fig_path.exists():
                        url = to_url(fig_path)
                        name_lower = rel_path.lower()
                        if "actual" in name_lower or "06_" in name_lower:
                            figures["actual_vs_hybrid"] = url
                        elif "dow" in name_lower or "12_" in name_lower or "bar" in name_lower:
                            figures["metrics_bar"] = url
            except Exception:
                pass

        if not figures["actual_vs_hybrid"]:
            for pattern in ["06_test_actual_vs_pred.png", "actual_vs_hybrid.png", "11_test_actual_vs_pred.png"]:
                p = figs_dir / pattern
                if p.exists():
                    figures["actual_vs_hybrid"] = to_url(p)
                    break

        if not figures["metrics_bar"]:
            for pattern in ["12_dow_mean_actual_vs_pred.png", "metric_bars.png"]:
                p = figs_dir / pattern
                if p.exists():
                    figures["metrics_bar"] = to_url(p)
                    break

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "manifest": manifest,
        "metrics": metrics,
        "figures": figures,
        "config": manifest.get("config", {}),
        "status": "complete"
    }

@app.get("/api/run/demand")
async def get_item_demand(
    run_id: str,
    month: Optional[str] = None,
    format: str = "json"
):
    run_dir: Optional[Path] = None
    for d in OUTPUTS_DIR.iterdir():
        if d.is_dir() and run_id in d.name:
            run_dir = d
            break
    
    if not run_dir:
        run_dir = find_latest_run()
    
    if not run_dir or not run_dir.exists():
        return JSONResponse(
            {"error": "Run directory not found", "run_id": run_id},
            status_code=404
        )
    
    try:
        test_pred_path = run_dir / "07_test" / "12_hybrid_test_predictions.csv"
        if not test_pred_path.exists():
            test_pred_path = run_dir / "07_test" / "12_arima_test_predictions.csv"
        
        if not test_pred_path.exists():
            return JSONResponse(
                {"error": "No test predictions found"},
                status_code=404
            )
        
        df_preds = pd.read_csv(test_pred_path, index_col=0, parse_dates=True)
        pred_col = 'yhat_hybrid' if 'yhat_hybrid' in df_preds.columns else 'yhat_arima'
        
        test_start = df_preds.index.min()
        test_end = df_preds.index.max()
        
        print(f"\n=== MONTHLY PRODUCT DEMAND (PURCHASED ITEMS ONLY) ===" )
        print(f"Test period: {test_start.date()} to {test_end.date()}")
        
        df_preds['month'] = df_preds.index.to_period('M').astype(str)
        monthly_totals = df_preds.groupby('month')[pred_col].sum().to_dict()
        available_months = sorted(df_preds['month'].unique())
        
        if not month:
            month = available_months[0]
        
        if month not in available_months:
            return JSONResponse(
                {"error": f"Month {month} not in test period"},
                status_code=400
            )
        
        days_in_month = len(df_preds[df_preds['month'] == month])
        month_total_pred = monthly_totals[month]
        
        print(f"Selected: {month} ({days_in_month} days, total pred: {month_total_pred:.0f})")
        
        data_dir = run_dir / "01_data"
        transactions_path = None
        
        if data_dir.exists():
            product_files = []
            for csv_file in data_dir.glob("*.csv"):
                name_lower = csv_file.name.lower()
                if 'aggregated' in name_lower or 'daily' in name_lower or 'preprocessed' in name_lower:
                    continue
                if 'product' in name_lower and 'transaction' in name_lower:
                    product_files.append(csv_file)
            
            if product_files:
                transactions_path = product_files[0]
            else:
                for csv_file in data_dir.glob("*.csv"):
                    if 'aggregated' in csv_file.name.lower() or 'preprocessed' in csv_file.name.lower():
                        continue
                    try:
                        df_test = pd.read_csv(csv_file, nrows=5)
                        cols_lower = {c.lower() for c in df_test.columns}
                        if any('product' in c for c in cols_lower):
                            transactions_path = csv_file
                            break
                    except Exception:
                        continue
        
        if not transactions_path:
            return JSONResponse(
                {"error": "No product-level CSV found"},
                status_code=404
            )
        
        df_trans = pd.read_csv(transactions_path)
        original_rows = len(df_trans)
        df_trans.columns = df_trans.columns.str.replace('_', '').str.strip()
        
        columns_lower = {col.lower(): col for col in df_trans.columns}
        
        date_col = None
        for candidate in ['date', 'transactiondate', 'orderdate', 'timestamp', 'datetime']:
            if candidate in columns_lower:
                date_col = columns_lower[candidate]
                break
        
        qty_col = None
        for candidate in ['quantitysold', 'quantity', 'qty', 'units', 'count']:
            if candidate in columns_lower:
                qty_col = columns_lower[candidate]
                break
        
        prod_col = None
        for candidate in ['productid', 'product', 'itemid', 'sku']:
            if candidate in columns_lower:
                prod_col = columns_lower[candidate]
                break
        
        if not prod_col or not qty_col or not date_col:
            return JSONResponse(
                {"error": f"Missing required columns"},
                status_code=404
            )
        
        print(f"[DEMAND-CLEAN] Cleaning product-level data...")
        print(f"[DEMAND-CLEAN] Original rows: {original_rows}")
        
        df_trans[prod_col] = pd.to_numeric(df_trans[prod_col], errors='coerce')
        invalid_prod = df_trans[prod_col].isna().sum()
        if invalid_prod > 0:
            print(f"[DEMAND-CLEAN] Dropping {invalid_prod} rows with invalid product_ids")
            df_trans = df_trans.dropna(subset=[prod_col])
        df_trans[prod_col] = df_trans[prod_col].astype(int)
        
        df_trans[qty_col] = pd.to_numeric(df_trans[qty_col], errors='coerce')
        invalid_qty = df_trans[qty_col].isna().sum()
        if invalid_qty > 0:
            print(f"[DEMAND-CLEAN] Dropping {invalid_qty} rows with invalid quantities")
            df_trans = df_trans.dropna(subset=[qty_col])
        
        neg_qty = (df_trans[qty_col] < 0).sum()
        if neg_qty > 0:
            print(f"[DEMAND-CLEAN] Converting {neg_qty} negative quantities to absolute")
            df_trans[qty_col] = df_trans[qty_col].abs()
        
        df_trans[date_col] = pd.to_datetime(df_trans[date_col], errors='coerce')
        invalid_dates = df_trans[date_col].isna().sum()
        if invalid_dates > 0:
            print(f"[DEMAND-CLEAN] Dropping {invalid_dates} rows with invalid dates")
            df_trans = df_trans.dropna(subset=[date_col])
        
        print(f"[DEMAND-CLEAN] Cleaned rows: {len(df_trans)} ({original_rows - len(df_trans)} removed)")
        
        df_trans['month'] = df_trans[date_col].dt.to_period('M').astype(str)
        
        df_month_actual = df_trans[df_trans['month'] == month].copy()
        
        if len(df_month_actual) == 0:
            return JSONResponse(
                {"error": f"No transactions found for month {month}"},
                status_code=404
            )
        
        actual_month_sales = (
            df_month_actual
            .groupby(prod_col)[qty_col]
            .sum()
            .reset_index()
            .rename(columns={prod_col: 'product_id', qty_col: 'actual_quantity'})
        )
        
        actual_month_sales = actual_month_sales[actual_month_sales['actual_quantity'] > 0].copy()
        
        if len(actual_month_sales) == 0:
            return JSONResponse(
                {"error": f"No products with sales > 0 for {month}"},
                status_code=404
            )
      
        total_actual = actual_month_sales['actual_quantity'].sum()
        actual_month_sales['proportion'] = actual_month_sales['actual_quantity'] / total_actual
        
        actual_month_sales['predicted_quantity'] = (
            actual_month_sales['proportion'] * month_total_pred
        )
        
        product_demand = actual_month_sales.sort_values('predicted_quantity', ascending=False)
        
        print(f"✓ {len(product_demand)} products with sales > 0 in {month}")
        
        product_names = {}
        products_path = None
        for p in data_dir.glob("*product*.csv"):
            if p.name.lower() == "products.csv":
                products_path = p
                break
        
        if products_path and products_path.exists():
            try:
                df_products = pd.read_csv(products_path)
                if 'product_id' in df_products.columns:
                    df_products['product_id'] = pd.to_numeric(df_products['product_id'], errors='coerce')
                    df_products = df_products.dropna(subset=['product_id'])
                    df_products['product_id'] = df_products['product_id'].astype(int)
                    
                    if 'product_name' in df_products.columns:
                        product_names = dict(zip(df_products['product_id'], df_products['product_name']))
            except Exception as e:
                print(f"[DEMAND-CLEAN] Warning: Could not load product names: {e}")
        
        products_list = []
        for idx, row in product_demand.iterrows():
            pid = int(row['product_id'])
            act_qty = float(row['actual_quantity'])
            pred_qty = float(row['predicted_quantity'])
            
            if act_qty <= 0:
                continue
                
            products_list.append({
                "rank": len(products_list) + 1,
                "product_id": str(pid),
                "product_name": product_names.get(pid, f"Product {pid}"),
                "predicted_quantity": round(pred_qty, 0),
                "actual_quantity": round(act_qty, 0),
                "proportion": round(float(row['proportion']) * 100, 2)
            })
        
        print(f"✓ Returning {len(products_list)} products")
        print("=== END ===\n")
        
        response_data = {
            "run_id": run_id,
            "data_type": "monthly_product_level",
            "products": products_list,
            "total_products": len(products_list),
            "selected_month": month,
            "available_months": available_months,
            "month_info": {
                "month": month,
                "days": days_in_month,
                "total_predicted": round(float(month_total_pred), 0),
                "total_actual": round(float(total_actual), 0)
            }
        }
        
        if format.lower() == "csv":
            import io
            output = io.StringIO()
            df_export = pd.DataFrame(products_list)
            df_export.to_csv(output, index=False)
            csv_content = output.getvalue()
            from fastapi.responses import Response
            return Response(
                content=csv_content,
                media_type="text/csv",
                headers={
                    "Content-Disposition": f"attachment; filename=demand_{month}_{run_id}.csv"
                }
            )
        
        return response_data
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            {"error": f"Failed to load demand: {str(e)}"},
            status_code=500
        )

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*70)
    print(">> Hybrid Forecasting API Server - COMPLETE WITH PREPROCESSING")
    print("="*70)
    print(f"[DIR] Outputs: {OUTPUTS_DIR}")
    print(f"[WEB] Frontend: http://localhost:8000")
    print(f"[API] Health: http://localhost:8000/health")
    print("="*70 + "\n")

    uvicorn.run(
        "server_fastapi:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )

@app.post("/shutdown")
def shutdown():
    os.kill(os.getpid(), signal.SIGTERM)
    return {"message": "Shutting down..."}
