from __future__ import annotations
import argparse, os
import numpy as np

try:
    from src.arima_phase import Config as ArimaConfig, run as run_arima
except ImportError:
    ArimaConfig = None
    run_arima = None

try:
    from src.lstm_phase import Config as LstmConfig, run as run_lstm_resid
except ImportError:
    LstmConfig = None
    run_lstm_resid = None

try:
    from src.report import generate_reports, write_metrics_status, generate_dmtest
except ImportError:
    generate_reports = None
    write_metrics_status = None
    generate_dmtest = None

try:
    from src.run_manifest import record_run, mark_stage, finalize_run
except ImportError:
    def record_run(output_dir: str, phase: str, cfg) -> str: return ""
    def mark_stage(output_dir: str, phase: str, state: str) -> None: pass
    def finalize_run(output_dir: str, status: str = "success") -> None: pass

def _ns_cfg(ns) -> dict:
    d = dict(vars(ns))
    d.pop("func", None)
    return d

def cmd_report(ns: argparse.Namespace) -> None:
    if generate_reports is None or write_metrics_status is None:
        raise SystemExit("report command not available (import failed).")
    run_dir = ns.run_dir
    record_run(run_dir, "report", {k:v for k,v in vars(ns).items() if k not in ("func",)})

    try:
        rep = generate_reports(
            run_dir=run_dir,
            seasonal_period=ns.seasonal_period,
            arima_csv=ns.arima_csv,
            hybrid_csv=ns.hybrid_csv,
            baseline_hybrid_csv=ns.baseline_hybrid_csv,
        )
        status = write_metrics_status(run_dir)

        has_metrics = bool(rep.get("has_metrics")) and bool(status.get("has_metrics"))
        if has_metrics:
            mark_stage(run_dir, "metrics", "done")
            mark_stage(run_dir, "figures", "done")
        else:
            mark_stage(run_dir, "metrics", "failed")
            mark_stage(run_dir, "figures", "skipped")

        if has_metrics and generate_dmtest is not None:
            try:
                did = generate_dmtest(
                    run_dir=run_dir,
                    seasonal_period=ns.seasonal_period,
                    arima_csv=ns.arima_csv,
                    hybrid_csv=ns.hybrid_csv,
                    h=getattr(ns, "h", 1),
                )
                mark_stage(run_dir, "dmtest", "done" if did else "skipped")
            except Exception:
                mark_stage(run_dir, "dmtest", "failed")

        mark_stage(run_dir, "report", "done" if has_metrics else "failed")
        finalize_run(run_dir, status="success" if has_metrics else "failed")
        print(f"[report] {'OK' if has_metrics else 'FAILED'} -> {run_dir}")

    except Exception:
        finalize_run(run_dir, status="failed")
        raise

def cmd_arima(ns: argparse.Namespace) -> None:
    if run_arima is None:
        raise SystemExit("ARIMA command not available (import failed).")
    cfg = ArimaConfig(
        csv_path=ns.csv_path,
        output_dir=ns.output_dir,
        seasonal_period=ns.seasonal_period,
        arima_mode=getattr(ns, "arima_mode", None),
    )
    record_run(ns.output_dir, "arima", _ns_cfg(ns))
    try:
        run_arima(cfg)
    except Exception:
        mark_stage(ns.output_dir, "arima", "failed")
        finalize_run(ns.output_dir, status="failed")
        raise
    else:
        mark_stage(ns.output_dir, "arima", "done")

def cmd_lstm_resid(ns: argparse.Namespace) -> None:
    if run_lstm_resid is None:
        raise SystemExit("lstm_resid command not available (import failed).")
    cfg = LstmConfig(
        arima_dir=ns.arima_dir,
        csv_path=ns.csv_path,
        out_dir=ns.out_dir,
        seasonal_period=ns.seasonal_period,
        lookback=ns.lookback,
        units=ns.units,
        dropout=ns.dropout,
        learning_rate=ns.learning_rate,
        batch_size=ns.batch_size,
        epochs=ns.epochs,
        patience=ns.patience,
        hybrid_mode=ns.hybrid_mode,
        seed=ns.seed,
    )
    record_run(ns.out_dir, "lstm_resid", _ns_cfg(ns))
    run_lstm_resid(cfg)
    try:
        mark_stage(ns.out_dir, "lstm", "done")
        mark_stage(ns.out_dir, "lstm_resid", "done")
        mark_stage(ns.out_dir, "hybrid", "done")
    except Exception:
        pass

def cmd_dmtest(ns: argparse.Namespace) -> None:
    if generate_dmtest is None:
        raise SystemExit("dmtest command not available (import failed).")
    run_dir = ns.run_dir
    record_run(run_dir, "dmtest", _ns_cfg(ns))
    try:
        did = generate_dmtest(
            run_dir=run_dir,
            seasonal_period=ns.seasonal_period,
            arima_csv=ns.arima_csv,
            hybrid_csv=ns.hybrid_csv,
            h=ns.h,
        )
        mark_stage(run_dir, "dmtest", "done" if did else "skipped")
        finalize_run(run_dir, status="success")
        print(f"[dmtest] Wrote DM outputs under: {run_dir}\\05_dmtest")
    except Exception:
        mark_stage(run_dir, "dmtest", "failed")
        finalize_run(run_dir, status="failed")
        raise

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Hybrid Forecasting Pipeline")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_arima = sp.add_parser("arima", help="ARIMA-family phase")
    p_arima.add_argument("--csv_path", required=True)
    p_arima.add_argument("--output_dir", required=True)
    p_arima.add_argument("--seasonal_period", type=int, required=True)
    p_arima.add_argument("--arima_mode", default="sarima")
    p_arima.set_defaults(func=cmd_arima)

    p_lstm = sp.add_parser("lstm_resid", help="LSTM on residuals → Hybrid")
    p_lstm.add_argument("--arima_dir", required=True)
    p_lstm.add_argument("--csv_path", required=True)
    p_lstm.add_argument("--out_dir", required=True)
    p_lstm.add_argument("--seasonal_period", type=int, required=True)
    p_lstm.add_argument("--lookback", type=int, default=28)
    p_lstm.add_argument("--units", type=int, default=16)
    p_lstm.add_argument("--dropout", type=float, default=0.2)
    p_lstm.add_argument("--learning_rate", type=float, default=1e-3)
    p_lstm.add_argument("--batch_size", type=int, default=64)
    p_lstm.add_argument("--epochs", type=int, default=120)
    p_lstm.add_argument("--patience", type=int, default=15)
    p_lstm.add_argument("--hybrid_mode", default="additive")
    p_lstm.add_argument("--seed", type=int, default=1337)
    p_lstm.set_defaults(func=cmd_lstm_resid)

    p_rep = sp.add_parser("report", help="Build figures + metrics.json + status.json (and DM if available)")
    p_rep.add_argument("--run_dir", required=True, help="Root of a run (expects 07_test/* CSVs etc.)")
    p_rep.add_argument("--seasonal_period", type=int, required=True)
    p_rep.add_argument("--arima_csv", default=None, help="(optional) path to ARIMA test predictions CSV")
    p_rep.add_argument("--hybrid_csv", default=None, help="(optional) path to HYBRID test predictions CSV")
    p_rep.add_argument("--baseline_hybrid_csv", default=None)
    p_rep.add_argument("--h", type=int, default=1, help="Forecast horizon for DM (bandwidth uses h-1)")
    p_rep.set_defaults(func=cmd_report)

    p_dm = sp.add_parser("dmtest", help="Run Diebold–Mariano test (Hybrid vs ARIMA)")
    p_dm.add_argument("--run_dir", required=True)
    p_dm.add_argument("--seasonal_period", type=int, required=True)
    p_dm.add_argument("--arima_csv", default=None)
    p_dm.add_argument("--hybrid_csv", default=None)
    p_dm.add_argument("--h", type=int, default=1)
    p_dm.set_defaults(func=cmd_dmtest)

    return ap

def main(argv=None) -> None:
    parser = build_parser()
    ns = parser.parse_args(argv)
    ns.func(ns)

if __name__ == "__main__":
    main()
