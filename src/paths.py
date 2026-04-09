from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os

@dataclass
class RunDirs:
    root: Path
    cfg: Path
    data: Path
    arima: Path
    lstm: Path
    hybrid: Path
    dm: Path
    metrics: Path
    tests: Path
    figs: Path

def cff(p: Path) -> Path:
    return Path(p.as_posix())

def _mkdir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def ensure(output_dir: str | os.PathLike) -> RunDirs:
    root   = Path(output_dir).resolve()
    cfg    = _mkdir(root / "00_config")
    data   = _mkdir(root / "01_data")
    arima  = _mkdir(root / "02_arima")
    lstm   = _mkdir(root / "03_lstm")
    hybrid = _mkdir(root / "04_hybrid")
    dm     = _mkdir(root / "05_dmtest")
    met    = _mkdir(root / "06_metrics")
    tst    = _mkdir(root / "07_test")
    fig    = _mkdir(root / "08_figures")

    return RunDirs(
        root=cff(root),
        cfg=cff(cfg),
        data=cff(data),
        arima=cff(arima),
        lstm=cff(lstm),
        hybrid=cff(hybrid),
        dm=cff(dm),
        metrics=cff(met),
        tests=cff(tst),
        figs=cff(fig),
    )
