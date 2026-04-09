from __future__ import annotations
from pathlib import Path
import json, tempfile, os, time
from typing import Any, Dict

LATEST_POINTER = Path("outputs/latest")

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=str(path.parent)) as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)

def _atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False))

def _read_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}

def _touch_success_flag(run_dir: Path) -> None:
    (run_dir / "_SUCCESS").touch(exist_ok=True)

def _touch_failed_flag(run_dir: Path) -> None:
    (run_dir / "_FAILED").touch(exist_ok=True)

def _update_latest_pointer(run_dir: Path) -> None:
    txt = str(run_dir.as_posix())
    _atomic_write_text(LATEST_POINTER, txt + "\n")

def _ensure_manifest(run_dir: Path) -> Path:
    man = run_dir / "run_manifest.json"
    if not man.exists():
        base = {
            "run_dir": run_dir.as_posix(),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "running",
            "stages": {},
            "history": [],
        }
        _atomic_write_json(man, base)
    return man

def _set_stage(man: Dict[str, Any], phase: str, state: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    man.setdefault("stages", {})
    man["stages"][phase] = state
    man.setdefault("history", []).append({
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase": phase,
        "state": state,
        "cfg": cfg,
    })
    return man

def record_run(output_dir: str, phase: str, cfg: Dict[str, Any]) -> str:
    run_dir = Path(output_dir).resolve()
    man_path = _ensure_manifest(run_dir)
    man = _read_json_if_exists(man_path)
    man = _set_stage(man, phase, "running", cfg or {})
    _atomic_write_json(man_path, man)
    return run_dir.as_posix()

def mark_stage(output_dir: str, phase: str, state: str) -> None:
    run_dir = Path(output_dir).resolve()
    man_path = _ensure_manifest(run_dir)
    man = _read_json_if_exists(man_path)
    man = _set_stage(man, phase, state, {})
    _atomic_write_json(man_path, man)

def finalize_run(output_dir: str, status: str = "success") -> None:
    run_dir = Path(output_dir).resolve()
    man_path = _ensure_manifest(run_dir)
    man = _read_json_if_exists(man_path)
    man["status"] = status
    _atomic_write_json(man_path, man)

    success_flag = run_dir / "_SUCCESS"
    failed_flag  = run_dir / "_FAILED"

    if status == "success":
        if failed_flag.exists():
            try: failed_flag.unlink()
            except Exception: pass
        success_flag.touch(exist_ok=True)
        _update_latest_pointer(run_dir)
    else:
        if success_flag.exists():
            try: success_flag.unlink()
            except Exception: pass
        failed_flag.touch(exist_ok=True)
