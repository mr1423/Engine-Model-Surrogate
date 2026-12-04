"""Active-learning pool update (TEST_INFRA section 3.2 item 8).

All work happens in ``<workdir>/.al_staging``: the pool is appended to a copy of
the data, models are retrained and the gates re-verified there. Production files
are replaced only after every step succeeded. A failed gate is a result, not an
error: it is recorded and keeps screening export locked.
"""
from __future__ import annotations

import csv
import importlib
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ingest = importlib.import_module("src.01_ingest_and_audit")

SRC = Path(__file__).resolve().parents[1]
LONG_NAME, WIDE_NAME = "ovc26_master_long.csv", "ovc26_curves_wide.parquet"
STAGING, BACKUP = ".al_staging", ".al_backup"
SUPPORTED_L_PRI = 230.0  # other values are appended but not used in training (PLAN 7.8)
GATE_KEYS = ("gate_1", "gate_2", "gate_3", "gate_4", "gate_5", "literature_audit")
Step = Callable[[Path], None]


class PoolError(RuntimeError):
    """The pool cannot be applied; nothing in the work directory was changed."""


def read_pool(pool_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audited ``(long, wide)`` rows of one pool. Raises on any OVC26 violation."""
    if not pool_dir.is_dir() or not any(pool_dir.iterdir()):
        raise PoolError(f"pool directory is missing or empty: {pool_dir}")
    long = ingest.audit_and_ingest_pool(pool_dir)
    if not (long["mesh_mm"] == 5).all():
        raise PoolError("only 5 mm pools can be appended")
    return long, ingest.build_curves_wide(long)


def append_data(data_dir: Path, long: pd.DataFrame, wide: pd.DataFrame) -> None:
    """Append in place (call on a staging copy). Existing CSV bytes are left as they are."""
    long_path, wide_path = data_dir / LONG_NAME, data_dir / WIDE_NAME
    old = pd.read_parquet(wide_path)
    clash = set(wide["dataset"].astype(str)) & set(old["dataset"].astype(str))
    if clash:
        raise PoolError(f"dataset id already present: {sorted(clash)}")
    with long_path.open(newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    if set(header) != set(long.columns):
        raise PoolError("master long table columns differ from the pool columns")
    needs_newline = not long_path.read_bytes().endswith(b"\n")
    with long_path.open("a", newline="", encoding="utf-8") as fh:
        if needs_newline:
            fh.write("\n")
        long[header].to_csv(fh, index=False, header=False)
    merged = pd.concat([old, wide.reindex(columns=old.columns)], ignore_index=True)
    merged.to_parquet(wide_path, index=False)


def run_script(name: str, args: list[str]) -> None:
    proc = subprocess.run([sys.executable, "-B", str(SRC / name), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise PoolError(f"{name} failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}")


def default_steps(allow_cpu: bool, extra: dict[str, int]) -> tuple[Step, Step]:
    """Full retraining and cross-validation on a staging directory."""
    cpu = ["--allow-cpu"] if allow_cpu else []
    opts = [x for k, v in extra.items() for x in (f"--{k.replace('_', '-')}", str(v))]

    def retrain(stage: Path) -> None:
        run_script("03_train_models.py", ["--data-path", str(stage / "data" / WIDE_NAME),
                                          "--models-dir", str(stage / "models"), *cpu, *opts])

    def validate(stage: Path) -> None:
        run_script("04_validate.py", ["--data-path", str(stage / "data" / WIDE_NAME), "--models-dir",
                                      str(stage / "models"), "--out-dir", str(stage / "reports"), *cpu, *opts])

    return retrain, validate


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def curve_entry(stage_label: str, pool_id: str, added: int, root: Path) -> dict[str, Any]:
    """One learning-curve row from ``root/models`` and ``root/reports``."""
    manifest = _read_json(root / "models" / "model_manifest.json")
    metrics = _read_json(root / "reports" / "validation_metrics.json")
    gates = metrics.get("gates", {})
    return {"stage": stage_label, "pool_id": pool_id, "added_train_curves": added,
            "n_train_curves": manifest.get("n_train_curves", ""),
            "gate1_midband_rmse_kw": gates.get("gate_1", {}).get("midband_rmse_kw", ""),
            "gate1_highband_rmse_kw": gates.get("gate_1", {}).get("highband_rmse_kw", ""),
            **{f"{k}_passed": gates.get(k, {}).get("passed", "") for k in GATE_KEYS},
            "all_active_gates_passed": metrics.get("all_active_gates_passed", "")}


def update(pool_dir: Path, workdir: Path, retrain: Step, validate: Step) -> dict[str, Any]:
    """Apply one pool. Returns a summary; raises without touching production files on failure."""
    long, wide = read_pool(pool_dir)
    pool_id = str(long["dataset"].iloc[0])
    eligible = wide[wide["train_eligible"].astype(bool)]
    n_added = int(len(eligible))
    unused = int((~np.isclose(eligible["L_PRI"].to_numpy(np.float64), SUPPORTED_L_PRI)).sum())
    summary = {"pool_id": pool_id, "curves": int(len(wide)), "train_eligible_added": n_added,
               "added_but_unused_l_pri": unused}
    if n_added == 0:
        return {**summary, "updated": False, "reason": "no train-eligible curves; nothing changed"}

    stage = workdir / STAGING
    shutil.rmtree(stage, ignore_errors=True)
    try:
        for sub in ("data", "reports"):
            if (workdir / sub).is_dir():
                shutil.copytree(workdir / sub, stage / sub, ignore=shutil.ignore_patterns("processed"))
            else:
                (stage / sub).mkdir(parents=True)
        (stage / "models").mkdir()
        append_data(stage / "data", long, wide)
        curve = stage / "reports" / "learning_curve.csv"
        rows = pd.read_csv(curve).to_dict("records") if curve.is_file() else \
            [curve_entry("baseline", "", 0, workdir)]
        retrain(stage)
        validate(stage)
        rows.append(curve_entry("update", pool_id, n_added, stage))
        pd.DataFrame(rows).to_csv(curve, index=False)
        _promote(stage, workdir, pool_id)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {**summary, "updated": True, "all_active_gates_passed": rows[-1]["all_active_gates_passed"]}


def _promote(stage: Path, workdir: Path, pool_id: str) -> None:
    """Back up the current files, then copy the staged ones over them; restore on failure."""
    backup = workdir / BACKUP / pool_id
    shutil.rmtree(backup, ignore_errors=True)
    staged = [p.relative_to(stage) for p in stage.rglob("*") if p.is_file()]
    for rel in staged:
        if (workdir / rel).is_file():
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(workdir / rel, backup / rel)
    done: list[Path] = []
    try:
        for rel in staged:
            (workdir / rel).parent.mkdir(parents=True, exist_ok=True)
            done.append(rel)
            shutil.copy2(stage / rel, workdir / rel)
    except OSError:
        for rel in done:
            if (backup / rel).is_file():
                shutil.copy2(backup / rel, workdir / rel)
            else:
                (workdir / rel).unlink(missing_ok=True)
        raise
