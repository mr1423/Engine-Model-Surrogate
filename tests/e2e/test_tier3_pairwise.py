"""Tier 3 E2E Tests: Cross-Feature Pairwise Interaction Matrix (T3-01 through T3-16).

Verifies end-to-end data, CLI, and physics/statistical contract handoffs between
adjacent and non-adjacent pipeline stages (F1-F15) using strictly opaque-box
interfaces, isolated tmp_path sandboxes for mutations/negative tests, and zero
live Ricardo WAVE solver executions or bulk-folder scans.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import conftest  # noqa: E402


# ---------------------------------------------------------------------------
# Local Helpers (Opaque-Box Subprocess & Artifact Inspection Utilities)
# ---------------------------------------------------------------------------


@contextmanager
def _simulated_wave_process(tmp_path: Path, exe_name: str) -> Iterator[subprocess.Popen[bytes]]:
    """Spawn a harmless OS dummy process named `wave.exe` or `waverunsolver*.exe`.

    Copies Windows System32 `sort.exe` (45 KB) to `tmp_path / exe_name` and holds
    it blocked on stdin PIPE so process-table queries see the exact process name
    without ever launching Ricardo WAVE.
    """
    src_exe = Path(r"C:\Windows\System32\sort.exe")
    if not src_exe.is_file():
        raise AssertionError(f"Expected Windows system binary at {src_exe}")
    dummy_exe = tmp_path / exe_name
    shutil.copy2(src_exe, dummy_exe)
    proc = subprocess.Popen(
        [str(dummy_exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        yield proc
    finally:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def _write_geometry_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write a geometry/calibration table CSV for `--predict` CLI calls."""
    if not rows:
        raise ValueError("rows must be non-empty")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _canonical_geom_row(**overrides: Any) -> dict[str, Any]:
    row = dict(conftest.CANONICAL_IFR03_GEOMETRY)
    row.update(overrides)
    return row


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _resolve_sandbox_artifact(out_dir: Path, subdir: str, filename: str) -> Path:
    """Locate an artifact produced inside an isolated `--out-dir` sandbox."""
    candidates = [
        out_dir / subdir / filename,
        out_dir / filename,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise AssertionError(
        f"Expected sandbox artifact '{filename}' under {out_dir / subdir} or {out_dir}, "
        "but neither exists."
    )


def _extract_plen_vol_l(row: dict[str, Any]) -> float:
    if "PLEN_VOL_L" in row and str(row["PLEN_VOL_L"]).strip() != "":
        return float(row["PLEN_VOL_L"])
    if "V_L" in row and str(row["V_L"]).strip() != "":
        return float(row["V_L"])
    val = float(row["PLEN_VOL"])
    return val / 1e6 if val > 100.0 else val


def _extract_role(row: dict[str, Any]) -> str:
    for col in ("selection_type", "category", "batch_role", "role", "group"):
        if col in row and str(row[col]).strip():
            return str(row[col]).strip().lower()
    raise AssertionError(f"Missing Cycle-1 acquisition role column in row keys: {list(row.keys())}")


# ---------------------------------------------------------------------------
# Tier 3 Cross-Feature Pairwise Tests (T3-01 through T3-16)
# ---------------------------------------------------------------------------


def test_t3_01_f1_x_f6_hw_guard_blocks_training_and_allows_cpu_fallback(
    tmp_path: Path,
) -> None:
    """T3-01 (F1 x F6): Simulated `wave.exe` blocks GPU training unless CPU fallback allowed."""
    sandbox = conftest.stage_isolated_workspace(
        tmp_path,
        include_data=True,
        include_models=True,
        include_reports=False,
    )
    in_csv = _write_geometry_csv(
        tmp_path / "predict_one.csv",
        [_canonical_geom_row(L_RUN=255.0, D_RUN=50.0, plenum_variant="A")],
    )
    out_csv = tmp_path / "pred_cpu.csv"

    with _simulated_wave_process(tmp_path, "wave.exe"):
        # 1) Direct hw_guard contract check in .venv while wave.exe is live
        guard_probe = conftest.run_python_code(
            """
import json
from src import hw_guard
procs = hw_guard.check_wave_processes()
assert len(procs) >= 1 and any("wave.exe" in p.lower() for p in procs), f"Expected wave.exe, got {procs}"
raised = False
try:
    hw_guard.assert_gpu_safe(allow_cpu_fallback=False)
except hw_guard.WaveProcessConflictError:
    raised = True
assert raised, "assert_gpu_safe(False) must raise WaveProcessConflictError when wave.exe is active"
dev = hw_guard.assert_gpu_safe(allow_cpu_fallback=True)
assert dev == "cpu", f"Expected cpu fallback, got {dev!r}"
print(json.dumps({"procs": procs, "dev": dev}))
""",
            check=True,
        )
        assert "cpu" in guard_probe.stdout

        # 2) Training CLI without --allow-cpu MUST be blocked immediately
        train_blocked = conftest.run_surrogate_script(
            "03_train_models.py",
            ["--models-dir", str(sandbox / "models"), "--data-path", str(sandbox / "data" / "ovc26_curves_wide.parquet")],
            cwd=sandbox,
            timeout=60,
        )
        assert train_blocked.returncode != 0, (
            "03_train_models.py should fail non-zero when wave.exe is running without --allow-cpu"
        )

        # 3) Inference CLI with --allow-cpu succeeds cleanly on CPU
        pred_cpu = conftest.run_surrogate_script(
            "03_train_models.py",
            [
                "--predict",
                "--input",
                str(in_csv),
                "--out",
                str(out_csv),
                "--models-dir",
                str(sandbox / "models"),
                "--allow-cpu",
            ],
            cwd=sandbox,
            timeout=120,
        )
        assert pred_cpu.returncode == 0, (
            f"03_train_models.py --predict --allow-cpu failed (exit={pred_cpu.returncode}):\n"
            f"{pred_cpu.stdout}\n{pred_cpu.stderr}"
        )
        assert out_csv.is_file() and out_csv.stat().st_size > 0


def test_t3_02_f1_x_f13_hw_guard_blocks_screening_unless_allow_cpu(
    tmp_path: Path,
) -> None:
    """T3-02 (F1 x F13): Simulated `waverunsolver` blocks GPU screening unless `--allow-cpu`."""
    sandbox = conftest.stage_isolated_workspace(
        tmp_path,
        include_data=True,
        include_models=True,
        include_reports=True,
    )
    out_dir = tmp_path / "screen_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    with _simulated_wave_process(tmp_path, "waverunsolver_test.exe"):
        blocked = conftest.run_surrogate_script(
            "05_screen_candidates.py",
            [
                "--n-candidates",
                "2000",
                "--out-dir",
                str(out_dir),
                "--metrics",
                str(sandbox / "reports" / "validation_metrics.json"),
                "--models-dir",
                str(sandbox / "models"),
            ],
            cwd=sandbox,
            timeout=60,
        )
        assert blocked.returncode != 0, (
            "05_screen_candidates.py must exit non-zero when waverunsolver is running without --allow-cpu"
        )

        allowed = conftest.run_surrogate_script(
            "05_screen_candidates.py",
            [
                "--n-candidates",
                "2000",
                "--out-dir",
                str(out_dir),
                "--metrics",
                str(sandbox / "reports" / "validation_metrics.json"),
                "--models-dir",
                str(sandbox / "models"),
                "--allow-cpu",
            ],
            cwd=sandbox,
            timeout=180,
        )
        assert allowed.returncode == 0, (
            f"05_screen_candidates.py --allow-cpu failed (exit={allowed.returncode}):\n"
            f"{allowed.stdout}\n{allowed.stderr}"
        )
        blind_csv = _resolve_sandbox_artifact(out_dir, "shortlists", "blind_validation_15.csv")
        assert blind_csv.stat().st_size > 0


def test_t3_03_f2_x_f3_ingested_curves_match_canonical_scoring_parity() -> None:
    """T3-03 (F2 x F3): Ingested Class A LS1A & RC5B curves match rc4b_score & ls1_score < 1e-6 kW."""
    wide_path = conftest.DATA_DIR / "ovc26_curves_wide.parquet"
    assert wide_path.is_file(), f"Missing ingested parquet: {wide_path}"

    golden_payload = {
        k: {
            "dataset": v["dataset"],
            "file": v["file"],
            "design": v["design"],
            "variant": v["variant"],
            "expected": v["expected"],
        }
        for k, v in conftest.GOLDEN_CURVES.items()
    }
    code = f"""
import json
import numpy as np
import pandas as pd
from src import scoring

WB = {{int(k): v for k, v in json.loads({json.dumps(conftest.WB)!r}).items()}}
GOLDEN = json.loads({json.dumps(golden_payload)!r})
RPM_GRID = np.array({json.dumps(list(conftest.RPM_GRID))}, dtype=float)

def ref_method_b(rpm, kw):
    order = np.argsort(rpm)
    xs = rpm[order]
    ys = kw[order]
    num, den = 0.0, 0.0
    for r, w in WB.items():
        if xs[0] <= r <= xs[-1]:
            num += w * float(np.interp(r, xs, ys))
            den += w
    p_eff = num / den
    top = [(float(x), float(y)) for x, y in zip(xs, ys) if 9000 <= x <= 12000]
    pk_rpm = max(top, key=lambda t: t[1])[0]
    pen = 0.25 * max(0.0, (pk_rpm - 10500.0) / 1000.0)
    return p_eff, pk_rpm, pen, p_eff - pen

df = pd.read_parquet(r"{wide_path}")
assert not df.empty, "ovc26_curves_wide.parquet is empty"

def extract_curve(row):
    # Support array columns (BPOWKW / PMAX_MAX on speed_rpm or canonical RPM_GRID) or wide RPM-suffixed columns
    if "BPOWKW" in row.index:
        p = np.asarray(row["BPOWKW"], dtype=float)
        if "speed_rpm" in row.index:
            r = np.asarray(row["speed_rpm"], dtype=float)
        elif "rpm_grid" in row.index:
            r = np.asarray(row["rpm_grid"], dtype=float)
        else:
            assert len(p) == len(RPM_GRID), f"BPOWKW length {{len(p)}} != {{len(RPM_GRID)}}"
            r = RPM_GRID
        px = np.asarray(row["PMAX_MAX"], dtype=float) if "PMAX_MAX" in row.index else None
        mask = np.isfinite(r) & np.isfinite(p)
        return r[mask], p[mask], (px[mask] if px is not None else None)
    rpm_cols = [c for c in df.columns if c.startswith("BPOWKW_")]
    if rpm_cols:
        rpms = np.array([int(c.split("_")[1]) for c in rpm_cols], dtype=float)
        kws = np.array([float(row[c]) for c in rpm_cols], dtype=float)
        pmax_cols = [f"PMAX_MAX_{{int(r)}}" for r in rpms]
        px = np.array([float(row[c]) for c in pmax_cols], dtype=float) if all(c in df.columns for c in pmax_cols) else None
        mask = np.isfinite(kws)
        return rpms[mask], kws[mask], (px[mask] if px is not None else None)
    raise AssertionError(f"Unrecognized curve schema in wide parquet: {{list(df.columns)[:20]}}")

# Check all 4 Golden Curves ingested into ovc26_curves_wide.parquet
for key, meta in GOLDEN.items():
    sub = df[
        (df["dataset"].astype(str) == meta["dataset"])
        & (df["design"].astype(str) == meta["design"])
        & (df["variant"].astype(str) == meta["variant"])
        & (df["mesh_mm"] == 5)
    ]
    assert len(sub) == 1, f"Expected 1 wide row for {{key}}, got {{len(sub)}}"
    row = sub.iloc[0]
    assert str(row["file"]).lower() == meta["file"].lower(), (key, row["file"], meta["file"])
    assert bool(row["train_eligible"]) is True, f"Golden curve {{key}} must be train_eligible"
    rpm, kw, pmax = extract_curve(row)
    res = scoring.score_curve(rpm, kw, pmax=pmax)
    exp = meta["expected"]
    assert abs(res["P_effB"] - exp["P_effB"]) < 1e-6, (key, res["P_effB"], exp["P_effB"])
    assert abs(res["method_b_raw"] - exp["method_b_raw"]) < 1e-6, (key, res["method_b_raw"], exp["method_b_raw"])
    assert int(res["pk_rpm"]) == int(exp["pk_rpm"]), (key, res["pk_rpm"], exp["pk_rpm"])
    assert int(res["pk_new_rpm"]) == int(exp["pk_new_rpm"]), (key, res["pk_new_rpm"], exp["pk_new_rpm"])
    assert bool(res["hole_75_85"]) is bool(exp["hole_75_85"]), (key, res["hole_75_85"], exp["hole_75_85"])
    assert bool(res["pmax_gt75"]) is bool(exp["pmax_gt75"]), (key, res["pmax_gt75"], exp["pmax_gt75"])
    assert bool(res["is_monotonic_hi"]) is bool(exp["is_monotonic_hi"]), (key, res["is_monotonic_hi"], exp["is_monotonic_hi"])

# Check RC5B Class A parity against rc4b_score.method_b
rc5b = df[(df["dataset"].astype(str) == "RC5B") & (df["train_eligible"] == True) & (df["mesh_mm"] == 5)]
assert len(rc5b) >= 1, "Expected train_eligible RC5B 5 mm curves"
for _, row in rc5b.head(5).iterrows():
    rpm, kw, pmax = extract_curve(row)
    res = scoring.score_curve(rpm, kw, pmax=pmax)
    ref_peff, ref_pk, ref_pen, ref_raw = ref_method_b(rpm, kw)
    assert abs(res["P_effB"] - ref_peff) < 1e-6
    assert abs(res["method_b_raw"] - ref_raw) < 1e-6
    assert int(res["pk_rpm"]) == int(ref_pk)
"""
    conftest.run_python_code(code, check=True)


def test_t3_04_f3_x_f4_ingested_geometries_feed_physics_features() -> None:
    """T3-04 (F3 x F4): Ingested unique geometries produce finite nondim features & QW ordering."""
    wide_path = conftest.DATA_DIR / "ovc26_curves_wide.parquet"
    assert wide_path.is_file(), f"Missing ingested parquet: {wide_path}"

    code = f"""
import importlib
import numpy as np
import pandas as pd

feat_mod = importlib.import_module("src.02_features")
df = pd.read_parquet(r"{wide_path}")
elig = df[(df["train_eligible"] == True) & (df["mesh_mm"] == 5)].copy()
assert len(elig) >= 50, f"Expected >=50 train_eligible 5mm curves, got {{len(elig)}}"

geom_cols = [
    c for c in [
        "L_RUN", "D_RUN", "ST_DD", "L_TAP", "PLEN_VOL", "PLEN_D",
        "L_PRI", "D_PRI", "L_SEC", "L_DIFF", "L_CP", "D_CP",
        "BELL_R", "INJ_X", "CD_THR", "K_INTAKE", "P_AMB", "T_AMB",
        "plenum_variant", "calib_bound",
    ]
    if c in elig.columns
]
unique_geoms = elig[geom_cols].drop_duplicates().reset_index(drop=True)
feats = feat_mod.compute_physics_features(unique_geoms)
required = [
    "I_int", "f_H", "N_H", "N_QW3", "N_QW4", "dL_end",
    "phi_entry", "phi_bell", "m_dot_choke", "N_exh_scav", "pi_plen",
]
for col in required:
    assert col in feats.columns, f"Missing physics feature {{col}}"
    vals = feats[col].to_numpy(dtype=float)
    assert np.all(np.isfinite(vals)), f"Non-finite values in {{col}}"

# Verify LS1A 215..295 runner length quarter-wave ordering
ls1a = elig[(elig["dataset"].astype(str) == "LS1A") & (elig["D_RUN"] == 50.0)].copy()
ls1a_u = ls1a.drop_duplicates(subset=["L_RUN"]).sort_values("L_RUN")
assert list(ls1a_u["L_RUN"].astype(int)) == [215, 235, 255, 275, 295], list(ls1a_u["L_RUN"])
f_ls1a = feat_mod.compute_physics_features(ls1a_u.reset_index(drop=True))
nqw3 = f_ls1a["N_QW3"].to_numpy(dtype=float)
nqw4 = f_ls1a["N_QW4"].to_numpy(dtype=float)
assert np.all(np.diff(nqw3) < 0), f"N_QW3 must strictly decrease with L_RUN: {{nqw3}}"
assert np.all(np.diff(nqw4) < 0), f"N_QW4 must strictly decrease with L_RUN: {{nqw4}}"
assert np.all(nqw4 < nqw3), "4th-order quarter wave speed must be below 3rd-order"
"""
    conftest.run_python_code(code, check=True)


def test_t3_05_f4_x_f5_nondim_features_and_analytical_prior_scaling() -> None:
    """T3-05 (F4 x F5): D_RUN & L_RUN shifts align nondim features and prior while preserving P=tau*w."""
    code = f"""
import importlib
import json
import math
import numpy as np
import pandas as pd

feat_mod = importlib.import_module("src.02_features")
base = json.loads({json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)!r})
rpm_grid = np.array({json.dumps(list(conftest.RPM_GRID))}, dtype=float)

# Sweep 1: L_RUN in [215, 235, 255, 275, 295] at D_RUN=50
len_rows = []
for l_run in [215.0, 235.0, 255.0, 275.0, 295.0]:
    r = dict(base)
    r["L_RUN"] = l_run
    len_rows.append(r)
df_len = pd.DataFrame(len_rows)
f_len = feat_mod.compute_physics_features(df_len)
prior_len = feat_mod.compute_analytical_prior(df_len, rpm_grid)

for key in ("torque_nm", "air_kgh", "pcp_bar", "power_kw"):
    arr = np.asarray(prior_len[key], dtype=float)
    assert arr.shape == (5, len(rpm_grid))
    assert np.all(np.isfinite(arr))

expected_p = prior_len["torque_nm"] * (2.0 * math.pi * rpm_grid[None, :] / 60000.0)
assert np.max(np.abs(prior_len["power_kw"] - expected_p)) < 1e-9

# Shorter runner (215 mm) must tune higher than longer runner (295 mm)
idx_8k = int(np.where(rpm_grid == 8000)[0][0])
idx_11k = int(np.where(rpm_grid == 11000)[0][0])
ratio_215 = prior_len["power_kw"][0, idx_11k] / prior_len["power_kw"][0, idx_8k]
ratio_295 = prior_len["power_kw"][4, idx_11k] / prior_len["power_kw"][4, idx_8k]
assert ratio_215 > ratio_295, f"Expected higher P(11k)/P(8k) for 215mm vs 295mm: {{ratio_215}} vs {{ratio_295}}"
assert float(f_len["N_QW3"].iloc[0]) > float(f_len["N_QW3"].iloc[4])

# Sweep 2: D_RUN in [50, 52, 54, 56] at L_RUN=255
dia_rows = []
for d_run in [50.0, 52.0, 54.0, 56.0]:
    r = dict(base)
    r["D_RUN"] = d_run
    r["ST_DD"] = round(38.8 - d_run, 2)
    dia_rows.append(r)
df_dia = pd.DataFrame(dia_rows)
f_dia = feat_mod.compute_physics_features(df_dia)
prior_dia = feat_mod.compute_analytical_prior(df_dia, rpm_grid)

expected_phi = np.array([(50.0 / d) ** 4 for d in [50.0, 52.0, 54.0, 56.0]])
assert np.max(np.abs(f_dia["phi_entry"].to_numpy(dtype=float) - expected_phi)) < 1e-6

# Choke ceiling respected at all speeds
m_choke_kgh = {conftest.M_DOT_CHOKE_DRY_KGH}
assert np.all(prior_dia["air_kgh"] <= m_choke_kgh + 1e-6)
assert np.all(prior_len["air_kgh"] <= m_choke_kgh + 1e-6)
"""
    conftest.run_python_code(code, check=True)


def test_t3_06_f3_x_f6_mesh_split_training_and_svd_gp_cokriging(tmp_path: Path) -> None:
    """T3-06 (F3 x F6): Separate 5mm/25mm datasets drive SVD-GP co-kriging with zero leak."""
    wide_path = conftest.DATA_DIR / "ovc26_curves_wide.parquet"
    manifest_path = conftest.MODELS_DIR / "model_manifest.json"
    assert wide_path.is_file(), f"Missing {wide_path}"
    assert manifest_path.is_file(), f"Missing {manifest_path}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert int(manifest["svd_k"]) == 8
    assert float(manifest["svd_explained_variance_cum"]) > 0.9996
    assert set(int(x) for x in manifest["cokriging_fidelities"]) == {5, 25}
    rho = manifest["cokriging_rho"]
    rho_vals = list(rho.values()) if isinstance(rho, dict) else (list(rho) if isinstance(rho, list) else [rho])
    assert all(math.isfinite(float(v)) and abs(float(v)) > 0.0 for v in rho_vals)
    assert len(manifest["gp_mode_files"]) == 8

    # Verify parquet splits and zero EGT/Class B leak
    conftest.run_python_code(
        f"""
import pandas as pd
df = pd.read_parquet(r"{wide_path}")
bad_cols = [c for c in df.columns if any(k in c.upper() for k in ("EGT", "TEXH", "TW_", "TORQ_COMP", "IFR DATA"))]
assert not bad_cols, f"Leak columns found: {{bad_cols}}"
elig = df[df["train_eligible"] == True]
assert set(elig["mesh_mm"].unique()) == {{5, 25}}, set(elig["mesh_mm"].unique())
if "rc_rescue_cls" in elig.columns:
    assert "B" not in set(elig["rc_rescue_cls"].astype(str)), "Class B leaked into train_eligible"
""",
        check=True,
    )

    # Verify 5 mm vs 25 mm co-kriging prediction differentiation
    in_csv = _write_geometry_csv(
        tmp_path / "mf_probe.csv",
        [
            _canonical_geom_row(L_RUN=255.0, D_RUN=50.0, plenum_variant="A", calib_bound="upper", mesh_mm=5),
            _canonical_geom_row(L_RUN=255.0, D_RUN=50.0, plenum_variant="A", calib_bound="upper", mesh_mm=25),
        ],
    )
    out_parquet = tmp_path / "mf_preds.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_parquet), "--allow-cpu"],
        check=True,
    )
    conftest.run_python_code(
        f"""
import numpy as np
import pandas as pd
pred = pd.read_parquet(r"{out_parquet}")
assert len(pred) == 2
pcols = [c for c in pred.columns if c.startswith("gp_power_kw")]
assert len(pcols) >= 1
if len(pcols) == 1:
    c5 = np.asarray(pred.iloc[0][pcols[0]], dtype=float)
    c25 = np.asarray(pred.iloc[1][pcols[0]], dtype=float)
else:
    c5 = pred.iloc[0][pcols].to_numpy(dtype=float)
    c25 = pred.iloc[1][pcols].to_numpy(dtype=float)
assert np.max(np.abs(c5 - c25)) > 1e-3, "5 mm vs 25 mm co-kriging predictions collapsed to identical curves"
""",
        check=True,
    )


def test_t3_07_f5_x_f7_prior_plus_mlp_aux_heads_and_disagreement_gate(
    tmp_path: Path,
) -> None:
    """T3-07 (F5 x F7): 5xMLP + aux heads on top of analytical prior + >0.12 kW LightGBM gate."""
    rows = [
        _canonical_geom_row(L_RUN=l_run, D_RUN=50.0, plenum_variant="A", calib_bound="upper", mesh_mm=5)
        for l_run in (215.0, 235.0, 255.0, 275.0, 295.0)
    ] + [
        # Boundary / OOD geometries to test variance & disagreement behavior
        _canonical_geom_row(L_RUN=155.0, D_RUN=64.0, PLEN_VOL=4.2e6, plenum_variant="A", calib_bound="upper", mesh_mm=5),
        _canonical_geom_row(L_RUN=340.0, D_RUN=42.0, PLEN_VOL=0.6e6, plenum_variant="B", calib_bound="lower", mesh_mm=5),
    ]
    in_csv = _write_geometry_csv(tmp_path / "f5_f7_in.csv", rows)
    out_parquet = tmp_path / "f5_f7_out.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_parquet), "--allow-cpu"],
        check=True,
    )

    conftest.run_python_code(
        f"""
import importlib
import numpy as np
import pandas as pd

feat_mod = importlib.import_module("src.02_features")
df_in = pd.read_csv(r"{in_csv}")
pred = pd.read_parquet(r"{out_parquet}")
assert len(pred) == len(df_in)

rpm_grid = np.array({json.dumps(list(conftest.RPM_GRID))}, dtype=float)
prior = feat_mod.compute_analytical_prior(df_in, rpm_grid)

def extract_mat(prefix):
    if prefix in pred.columns:
        return np.vstack([np.asarray(v, dtype=float) for v in pred[prefix]])
    cols = sorted([c for c in pred.columns if c.startswith(prefix + "_")], key=lambda s: int(s.split("_")[-1]))
    assert cols, f"Missing prediction columns with prefix {{prefix}}"
    return pred[cols].to_numpy(dtype=float)

mlp_p = extract_mat("mlp_power_kw")
assert np.all(np.isfinite(mlp_p))
# MLP predicts residual over mu_phys, so full prediction differs from raw prior
assert np.max(np.abs(mlp_p - prior["power_kw"])) > 1e-2

ale = extract_mat("mlp_aleatoric_var_kw")
epi = extract_mat("mlp_epistemic_var_kw")
assert np.all(ale > 0.0), "Aleatoric variance must be strictly positive"
assert np.all(epi >= 0.0) and np.max(epi) > 1e-8, "Ensemble members must exhibit non-zero epistemic variance"

v1 = extract_mat("volef1")
v2 = extract_mat("volef2")
pmep = extract_mat("pmep_bar")
assert np.all((v1 >= 0.40) & (v1 <= 1.35)), (v1.min(), v1.max())
assert np.all((v2 >= 0.40) & (v2 <= 1.35)), (v2.min(), v2.max())
assert np.all((pmep >= -2.5) & (pmep <= 0.5)), (pmep.min(), pmep.max())
assert np.max(np.abs(v1 - v2)) > 1e-3, "VOLEF1 and VOLEF2 auxiliary heads must not collapse identically"

lgbm = pred["lgbm_method_b_kw"].to_numpy(dtype=float)
assert np.all(np.isfinite(lgbm) & (lgbm > 0.0))

dis_kw = pred["disagreement_kw"].to_numpy(dtype=float)
dis_flag = pred["disagreement_flag"].to_numpy(dtype=bool)
assert np.all(dis_flag == (dis_kw > 0.12)), "disagreement_flag must strictly match disagreement_kw > 0.12"
""",
        check=True,
    )


def test_t3_08_f6_x_f8_predictions_respect_physics_and_conformal(tmp_path: Path) -> None:
    """T3-08 (F6 x F8): Surrogate obeys choke bound, eta_brake [0.24, 0.39], 3x noise >11.5k, ordered PI."""
    manifest_path = conftest.MODELS_DIR / "model_manifest.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert int(manifest["high_rpm_noise_threshold"]) == 11500
    assert float(manifest["high_rpm_noise_multiplier"]) == pytest.approx(3.0, abs=1e-6)
    assert float(manifest["conformal_alpha"]) == pytest.approx(0.05, abs=1e-6)

    geoms = []
    for l_run in (215.0, 235.0, 255.0, 275.0, 295.0):
        for d_run in (50.0, 54.0):
            geoms.append(
                _canonical_geom_row(
                    L_RUN=l_run,
                    D_RUN=d_run,
                    ST_DD=round(38.8 - d_run, 2),
                    PLEN_VOL=1.6e6 if d_run == 50.0 else 2.6e6,
                    plenum_variant="A" if d_run == 50.0 else "B",
                    calib_bound="upper",
                    mesh_mm=5,
                )
            )
    in_csv = _write_geometry_csv(tmp_path / "f6_f8_in.csv", geoms)
    out_parquet = tmp_path / "f6_f8_out.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_parquet), "--allow-cpu"],
        check=True,
    )

    conftest.run_python_code(
        f"""
import numpy as np
import pandas as pd

pred = pd.read_parquet(r"{out_parquet}")
rpm_grid = np.array({json.dumps(list(conftest.RPM_GRID))}, dtype=float)

def extract_mat(prefix):
    if prefix in pred.columns:
        return np.vstack([np.asarray(v, dtype=float) for v in pred[prefix]])
    cols = sorted([c for c in pred.columns if c.startswith(prefix + "_")], key=lambda s: int(s.split("_")[-1]))
    assert cols, f"Missing prediction columns with prefix {{prefix}}"
    return pred[cols].to_numpy(dtype=float)

air = extract_mat("gp_air_kgh")
pwr = extract_mat("gp_power_kw")
sig2 = extract_mat("gp_sigma2_kw")
pi_lo = extract_mat("pi_lower_kw")
pi_med = extract_mat("pi_median_kw")
pi_hi = extract_mat("pi_upper_kw")

choke_995 = {conftest.CHOKE_995_BOUND_KGH}
assert np.all(air <= choke_995 + 1e-2), f"Max predicted air {{air.max()}} exceeded 0.995*choke={{choke_995}}"

# eta_brake consistency in 7,000..12,000 rpm (E85 Q_LHV = 29200 kJ/kg, AFR = 8.5)
mid_mask = (rpm_grid >= 7000) & (rpm_grid <= 12000)
fuel_kgs = (air[:, mid_mask] / 3600.0) / 8.5
eta = pwr[:, mid_mask] / (fuel_kgs * 29200.0)
assert np.all((eta >= 0.24) & (eta <= 0.39)), f"eta_brake outside [0.24, 0.39]: min={{eta.min():.4f}}, max={{eta.max():.4f}}"

# 3x noise weighting > 11,500 rpm vs 7,000..10,750 rpm
lo_band = (rpm_grid >= 7000) & (rpm_grid <= 10750)
hi_band = rpm_grid >= 11750
std = np.sqrt(sig2)
ratio = float(std[:, hi_band].mean() / std[:, lo_band].mean())
assert ratio >= 1.5, f"Expected high-RPM std ratio >= 1.5 under 3x noise weighting, got {{ratio:.3f}}"

# Ordered split-conformal intervals
assert np.all(pi_lo <= pi_med + 1e-9) and np.all(pi_med <= pi_hi + 1e-9)
assert np.all((pi_hi - pi_lo) > 0.0)
""",
        check=True,
    )


def test_t3_09_f2_x_f9_validation_gates_2_and_3_use_canonical_method_b(
    tmp_path: Path,
) -> None:
    """T3-09 (F2 x F9): `04_validate.py` uses canonical Method B scoring for Gate 2 & Gate 3."""
    metrics_path = conftest.REPORTS_DIR / "validation_metrics.json"
    assert metrics_path.is_file(), f"Missing {metrics_path}"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    gates = metrics["gates"]
    assert gates["gate_2"]["passed"] is True
    assert gates["gate_3"]["passed"] is True

    # Verify Gate 2 slices meet <= 0.10 kW and Spearman >= 0.95
    slices = gates["gate_2"].get("slices") or gates["gate_2"].get("per_slice") or gates["gate_2"]
    if isinstance(slices, dict):
        slice_vals = [v for v in slices.values() if isinstance(v, dict) and "pairwise_rmse_kw" in v]
    else:
        slice_vals = list(slices)
    assert len(slice_vals) == 4, f"Expected 4 (plenum, calib_bound) Gate 2 slices, got {len(slice_vals)}"
    for sv in slice_vals:
        assert float(sv["pairwise_rmse_kw"]) <= 0.10
        assert float(sv["spearman_rho"]) >= 0.95

    # Independently predict the 20 LS1A/LS1B {215..295} x {A,B} x {upper,lower} geometries and score with scoring.py
    rows = []
    for plen in ("A", "B"):
        for bound in ("upper", "lower"):
            for l_run in (215.0, 235.0, 255.0, 275.0, 295.0):
                rows.append(
                    _canonical_geom_row(
                        L_RUN=l_run,
                        D_RUN=50.0,
                        PLEN_VOL=2.6e6,
                        plenum_variant=plen,
                        calib_bound=bound,
                        mesh_mm=5,
                    )
                )
    in_csv = _write_geometry_csv(tmp_path / "gate3_sweep.csv", rows)
    out_parquet = tmp_path / "gate3_preds.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_parquet), "--allow-cpu"],
        check=True,
    )

    conftest.run_python_code(
        f"""
import numpy as np
import pandas as pd
from src import scoring

df_in = pd.read_csv(r"{in_csv}")
pred = pd.read_parquet(r"{out_parquet}")
rpm_grid = np.array({json.dumps(list(conftest.RPM_GRID))}, dtype=float)

if "gp_power_kw" in pred.columns:
    pwr = np.vstack([np.asarray(v, dtype=float) for v in pred["gp_power_kw"]])
else:
    pcols = sorted([c for c in pred.columns if c.startswith("gp_power_kw_")], key=lambda s: int(s.split("_")[-1]))
    pwr = pred[pcols].to_numpy(dtype=float)

df_in["method_b"] = [scoring.score_curve(rpm_grid, pwr[i])["method_b_raw"] for i in range(len(df_in))]
for plen in ("A", "B"):
    for bound in ("upper", "lower"):
        sub = df_in[(df_in["plenum_variant"] == plen) & (df_in["calib_bound"] == bound)].sort_values("L_RUN")
        vals = sub["method_b"].to_numpy(dtype=float)
        assert np.all(np.diff(vals) < 0), f"Gate 3 ordering violated on ({{plen}}, {{bound}}): {{vals}}"
""",
        check=True,
    )


def test_t3_10_f5_x_f10_prior_and_surrogate_pass_literature_audit(tmp_path: Path) -> None:
    """T3-10 (F5 x F10): Literature audit verifies Blair +/-400 rpm, Cd=0.92 choke, and >52 mm curvature."""
    metrics_path = conftest.REPORTS_DIR / "validation_metrics.json"
    lit_md_path = conftest.REPORTS_DIR / "literature_audit.md"
    assert metrics_path.is_file(), f"Missing {metrics_path}"
    assert lit_md_path.is_file(), f"Missing {lit_md_path}"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    lit = metrics["gates"]["literature_audit"]
    assert lit["passed"] is True
    assert int(lit["total_violations"]) == 0
    assert float(lit["max_blair_peak_delta_rpm"]) <= 400.0
    assert lit["peak_shift_monotonic"] is True
    assert int(lit["choke_violations"]) == 0
    assert int(lit["sobol_checked_count"]) >= 10000
    assert lit["diminishing_returns_above_52mm_passed"] is True

    # Cross-verify diminishing returns above 52 mm & choke bound on predicted LS3 D_RUN sweep
    rows = [
        _canonical_geom_row(
            L_RUN=215.0,
            D_RUN=d_run,
            ST_DD=round(38.8 - d_run, 2),
            plenum_variant="A",
            calib_bound="upper",
            mesh_mm=5,
        )
        for d_run in (50.0, 52.0, 54.0, 56.0)
    ]
    in_csv = _write_geometry_csv(tmp_path / "ls3_dia.csv", rows)
    out_parquet = tmp_path / "ls3_dia_preds.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_parquet), "--allow-cpu"],
        check=True,
    )
    conftest.run_python_code(
        f"""
import numpy as np
import pandas as pd
from src import scoring

pred = pd.read_parquet(r"{out_parquet}")
rpm_grid = np.array({json.dumps(list(conftest.RPM_GRID))}, dtype=float)

def extract_mat(prefix):
    if prefix in pred.columns:
        return np.vstack([np.asarray(v, dtype=float) for v in pred[prefix]])
    cols = sorted([c for c in pred.columns if c.startswith(prefix + "_")], key=lambda s: int(s.split("_")[-1]))
    return pred[cols].to_numpy(dtype=float)

pwr = extract_mat("gp_power_kw")
air = extract_mat("gp_air_kgh")
assert np.all(air <= {conftest.M_DOT_CHOKE_DRY_KGH} + 1e-3)
scores = [scoring.score_curve(rpm_grid, pwr[i])["method_b_raw"] for i in range(4)]
# 2nd difference across D_RUN = 52, 54, 56 (indices 1, 2, 3) must be negative
d2 = scores[3] - 2.0 * scores[2] + scores[1]
assert d2 < 0.0, f"Expected diminishing returns (d2 < 0) above 52 mm, got d2={{d2:.6f}} for scores={{scores}}"
""",
        check=True,
    )


def test_t3_11_f9_x_f12_validation_metrics_verbatim_in_offline_qwen_report(
    tmp_path: Path,
) -> None:
    """T3-11 (F9 x F12): `07_summarize_qwen.py` emits exact locked JSON metrics in zero-LLM default and `--use-llm` fallback."""
    prod_metrics = conftest.REPORTS_DIR / "validation_metrics.json"
    assert prod_metrics.is_file(), f"Missing {prod_metrics}"

    # 1) Production validation_metrics.json under default zero-LLM mode (no --use-llm / --ollama-url)
    out_prod_md = tmp_path / "prod_summary.md"
    conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        [
            "--metrics",
            str(prod_metrics),
            "--out",
            str(out_prod_md),
        ],
        check=True,
    )
    assert out_prod_md.is_file() and out_prod_md.stat().st_size > 200

    # 2) Sentinel JSON with unique digits to prove zero recalculation + byte-identical default vs --use-llm offline fallback
    sentinel_data = json.loads(prod_metrics.read_text(encoding="utf-8"))
    sentinel_data["gates"]["gate_1"]["midband_rmse_kw"] = 0.08123
    sentinel_data["gates"]["gate_1"]["highband_rmse_kw"] = 0.19457
    sentinel_data["gates"]["gate_5"]["empirical_coverage_95"] = 0.94812
    sentinel_json = tmp_path / "sentinel_metrics.json"
    sentinel_json.write_text(json.dumps(sentinel_data, indent=2), encoding="utf-8")

    md1 = tmp_path / "sentinel_1_default.md"
    md2 = tmp_path / "sentinel_2_llm_offline.md"
    conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        [
            "--metrics",
            str(sentinel_json),
            "--out",
            str(md1),
        ],
        cwd=tmp_path,
        check=True,
    )
    conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        [
            "--metrics",
            str(sentinel_json),
            "--out",
            str(md2),
            "--use-llm",
            "--ollama-url",
            "http://127.0.0.1:59999",
        ],
        cwd=tmp_path,
        check=True,
    )
    text1 = md1.read_text(encoding="utf-8")
    text2 = md2.read_text(encoding="utf-8")
    assert text1 == text2, "Default zero-LLM and offline --use-llm fallback must be byte-for-byte identical"
    assert "0.08123" in text1
    assert "0.19457" in text1
    assert ("0.94812" in text1) or ("94.812" in text1)


def test_t3_12_f9_x_f13_gate_status_controls_screening_export(tmp_path: Path) -> None:
    """T3-12 (F9 x F13): Flipping any gate to False blocks shortlist export; True unlocks export."""
    sandbox = conftest.stage_isolated_workspace(
        tmp_path,
        include_data=True,
        include_models=True,
        include_reports=True,
    )
    metrics_file = sandbox / "reports" / "validation_metrics.json"
    metrics_obj = json.loads(metrics_file.read_text(encoding="utf-8"))

    # Inject gate failure
    failing_obj = json.loads(json.dumps(metrics_obj))
    failing_obj["gates"]["gate_2"]["passed"] = False
    failing_obj["all_active_gates_passed"] = False
    metrics_file.write_text(json.dumps(failing_obj, indent=2), encoding="utf-8")

    shortlists_dir = sandbox / "shortlists"
    shortlists_dir.mkdir(parents=True, exist_ok=True)
    sentinel_path = shortlists_dir / "blind_validation_15.csv"
    sentinel_bytes = b"SENTINEL_MUST_NOT_BE_OVERWRITTEN\n"
    sentinel_path.write_bytes(sentinel_bytes)

    blocked = conftest.run_surrogate_script(
        "05_screen_candidates.py",
        [
            "--n-candidates",
            "2000",
            "--out-dir",
            str(sandbox),
            "--metrics",
            str(metrics_file),
            "--models-dir",
            str(sandbox / "models"),
            "--allow-cpu",
        ],
        cwd=sandbox,
        timeout=120,
    )
    assert blocked.returncode != 0, "05_screen_candidates.py must refuse export when all_active_gates_passed is False"
    assert sentinel_path.read_bytes() == sentinel_bytes, "Failing gate overwrote sentinel shortlist!"

    # Restore passing gates and verify export succeeds
    metrics_file.write_text(json.dumps(metrics_obj, indent=2), encoding="utf-8")
    unlocked = conftest.run_surrogate_script(
        "05_screen_candidates.py",
        [
            "--n-candidates",
            "2000",
            "--out-dir",
            str(sandbox),
            "--metrics",
            str(metrics_file),
            "--models-dir",
            str(sandbox / "models"),
            "--allow-cpu",
        ],
        cwd=sandbox,
        timeout=180,
    )
    assert unlocked.returncode == 0, f"Unlocked screening failed:\n{unlocked.stdout}\n{unlocked.stderr}"
    assert sentinel_path.read_bytes() != sentinel_bytes
    assert len(_read_csv_rows(sentinel_path)) == 15


def test_t3_13_f2_x_f13_kappa_lag_shifts_track_pareto_not_steady_method_b(
    tmp_path: Path,
) -> None:
    """T3-13 (F2 x F13): `--kappa-lag` shifts track-balanced `s_track` while steady Method B stays invariant."""
    sandbox = conftest.stage_isolated_workspace(
        tmp_path,
        include_data=True,
        include_models=True,
        include_reports=True,
    )
    out0 = tmp_path / "run_k0"
    out60 = tmp_path / "run_k060"
    out0.mkdir(parents=True, exist_ok=True)
    out60.mkdir(parents=True, exist_ok=True)

    for kappa, out_dir in (("0.0", out0), ("0.60", out60)):
        conftest.run_surrogate_script(
            "05_screen_candidates.py",
            [
                "--kappa-lag",
                kappa,
                "--n-candidates",
                "4000",
                "--out-dir",
                str(out_dir),
                "--metrics",
                str(sandbox / "reports" / "validation_metrics.json"),
                "--models-dir",
                str(sandbox / "models"),
                "--allow-cpu",
            ],
            cwd=sandbox,
            timeout=180,
            check=True,
        )

    steady0 = _read_csv_rows(_resolve_sandbox_artifact(out0, "reports", "pareto_steady_state.csv"))
    steady60 = _read_csv_rows(_resolve_sandbox_artifact(out60, "reports", "pareto_steady_state.csv"))
    assert len(steady0) > 0 and len(steady0) == len(steady60)
    mb_col = "method_b_raw" if "method_b_raw" in steady0[0] else "method_b"
    top0 = sorted(float(r[mb_col]) for r in steady0)
    top60 = sorted(float(r[mb_col]) for r in steady60)
    assert np.allclose(top0, top60, atol=1e-6), "Steady-state Method B Pareto scores changed under --kappa-lag!"

    track0 = _read_csv_rows(_resolve_sandbox_artifact(out0, "reports", "pareto_track_balanced.csv"))
    track60 = _read_csv_rows(_resolve_sandbox_artifact(out60, "reports", "pareto_track_balanced.csv"))
    assert len(track0) > 0 and len(track60) > 0

    # Mean s_track for large plenums (or top-ranked plenum size) must respond downward as kappa increases
    s0 = [float(r["s_track"]) for r in track0]
    s60 = [float(r["s_track"]) for r in track60]
    mean_v0 = float(np.mean([_extract_plen_vol_l(r) for r in track0]))
    mean_v60 = float(np.mean([_extract_plen_vol_l(r) for r in track60]))
    assert (max(s60) < max(s0)) or (mean_v60 <= mean_v0), (
        f"Expected track-balanced front to shift under kappa_lag 0.0 -> 0.60: "
        f"max_s=({max(s0):.4f}->{max(s60):.4f}), mean_V=({mean_v0:.3f}->{mean_v60:.3f})"
    )


def test_t3_14_f13_x_f14_shortlists_satisfy_masks_and_wave_configs_pass_plan_only() -> None:
    """T3-14 (F13 x F14): Shortlists satisfy Layer 2 masks and map 1:1 to `-PlanOnly` WAVE configs."""
    blind_path = conftest.SHORTLISTS_DIR / "blind_validation_15.csv"
    cycle1_path = conftest.SHORTLISTS_DIR / "wave_pool_shortlist_cycle1.csv"
    assert blind_path.is_file(), f"Missing {blind_path}"
    assert cycle1_path.is_file(), f"Missing {cycle1_path}"

    blind_rows = _read_csv_rows(blind_path)
    cycle1_rows = _read_csv_rows(cycle1_path)
    assert len(blind_rows) == 15, f"Expected 15 blind rows, got {len(blind_rows)}"
    assert len(cycle1_rows) == 40, f"Expected 40 cycle1 rows, got {len(cycle1_rows)}"

    for idx, row in enumerate(blind_rows + cycle1_rows):
        ok, reasons = conftest.check_layer2_feasibility(row)
        assert ok, f"Shortlist row {idx} violated Layer 2 feasibility: {reasons}"
        if "extrapolated" in row:
            ext_val = str(row["extrapolated"]).strip().lower() == "true"
            if idx < 15 or "exploit" in _extract_role(row):
                assert not ext_val, f"Extrapolated candidate in blind/Exploit row {idx}"

    configs = sorted(conftest.WAVE_CONFIGS_DIR.glob("*.json"))
    assert len(configs) >= 2, f"Expected >=2 configs in {conftest.WAVE_CONFIGS_DIR}, found {len(configs)}"

    total_designs_in_configs = 0
    for cfg_path in configs:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for study in cfg.get("studies", []):
            total_designs_in_configs += len(study.get("designs", []))
        proc = conftest.run_build_from_config(cfg_path, plan_only=True)
        assert proc.returncode == 0, (
            f"build_from_config.ps1 -PlanOnly failed for {cfg_path.name}:\n{proc.stdout}\n{proc.stderr}"
        )
        assert "Plan summary:" in proc.stdout

    assert total_designs_in_configs == 55, (
        f"Expected 15 + 40 = 55 shortlist designs across wave_configs/*.json, found {total_designs_in_configs}"
    )


def test_t3_15_f3_x_f11_active_loop_rejects_bad_pool_and_accepts_valid_5mm_class_a(
    tmp_path: Path,
) -> None:
    """T3-15 (F3 x F11): `06_active_loop_update.py` rejects non-OVC26 and appends valid 5mm Class A."""
    sandbox = conftest.stage_isolated_workspace(
        tmp_path,
        include_data=True,
        include_models=True,
        include_reports=True,
    )

    def count_wide_rows() -> int:
        res = conftest.run_python_code(
            f"import pandas as pd; print(len(pd.read_parquet(r'{sandbox / 'data' / 'ovc26_curves_wide.parquet'}')))",
            check=True,
        )
        return int(res.stdout.strip().splitlines()[-1])

    baseline_curves = count_wide_rows()

    # 1) Reject non-OVC26 + EGT leak pool without mutating sandbox
    bad_pool = conftest.build_synthetic_ovc26_pool(
        tmp_path / "bad_pool",
        study_id="BAD_OVC23",
        n_geoms=1,
        cd_thr=0.96,
        burn_fraction=0.90,
        include_egt_columns=True,
        include_ifr_data_file=True,
    )
    bad_run = conftest.run_surrogate_script(
        "06_active_loop_update.py",
        ["--pool_dir", str(bad_pool), "--workdir", str(sandbox)],
        cwd=sandbox,
        timeout=120,
    )
    assert bad_run.returncode != 0, "06_active_loop_update.py must reject non-OVC26 / EGT leak pool"
    assert count_wide_rows() == baseline_curves, "Rejected pool mutated ovc26_curves_wide.parquet!"

    # 2) Accept valid OVC26 5mm pool with 1 Class A + 1 Class B (filters Class B)
    good_pool = conftest.build_synthetic_ovc26_pool(
        tmp_path / "good_pool",
        study_id="AL_C1_TEST",
        n_geoms=2,
        dx_cap=5.0,
        class_labels=["A", "B"],
    )
    good_run = conftest.run_surrogate_script(
        "06_active_loop_update.py",
        ["--pool_dir", str(good_pool), "--workdir", str(sandbox)],
        cwd=sandbox,
        timeout=300,
    )
    assert good_run.returncode == 0, (
        f"06_active_loop_update.py failed on valid 5mm OVC26 pool:\n{good_run.stdout}\n{good_run.stderr}"
    )

    # Only the 1 Class A curve becomes train_eligible; zero EGT columns
    conftest.run_python_code(
        f"""
import pandas as pd
df = pd.read_parquet(r"{sandbox / 'data' / 'ovc26_curves_wide.parquet'}")
new_elig = df[(df["dataset"].astype(str).str.contains("AL_C1_TEST")) & (df["train_eligible"] == True)]
assert len(new_elig) == 1, f"Expected exactly 1 train_eligible Class A curve from mixed pool, got {{len(new_elig)}}"
assert int(new_elig.iloc[0]["mesh_mm"]) == 5
bad_cols = [c for c in df.columns if any(k in c.upper() for k in ("EGT", "TEXH", "TW_"))]
assert not bad_cols
""",
        check=True,
    )
    updated_metrics = json.loads((sandbox / "reports" / "validation_metrics.json").read_text(encoding="utf-8"))
    assert "gate_1" in updated_metrics["gates"] and "gate_5" in updated_metrics["gates"]
    lc_path = sandbox / "reports" / "learning_curve.csv"
    assert lc_path.is_file() and lc_path.stat().st_size > 0


def test_t3_16_f10_x_f15_readme_and_governance_match_validation_and_lit_audit() -> None:
    """T3-16 (F10 x F15): README.md & governance docs match validation_metrics.json & lit audit."""
    readme_path = conftest.SURROGATE_README
    metrics_path = conftest.REPORTS_DIR / "validation_metrics.json"
    lit_md_path = conftest.REPORTS_DIR / "literature_audit.md"
    handover_path = conftest.HANDOVER_NOTES_MD

    for p in (readme_path, metrics_path, lit_md_path, handover_path):
        assert p.is_file(), f"Missing required artifact: {p}"

    readme_text = readme_path.read_text(encoding="utf-8")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    lit_text = lit_md_path.read_text(encoding="utf-8")
    handover_text = handover_path.read_text(encoding="utf-8")

    # README must accurately reflect Gate 1-5 & Lit Audit metrics and disclaim WAVE confirmation
    mid_rmse = float(metrics["gates"]["gate_1"]["midband_rmse_kw"])
    assert f"{mid_rmse:.3f}" in readme_text or f"{mid_rmse:.2f}" in readme_text or f"{mid_rmse:.4f}" in readme_text, (
        f"README.md does not report Gate 1 midband_rmse_kw={mid_rmse}"
    )
    assert "0.22" in readme_text and "--kappa-lag" in readme_text
    assert "OVC26" in readme_text and "0.92" in readme_text
    assert "WAVE" in readme_text and ("screen" in readme_text.lower() or "pre-screen" in readme_text.lower())

    # literature_audit.md must agree with validation_metrics.json zero-violation pass
    assert metrics["gates"]["literature_audit"]["passed"] is True
    assert "0" in lit_text and ("pass" in lit_text.lower() or "passed" in lit_text.lower())

    # HANDOVER NOTES.md Session 4 update must reference M:\Documents\Engine-Model-Surrogate\ and WAVE confirmation
    tail_text = "\n".join(handover_text.splitlines()[1012:])
    assert "Engine-Model-Surrogate" in tail_text
    assert "WAVE" in tail_text and ("screen" in tail_text.lower() or "confirm" in tail_text.lower())
