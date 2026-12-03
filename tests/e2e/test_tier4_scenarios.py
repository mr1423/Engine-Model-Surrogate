r"""Tier 4 E2E Tests: Full End-to-End Application Scenarios (T4-S01 through T4-S08).

Executes realistic multi-step user workflows end-to-end across the surrogate
pipeline (`src\01_ingest_and_audit.py` through `src\07_summarize_qwen.py`,
`src\hw_guard.py`, `src\scoring.py`, `wave_configs\*.json`, and governance
documents) as strictly opaque-box tests with isolated `tmp_path` sandboxes for
all mutating/negative scenarios and zero live Ricardo WAVE solver launches.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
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
# Local Helpers
# ---------------------------------------------------------------------------


@contextmanager
def _simulated_wave_process(tmp_path: Path, exe_name: str) -> Iterator[subprocess.Popen[bytes]]:
    """Spawn a harmless OS dummy process with a WAVE-like executable name."""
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


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_geometry_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _resolve_sandbox_artifact(out_dir: Path, subdir: str, filename: str) -> Path:
    for cand in (out_dir / subdir / filename, out_dir / filename):
        if cand.is_file():
            return cand
    raise AssertionError(
        f"Expected sandbox artifact '{filename}' under {out_dir / subdir} or {out_dir}"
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
    raise AssertionError(f"Missing acquisition role column in row keys: {list(row.keys())}")


def _xlsx_read_sheets_and_rows(xlsx_path: Path) -> tuple[list[str], dict[str, list[dict[str, str]]]]:
    """Read an .xlsx workbook strictly read-only via zipfile + ElementTree."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        assert zf.testzip() is None, f"CRC corruption detected in {xlsx_path}"

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("main:si", ns):
                parts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(parts))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target: dict[str, str] = {}
        for rel in rels_root:
            rid = rel.attrib.get("Id", "")
            tgt = rel.attrib.get("Target", "")
            if not tgt.startswith("xl/"):
                tgt = f"xl/{tgt.lstrip('/')}"
            rid_to_target[rid] = tgt

        sheet_names: list[str] = []
        sheets_data: dict[str, list[dict[str, str]]] = {}
        for sh in wb_root.findall(".//main:sheet", ns):
            name = sh.attrib["name"]
            rid = sh.attrib[f"{{{rel_ns}}}id"]
            sheet_names.append(name)
            sh_root = ET.fromstring(zf.read(rid_to_target[rid]))
            rows_list: list[dict[str, str]] = []
            for row_el in sh_root.findall(".//main:sheetData/main:row", ns):
                row_map: dict[str, str] = {}
                for cell in row_el.findall("main:c", ns):
                    ref = cell.attrib.get("r", "")
                    col_letters = "".join(ch for ch in ref if ch.isalpha())
                    ctype = cell.attrib.get("t", "")
                    val_text = ""
                    if ctype == "s":
                        v_el = cell.find("main:v", ns)
                        if v_el is not None and v_el.text is not None:
                            val_text = shared_strings[int(v_el.text)]
                    elif ctype == "inlineStr":
                        val_text = "".join(t.text or "" for t in cell.findall(".//main:t", ns))
                    else:
                        v_el = cell.find("main:v", ns)
                        if v_el is not None and v_el.text is not None:
                            val_text = v_el.text
                    if val_text != "":
                        row_map[col_letters] = val_text
                if row_map:
                    row_map["_row_idx"] = row_el.attrib.get("r", "")
                    rows_list.append(row_map)
            sheets_data[name] = rows_list

    return sheet_names, sheets_data


# ---------------------------------------------------------------------------
# Tier 4 Real-World Application Scenarios (T4-S01 through T4-S08)
# ---------------------------------------------------------------------------


def test_t4_s01_cold_start_full_artifact_and_contract_integrity_audit() -> None:
    """T4-S01: End-state read-only integrity audit across M:\\Documents\\Engine-Model-Surrogate\\."""
    assert not conftest.LEGACY_UNHYPHENATED_DIR.exists(), (
        f"Legacy unhyphenated directory must not exist: {conftest.LEGACY_UNHYPHENATED_DIR}"
    )

    # 1) Isolated .venv + required scientific packages
    conftest.run_python_code(
        """
import torch, gpytorch, lightgbm, sklearn, scipy, pandas, pyarrow, requests, pytest
print("OK_IMPORTS")
""",
        check=True,
    )

    # 2) Data layer hygiene & contracts
    long_csv = conftest.DATA_DIR / "ovc26_master_long.csv"
    wide_parquet = conftest.DATA_DIR / "ovc26_curves_wide.parquet"
    dict_md = conftest.DATA_DIR / "data_dictionary.md"
    ingest_json = conftest.REPORTS_DIR / "ingest_audit_summary.json"
    for p in (long_csv, wide_parquet, dict_md, ingest_json):
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty data deliverable: {p}"

    conftest.run_python_code(
        f"""
import pandas as pd
df_long = pd.read_csv(r"{long_csv}", nrows=5)
df_wide = pd.read_parquet(r"{wide_parquet}")
for name, cols in (("long", df_long.columns), ("wide", df_wide.columns)):
    bad = [c for c in cols if any(k in c.upper() for k in ("EGT", "TEXH", "TW_", "TORQ_COMP", "IFR DATA"))]
    assert not bad, f"Prohibited leak columns in {{name}}: {{bad}}"

rc5_elig = df_wide[(df_wide["dataset"].astype(str) == "RC5") & (df_wide["train_eligible"] == True)]
assert len(rc5_elig) == 0, f"RC5 (burn=0.90) leaked into train_eligible: {{len(rc5_elig)}}"

elig = df_wide[df_wide["train_eligible"] == True]
assert set(elig["mesh_mm"].unique()) == {{5, 25}}, set(elig["mesh_mm"].unique())
if "rc_rescue_cls" in elig.columns:
    assert "B" not in set(elig["rc_rescue_cls"].astype(str)), "Class B leaked into train_eligible"
""",
        check=True,
    )

    # 3) Models & manifest
    manifest_path = conftest.MODELS_DIR / "model_manifest.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert int(manifest["svd_k"]) == 8
    assert float(manifest["svd_explained_variance_cum"]) > 0.9996
    assert int(manifest["ensemble_size"]) == 5
    for gp_rel in manifest["gp_mode_files"]:
        gp_file = (conftest.SURROGATE_ROOT / gp_rel) if not Path(gp_rel).is_absolute() else Path(gp_rel)
        if not gp_file.is_file():
            gp_file = conftest.MODELS_DIR / Path(gp_rel).name
        assert gp_file.is_file() and gp_file.stat().st_size > 0, f"Missing GP artifact {gp_rel}"

    # 4) Reports & Validation Gates
    metrics_path = conftest.REPORTS_DIR / "validation_metrics.json"
    gate_md = conftest.REPORTS_DIR / "validation_gate_report.md"
    lit_md = conftest.REPORTS_DIR / "literature_audit.md"
    exec_md = conftest.REPORTS_DIR / "executive_summary.md"
    for p in (metrics_path, gate_md, lit_md, exec_md):
        assert p.is_file() and p.stat().st_size > 0, f"Missing report deliverable: {p}"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["all_active_gates_passed"] is True
    for gname in ("gate_1", "gate_2", "gate_3", "gate_4", "gate_5", "literature_audit"):
        assert metrics["gates"][gname]["passed"] is True, f"{gname} did not pass"
    plots = list((conftest.REPORTS_DIR / "plots").glob("*.png"))
    assert len(plots) >= 1, "Expected validation error plots under reports/plots/*.png"

    # 5) Shortlists, WAVE configs (-PlanOnly), & README
    blind_rows = _read_csv_rows(conftest.SHORTLISTS_DIR / "blind_validation_15.csv")
    cycle1_rows = _read_csv_rows(conftest.SHORTLISTS_DIR / "wave_pool_shortlist_cycle1.csv")
    assert len(blind_rows) == 15
    assert len(cycle1_rows) == 40
    roles = [_extract_role(r) for r in cycle1_rows]
    assert sum("exploit" in r for r in roles) == 28
    assert sum("bound" in r or "bridge" in r for r in roles) == 6
    assert sum("explore" in r for r in roles) == 6

    configs = sorted(conftest.WAVE_CONFIGS_DIR.glob("*.json"))
    assert len(configs) >= 2
    for cfg in configs:
        proc = conftest.run_build_from_config(cfg, plan_only=True)
        assert proc.returncode == 0, f"-PlanOnly failed for {cfg}: {proc.stderr}"
    assert conftest.SURROGATE_README.is_file() and conftest.SURROGATE_README.stat().st_size >= 1000


def test_t4_s02_fresh_ovc26_ingestion_to_parity_scoring_and_features_flow(
    tmp_path: Path,
) -> None:
    """T4-S02: Fresh OVC26 ingestion in tmp_path -> parity scoring -> features & prior flow."""
    tmp_work = tmp_path / "fresh_ingest"
    tmp_work.mkdir(parents=True, exist_ok=True)

    conftest.run_surrogate_script(
        "01_ingest_and_audit.py",
        ["--out-dir", str(tmp_work)],
        cwd=tmp_work,
        timeout=300,
        check=True,
    )

    long_csv = _resolve_sandbox_artifact(tmp_work, "data", "ovc26_master_long.csv")
    wide_parquet = _resolve_sandbox_artifact(tmp_work, "data", "ovc26_curves_wide.parquet")

    # 1) Verify ingestion hygiene, mesh separation, RC5 exclusion, and 250 rpm peak band
    # 2) Verify scoring parity against Golden Curves 1-4 & RC5B via src.scoring
    # 3) Verify physics features & analytical prior power identity to 1e-9
    golden_c1 = {
        "dataset": conftest.GOLDEN_CURVES["LS1A_LS215_C037"]["dataset"],
        "design": conftest.GOLDEN_CURVES["LS1A_LS215_C037"]["design"],
        "variant": conftest.GOLDEN_CURVES["LS1A_LS215_C037"]["variant"],
        "file": conftest.GOLDEN_CURVES["LS1A_LS215_C037"]["file"],
        "expected": conftest.GOLDEN_CURVES["LS1A_LS215_C037"]["expected"],
    }
    conftest.run_python_code(
        f"""
import importlib
import json
import math
import numpy as np
import pandas as pd
from src import scoring

feat_mod = importlib.import_module("src.02_features")
WB = {{int(k): v for k, v in json.loads({json.dumps(conftest.WB)!r}).items()}}
GOLDEN_C1 = json.loads({json.dumps(golden_c1)!r})
RPM_PEAK = {list(conftest.RPM_PEAK_BAND)}
RPM_GRID = np.array({list(conftest.RPM_GRID)}, dtype=float)

df_long = pd.read_csv(r"{long_csv}")
df_wide = pd.read_parquet(r"{wide_parquet}")
assert not df_long.empty and not df_wide.empty

for cols in (df_long.columns, df_wide.columns):
    bad = [c for c in cols if any(k in c.upper() for k in ("EGT", "TEXH", "TW_", "TORQ_COMP", "IFR DATA"))]
    assert not bad, f"Leak columns found: {{bad}}"

rc5 = df_wide[df_wide["dataset"].astype(str) == "RC5"]
assert len(rc5) > 0 and bool(rc5["ovc26_compliant"].any()) is False and bool(rc5["train_eligible"].any()) is False
if "rc_rescue_cls" in df_long.columns:
    assert len(df_long[(df_long["rc_rescue_cls"] == "B") & (df_long["train_eligible"] == True)]) == 0

# Verify canonical 250 rpm peak band preserved in long data for LS1A
ls1a_speeds = set(df_long[df_long["dataset"].astype(str) == "LS1A"]["speed_rpm"].astype(int).unique())
for s in RPM_PEAK:
    assert s in ls1a_speeds, f"Peak-band speed {{s}} missing from LS1A"

def extract_curve(row):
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
        m = np.isfinite(r) & np.isfinite(p)
        return r[m], p[m], (px[m] if px is not None else None)
    rpm_cols = [c for c in df_wide.columns if c.startswith("BPOWKW_")]
    rpms = np.array([int(c.split("_")[1]) for c in rpm_cols], dtype=float)
    kws = np.array([float(row[c]) for c in rpm_cols], dtype=float)
    m = np.isfinite(kws)
    return rpms[m], kws[m], None

# Score ingested Golden Curve 1 (LS1A_LS215_C037 -> LS1A R215 s037)
c1_sub = df_wide[
    (df_wide["dataset"].astype(str) == GOLDEN_C1["dataset"])
    & (df_wide["design"].astype(str) == GOLDEN_C1["design"])
    & (df_wide["variant"].astype(str) == GOLDEN_C1["variant"])
    & (df_wide["mesh_mm"] == 5)
]
assert len(c1_sub) == 1, f"Expected 1 wide row for LS1A_LS215_C037, got {{len(c1_sub)}}"
c1_row = c1_sub.iloc[0]
assert str(c1_row["file"]).lower() == GOLDEN_C1["file"].lower(), (c1_row["file"], GOLDEN_C1["file"])
r1, p1, px1 = extract_curve(c1_row)
s1 = scoring.score_curve(r1, p1, pmax=px1)
assert abs(s1["P_effB"] - GOLDEN_C1["expected"]["P_effB"]) < 1e-6
assert abs(s1["method_b_raw"] - GOLDEN_C1["expected"]["method_b_raw"]) < 1e-6

# Score ingested RC5B Class A vs canonical rc4b_score.method_b
rc5b_row = df_wide[(df_wide["dataset"].astype(str) == "RC5B") & (df_wide["train_eligible"] == True) & (df_wide["mesh_mm"] == 5)].iloc[0]
r_rc, p_rc, px_rc = extract_curve(rc5b_row)
s_rc = scoring.score_curve(r_rc, p_rc, pmax=px_rc)
order = np.argsort(r_rc)
xs, ys = r_rc[order], p_rc[order]
num = sum(w * float(np.interp(spd, xs, ys)) for spd, w in WB.items() if xs[0] <= spd <= xs[-1])
den = sum(w for spd, w in WB.items() if xs[0] <= spd <= xs[-1])
assert abs(s_rc["P_effB"] - (num / den)) < 1e-6

# Feed unique geometries into 02_features & analytical prior
elig5 = df_wide[(df_wide["train_eligible"] == True) & (df_wide["mesh_mm"] == 5)].head(10).reset_index(drop=True)
feats = feat_mod.compute_physics_features(elig5)
for col in ("I_int", "f_H", "N_H", "N_QW3", "N_QW4", "dL_end", "phi_entry", "phi_bell", "m_dot_choke", "N_exh_scav", "pi_plen"):
    assert np.all(np.isfinite(feats[col].to_numpy(dtype=float)))
rpm_grid = np.array({list(conftest.RPM_GRID)}, dtype=float)
prior = feat_mod.compute_analytical_prior(elig5, rpm_grid)
expected_kw = prior["torque_nm"] * (2.0 * math.pi * rpm_grid[None, :] / 60000.0)
assert np.max(np.abs(prior["power_kw"] - expected_kw)) < 1e-9
assert np.all(prior["air_kgh"] <= {conftest.M_DOT_CHOKE_DRY_KGH} + 1e-6)
""",
        check=True,
    )


def test_t4_s03_surrogate_inference_gate_lock_to_shortlist_and_wave_config_flow(
    tmp_path: Path,
) -> None:
    """T4-S03: Inference -> gate-failure lock -> gate-pass 250k screening + Cycle 1 spacing + WAVE configs."""
    sandbox = conftest.stage_isolated_workspace(
        tmp_path,
        include_data=True,
        include_models=True,
        include_reports=True,
    )

    # Step A: Surrogate inference on 5 LS1A geometries
    in_csv = _write_geometry_csv(
        tmp_path / "ls1a_5.csv",
        [
            {
                **conftest.CANONICAL_IFR03_GEOMETRY,
                "L_RUN": l_run,
                "plenum_variant": "A",
                "calib_bound": "upper",
                "mesh_mm": 5,
            }
            for l_run in (215.0, 235.0, 255.0, 275.0, 295.0)
        ],
    )
    preds_parquet = tmp_path / "ls1a_preds.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(preds_parquet), "--allow-cpu"],
        check=True,
    )
    conftest.run_python_code(
        f"""
import pandas as pd
pred = pd.read_parquet(r"{preds_parquet}")
assert len(pred) == 5
for req in ("lgbm_method_b_kw", "disagreement_kw", "disagreement_flag", "mahalanobis_d", "extrapolated", "p_pcp_ge_75bar"):
    assert req in pred.columns, f"Missing inference output {{req}}"
""",
        check=True,
    )

    # Step B: Failing validation_metrics.json blocks 05_screen_candidates.py cleanly
    metrics_path = sandbox / "reports" / "validation_metrics.json"
    orig_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    bad_metrics = json.loads(json.dumps(orig_metrics))
    bad_metrics["gates"]["gate_2"]["passed"] = False
    bad_metrics["all_active_gates_passed"] = False
    metrics_path.write_text(json.dumps(bad_metrics, indent=2), encoding="utf-8")

    screen_out = tmp_path / "screen_sandbox"
    (screen_out / "shortlists").mkdir(parents=True, exist_ok=True)
    sentinel = screen_out / "shortlists" / "blind_validation_15.csv"
    sentinel.write_text("LOCKED_SENTINEL\n", encoding="utf-8")

    blocked = conftest.run_surrogate_script(
        "05_screen_candidates.py",
        [
            "--n-candidates",
            "2000",
            "--out-dir",
            str(screen_out),
            "--metrics",
            str(metrics_path),
            "--models-dir",
            str(sandbox / "models"),
            "--allow-cpu",
        ],
        cwd=sandbox,
        timeout=120,
    )
    assert blocked.returncode != 0, "Failing gate must block shortlist export"
    assert sentinel.read_text(encoding="utf-8") == "LOCKED_SENTINEL\n"

    # Step C: Passing validation_metrics.json unlocks 250k screening + shortlists + WAVE configs
    metrics_path.write_text(json.dumps(orig_metrics, indent=2), encoding="utf-8")
    conftest.run_surrogate_script(
        "05_screen_candidates.py",
        [
            "--n-candidates",
            "250000",
            "--out-dir",
            str(screen_out),
            "--metrics",
            str(metrics_path),
            "--models-dir",
            str(sandbox / "models"),
            "--allow-cpu",
        ],
        cwd=sandbox,
        timeout=300,
        check=True,
    )

    steady_rows = _read_csv_rows(_resolve_sandbox_artifact(screen_out, "reports", "pareto_steady_state.csv"))
    track_rows = _read_csv_rows(_resolve_sandbox_artifact(screen_out, "reports", "pareto_track_balanced.csv"))
    blind_rows = _read_csv_rows(_resolve_sandbox_artifact(screen_out, "shortlists", "blind_validation_15.csv"))
    cycle1_rows = _read_csv_rows(_resolve_sandbox_artifact(screen_out, "shortlists", "wave_pool_shortlist_cycle1.csv"))
    assert len(steady_rows) > 0 and len(track_rows) > 0
    assert len(blind_rows) == 15
    assert len(cycle1_rows) == 40

    exploit_rows = [r for r in cycle1_rows if "exploit" in _extract_role(r)]
    boundary_rows = [r for r in cycle1_rows if "bound" in _extract_role(r) or "bridge" in _extract_role(r)]
    explore_rows = [r for r in cycle1_rows if "explore" in _extract_role(r)]
    assert (len(exploit_rows), len(boundary_rows), len(explore_rows)) == (28, 6, 6)

    # Check (4 mm, 1 mm, 8 mm) spacing across all 378 pairs of the 28 Exploit picks
    for i in range(len(exploit_rows)):
        for j in range(i + 1, len(exploit_rows)):
            ri, rj = exploit_rows[i], exploit_rows[j]
            dl = abs(float(ri["L_RUN"]) - float(rj["L_RUN"]))
            dd = abs(float(ri["D_RUN"]) - float(rj["D_RUN"]))
            dp = abs(float(ri["L_PRI"]) - float(rj["L_PRI"]))
            assert (dl >= 4.0 - 1e-6) or (dd >= 1.0 - 1e-6) or (dp >= 8.0 - 1e-6), (
                f"Exploit spacing violated for pair ({i}, {j}): dL={dl}, dD={dd}, dL_PRI={dp}"
            )

    # Verify exported wave_configs in sandbox pass build_from_config.ps1 -PlanOnly
    cfg_dir = screen_out / "wave_configs"
    cfgs = sorted(cfg_dir.glob("*.json"))
    assert len(cfgs) >= 2, f"Expected exported wave_configs in {cfg_dir}"
    for cfg in cfgs:
        proc = conftest.run_build_from_config(cfg, plan_only=True)
        assert proc.returncode == 0, f"-PlanOnly failed for {cfg}: {proc.stderr}"


def test_t4_s04_kappa_lag_sensitivity_sweep_0_022_060(tmp_path: Path) -> None:
    """T4-S04: `--kappa-lag` sweep (0.0, 0.22, 0.60) leaves Method B/tau_fill invariant & shifts track front."""
    sandbox = conftest.stage_isolated_workspace(
        tmp_path,
        include_data=True,
        include_models=True,
        include_reports=True,
    )
    kappas = ("0.0", "0.22", "0.60")
    outs: dict[str, Path] = {}
    for k in kappas:
        od = tmp_path / f"sweep_k_{k.replace('.', '_')}"
        od.mkdir(parents=True, exist_ok=True)
        conftest.run_surrogate_script(
            "05_screen_candidates.py",
            [
                "--kappa-lag",
                k,
                "--n-candidates",
                "6000",
                "--out-dir",
                str(od),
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
        outs[k] = od

    # 1) Steady-state Method B top picks invariant across all three kappas
    steady_scores: dict[str, list[float]] = {}
    for k in kappas:
        s_rows = _read_csv_rows(_resolve_sandbox_artifact(outs[k], "reports", "pareto_steady_state.csv"))
        mb_col = "method_b_raw" if "method_b_raw" in s_rows[0] else "method_b"
        steady_scores[k] = sorted(float(r[mb_col]) for r in s_rows)
    assert np.allclose(steady_scores["0.0"], steady_scores["0.22"], atol=1e-6)
    assert np.allclose(steady_scores["0.22"], steady_scores["0.60"], atol=1e-6)

    # 2) Track-balanced Pareto s_track & mean PLEN_VOL shift monotonically away from > 1.40 L
    max_s_track: list[float] = []
    mean_v_l: list[float] = []
    for k in kappas:
        t_rows = _read_csv_rows(_resolve_sandbox_artifact(outs[k], "reports", "pareto_track_balanced.csv"))
        assert len(t_rows) > 0
        max_s_track.append(max(float(r["s_track"]) for r in t_rows))
        mean_v_l.append(float(np.mean([_extract_plen_vol_l(r) for r in t_rows])))

    assert max_s_track[0] >= max_s_track[1] >= max_s_track[2], (
        f"Expected monotonic non-increasing max s_track as kappa_lag increases: {max_s_track}"
    )
    assert mean_v_l[2] <= mean_v_l[0] + 1e-6, (
        f"Expected track-balanced mean PLEN_VOL_L to shift <= at kappa=0.60 vs 0.0: {mean_v_l}"
    )

    # 3) Direct scoring.py tau_fill invariance check across kappa_lag
    g1 = conftest.GOLDEN_CURVES["LS1A_LS215_C037"]
    res_json = conftest.run_python_code(
        f"""
import json, numpy as np
from src import scoring
rpm = np.array({g1["rpm"].tolist()}, dtype=float)
kw = np.array({g1["kw"].tolist()}, dtype=float)
out = [scoring.score_curve(rpm, kw, kappa_lag=k, plen_vol_l=2.60) for k in (0.0, 0.22, 0.60)]
print(json.dumps(out))
""",
        check=True,
    )
    scored = json.loads(res_json.stdout.strip().splitlines()[-1])
    assert scored[0]["tau_fill_90_ms"] == pytest.approx(scored[1]["tau_fill_90_ms"], abs=1e-9)
    assert scored[1]["tau_fill_90_ms"] == pytest.approx(scored[2]["tau_fill_90_ms"], abs=1e-9)
    assert scored[0]["s_track"] > scored[1]["s_track"] > scored[2]["s_track"]


def test_t4_s05_active_learning_cycle1_reject_non_ovc26_and_accept_valid_5mm_class_a(
    tmp_path: Path,
) -> None:
    """T4-S05: Active learning rejects non-OVC26 pool & accepts valid 5mm Class A (filtering Class B)."""
    sandbox = conftest.stage_isolated_workspace(
        tmp_path,
        include_data=True,
        include_models=True,
        include_reports=True,
    )
    manifest_path = sandbox / "models" / "model_manifest.json"
    baseline_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def get_wide_count() -> int:
        res = conftest.run_python_code(
            f"import pandas as pd; print(len(pd.read_parquet(r'{sandbox / 'data' / 'ovc26_curves_wide.parquet'}')))",
            check=True,
        )
        return int(res.stdout.strip().splitlines()[-1])

    base_count = get_wide_count()

    # Part A: Reject non-OVC26 + EGT + IFR Data.txt pool without mutating data or models
    bad_pool = conftest.build_synthetic_ovc26_pool(
        tmp_path / "bad_pool",
        study_id="BAD_OVC19",
        n_geoms=2,
        cd_thr=0.96,
        burn_fraction=0.90,
        include_egt_columns=True,
        include_ifr_data_file=True,
        include_comp_torque=True,
    )
    rej = conftest.run_surrogate_script(
        "06_active_loop_update.py",
        ["--pool_dir", str(bad_pool), "--workdir", str(sandbox)],
        cwd=sandbox,
        timeout=120,
    )
    assert rej.returncode != 0
    assert get_wide_count() == base_count
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["n_train_curves"] == baseline_manifest["n_train_curves"]

    # Part B: Accept valid OVC26 5mm pool with 2 Class A + 1 Class B geometries
    good_pool = conftest.build_synthetic_ovc26_pool(
        tmp_path / "good_pool",
        study_id="CYC1_NEW_POOL",
        n_geoms=3,
        dx_cap=5.0,
        class_labels=["A", "A", "B"],
    )
    conftest.run_surrogate_script(
        "06_active_loop_update.py",
        ["--pool_dir", str(good_pool), "--workdir", str(sandbox)],
        cwd=sandbox,
        timeout=300,
        check=True,
    )

    conftest.run_python_code(
        f"""
import pandas as pd
df = pd.read_parquet(r"{sandbox / 'data' / 'ovc26_curves_wide.parquet'}")
added = df[(df["dataset"].astype(str).str.contains("CYC1_NEW_POOL")) & (df["train_eligible"] == True)]
assert len(added) == 2, f"Expected 2 Class A curves added (1 Class B filtered), got {{len(added)}}"
assert all(added["mesh_mm"] == 5)
bad_cols = [c for c in df.columns if any(k in c.upper() for k in ("EGT", "TEXH", "TW_", "TORQ_COMP"))]
assert not bad_cols
""",
        check=True,
    )

    new_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert int(new_manifest["n_train_curves"]) >= int(baseline_manifest["n_train_curves"]) + 2
    new_metrics = json.loads((sandbox / "reports" / "validation_metrics.json").read_text(encoding="utf-8"))
    for g in ("gate_1", "gate_2", "gate_3", "gate_4", "gate_5"):
        assert g in new_metrics["gates"]
    lc_csv = sandbox / "reports" / "learning_curve.csv"
    assert lc_csv.is_file() and len(_read_csv_rows(lc_csv)) >= 2


def test_t4_s06_offline_ollama_and_deterministic_prose_reporting(
    tmp_path: Path,
    offline_or_failing_ollama_server: conftest.MockOllamaEndpoints,
) -> None:
    """T4-S06: `07_summarize_qwen.py` succeeds in default zero-LLM mode and `--use-llm` offline/HTTP-500 fallback."""
    prod_metrics = conftest.REPORTS_DIR / "validation_metrics.json"
    assert prod_metrics.is_file(), f"Missing {prod_metrics}"

    # Isolated dir containing ONLY validation_metrics.json (proves zero curve/data recalculation)
    iso_dir = tmp_path / "json_only"
    iso_dir.mkdir(parents=True, exist_ok=True)
    iso_metrics = iso_dir / "validation_metrics.json"
    shutil.copy2(prod_metrics, iso_metrics)
    metrics_data = json.loads(iso_metrics.read_text(encoding="utf-8"))

    out_default = iso_dir / "summary_default.md"
    out_closed = iso_dir / "summary_closed.md"
    out_500 = iso_dir / "summary_500.md"

    conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        [
            "--metrics",
            str(iso_metrics),
            "--out",
            str(out_default),
        ],
        cwd=iso_dir,
        check=True,
    )
    conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        [
            "--metrics",
            str(iso_metrics),
            "--out",
            str(out_closed),
            "--use-llm",
            "--ollama-url",
            offline_or_failing_ollama_server.closed_port_url,
        ],
        cwd=iso_dir,
        check=True,
    )
    conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        [
            "--metrics",
            str(iso_metrics),
            "--out",
            str(out_500),
            "--use-llm",
            "--ollama-url",
            offline_or_failing_ollama_server.http_500_url,
        ],
        cwd=iso_dir,
        check=True,
    )

    md_default = out_default.read_text(encoding="utf-8")
    md_closed = out_closed.read_text(encoding="utf-8")
    md_500 = out_500.read_text(encoding="utf-8")
    assert len(md_default) > 300
    assert md_default == md_closed == md_500, "Zero-LLM default and --use-llm fallback differed"

    # Exact JSON numeric metrics preserved verbatim
    g1_mid = str(metrics_data["gates"]["gate_1"]["midband_rmse_kw"])
    assert g1_mid[:6] in md_closed, f"Locked Gate 1 midband_rmse_kw={g1_mid} missing from summary"
    assert "WAVE" in md_closed and ("screen" in md_closed.lower() or "confirm" in md_closed.lower())


def test_t4_s07_hardware_power_isolation_guard_under_simulated_wave_contention(
    tmp_path: Path,
) -> None:
    """T4-S07: `hw_guard` blocks GPU on simulated WAVE contention, allows `--allow-cpu`, ignores audio svcs."""
    # 1) Real idle Windows host (where WavesAudioService/WavesSvc64/WavesSysSvc64 may run) is NOT blocked
    conftest.run_surrogate_script("hw_guard.py", [], check=True)
    conftest.run_python_code(
        """
from src import hw_guard
assert hw_guard.check_wave_processes() == [], f"False-positive WAVE process: {hw_guard.check_wave_processes()}"
dev = hw_guard.assert_gpu_safe(allow_cpu_fallback=False)
assert dev in ("cuda", "cpu")
""",
        check=True,
    )

    sandbox = conftest.stage_isolated_workspace(
        tmp_path,
        include_data=True,
        include_models=True,
        include_reports=True,
    )
    screen_out = tmp_path / "screen_out"
    screen_out.mkdir(parents=True, exist_ok=True)
    in_csv = _write_geometry_csv(
        tmp_path / "one.csv",
        [{**conftest.CANONICAL_IFR03_GEOMETRY, "plenum_variant": "A"}],
    )
    out_csv = tmp_path / "one_pred.csv"

    # 2) Simulated active waverunsolver blocks GPU training/screening unless --allow-cpu
    with _simulated_wave_process(tmp_path, "waverunsolver_dummy.exe"):
        conftest.run_python_code(
            """
from src import hw_guard
procs = hw_guard.check_wave_processes()
assert len(procs) >= 1
try:
    hw_guard.assert_gpu_safe(allow_cpu_fallback=False)
    raise AssertionError("Expected WaveProcessConflictError")
except hw_guard.WaveProcessConflictError:
    pass
assert hw_guard.assert_gpu_safe(allow_cpu_fallback=True) == "cpu"
""",
            check=True,
        )

        train_blocked = conftest.run_surrogate_script(
            "03_train_models.py",
            ["--models-dir", str(sandbox / "models"), "--data-path", str(sandbox / "data" / "ovc26_curves_wide.parquet")],
            cwd=sandbox,
            timeout=60,
        )
        assert train_blocked.returncode != 0

        screen_blocked = conftest.run_surrogate_script(
            "05_screen_candidates.py",
            [
                "--n-candidates",
                "2000",
                "--out-dir",
                str(screen_out),
                "--metrics",
                str(sandbox / "reports" / "validation_metrics.json"),
                "--models-dir",
                str(sandbox / "models"),
            ],
            cwd=sandbox,
            timeout=60,
        )
        assert screen_blocked.returncode != 0

        conftest.run_surrogate_script(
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
            check=True,
        )
        conftest.run_surrogate_script(
            "05_screen_candidates.py",
            [
                "--n-candidates",
                "2000",
                "--out-dir",
                str(screen_out),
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
        assert out_csv.is_file() and out_csv.stat().st_size > 0


def test_t4_s08_end_to_end_wave_configs_build_only_xml_lock_and_governance_audit(
    tmp_path: Path,
) -> None:
    """T4-S08: `wave_configs` -> `build_from_config.ps1 -BuildOnly` -> `.wvmx` XML lock + governance audit."""
    configs = sorted(conftest.WAVE_CONFIGS_DIR.glob("*.json"))
    assert len(configs) >= 2, f"Expected >=2 WAVE configs in {conftest.WAVE_CONFIGS_DIR}"
    target_cfg = next((c for c in configs if "blind" in c.name.lower()), configs[0])

    # 1) BuildOnly into isolated tmp_path -OutDir (never launches WAVE solver)
    tmp_camp = tmp_path / "camp_build"
    proc = conftest.run_build_from_config(
        target_cfg,
        plan_only=False,
        build_only=True,
        out_dir=tmp_camp,
        overwrite=True,
        timeout=180,
    )
    assert proc.returncode == 0, (
        f"build_from_config.ps1 -BuildOnly failed for {target_cfg}:\n{proc.stdout}\n{proc.stderr}"
    )

    wvmx_files = list(tmp_camp.rglob("*.wvmx"))
    variant_csvs = list(tmp_camp.rglob("*study variants.csv"))
    assert len(wvmx_files) >= 1, f"No .wvmx files generated under {tmp_camp}"
    assert len(variant_csvs) >= 1, f"No study variants.csv generated under {tmp_camp}"

    # Verify study variants.csv schema (L_RUN, D_RUN, DH, V_L, L_SEC, THR)
    v_rows = _read_csv_rows(variant_csvs[0])
    assert len(v_rows) >= 1
    for vr in v_rows:
        l_run = float(vr["L_RUN"])
        d_run = float(vr["D_RUN"])
        dh = float(vr["DH"])
        v_l = float(vr["V_L"])
        l_sec = float(vr["L_SEC"])
        thr = float(vr["THR"])
        assert 150.0 <= l_run <= 350.0
        assert 40.0 <= d_run <= 60.0
        assert dh > 0.0 and l_run - 8.0 - dh > 0.0
        assert 0.8 <= v_l <= 3.2
        assert l_sec > 0.0
        assert thr == pytest.approx(90.0, abs=1e-6)

    # Verify OVC26 lock parameters (CD_THR, burnComplete, ST_DD, L_TAP, INJ_X) and manual cams in built .wvmx session.xml
    study_wvmx = [p for p in wvmx_files if "timing check" not in p.parent.name.lower()] or wvmx_files
    with zipfile.ZipFile(study_wvmx[0], "r") as zf:
        xml_names = [n for n in zf.namelist() if n.lower().endswith("session.xml")]
        assert xml_names, f"No session.xml inside {study_wvmx[0]}"
        root = ET.fromstring(zf.read(xml_names[0]))

    burn_nodes = root.findall(".//scalar[@name='burnComplete']")
    assert burn_nodes, "Missing burnComplete scalar in built .wvmx session.xml"
    for bn in burn_nodes:
        assert bn.text is not None and float(bn.text) == pytest.approx(1.0, abs=1e-6)

    cases_list = root.find(".//list[@name='cases']")
    cases = cases_list.findall("./composite") if cases_list is not None else []
    assert len(cases) >= 1, "No cases found in built .wvmx session.xml"

    def _case_or_param(case_el: ET.Element, name: str) -> float:
        sc = case_el.find(f"./scalar[@name='{name}']")
        if sc is not None and sc.text is not None and sc.attrib.get("type") != "invalid":
            return float(sc.text)
        p_el = root.find(f".//parameter[@name='{name}']//scalar[@name='value']")
        if p_el is not None and p_el.text is not None:
            return float(p_el.text)
        raise AssertionError(f"Missing parameter/case scalar {name} in built .wvmx session.xml")

    for c_el in cases:
        cd_val = _case_or_param(c_el, "CD_THR")
        d_run = _case_or_param(c_el, "D_RUN")
        st_dd = _case_or_param(c_el, "ST_DD")
        l_tap = _case_or_param(c_el, "L_TAP")
        inj_x = _case_or_param(c_el, "INJ_X")
        assert cd_val == pytest.approx(0.92, abs=1e-6)
        assert st_dd == pytest.approx(round(38.8 - d_run, 2), abs=0.02)
        assert 12.0 <= inj_x <= l_tap - 0.5, (
            f"INJ_X={inj_x} outside head-datum collar [12.0, {l_tap - 0.5}]"
        )

    def _check_cam(label: str, exp_open: float, exp_close: float) -> None:
        prof = root.find(f".//referenceobject[@label='{label}']")
        assert prof is not None, f"Missing {label} in built .wvmx session.xml"
        ang_el = prof.find(".//array[@name='angle']")
        lif_el = prof.find(".//array[@name='lift']")
        assert ang_el is not None and lif_el is not None
        ang = [float(v.text) for v in ang_el.findall("v") if v.text is not None]
        lif = [float(v.text) for v in lif_el.findall("v") if v.text is not None]
        pos_idx = [i for i, lv in enumerate(lif) if lv > 0.0]
        assert pos_idx and pos_idx[0] >= 1 and pos_idx[-1] < len(ang) - 1
        assert ang[pos_idx[0] - 1] == pytest.approx(exp_open, abs=0.05)
        assert ang[pos_idx[-1] + 1] == pytest.approx(exp_close, abs=0.05)

    _check_cam("Valve Lift Profile_1", -206.0, 62.0)
    _check_cam("Valve Lift Profile_2", -53.0, 199.0)

    # 2) Read-only governance audit across README, HANDOVER NOTES, Design Doc, and Archive backup
    assert conftest.SURROGATE_README.is_file()
    readme_txt = conftest.SURROGATE_README.read_text(encoding="utf-8")
    assert "OVC26" in readme_txt and "--kappa-lag" in readme_txt and "WAVE" in readme_txt

    assert conftest.HANDOVER_NOTES_MD.is_file()
    handover_txt = conftest.HANDOVER_NOTES_MD.read_text(encoding="utf-8")
    assert "## Runner scoring comparison: Method B, 2025 comp logs, lap sim" in handover_txt
    tail_txt = "\n".join(handover_txt.splitlines()[1012:])
    assert "Engine-Model-Surrogate" in tail_txt
    assert "M:\\Documents\\Engine Model\\Surrogate model" not in tail_txt
    assert "WAVE" in tail_txt and ("screen" in tail_txt.lower() or "confirm" in tail_txt.lower())

    assert conftest.DESIGN_DOC_BACKUP_DIR.is_dir()
    backups = sorted(
        p for p in conftest.DESIGN_DOC_BACKUP_DIR.iterdir()
        if p.is_file() and "2026-12-" in p.name and p.suffix.lower() == ".xlsx"
    )
    assert len(backups) >= 1 and backups[-1].stat().st_size > 50_000

    assert conftest.DESIGN_DOC_XLSX.is_file()
    sheets, data_by_sheet = _xlsx_read_sheets_and_rows(conftest.DESIGN_DOC_XLSX)
    assert len(sheets) == 19
    overview_rows = data_by_sheet["Overview"]
    results_rows = data_by_sheet["Results 14-29 Nov"]
    assert any(int(r["_row_idx"]) >= 41 and "Engine-Model-Surrogate" in " ".join(r.values()) for r in overview_rows)
    assert any(int(r["_row_idx"]) >= 39 and "Engine-Model-Surrogate" in " ".join(r.values()) for r in results_rows)
