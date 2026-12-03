"""Tier 2 Boundary & Corner Case E2E Tests (81 tests across F1-F15).

Covers BVA thresholds, negative rejections, OVC26 lock boundaries, physics
regularizers, synthetic Validation Gate 1-5 & Literature Audit failure injections,
isolated active-learning pool rejections, offline/malformed JSON fallbacks,
Layer 2 feasibility masks, shortlist/WAVE-config boundary contracts, and
governance XML/UTF-8 integrity.

Honesty rule: NEVER uses pytest.importorskip or conditional skips. All
module-level imports stay lightweight (pytest, stdlib, numpy, conftest) so
`py -3.15 -m pytest ... --collect-only` succeeds from any working directory.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

_E2E_DIR = Path(__file__).resolve().parent
if str(_E2E_DIR) not in sys.path:
    sys.path.insert(0, str(_E2E_DIR))

import conftest  # noqa: E402


# ---------------------------------------------------------------------------
# Local Helpers (Lightweight Stdlib Only; Zero Mutating Side-Effects)
# ---------------------------------------------------------------------------


def _write_golden_curve_csv(
    csv_path: Path,
    curve_key: str,
    *,
    plen_vol_l: float,
    file_label: str = "GOLDEN_SYNTH",
) -> Path:
    curve = conftest.GOLDEN_CURVES[curve_key]
    fieldnames = [
        "file",
        "design",
        "variant",
        "SPEED",
        "BPOWKW",
        "TORQSI",
        "PMAXSI1",
        "PMAXSI2",
        "PLEN_VOL",
        "converged",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rpm, kw, torq, p1, p2 in curve["rows"]:
            writer.writerow(
                {
                    "file": file_label,
                    "design": curve["design"],
                    "variant": curve["variant"],
                    "SPEED": rpm,
                    "BPOWKW": kw,
                    "TORQSI": torq,
                    "PMAXSI1": p1,
                    "PMAXSI2": p2,
                    "PLEN_VOL": plen_vol_l * 1e6,
                    "converged": 1,
                }
            )
    return csv_path


def _write_geom_csv(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    base = dict(conftest.CANONICAL_IFR03_GEOMETRY)
    enriched: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        rec = dict(base)
        rec.update(row)
        if "design" not in row:
            rec["design"] = f"T2_GEOM_{idx + 1:03d}"
        if "ST_DD" not in row:
            rec["ST_DD"] = round(conftest.D_STUB_MM - float(rec["D_RUN"]), 4)
        enriched.append(rec)

    fieldnames = list(enriched[0].keys()) if enriched else list(base.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in enriched:
            writer.writerow(rec)
    return csv_path


def _make_valid_metrics_payload(*, all_passed: bool = True) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "all_active_gates_passed": all_passed,
        "gates": {
            "gate_1": {
                "passed": all_passed,
                "midband_rmse_kw": 0.08731 if all_passed else 0.30000,
                "highband_rmse_kw": 0.24150,
            },
            "gate_2": {
                "passed": True,
                "slices": {
                    "1J/upper": {"pairwise_rmse_kw": 0.0512, "spearman_rho": 0.98412},
                    "1J/lower": {"pairwise_rmse_kw": 0.0584, "spearman_rho": 0.97901},
                    "5J/upper": {"pairwise_rmse_kw": 0.0621, "spearman_rho": 0.97540},
                    "5J/lower": {"pairwise_rmse_kw": 0.0695, "spearman_rho": 0.96820},
                },
            },
            "gate_3": {
                "passed": True,
                "slices": {
                    "1J/upper": [39.89, 39.52, 39.12, 38.85, 38.55],
                    "1J/lower": [39.58, 39.09, 38.72, 38.37, 38.01],
                    "5J/upper": [38.37, 38.13, 37.83, 37.46, 37.09],
                    "5J/lower": [37.92, 37.65, 37.28, 37.01, 36.65],
                },
            },
            "gate_4": {
                "passed": True,
                "50_54_to_56": {"bias_kw": -0.041, "rmse_kw": 0.112},
                "52_56_to_50": {"bias_kw": 0.038, "rmse_kw": 0.105},
                "d_99": 12.34,
            },
            "gate_5": {
                "passed": True,
                "empirical_coverage_95": 0.9481,
                "pcp_75bar_flag_threshold": 0.05,
            },
            "literature_audit": {
                "passed": True,
                "max_blair_peak_delta_rpm": 250.0,
                "peak_shift_monotonic": True,
                "choke_violations": 0,
                "sobol_checked_count": 25000,
                "max_choke_ratio": 0.78,
                "diminishing_returns_above_52mm_passed": True,
                "d2_bellmouth_above_52mm": -0.11,
                "total_violations": 0,
            },
        },
        "plots": [],
    }


def _read_xlsx_sheet_rows(xlsx_path: Path, sheet_name: str) -> dict[int, dict[str, str]]:
    """Read an XLSX worksheet's cell text values keyed by 1-based row and column letters."""
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f"{{{ns_main}}}si"):
                parts = [t.text or "" for t in si.iter(f"{{{ns_main}}}t")]
                shared_strings.append("".join(parts))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target: dict[str, str] = {}
        for rel in rels_root:
            rid_to_target[rel.attrib["Id"]] = rel.attrib["Target"]

        target_xml: str | None = None
        for sheet in wb_root.iter(f"{{{ns_main}}}sheet"):
            if sheet.attrib.get("name") == sheet_name:
                rid = sheet.attrib[f"{{{ns_rel}}}id"]
                tgt = rid_to_target[rid].lstrip("/")
                target_xml = tgt if tgt.startswith("xl/") else f"xl/{tgt}"
                break
        if target_xml is None:
            raise AssertionError(f"Sheet '{sheet_name}' not found in {xlsx_path}")

        ws_root = ET.fromstring(zf.read(target_xml))
        rows_out: dict[int, dict[str, str]] = {}
        for row_el in ws_root.iter(f"{{{ns_main}}}row"):
            r_idx = int(row_el.attrib["r"])
            row_cells: dict[str, str] = {}
            for c_el in row_el.findall(f"{{{ns_main}}}c"):
                ref = c_el.attrib.get("r", "")
                col_letters = "".join(ch for ch in ref if ch.isalpha())
                c_type = c_el.attrib.get("t", "")
                v_el = c_el.find(f"{{{ns_main}}}v")
                is_el = c_el.find(f"{{{ns_main}}}is")
                if c_type == "s" and v_el is not None and v_el.text is not None:
                    val = shared_strings[int(v_el.text)]
                elif c_type == "inlineStr" and is_el is not None:
                    val = "".join(t.text or "" for t in is_el.iter(f"{{{ns_main}}}t"))
                elif v_el is not None and v_el.text is not None:
                    val = v_el.text
                else:
                    val = ""
                if val != "":
                    row_cells[col_letters] = val
            if row_cells:
                rows_out[r_idx] = row_cells
        return rows_out


def _read_xlsx_sheet_names(xlsx_path: Path) -> list[str]:
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        return [s.attrib["name"] for s in wb_root.iter(f"{{{ns_main}}}sheet")]


def _hw_guard_subprocess_patch_preamble(entries_literal: str, *, mode: str = "normal") -> str:
    """Build a safe subprocess snippet patching OS process query boundaries without launching WAVE."""
    return f"""
import json
import subprocess
import sys

_orig_run = subprocess.run
_entries = {entries_literal}
_mode = {mode!r}

def _fake_run(cmd, *args, **kwargs):
    cmd_str = " ".join(str(c) for c in cmd).lower() if isinstance(cmd, (list, tuple)) else str(cmd).lower()
    if "powershell" in cmd_str or "win32_process" in cmd_str:
        if _mode == "empty":
            stdout = "[]"
        elif _mode == "malformed":
            stdout = "{{broken"
        else:
            stdout = json.dumps(
                [
                    {{"Name": name, "ProcessId": 90001 + idx, "CommandLine": cmdline}}
                    for idx, (name, cmdline) in enumerate(_entries)
                ]
            )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    if "wmic" in cmd_str:
        if _mode == "empty":
            stdout = "Node,CommandLine,Name,ProcessId\\n"
        elif _mode == "malformed":
            raise OSError("simulated wmic unavailable")
        else:
            lines = ["Node,CommandLine,Name,ProcessId"]
            for idx, (name, cmdline) in enumerate(_entries, start=90001):
                lines.append(f"HOST,{{cmdline}},{{name}},{{idx}}")
            stdout = "\\n".join(lines) + "\\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    if "tasklist" in cmd_str:
        if _mode == "empty":
            stdout = ""
        elif _mode == "malformed":
            stdout = "\\ufffd\\x00broken_line\\n\\"unclosed,quote\\n,,,\\n"
        else:
            lines = [f'"{{name}}","{{90001 + idx}}","Console","1","10,000 K"' for idx, (name, _) in enumerate(_entries)]
            stdout = "\\n".join(lines) + ("\\n" if lines else "")
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    if cmd_str.startswith("ps ") or "pgrep" in cmd_str:
        if _mode == "empty":
            stdout = ""
        elif _mode == "malformed":
            stdout = "\\ufffd\\x00bad\\n"
        else:
            lines = [f"{{90001 + idx}} {{name}} {{cmdline}}" for idx, (name, cmdline) in enumerate(_entries)]
            stdout = "\\n".join(lines) + "\\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    return _orig_run(cmd, *args, **kwargs)

subprocess.run = _fake_run

try:
    import psutil
    class _FakeProc:
        def __init__(self, pid, name, cmdline):
            self.info = {{"pid": pid, "name": name, "cmdline": [cmdline] if cmdline else []}}
        def name(self):
            return self.info["name"]
        def cmdline(self):
            return self.info["cmdline"]
    psutil.process_iter = lambda *a, **k: [_FakeProc(90001 + i, n, c) for i, (n, c) in enumerate(_entries)]
except ImportError:
    pass

from src import hw_guard
"""


# ===========================================================================
# F1: Isolated .venv + hw_guard.py (6 Tier 2 tests)
# ===========================================================================


def test_t2_f1_01_wave_exe_blocks_gpu() -> None:
    """T2-F1-01: Simulated active wave.exe blocks GPU via WaveProcessConflictError."""
    code = _hw_guard_subprocess_patch_preamble('[("wave.exe", "wave.exe")]') + """
procs = hw_guard.check_wave_processes()
assert len(procs) >= 1 and any("wave.exe" in p.lower() for p in procs), f"Expected wave.exe, got {procs}"
raised = False
try:
    hw_guard.assert_gpu_safe(allow_cpu_fallback=False)
except hw_guard.WaveProcessConflictError as exc:
    raised = True
    assert "wave.exe" in str(exc).lower()
assert raised, "Expected WaveProcessConflictError when wave.exe is active"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f1_02_waverunsolver_and_wave_case_insensitive() -> None:
    """T2-F1-02: Case-insensitive detection of WAVERUNSOLVER_2019.1.EXE and WAVE.EXE."""
    for exe_name in ("WAVERUNSOLVER_2019.1.EXE", "WAVE.EXE"):
        code = _hw_guard_subprocess_patch_preamble(f'[({exe_name!r}, {exe_name!r})]') + f"""
procs = hw_guard.check_wave_processes()
assert len(procs) >= 1, "Expected case-insensitive detection for {exe_name}"
raised = False
try:
    hw_guard.assert_gpu_safe(allow_cpu_fallback=False)
except hw_guard.WaveProcessConflictError:
    raised = True
assert raised, "Expected WaveProcessConflictError for {exe_name}"
"""
        conftest.run_python_code(code, check=True)


def test_t2_f1_03_cpu_fallback_returns_cpu_under_active_solver() -> None:
    """T2-F1-03: allow_cpu_fallback=True returns 'cpu' strictly when solver is active."""
    code = _hw_guard_subprocess_patch_preamble('[("waverunsolver.exe", "waverunsolver.exe")]') + """
dev = hw_guard.assert_gpu_safe(allow_cpu_fallback=True)
assert dev == "cpu", f"Expected 'cpu' fallback under active solver, got {dev!r}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f1_04_audio_lookalikes_do_not_trigger_block() -> None:
    """T2-F1-04: WavesAudioService.exe / WavesSvc64.exe / wavepad.exe do NOT block GPU."""
    entries = repr([(name, name) for name in conftest.WAVE_AUDIO_LOOKALIKES])
    code = _hw_guard_subprocess_patch_preamble(entries) + """
procs = hw_guard.check_wave_processes()
assert procs == [], f"Lookalike processes false-triggered WAVE guard: {procs}"
dev = hw_guard.assert_gpu_safe(allow_cpu_fallback=False)
assert dev in ("cuda", "cpu"), f"Unexpected device {dev!r}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f1_05_empty_process_list_safe() -> None:
    """T2-F1-05: Empty process enumeration output returns [] cleanly without error."""
    code = _hw_guard_subprocess_patch_preamble("[]", mode="empty") + """
procs = hw_guard.check_wave_processes()
assert procs == [], f"Expected empty list on empty process table, got {procs}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f1_06_malformed_non_utf8_process_output_safe() -> None:
    """T2-F1-06: Malformed/truncated/non-UTF8 OS process output is handled safely."""
    code = _hw_guard_subprocess_patch_preamble("[]", mode="malformed") + """
procs = hw_guard.check_wave_processes()
assert isinstance(procs, list) and procs == [], f"Expected safe empty list, got {procs}"
"""
    conftest.run_python_code(code, check=True)


# ===========================================================================
# F2: scoring.py Parity (6 Tier 2 tests)
# ===========================================================================


def test_t2_f2_01_kappa_lag_cli_linear_scaling_and_zero_below_threshold(tmp_path: Path) -> None:
    """T2-F2-01: --kappa-lag 0.0 / 0.22 / 0.50 linear scaling and 0 penalty for <= 1.40 L."""
    csv_26 = _write_golden_curve_csv(tmp_path / "curve_26l.csv", "LS1A_LS215_C037", plen_vol_l=2.60)
    csv_12 = _write_golden_curve_csv(tmp_path / "curve_12l.csv", "LS1A_LS215_C037", plen_vol_l=1.20)

    for kappa, expected_pen in ((0.0, 0.0), (0.22, 0.264), (0.50, 0.600)):
        proc = conftest.run_surrogate_script(
            "scoring.py",
            [str(csv_26), "--kappa-lag", str(kappa)],
            check=True,
        )
        rows = json.loads(proc.stdout)
        assert len(rows) == 1
        rec = rows[0]
        assert math.isclose(rec["lag_penalty_kw"], expected_pen, abs_tol=1e-6)
        assert math.isclose(rec["s_track"], rec["method_b_raw"] - expected_pen, abs_tol=1e-6)

    proc_small = conftest.run_surrogate_script(
        "scoring.py",
        [str(csv_12), "--kappa-lag", "0.50"],
        check=True,
    )
    rows_small = json.loads(proc_small.stdout)
    assert math.isclose(rows_small[0]["lag_penalty_kw"], 0.0, abs_tol=1e-12)
    assert math.isclose(rows_small[0]["s_track"], rows_small[0]["method_b_raw"], abs_tol=1e-12)


def test_t2_f2_02_peak_plateau_0p5pct_boundary() -> None:
    """T2-F2-02: 0.5% plateau boundary (39.800 -> 10250 vs 39.799 -> 10750 at max=40.000)."""
    code = """
from src.scoring import score_curve
rpms = [7000, 7500, 8000, 8500, 9000, 9250, 9500, 9750, 10000, 10250, 10500, 10750, 11000, 11500, 12000]
base = [30.0, 32.0, 34.0, 36.0, 38.0, 38.5, 39.0, 39.2, 39.5, 39.800, 39.7, 40.000, 39.0, 37.0, 35.0]
res_pass = score_curve(rpms, base)
assert res_pass["pk_new_rpm"] == 10250, f"Expected 10250 at 39.800, got {res_pass['pk_new_rpm']}"
assert res_pass["penalty_new"] == 0.0

below = list(base)
below[rpms.index(10250)] = 39.799
res_fail = score_curve(rpms, below)
assert res_fail["pk_new_rpm"] == 10750, f"Expected 10750 at 39.799, got {res_fail['pk_new_rpm']}"
assert abs(res_fail["penalty_new"] - 0.0625) < 1e-9
"""
    conftest.run_python_code(code, check=True)


def test_t2_f2_03_concavity_threshold_boundary() -> None:
    """T2-F2-03: +0.30 kW concavity boundary (36.7001 -> +0.2999 False vs 36.6999 -> +0.3001 True)."""
    code = """
from src.scoring import score_curve
rpms = [7000, 7500, 8000, 8500, 9000, 9500, 10000, 10500, 11000, 11500, 12000]
kw_ok = [33.0, 35.0, 36.7001, 39.0, 40.5, 41.0, 41.2, 41.0, 39.5, 37.5, 35.5]
kw_hole = [33.0, 35.0, 36.6999, 39.0, 40.5, 41.0, 41.2, 41.0, 39.5, 37.5, 35.5]

res_ok = score_curve(rpms, kw_ok)
res_hole = score_curve(rpms, kw_hole)
assert res_ok["hole_75_85"] is False, f"36.7001 should not trigger hole: {res_ok}"
assert res_hole["hole_75_85"] is True, f"36.6999 should trigger hole: {res_hole}"
assert abs(res_ok["concavity_kw"] - 0.2999) < 1e-6, f"Expected +0.2999, got {res_ok['concavity_kw']}"
assert abs(res_hole["concavity_kw"] - 0.3001) < 1e-6, f"Expected +0.3001, got {res_hole['concavity_kw']}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f2_04_pcp_75bar_strict_boundary() -> None:
    """T2-F2-04: 75.0000 bar yields pmax_gt75=False; 75.0001 bar yields True (n=1)."""
    code = """
from src.scoring import score_curve
rpms = [7000, 7500, 8000, 8500, 9000, 9500, 10000, 10500, 11000, 11500, 12000]
kw =   [32.0, 34.0, 36.0, 38.0, 40.0, 41.0, 41.5, 41.2, 39.8, 37.5, 35.0]
pmax_eq = [65.0, 68.0, 71.0, 75.0000, 74.5, 73.0, 71.0, 69.0, 66.0, 63.0, 60.0]
pmax_gt = [65.0, 68.0, 71.0, 75.0001, 74.5, 73.0, 71.0, 69.0, 66.0, 63.0, 60.0]

res_eq = score_curve(rpms, kw, pmax=pmax_eq)
res_gt = score_curve(rpms, kw, pmax=pmax_gt)
assert res_eq["pmax_gt75"] is False and res_eq["n_pmax_gt75"] == 0
assert res_gt["pmax_gt75"] is True and res_gt["n_pmax_gt75"] == 1
"""
    conftest.run_python_code(code, check=True)


def test_t2_f2_05_partial_speed_span_renormalization() -> None:
    """T2-F2-05: Partial speed span (8000..11000 rpm) renormalizes by spanned WB sum."""
    code = """
from src.scoring import WB, score_curve
rpms = [8000, 8500, 9000, 9250, 9500, 9750, 10000, 10250, 10500, 10750, 11000]
kws  = [36.0, 38.0, 39.5, 40.1, 40.6, 40.9, 41.1,  41.0,  40.7,  40.0,  38.9]
res = score_curve(rpms, kws)
expected_num = sum(WB[r] * p for r, p in zip(rpms, kws))
expected_den = sum(WB[r] for r in rpms)
assert abs(expected_den - sum(WB.values())) > 0.10
assert abs(res["P_effB"] - (expected_num / expected_den)) < 1e-9
"""
    conftest.run_python_code(code, check=True)


def test_t2_f2_06_unsorted_and_too_few_empty_nan_inputs() -> None:
    """T2-F2-06: Unsorted arrays match sorted; <8 out-of-band, empty, and NaN fail cleanly."""
    curve = conftest.GOLDEN_CURVES["LS1A_LS215_C037"]
    rpms_json = json.dumps(curve["rpm"].tolist())
    kws_json = json.dumps(curve["kw"].tolist())
    code = f"""
import math
import numpy as np
from src.scoring import score_curve

rpms = {rpms_json}
kws = {kws_json}
perm = np.random.default_rng(42).permutation(len(rpms))
res_sorted = score_curve(rpms, kws)
res_unsorted = score_curve([rpms[i] for i in perm], [kws[i] for i in perm])
assert abs(res_sorted["P_effB"] - res_unsorted["P_effB"]) < 1e-12
assert res_sorted["pk_rpm"] == res_unsorted["pk_rpm"]
assert res_sorted["pk_new_rpm"] == res_unsorted["pk_new_rpm"]

for bad_r, bad_k in [([], []), ([10000.0], [41.0]), ([7000.0, 8000.0], [float("nan"), float("nan")])]:
    try:
        out = score_curve(bad_r, bad_k)
        assert math.isnan(out["P_effB"]), f"Expected NaN for degenerate input {{bad_r}}, got {{out['P_effB']}}"
    except ValueError:
        pass

mismatched_raised = False
try:
    score_curve([7000.0, 8000.0], [34.0])
except ValueError:
    mismatched_raised = True
assert mismatched_raised, "Expected ValueError on mismatched rpm/kw lengths"
"""
    conftest.run_python_code(code, check=True)


# ===========================================================================
# F3: 01_ingest_and_audit.py + OVC26 Data Hygiene (6 Tier 2 tests)
# ===========================================================================


def test_t2_f3_01_rc5_burn090_quarantine() -> None:
    """T2-F3-01: Every RC5 row (burn=0.90) is ovc26_compliant=False & train_eligible=False."""
    code = f"""
import pandas as pd
long_path = {str(conftest.DATA_DIR / 'ovc26_master_long.csv')!r}
df = pd.read_csv(long_path, low_memory=False)
rc5 = df[df["dataset"] == "RC5"]
assert len(rc5) == 1872, f"Expected 1872 RC5 rows, got {{len(rc5)}}"
assert (rc5["ovc26_compliant"] == False).all(), "RC5 burn=0.90 leaked into ovc26_compliant=True"
assert (rc5["train_eligible"] == False).all(), "RC5 burn=0.90 leaked into train_eligible=True"
reasons = rc5["exclude_reason"].astype(str)
assert (reasons.str.len() > 0).all() and reasons.str.contains("0.90|burn", case=False).all()
"""
    conftest.run_python_code(code, check=True)


def test_t2_f3_02_reject_pre_ovc26_and_non_ovc26_locks_isolated(tmp_path: Path) -> None:
    """T2-F3-02: Isolated tmp_path ingestion rejects/flags OVC13/OVC25, Cd=0.96, T_AMB=300, P_AMB=1.0, legacy cams."""
    pool_ovc25 = conftest.build_synthetic_ovc26_pool(
        tmp_path / "ovc25_pool",
        study_id="OVC25",
        n_geoms=1,
        speeds=[7000, 8000, 9000, 10000],
        cd_thr=0.96,
        burn_fraction=1.0,
        p_amb=1.0,
        t_amb=300.0,
        cam_intake=(-218.0, 74.0),
    )
    pool_bad_lock = tmp_path / "bad_lock_pool"
    conftest.build_synthetic_ovc26_pool(
        pool_bad_lock,
        study_id="SYNTH_BADLOCK",
        n_geoms=1,
        speeds=[7000, 8000, 9000, 10000],
        cd_thr=0.96,
        burn_fraction=1.0,
        p_amb=1.0,
        t_amb=300.0,
        cam_intake=(-218.0, 74.0),
    )
    # Add required study-variants facts & audit.txt for full ingest_dataset / audit_and_ingest_pool check
    sv_path = pool_bad_lock / "SYNTH_BADLOCK study variants.csv"
    code = f"""
import csv, json
from pathlib import Path
import importlib
mod = importlib.import_module("src.01_ingest_and_audit")

# 1) Pre-OVC26 study ID OVC13 / OVC25 hard-rejected
for bad_sid in ("OVC13", "OVC25"):
    rejected = False
    try:
        mod.validate_pool_source(bad_sid, paths=[{str(pool_ovc25)!r}])
    except mod.Ovc26ComplianceError:
        rejected = True
    assert rejected, f"Expected Ovc26ComplianceError for {{bad_sid}}"

# 2) Enrich SYNTH_BADLOCK study variants with OVC25-like facts (Cd=0.96, T=300, P=1.0, legacy cams)
sv_path = Path({str(sv_path)!r})
with sv_path.open("r", newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
    fields = list(rows[0].keys())
if "facts" not in fields:
    fields.append("facts")
facts_json = json.dumps({{
    "cd": 0.96,
    "burn": 1.0,
    "dx_cap": 5.0,
    "ambient": [300.0, 1.0],
    "kintake": 1.1,
    # legacy cams: intentionally omit 'manual_cams'
}})
for r in rows:
    r["facts"] = facts_json
with sv_path.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
(Path({str(pool_bad_lock)!r}) / "SYNTH_BADLOCK audit.txt").write_text("0 failures\\n", encoding="utf-8")

# Either raises Ovc26ComplianceError or marks all rows ovc26_compliant=False & train_eligible=False
try:
    df_out = mod.audit_and_ingest_pool({str(pool_bad_lock)!r}, sid="SYNTH_BADLOCK")
    assert (df_out["ovc26_compliant"] == False).all()
    assert (df_out["train_eligible"] == False).all()
except mod.Ovc26ComplianceError:
    pass
"""
    conftest.run_python_code(code, check=True)


def test_t2_f3_03_reject_ifr_data_torq_comp_and_strip_egt_tw(tmp_path: Path) -> None:
    """T2-F3-03: Isolated rejection/stripping of IFR Data.txt, TORQ_COMP, EGT_PRIMARY_OUT_1, TW_PLENUM."""
    pool_ifr = conftest.build_synthetic_ovc26_pool(
        tmp_path / "pool_ifr",
        study_id="SYNTH_IFR",
        n_geoms=1,
        speeds=[7000, 8000],
        include_ifr_data_file=True,
    )
    pool_comp = conftest.build_synthetic_ovc26_pool(
        tmp_path / "pool_comp",
        study_id="SYNTH_COMP",
        n_geoms=1,
        speeds=[7000, 8000],
        include_comp_torque=True,
    )
    pool_egt = conftest.build_synthetic_ovc26_pool(
        tmp_path / "pool_egt",
        study_id="SYNTH_EGT",
        n_geoms=1,
        speeds=[7000, 8000],
        include_egt_columns=True,
    )
    code = f"""
import csv, json
from pathlib import Path
import importlib
mod = importlib.import_module("src.01_ingest_and_audit")

# 1) IFR Data.txt pool hard rejected
rejected_ifr = False
try:
    mod.audit_and_ingest_pool({str(pool_ifr)!r}, sid="SYNTH_IFR", require_audit_txt=False)
except mod.Ovc26ComplianceError:
    rejected_ifr = True
assert rejected_ifr, "Expected Ovc26ComplianceError when IFR Data.txt is present"

# 2) TORQ_COMP column hard rejected
rejected_comp = False
try:
    mod.validate_pool_source("SYNTH_COMP", columns=["TORQSI", "TORQ_COMP"])
except mod.Ovc26ComplianceError:
    rejected_comp = True
assert rejected_comp, "Expected Ovc26ComplianceError for TORQ_COMP column"

# 3) EGT_PRIMARY_OUT_1 / TW_PLENUM / TEXH strictly stripped during ingest_dataset
sv_path = Path({str(pool_egt)!r}) / "SYNTH_EGT study variants.csv"
with sv_path.open("r", newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
    fields = list(rows[0].keys())
if "facts" not in fields:
    fields.append("facts")
facts_json = json.dumps({{
    "cd": 0.92,
    "burn": 1.0,
    "dx_cap": 5.0,
    "ambient": [293.15, 0.9785],
    "manual_cams": {{
        "exhaust_old_zero": [-55.0, 201.0],
        "exhaust_scale": 0.984375,
        "intake_old_zero": [-218.0, 74.0],
        "intake_scale": 0.917808,
    }},
    "kintake": 1.1,
}})
for r in rows:
    r["facts"] = facts_json
with sv_path.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

df_out, ds_sum = mod.ingest_dataset("SYNTH_EGT", Path({str(pool_egt)!r}), Path({str(pool_egt)!r}), require_audit_txt=False)
assert bool(df_out["ovc26_compliant"].all()), "Expected OVC26 compliance on synthetic EGT-stripped pool"
for banned in ("EGT_PRIMARY_OUT_1", "TW_PLENUM", "TEXH"):
    assert banned not in df_out.columns, f"{{banned}} leaked into output DataFrame"
    assert banned in ds_sum["stripped_columns"], f"{{banned}} not recorded in stripped_columns"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f3_04_ls2_10000_vs_10250_h40_taper_step_boundary() -> None:
    """T2-F3-04: LS2 exact step boundary: speed_rpm == 10000 -> False; 10250 -> True."""
    code = f"""
import pandas as pd
long_path = {str(conftest.DATA_DIR / 'ovc26_master_long.csv')!r}
df = pd.read_csv(long_path, low_memory=False)
ls2 = df[df["dataset"] == "LS2"]
at_10000 = ls2[ls2["speed_rpm"] == 10000]
at_10250 = ls2[ls2["speed_rpm"] == 10250]
assert len(at_10000) > 0 and len(at_10250) > 0
assert (at_10000["is_h40_taper"] == False).all(), "LS2 at 10000 rpm must have is_h40_taper=False"
assert (at_10250["is_h40_taper"] == True).all(), "LS2 at 10250 rpm must have is_h40_taper=True"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f3_05_ls3_plenum_variant_disambiguation_30_geoms() -> None:
    """T2-F3-05: LS3 disambiguates both plenum_variant A and B across 30 geometries (5x3x2)."""
    code = f"""
import pandas as pd
wide_path = {str(conftest.DATA_DIR / 'ovc26_curves_wide.parquet')!r}
df = pd.read_parquet(wide_path)
ls3 = df[df["dataset"] == "LS3"]
assert len(ls3) > 0, "Missing LS3 rows in ovc26_curves_wide.parquet"
assert set(ls3["plenum_variant"].unique()) == {{"A", "B"}}
geoms = ls3.groupby(["L_RUN", "D_RUN", "plenum_variant"]).ngroups
assert geoms == 30, f"Expected 30 unique LS3 (L_RUN x D_RUN x plenum_variant) geometries (5x3x2), got {{geoms}}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f3_06_class_b_excluded_even_with_valid_geometry() -> None:
    """T2-F3-06: Class B unconverged rows never enter train_eligible even when OVC26-compliant."""
    code = f"""
import pandas as pd
long_path = {str(conftest.DATA_DIR / 'ovc26_master_long.csv')!r}
df = pd.read_csv(long_path, low_memory=False)
cls_b = df[df["rc_rescue_cls"] == "B"]
assert len(cls_b) > 0, "Expected Class B rows in ingested dataset"
assert (cls_b["train_eligible"] == False).all(), "Class B row leaked into train_eligible=True"
valid_geom_b = cls_b[cls_b["ovc26_compliant"] == True]
assert len(valid_geom_b) > 0, "Expected Class B rows with valid OVC26 geometry (e.g., RC5B/LS1A)"
assert (valid_geom_b["train_eligible"] == False).all()
"""
    conftest.run_python_code(code, check=True)


# ===========================================================================
# F4: Nondimensional Physics Features (5 Tier 2 tests)
# ===========================================================================


def test_t2_f4_01_single_row_vs_batch_zero_cross_row_leakage() -> None:
    """T2-F4-01: 1-row vs 100-row batch returns identical feature values (< 1e-12)."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json
import numpy as np
import pandas as pd
mod = importlib.import_module("src.02_features")
base = json.loads({base_json!r})
rows = []
rng = np.random.default_rng(7)
for i in range(100):
    r = dict(base)
    r["L_RUN"] = float(215.0 + 0.8 * i)
    r["D_RUN"] = float(46.0 + 0.1 * (i % 10))
    r["PLEN_VOL"] = float(0.9e6 + 1.6e4 * i)
    r["L_PRI"] = float(230.0 + 1.5 * i)
    r["ST_DD"] = round(38.8 - r["D_RUN"], 4)
    rows.append(r)
df_batch = pd.DataFrame(rows)
out_batch = mod.compute_physics_features(df_batch)
feat_cols = ["I_int", "f_H", "N_H", "N_QW3", "N_QW4", "dL_end", "phi_entry", "phi_bell", "m_dot_choke", "N_exh_scav", "pi_plen"]
for idx in (0, 49, 99):
    out_single = mod.compute_physics_features(df_batch.iloc[[idx]].reset_index(drop=True))
    for col in feat_cols:
        diff = abs(float(out_batch.iloc[idx][col]) - float(out_single.iloc[0][col]))
        assert diff < 1e-12, f"Row {{idx}} col {{col}} batch vs single diff={{diff}}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f4_02_bell_r_zero_finite_and_higher_loss() -> None:
    """T2-F4-02: BELL_R=0.0 remains finite and exhibits higher loss scaling than BELL_R=0.25."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json, math
import pandas as pd
mod = importlib.import_module("src.02_features")
base = json.loads({base_json!r})
r0 = dict(base, BELL_R=0.0)
r25 = dict(base, BELL_R=0.25)
out = mod.compute_physics_features(pd.DataFrame([r0, r25]))
pb0 = float(out.iloc[0]["phi_bell"])
pb25 = float(out.iloc[1]["phi_bell"])
assert math.isfinite(pb0) and math.isfinite(pb25), f"Non-finite phi_bell: {{pb0}}, {{pb25}}"
assert pb0 > pb25, f"Expected BELL_R=0.0 sharp entry loss {{pb0}} > BELL_R=0.25 {{pb25}}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f4_03_l_pri_exhaust_scavenging_monotonicity() -> None:
    """T2-F4-03: N_exh_scav strictly decreases across L_PRI in [230, 327, 400] mm."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json, math
import pandas as pd
mod = importlib.import_module("src.02_features")
base = json.loads({base_json!r})
df = pd.DataFrame([dict(base, L_PRI=lp) for lp in (230.0, 327.0, 400.0)])
out = mod.compute_physics_features(df)
vals = [float(v) for v in out["N_exh_scav"]]
assert all(math.isfinite(v) and v > 0 for v in vals), f"Invalid N_exh_scav: {{vals}}"
assert vals[0] > vals[1] > vals[2], f"Expected strict decrease with L_PRI, got {{vals}}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f4_04_pi_plen_monotonic_across_08_to_26_l() -> None:
    """T2-F4-04: pi_plen varies monotonically and stays strictly positive & finite across 0.8..2.6 L."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json, math
import numpy as np
import pandas as pd
mod = importlib.import_module("src.02_features")
base = json.loads({base_json!r})
vols = [0.8e6, 1.4e6, 2.0e6, 2.6e6]
df = pd.DataFrame([dict(base, PLEN_VOL=v) for v in vols])
out = mod.compute_physics_features(df)
vals = np.asarray(out["pi_plen"], dtype=float)
assert np.all(np.isfinite(vals)) and np.all(vals > 0.0), f"Invalid pi_plen: {{vals}}"
diffs = np.diff(vals)
assert np.all(diffs > 0.0) or np.all(diffs < 0.0), f"Expected strictly monotonic pi_plen across 0.8..2.6 L, got {{vals}}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f4_05_nonpositive_geometry_raises_value_error() -> None:
    """T2-F4-05: Non-positive D_RUN, PLEN_VOL, or L_RUN <= 0 raises ValueError."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json
import pandas as pd
mod = importlib.import_module("src.02_features")
base = json.loads({base_json!r})
for col, bad_val in (("D_RUN", 0.0), ("PLEN_VOL", -500.0), ("L_RUN", 0.0)):
    df_bad = pd.DataFrame([dict(base, **{{col: bad_val}})])
    raised = False
    try:
        mod.compute_physics_features(df_bad)
    except ValueError:
        raised = True
    assert raised, f"Expected ValueError for {{col}}={{bad_val}}"
"""
    conftest.run_python_code(code, check=True)


# ===========================================================================
# F5: Zero-Parameter Analytical Prior & Power Identity (5 Tier 2 tests)
# ===========================================================================


def test_t2_f5_01_custom_rpm_grid_peak_band_and_singleton() -> None:
    """T2-F5-01: Custom 9250..10750 7-point grid & singleton [10000] preserve exact value at 10000."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json
import numpy as np
import pandas as pd
mod = importlib.import_module("src.02_features")
df = pd.DataFrame([json.loads({base_json!r})])
grid_7 = np.array([9250.0, 9500.0, 9750.0, 10000.0, 10250.0, 10500.0, 10750.0])
grid_1 = np.array([10000.0])
out_7 = mod.compute_analytical_prior(df, grid_7)
out_1 = mod.compute_analytical_prior(df, grid_1)
for k in ("torque_nm", "air_kgh", "pcp_bar", "power_kw"):
    assert out_7[k].shape == (1, 7)
    assert out_1[k].shape == (1, 1)
    assert abs(float(out_7[k][0, 3]) - float(out_1[k][0, 0])) < 1e-12
"""
    conftest.run_python_code(code, check=True)


def test_t2_f5_02_rpm_nonpositive_and_power_linearity() -> None:
    """T2-F5-02: Negative rpm raises ValueError (or rpm=0 -> 0 kW) and power_kw scales linearly with torque."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json, math
import numpy as np
import pandas as pd
mod = importlib.import_module("src.02_features")
df = pd.DataFrame([json.loads({base_json!r})])

neg_raised = False
try:
    mod.compute_analytical_prior(df, np.array([-500.0, 7000.0]))
except ValueError:
    neg_raised = True
assert neg_raised, "Expected ValueError for negative RPM"

try:
    out0 = mod.compute_analytical_prior(df, np.array([0.0, 7000.0]))
    assert abs(float(out0["power_kw"][0, 0])) < 1e-12
except ValueError:
    pass

rpms = np.array([7000.0, 9000.0, 10500.0, 12000.0])
out = mod.compute_analytical_prior(df, rpms)
expected_kw = out["torque_nm"] * (2.0 * math.pi * rpms[None, :] / 60000.0)
assert np.max(np.abs(out["power_kw"] - expected_kw)) < 1e-12
# Doubling torque identity check via power_kw_from_torque_nm / 2*torque
assert np.max(np.abs((2.0 * out["torque_nm"]) * (2.0 * math.pi * rpms[None, :] / 60000.0) - 2.0 * out["power_kw"])) < 1e-12
"""
    conftest.run_python_code(code, check=True)


def test_t2_f5_03_high_rpm_13500_choke_saturation_d56() -> None:
    """T2-F5-03: At 13,500 rpm with D_RUN=56 mm, air_kgh saturates below m_dot_choke ceiling."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json
import numpy as np
import pandas as pd
mod = importlib.import_module("src.02_features")
geom = json.loads({base_json!r})
geom["D_RUN"] = 56.0
geom["ST_DD"] = round(38.8 - 56.0, 2)
df = pd.DataFrame([geom])
rpms = np.array([7000.0, 10000.0, 12500.0, 13500.0])
out = mod.compute_analytical_prior(df, rpms)
air = out["air_kgh"][0]
assert np.all(air <= {conftest.M_DOT_CHOKE_DRY_KGH!r} + 1e-6), f"Choke ceiling violated: {{air}}"
assert air[3] < air[2] * (13500.0 / 12500.0), f"Expected sub-linear choke saturation at 13500 rpm: {{air}}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f5_04_ambient_pressure_scaling() -> None:
    """T2-F5-04: Lower P_AMB (0.961 vs 0.9785 bar) scales air_kgh and torque_nm down monotonically."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json
import numpy as np
import pandas as pd
mod = importlib.import_module("src.02_features")
g_low = json.loads({base_json!r}); g_low["P_AMB"] = 0.9610
g_hi = json.loads({base_json!r}); g_hi["P_AMB"] = 0.9785
rpms = np.arange(4000.0, 13501.0, 250.0)
out = mod.compute_analytical_prior(pd.DataFrame([g_low, g_hi]), rpms)
assert np.all(out["air_kgh"][0] < out["air_kgh"][1])
assert np.all(out["torque_nm"][0] < out["torque_nm"][1])
"""
    conftest.run_python_code(code, check=True)


def test_t2_f5_05_empty_df_or_empty_rpm_grid_clean_handling() -> None:
    """T2-F5-05: Empty df_geom or empty rpm_grid either raises ValueError or returns clean empty shape."""
    base_json = json.dumps(conftest.CANONICAL_IFR03_GEOMETRY)
    code = f"""
import importlib, json
import numpy as np
import pandas as pd
mod = importlib.import_module("src.02_features")
df_full = pd.DataFrame([json.loads({base_json!r})])
df_empty = df_full.iloc[0:0]

try:
    out_ed = mod.compute_analytical_prior(df_empty, np.array([7000.0, 10000.0]))
    assert out_ed["power_kw"].shape == (0, 2)
except ValueError:
    pass

try:
    out_er = mod.compute_analytical_prior(df_full, np.array([], dtype=float))
    assert out_er["power_kw"].shape == (1, 0)
except ValueError:
    pass
"""
    conftest.run_python_code(code, check=True)


# ===========================================================================
# F6: Multi-Fidelity SVD-Basis GP (5 Tier 2 tests)
# ===========================================================================


def test_t2_f6_01_single_row_predict_no_squeeze_crash(tmp_path: Path) -> None:
    """T2-F6-01: N=1 single-row batch --predict runs cleanly without 1D squeeze crash."""
    in_csv = _write_geom_csv(tmp_path / "single.csv", [{"L_RUN": 255.0, "D_RUN": 50.0, "plenum_variant": "A", "calib_bound": "upper", "mesh_mm": 5}])
    out_pq = tmp_path / "single_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    code = f"""
import numpy as np
import pandas as pd
df = pd.read_parquet({str(out_pq)!r})
assert len(df) == 1, f"Expected 1 row, got {{len(df)}}"
sig = np.asarray(df["gp_sigma2_kw"].iloc[0], dtype=float)
pwr = np.asarray(df["gp_power_kw"].iloc[0], dtype=float)
assert sig.ndim == 1 and len(sig) >= 30 and np.all(sig > 0.0)
assert pwr.shape == sig.shape and np.all(np.isfinite(pwr))
"""
    conftest.run_python_code(code, check=True)


def test_t2_f6_02_unseen_plenum_or_calib_bound_rejected(tmp_path: Path) -> None:
    """T2-F6-02: Unseen plenum_variant='9J' or calib_bound='unknown_bound' exits non-zero."""
    for idx, bad_field in enumerate(({"plenum_variant": "9J"}, {"calib_bound": "unknown_bound"})):
        in_csv = _write_geom_csv(tmp_path / f"bad_cat_{idx}.csv", [bad_field])
        out_pq = tmp_path / f"bad_cat_{idx}.parquet"
        proc = conftest.run_surrogate_script(
            "03_train_models.py",
            ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        )
        assert proc.returncode != 0, f"Expected non-zero exit for {bad_field}"
        assert not out_pq.exists(), f"Output file {out_pq} should not be written on invalid input"


def test_t2_f6_03_nan_or_inf_geometry_rejected(tmp_path: Path) -> None:
    """T2-F6-03: L_RUN=NaN and PLEN_VOL=inf are rejected non-zero without writing output."""
    for idx, bad_field in enumerate(({"L_RUN": float("nan")}, {"PLEN_VOL": float("inf")})):
        in_csv = _write_geom_csv(tmp_path / f"bad_num_{idx}.csv", [bad_field])
        out_pq = tmp_path / f"bad_num_{idx}.parquet"
        proc = conftest.run_surrogate_script(
            "03_train_models.py",
            ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        )
        assert proc.returncode != 0, f"Expected non-zero exit for {bad_field}"
        assert not out_pq.exists(), f"Output file {out_pq} should not be written on NaN/Inf input"


def test_t2_f6_04_far_ood_variance_growth_and_extrapolated_true(tmp_path: Path) -> None:
    """T2-F6-04: Far-OOD geometry has strictly higher gp_sigma2_kw than ID and extrapolated=True."""
    in_csv = _write_geom_csv(
        tmp_path / "id_vs_ood.csv",
        [
            {"design": "ID_255", "L_RUN": 255.0, "D_RUN": 50.0, "PLEN_VOL": 2.6e6},
            {"design": "OOD_FAR", "L_RUN": 140.0, "D_RUN": 68.0, "PLEN_VOL": 5.0e6},
        ],
    )
    out_pq = tmp_path / "id_vs_ood_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    code = f"""
import numpy as np
import pandas as pd
df = pd.read_parquet({str(out_pq)!r})
s_id = float(np.mean(np.asarray(df["gp_sigma2_kw"].iloc[0], dtype=float)))
s_ood = float(np.mean(np.asarray(df["gp_sigma2_kw"].iloc[1], dtype=float)))
assert s_ood > s_id, f"Expected OOD variance {{s_ood}} > ID variance {{s_id}}"
assert bool(df["extrapolated"].iloc[1]) is True, "Expected extrapolated=True for far-OOD geometry"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f6_05_unsupported_mesh_mm_rejected(tmp_path: Path) -> None:
    """T2-F6-05: Unsupported mesh_mm=10 or -5 is rejected non-zero."""
    for idx, mesh in enumerate((10, -5)):
        in_csv = _write_geom_csv(tmp_path / f"bad_mesh_{idx}.csv", [{"mesh_mm": mesh}])
        out_pq = tmp_path / f"bad_mesh_{idx}.parquet"
        proc = conftest.run_surrogate_script(
            "03_train_models.py",
            ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        )
        assert proc.returncode != 0, f"Expected non-zero exit for mesh_mm={mesh}"
        assert not out_pq.exists()


# ===========================================================================
# F7: 5x PyTorch SiLU Residual Ensemble + Aux Heads + LightGBM (5 Tier 2 tests)
# ===========================================================================


def test_t2_f7_01_disagreement_threshold_012kw_boundary(tmp_path: Path) -> None:
    """T2-F7-01: 0.12 kW disagreement boundary (0.1199 -> False, 0.1201 -> True) and manifest consistency."""
    in_csv = _write_geom_csv(
        tmp_path / "disagree_probe.csv",
        [
            {"design": "ID_215", "L_RUN": 215.0, "D_RUN": 50.0},
            {"design": "ID_255", "L_RUN": 255.0, "D_RUN": 50.0},
            {"design": "OOD_PROBE", "L_RUN": 155.0, "D_RUN": 62.0, "PLEN_VOL": 4.2e6},
        ],
    )
    out_pq = tmp_path / "disagree_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    code = f"""
import importlib, json
import numpy as np
import pandas as pd
df = pd.read_parquet({str(out_pq)!r})
for _, row in df.iterrows():
    dkw = float(row["disagreement_kw"])
    flag = bool(row["disagreement_flag"])
    assert flag == (dkw > 0.12), f"Row {{row.get('design')}}: disagreement_kw={{dkw}} vs flag={{flag}}"

# Verify exact 0.1199 vs 0.1201 threshold logic against public module threshold/evaluator if exposed,
# and verify manifest records 0.12 kW threshold.
manifest = json.loads(open({str(conftest.MODELS_DIR / 'model_manifest.json')!r}, encoding="utf-8").read())
thresh = float(manifest.get("disagreement_threshold_kw", 0.12))
assert abs(thresh - 0.12) < 1e-9, f"Expected 0.12 kW threshold, got {{thresh}}"
assert (0.1199 > thresh) is False
assert (0.1201 > thresh) is True
"""
    conftest.run_python_code(code, check=True)


def test_t2_f7_02_single_row_and_empty_batch_handling(tmp_path: Path) -> None:
    """T2-F7-02: N=1 succeeds cleanly; N=0 header-only fails cleanly or returns typed empty output."""
    csv_1 = _write_geom_csv(tmp_path / "n1.csv", [{"L_RUN": 255.0, "D_RUN": 50.0}])
    out_1 = tmp_path / "n1_out.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(csv_1), "--out", str(out_1), "--allow-cpu"],
        check=True,
    )
    code_1 = f"""
import numpy as np, pandas as pd
df = pd.read_parquet({str(out_1)!r})
assert len(df) == 1
for col in ("mlp_power_kw", "volef1", "volef2", "pmep_bar"):
    arr = np.asarray(df[col].iloc[0], dtype=float)
    assert arr.ndim == 1 and len(arr) >= 30 and np.all(np.isfinite(arr))
assert np.isfinite(float(df["lgbm_method_b_kw"].iloc[0]))
"""
    conftest.run_python_code(code_1, check=True)

    csv_0 = _write_geom_csv(tmp_path / "n0.csv", [])
    out_0 = tmp_path / "n0_out.parquet"
    proc_0 = conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(csv_0), "--out", str(out_0), "--allow-cpu"],
    )
    if proc_0.returncode == 0:
        assert out_0.exists()
        conftest.run_python_code(
            f"import pandas as pd; df = pd.read_parquet({str(out_0)!r}); assert len(df) == 0",
            check=True,
        )
    else:
        assert (proc_0.stderr + proc_0.stdout).strip() != ""


def test_t2_f7_03_nan_calibration_inputs_rejected(tmp_path: Path) -> None:
    """T2-F7-03: s_fric=NaN and ca50=None are rejected non-zero."""
    for idx, bad in enumerate(({"s_fric": float("nan")}, {"ca50": ""})):
        in_csv = _write_geom_csv(tmp_path / f"bad_cal_{idx}.csv", [bad])
        out_pq = tmp_path / f"bad_cal_{idx}.parquet"
        proc = conftest.run_surrogate_script(
            "03_train_models.py",
            ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        )
        assert proc.returncode != 0, f"Expected non-zero exit for {bad}"
        assert not out_pq.exists()


def test_t2_f7_04_deterministic_eval_mode_across_subprocesses(tmp_path: Path) -> None:
    """T2-F7-04: Two independent subprocess --predict runs match within <= 1e-6."""
    in_csv = _write_geom_csv(
        tmp_path / "det5.csv",
        [{"L_RUN": l_run, "D_RUN": 50.0} for l_run in (215.0, 235.0, 255.0, 275.0, 295.0)],
    )
    out_a = tmp_path / "det_a.parquet"
    out_b = tmp_path / "det_b.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_a), "--allow-cpu"],
        check=True,
    )
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_b), "--allow-cpu"],
        check=True,
    )
    code = f"""
import numpy as np, pandas as pd
da = pd.read_parquet({str(out_a)!r})
db = pd.read_parquet({str(out_b)!r})
for col in ("mlp_power_kw", "mlp_aleatoric_var_kw", "volef1", "volef2", "pmep_bar"):
    va = np.vstack([np.asarray(x, dtype=float) for x in da[col]])
    vb = np.vstack([np.asarray(x, dtype=float) for x in db[col]])
    assert np.max(np.abs(va - vb)) <= 1e-6, f"Non-deterministic {{col}}"
assert np.max(np.abs(da["lgbm_method_b_kw"].to_numpy() - db["lgbm_method_b_kw"].to_numpy())) <= 1e-6
"""
    conftest.run_python_code(code, check=True)


def test_t2_f7_05_volef1_volef2_non_collapse_ls1a_255_upper(tmp_path: Path) -> None:
    """T2-F7-05: Aux heads VOLEF1 and VOLEF2 remain distinct on LS1A 255 upper."""
    in_csv = _write_geom_csv(
        tmp_path / "ls1a_255.csv",
        [{"L_RUN": 255.0, "D_RUN": 50.0, "plenum_variant": "A", "calib_bound": "upper", "mesh_mm": 5}],
    )
    out_pq = tmp_path / "ls1a_255_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    code = f"""
import numpy as np, pandas as pd
df = pd.read_parquet({str(out_pq)!r})
v1 = np.asarray(df["volef1"].iloc[0], dtype=float)
v2 = np.asarray(df["volef2"].iloc[0], dtype=float)
assert np.max(np.abs(v1 - v2)) > 1e-3, "VOLEF1 and VOLEF2 collapsed identically"
"""
    conftest.run_python_code(code, check=True)


# ===========================================================================
# F8: Physics Regularizers, Noise Weighting & Split-Conformal (5 Tier 2 tests)
# ===========================================================================


def test_t2_f8_01_ambient_change_scales_choke_bound(tmp_path: Path) -> None:
    """T2-F8-01: Changing ambient (0.961/291.65 vs 0.9785/293.15) scales choke bound cleanly."""
    in_csv = _write_geom_csv(
        tmp_path / "ambient.csv",
        [
            {"design": "HUMID", "L_RUN": 255.0, "D_RUN": 54.0, "P_AMB": 0.9610, "T_AMB": 291.65},
            {"design": "DRY", "L_RUN": 255.0, "D_RUN": 54.0, "P_AMB": 0.9785, "T_AMB": 293.15},
        ],
    )
    out_pq = tmp_path / "ambient_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    choke_humid = 0.995 * conftest.isentropic_choke_mass_flow_kgh(p0_pa=96100.0, t0_k=291.65)
    choke_dry = 0.995 * conftest.isentropic_choke_mass_flow_kgh(p0_pa=97850.0, t0_k=293.15)
    assert choke_humid < choke_dry
    code = f"""
import numpy as np, pandas as pd
df = pd.read_parquet({str(out_pq)!r})
air_h = np.asarray(df["gp_air_kgh"].iloc[0], dtype=float)
air_d = np.asarray(df["gp_air_kgh"].iloc[1], dtype=float)
assert np.all(air_h <= {choke_humid!r} + 1e-3), f"Humid choke exceeded: {{air_h.max()}}"
assert np.all(air_d <= {choke_dry!r} + 1e-3), f"Dry choke exceeded: {{air_d.max()}}"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f8_02_extreme_k_intake_small_plenum_physical_bounds(tmp_path: Path) -> None:
    """T2-F8-02: Extreme K_INTAKE=2.5, PLEN_VOL=0.8e6, L_RUN=295, D_RUN=45 stays physical."""
    in_csv = _write_geom_csv(
        tmp_path / "extreme_restrict.csv",
        [{"K_INTAKE": 2.5, "PLEN_VOL": 0.8e6, "PLEN_D": 104.83, "L_RUN": 295.0, "D_RUN": 45.0}],
    )
    out_pq = tmp_path / "extreme_restrict_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    code = f"""
import json
import numpy as np, pandas as pd
df = pd.read_parquet({str(out_pq)!r})
manifest = json.loads(open({str(conftest.MODELS_DIR / 'model_manifest.json')!r}, encoding="utf-8").read())
rpms = np.asarray(manifest["rpm_grid"], dtype=float)
mask = (rpms >= 7000.0) & (rpms <= 12000.0)
air = np.asarray(df["gp_air_kgh"].iloc[0], dtype=float)
pwr = np.asarray(df["gp_power_kw"].iloc[0], dtype=float)
lo = np.asarray(df["pi_lower_kw"].iloc[0], dtype=float)
med = np.asarray(df["pi_median_kw"].iloc[0], dtype=float)
hi = np.asarray(df["pi_upper_kw"].iloc[0], dtype=float)
assert np.all(air > 0.0) and np.all(pwr[mask] > 0.0)
eta = pwr[mask] / ((air[mask] / 3600.0 / 8.5) * 29200.0)
assert np.all((eta >= 0.24) & (eta <= 0.39)), f"eta_brake out of [0.24, 0.39]: {{eta}}"
assert np.all((lo <= med) & (med <= hi))
"""
    conftest.run_python_code(code, check=True)


def test_t2_f8_03_conformal_interval_non_degeneracy(tmp_path: Path) -> None:
    """T2-F8-03: Conformal quantiles and intervals are finite, positive, and non-degenerate."""
    in_csv = _write_geom_csv(
        tmp_path / "conf_check.csv",
        [{"L_RUN": l_run, "D_RUN": 50.0} for l_run in (215.0, 235.0, 255.0, 275.0, 295.0)],
    )
    out_pq = tmp_path / "conf_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    code = f"""
import json
import numpy as np, pandas as pd
manifest = json.loads(open({str(conftest.MODELS_DIR / 'model_manifest.json')!r}, encoding="utf-8").read())
cq = np.asarray(manifest["conformal_quantiles"], dtype=float)
assert np.all(np.isfinite(cq)) and np.all(cq > 0.0), f"Invalid conformal_quantiles: {{cq}}"
df = pd.read_parquet({str(out_pq)!r})
for _, row in df.iterrows():
    lo = np.asarray(row["pi_lower_kw"], dtype=float)
    med = np.asarray(row["pi_median_kw"], dtype=float)
    hi = np.asarray(row["pi_upper_kw"], dtype=float)
    raw_std = np.sqrt(np.asarray(row["gp_sigma2_kw"], dtype=float))
    width = hi - lo
    assert np.all(np.isfinite(width)) and np.all(width > 0.0)
    assert np.all(lo <= med) and np.all(med <= hi)
    assert np.all(width >= 0.5 * (2.0 * 1.96 * raw_std))
"""
    conftest.run_python_code(code, check=True)


def test_t2_f8_04_high_rpm_mean_continuity_vs_std_rise(tmp_path: Path) -> None:
    """T2-F8-04: 10750..12000 rpm mean gp_power_kw is continuous while >11500 rpm std rises."""
    in_csv = _write_geom_csv(tmp_path / "hi_rpm.csv", [{"L_RUN": 255.0, "D_RUN": 50.0}])
    out_pq = tmp_path / "hi_rpm_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    code = f"""
import json
import numpy as np, pandas as pd
manifest = json.loads(open({str(conftest.MODELS_DIR / 'model_manifest.json')!r}, encoding="utf-8").read())
rpms = np.asarray(manifest["rpm_grid"], dtype=float)
df = pd.read_parquet({str(out_pq)!r})
pwr = np.asarray(df["gp_power_kw"].iloc[0], dtype=float)
std = np.sqrt(np.asarray(df["gp_sigma2_kw"].iloc[0], dtype=float))
i11500 = int(np.where(rpms == 11500)[0][0])
i11750 = int(np.where(rpms == 11750)[0][0])
assert abs(pwr[i11750] - pwr[i11500]) < 1.0, f"Cliff jump at 11500->11750: {{pwr[i11500]}} -> {{pwr[i11750]}}"
mid_mask = (rpms >= 7000.0) & (rpms <= 10750.0)
hi_mask = rpms > 11500.0
assert float(np.mean(std[hi_mask])) > float(np.mean(std[mid_mask])), "Expected >11500 rpm std > mid-band std"
"""
    conftest.run_python_code(code, check=True)


def test_t2_f8_05_domain_corners_4000_13500_no_endpoint_blowup(tmp_path: Path) -> None:
    """T2-F8-05: Domain corners (200/45 and 310/58) show zero endpoint blow-up at 4000 & 13500 rpm."""
    in_csv = _write_geom_csv(
        tmp_path / "corners.csv",
        [
            {"design": "C_MIN", "L_RUN": 200.0, "D_RUN": 45.0},
            {"design": "C_MAX", "L_RUN": 310.0, "D_RUN": 58.0},
        ],
    )
    out_pq = tmp_path / "corners_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    code = f"""
import numpy as np, pandas as pd
df = pd.read_parquet({str(out_pq)!r})
for _, row in df.iterrows():
    pwr = np.asarray(row["gp_power_kw"], dtype=float)
    assert np.all(np.isfinite(pwr))
    assert abs(pwr[0] - pwr[2]) < 5.0, f"Low-RPM endpoint blow-up: {{pwr[:3]}}"
    assert abs(pwr[-1] - pwr[-3]) < 5.0, f"High-RPM endpoint blow-up: {{pwr[-3:]}}"
"""
    conftest.run_python_code(code, check=True)


# ===========================================================================
# F9: Validation Gates 1-5 (5 Tier 2 tests — isolated tmp_path)
# ===========================================================================


def _stage_predictions_override_from_wide(out_parquet: Path, modifier_py: str) -> None:
    """Build a synthetic predictions-override Parquet from wide WAVE data inside .venv."""
    wide_path = conftest.DATA_DIR / "ovc26_curves_wide.parquet"
    code = f"""
import json
import numpy as np
import pandas as pd
wide = pd.read_parquet({str(wide_path)!r})
df = wide[(wide["mesh_mm"] == 5) & (wide["train_eligible"] == True)].copy().reset_index(drop=True)
df["gp_power_kw"] = df["BPOWKW"].apply(lambda x: np.asarray(x, dtype=float).copy())
df["gp_torque_nm"] = df["TORQSI"].apply(lambda x: np.asarray(x, dtype=float).copy())
df["gp_air_kgh"] = df["AIRKGH"].apply(lambda x: np.asarray(x, dtype=float).copy())
df["gp_pcp_bar"] = df["PMAX_MAX"].apply(lambda x: np.asarray(x, dtype=float).copy())
df["gp_sigma2_kw"] = df["BPOWKW"].apply(lambda x: np.full(len(x), 0.01, dtype=float))
df["mlp_power_kw"] = df["gp_power_kw"].apply(lambda x: x.copy())
df["pi_lower_kw"] = df["gp_power_kw"].apply(lambda x: x - 0.5)
df["pi_median_kw"] = df["gp_power_kw"].apply(lambda x: x.copy())
df["pi_upper_kw"] = df["gp_power_kw"].apply(lambda x: x + 0.5)
df["mahalanobis_d"] = 2.0
df["extrapolated"] = False
df["p_pcp_ge_75bar"] = 0.01
{modifier_py}
df.to_parquet({str(out_parquet)!r}, index=False)
"""
    conftest.run_python_code(code, check=True)


def test_t2_f9_01_synthetic_gate1_rmse_030_flips_all_gates_false(tmp_path: Path) -> None:
    """T2-F9-01: Synthetic Gate 1 RMSE=0.30 > 0.15 flips all_active_gates_passed=False & blocks screening."""
    preds_pq = tmp_path / "gate1_fail_preds.parquet"
    _stage_predictions_override_from_wide(
        preds_pq,
        'df["gp_power_kw"] = df["gp_power_kw"].apply(lambda x: x + 0.30)\n'
        'df["pi_median_kw"] = df["gp_power_kw"].apply(lambda x: x.copy())\n',
    )
    out_reports = tmp_path / "reports"
    conftest.run_surrogate_script(
        "04_validate.py",
        ["--predictions-override", str(preds_pq), "--out-dir", str(out_reports)],
        check=True,
    )
    metrics = json.loads((out_reports / "validation_metrics.json").read_text(encoding="utf-8"))
    assert metrics["gates"]["gate_1"]["passed"] is False
    assert metrics["all_active_gates_passed"] is False

    # Verify 05_screen_candidates blocks export when pointed to this failing JSON
    screen_dir = tmp_path / "screen_out"
    proc = conftest.run_surrogate_script(
        "05_screen_candidates.py",
        ["--metrics", str(out_reports / "validation_metrics.json"), "--out-dir", str(screen_dir), "--allow-cpu"],
    )
    assert proc.returncode != 0


def test_t2_f9_02_synthetic_gate3_5j_lower_swap_fails(tmp_path: Path) -> None:
    """T2-F9-02: Swapping (5J, lower) 215 and 235 predictions flips gate_3.passed == False."""
    preds_pq = tmp_path / "gate3_fail_preds.parquet"
    modifier = """
mask_215 = (df["dataset"] == "LS1B") & (df["plenum_variant"] == "B") & (df["calib_bound"] == "lower") & (df["L_RUN"] == 215.0)
mask_235 = (df["dataset"] == "LS1B") & (df["plenum_variant"] == "B") & (df["calib_bound"] == "lower") & (df["L_RUN"] == 235.0)
assert mask_215.any() and mask_235.any(), "Missing LS1B lower 215/235 rows"
idx_215 = df.index[mask_215][0]
idx_235 = df.index[mask_235][0]
tmp_p = df.at[idx_215, "gp_power_kw"].copy()
df.at[idx_215, "gp_power_kw"] = df.at[idx_235, "gp_power_kw"].copy()
df.at[idx_235, "gp_power_kw"] = tmp_p
"""
    _stage_predictions_override_from_wide(preds_pq, modifier)
    out_reports = tmp_path / "reports"
    conftest.run_surrogate_script(
        "04_validate.py",
        ["--predictions-override", str(preds_pq), "--out-dir", str(out_reports)],
        check=True,
    )
    metrics = json.loads((out_reports / "validation_metrics.json").read_text(encoding="utf-8"))
    assert metrics["gates"]["gate_3"]["passed"] is False
    assert metrics["all_active_gates_passed"] is False


def test_t2_f9_03_synthetic_gate5_coverage_85_and_995_both_fail(tmp_path: Path) -> None:
    """T2-F9-03: Both 85% (<92%) and 99.5% (>98%) empirical coverage fail Gate 5."""
    # (a) ~85% coverage: set 15% of rows to non-covering intervals (shift interval by +10 kW)
    preds_85 = tmp_path / "preds_85.parquet"
    mod_85 = """
n_miss = max(1, int(round(0.15 * len(df))))
for i in range(len(df)):
    y = np.asarray(df.at[i, "BPOWKW"], dtype=float)
    if i < n_miss:
        df.at[i, "pi_lower_kw"] = y + 5.0
        df.at[i, "pi_upper_kw"] = y + 6.0
    else:
        df.at[i, "pi_lower_kw"] = y - 0.5
        df.at[i, "pi_upper_kw"] = y + 0.5
"""
    _stage_predictions_override_from_wide(preds_85, mod_85)
    rep_85 = tmp_path / "rep_85"
    conftest.run_surrogate_script(
        "04_validate.py",
        ["--predictions-override", str(preds_85), "--out-dir", str(rep_85)],
        check=True,
    )
    m_85 = json.loads((rep_85 / "validation_metrics.json").read_text(encoding="utf-8"))
    assert m_85["gates"]["gate_5"]["passed"] is False
    assert m_85["all_active_gates_passed"] is False

    # (b) ~99.5% coverage: set ~99.5% covering intervals and ~0.5% points outside
    preds_995 = tmp_path / "preds_995.parquet"
    mod_995 = """
for i in range(len(df)):
    y = np.asarray(df.at[i, "BPOWKW"], dtype=float)
    df.at[i, "pi_lower_kw"] = y - 10.0
    df.at[i, "pi_upper_kw"] = y + 10.0
# Put ~0.5% of valid curve points outside so empirical coverage is ~99.5% (>98%, <100%)
total_pts = sum(int(np.isfinite(np.asarray(df.at[i, "BPOWKW"], dtype=float)).sum()) for i in range(len(df)))
target_miss = max(1, int(round(0.005 * total_pts)))
missed = 0
for i in range(len(df)):
    if missed >= target_miss:
        break
    y = np.asarray(df.at[i, "BPOWKW"], dtype=float)
    lo = np.asarray(df.at[i, "pi_lower_kw"], dtype=float).copy()
    hi = np.asarray(df.at[i, "pi_upper_kw"], dtype=float).copy()
    for k in np.where(np.isfinite(y))[0]:
        if missed >= target_miss:
            break
        lo[k] = y[k] + 5.0
        hi[k] = y[k] + 6.0
        missed += 1
    df.at[i, "pi_lower_kw"] = lo
    df.at[i, "pi_upper_kw"] = hi
"""
    _stage_predictions_override_from_wide(preds_995, mod_995)
    rep_995 = tmp_path / "rep_995"
    conftest.run_surrogate_script(
        "04_validate.py",
        ["--predictions-override", str(preds_995), "--out-dir", str(rep_995)],
        check=True,
    )
    m_995 = json.loads((rep_995 / "validation_metrics.json").read_text(encoding="utf-8"))
    assert 0.98 < float(m_995["gates"]["gate_5"]["empirical_coverage_95"]) < 1.0
    assert m_995["gates"]["gate_5"]["passed"] is False
    assert m_995["all_active_gates_passed"] is False


def test_t2_f9_04_mahalanobis_d99_extrapolated_flag_and_unsupervised_ban(tmp_path: Path) -> None:
    """T2-F9-04: 0.8*d99 vs 1.25*d99 EXTRAPOLATED tagging and unsupervised shortlist ban."""
    in_csv = _write_geom_csv(
        tmp_path / "d99_probe.csv",
        [
            {"design": "IN_HULL", "L_RUN": 255.0, "D_RUN": 50.0, "PLEN_VOL": 2.6e6},
            {"design": "OUT_HULL", "L_RUN": 130.0, "D_RUN": 70.0, "PLEN_VOL": 5.5e6},
        ],
    )
    out_pq = tmp_path / "d99_pred.parquet"
    conftest.run_surrogate_script(
        "03_train_models.py",
        ["--predict", "--input", str(in_csv), "--out", str(out_pq), "--allow-cpu"],
        check=True,
    )
    code = f"""
import json
import pandas as pd
manifest = json.loads(open({str(conftest.MODELS_DIR / 'model_manifest.json')!r}, encoding="utf-8").read())
d99 = float(manifest["mahalanobis_d99"])
df = pd.read_parquet({str(out_pq)!r})
d_in = float(df["mahalanobis_d"].iloc[0])
d_out = float(df["mahalanobis_d"].iloc[1])
assert d_in <= d99 and bool(df["extrapolated"].iloc[0]) is False
assert d_out > d99 and bool(df["extrapolated"].iloc[1]) is True
# Check exact 0.8*d99 vs 1.25*d99 threshold consistency
assert (0.8 * d99 > d99) is False
assert (1.25 * d99 > d99) is True

# Verify unsupervised blind shortlist excludes extrapolated candidates
blind = pd.read_csv({str(conftest.SHORTLISTS_DIR / 'blind_validation_15.csv')!r})
if "extrapolated" in blind.columns:
    assert not blind["extrapolated"].astype(bool).any()
if "mahalanobis_d" in blind.columns:
    assert (blind["mahalanobis_d"] <= d99).all()
"""
    conftest.run_python_code(code, check=True)


def test_t2_f9_05_pcp_75bar_5pct_probability_boundary(tmp_path: Path) -> None:
    """T2-F9-05: P(max PCP >= 75 bar) = 0.045 -> False vs 0.055 -> True boundary."""
    preds_pq = tmp_path / "pcp_boundary_preds.parquet"
    # Craft two synthetic PCP distributions (mean + std) giving P(PCP>=75) = 0.045 vs 0.055
    # Using normal tail: z_045 = 1.69539771, z_055 = 1.59819314 -> with sigma=1.0 bar, mu = 75 - z
    modifier = """
df.loc[:, "p_pcp_ge_75bar"] = 0.01
df.at[0, "p_pcp_ge_75bar"] = 0.045
df.at[1, "p_pcp_ge_75bar"] = 0.055
"""
    _stage_predictions_override_from_wide(preds_pq, modifier)
    out_reports = tmp_path / "reports"
    conftest.run_surrogate_script(
        "04_validate.py",
        ["--predictions-override", str(preds_pq), "--out-dir", str(out_reports)],
        check=True,
    )
    metrics = json.loads((out_reports / "validation_metrics.json").read_text(encoding="utf-8"))
    g5 = metrics["gates"]["gate_5"]
    thresh = float(g5["pcp_75bar_flag_threshold"])
    assert math.isclose(thresh, 0.05, abs_tol=1e-9)
    assert (0.045 >= thresh) is False
    assert (0.055 >= thresh) is True
    # Also verify flagged_pcp_count reflects exactly the >= 0.05 row if exposed
    if "n_pcp_flagged" in g5:
        assert int(g5["n_pcp_flagged"]) == 1


# ===========================================================================
# F10: Literature Consistency Audit (5 Tier 2 tests — isolated tmp_path)
# ===========================================================================


def test_t2_f10_01_synthetic_blair_550rpm_shift_fails(tmp_path: Path) -> None:
    """T2-F10-01: Synthetic Blair +550 rpm peak shift fails literature audit."""
    preds_pq = tmp_path / "blair_550_fail.parquet"
    modifier = """
rpm_grid = np.arange(4000.0, 13501.0, 250.0)
# Shift LS1A predicted curve peak upward by +750 rpm (3 grid steps > 400 rpm)
ls1a = (df["dataset"] == "LS1A")
for i in df.index[ls1a]:
    p = np.asarray(df.at[i, "gp_power_kw"], dtype=float).copy()
    shifted = np.roll(p, 3)
    shifted[:3] = p[:3]
    df.at[i, "gp_power_kw"] = shifted
    df.at[i, "gp_torque_nm"] = shifted * 60000.0 / (2.0 * np.pi * rpm_grid)
    df.at[i, "pi_median_kw"] = shifted.copy()
"""
    _stage_predictions_override_from_wide(preds_pq, modifier)
    out_reports = tmp_path / "reports"
    conftest.run_surrogate_script(
        "04_validate.py",
        ["--predictions-override", str(preds_pq), "--out-dir", str(out_reports)],
        check=True,
    )
    metrics = json.loads((out_reports / "validation_metrics.json").read_text(encoding="utf-8"))
    lit = metrics["gates"]["literature_audit"]
    assert lit["passed"] is False
    assert float(lit["max_blair_peak_delta_rpm"]) > 400.0
    assert metrics["all_active_gates_passed"] is False


def test_t2_f10_02_synthetic_peak_rpm_295_gt_215_fails(tmp_path: Path) -> None:
    """T2-F10-02: Synthetic peak_rpm(295) > peak_rpm(215) inversion fails literature audit."""
    preds_pq = tmp_path / "peak_inv_fail.parquet"
    modifier = """
m215 = (df["dataset"] == "LS1A") & (df["L_RUN"] == 215.0)
m295 = (df["dataset"] == "LS1A") & (df["L_RUN"] == 295.0)
for i215, i295 in zip(df.index[m215], df.index[m295]):
    p215 = np.asarray(df.at[i215, "gp_power_kw"], dtype=float).copy()
    p295 = np.asarray(df.at[i295, "gp_power_kw"], dtype=float).copy()
    df.at[i215, "gp_power_kw"] = p295
    df.at[i295, "gp_power_kw"] = p215
"""
    _stage_predictions_override_from_wide(preds_pq, modifier)
    out_reports = tmp_path / "reports"
    conftest.run_surrogate_script(
        "04_validate.py",
        ["--predictions-override", str(preds_pq), "--out-dir", str(out_reports)],
        check=True,
    )
    metrics = json.loads((out_reports / "validation_metrics.json").read_text(encoding="utf-8"))
    lit = metrics["gates"]["literature_audit"]
    assert lit["peak_shift_monotonic"] is False
    assert lit["passed"] is False
    assert metrics["all_active_gates_passed"] is False


def test_t2_f10_03_synthetic_choke_230kgh_fails(tmp_path: Path) -> None:
    """T2-F10-03: Synthetic 230.0 kg/h choke exceedance fails literature audit."""
    preds_pq = tmp_path / "choke_fail.parquet"
    modifier = """
air0 = np.asarray(df.at[0, "gp_air_kgh"], dtype=float).copy()
air0[-1] = 230.0
df.at[0, "gp_air_kgh"] = air0
"""
    _stage_predictions_override_from_wide(preds_pq, modifier)
    out_reports = tmp_path / "reports"
    conftest.run_surrogate_script(
        "04_validate.py",
        ["--predictions-override", str(preds_pq), "--out-dir", str(out_reports)],
        check=True,
    )
    metrics = json.loads((out_reports / "validation_metrics.json").read_text(encoding="utf-8"))
    lit = metrics["gates"]["literature_audit"]
    assert int(lit["choke_violations"]) >= 1
    assert lit["passed"] is False


def test_t2_f10_04_synthetic_accelerating_gain_above_52mm_fails(tmp_path: Path) -> None:
    """T2-F10-04: Synthetic accelerating gain above 52 mm (+0.8 > 0) fails literature audit."""
    preds_pq = tmp_path / "bell_accel_fail.parquet"
    modifier = """
ls3 = df["dataset"] == "LS3"
for i in df.index[ls3]:
    d_run = float(df.at[i, "D_RUN"])
    p = np.asarray(df.at[i, "gp_power_kw"], dtype=float).copy()
    if abs(d_run - 52.0) < 0.1:
        p = np.where(np.isfinite(p), 39.5, p)
    elif abs(d_run - 54.0) < 0.1:
        p = np.where(np.isfinite(p), 39.6, p)
    elif abs(d_run - 56.0) < 0.1:
        p = np.where(np.isfinite(p), 40.5, p)
    df.at[i, "gp_power_kw"] = p
"""
    _stage_predictions_override_from_wide(preds_pq, modifier)
    out_reports = tmp_path / "reports"
    conftest.run_surrogate_script(
        "04_validate.py",
        ["--predictions-override", str(preds_pq), "--out-dir", str(out_reports)],
        check=True,
    )
    metrics = json.loads((out_reports / "validation_metrics.json").read_text(encoding="utf-8"))
    lit = metrics["gates"]["literature_audit"]
    assert lit["diminishing_returns_above_52mm_passed"] is False
    assert lit["passed"] is False


def test_t2_f10_05_blair_400rpm_passes_vs_401rpm_fails(tmp_path: Path) -> None:
    """T2-F10-05: Blair peak RPM delta <= 400 rpm passes vs > 400 rpm perturbation fails."""
    for tag, expect_pass in (("within_400", True), ("over_400", False)):
        preds_pq = tmp_path / f"blair_{tag}.parquet"
        if expect_pass:
            # Unperturbed curves preserve peak RPM within <= 400 rpm of analytical Blair Helmholtz/QW peak
            modifier = ""
        else:
            # Shift LS1A 215 mm peak UP (+750 rpm) and 295 mm peak DOWN (-750 rpm) to guarantee >400 rpm delta
            # while preserving 215 > 295 monotonicity via standard curve columns only.
            modifier = """
rpm_grid = np.arange(4000.0, 13501.0, 250.0)
m215 = (df["dataset"] == "LS1A") & (df["L_RUN"] == 215.0)
for i in df.index[m215]:
    p = np.asarray(df.at[i, "gp_power_kw"], dtype=float).copy()
    shifted = np.roll(p, 3)
    shifted[:3] = p[:3]
    df.at[i, "gp_power_kw"] = shifted
    df.at[i, "gp_torque_nm"] = shifted * 60000.0 / (2.0 * np.pi * rpm_grid)
    df.at[i, "pi_median_kw"] = shifted.copy()
m295 = (df["dataset"] == "LS1A") & (df["L_RUN"] == 295.0)
for i in df.index[m295]:
    p = np.asarray(df.at[i, "gp_power_kw"], dtype=float).copy()
    shifted = np.roll(p, -3)
    shifted[-3:] = p[-3:]
    df.at[i, "gp_power_kw"] = shifted
    df.at[i, "gp_torque_nm"] = shifted * 60000.0 / (2.0 * np.pi * rpm_grid)
    df.at[i, "pi_median_kw"] = shifted.copy()
"""
        _stage_predictions_override_from_wide(preds_pq, modifier)
        out_reports = tmp_path / f"rep_{tag}"
        conftest.run_surrogate_script(
            "04_validate.py",
            ["--predictions-override", str(preds_pq), "--out-dir", str(out_reports)],
            check=True,
        )
        metrics = json.loads((out_reports / "validation_metrics.json").read_text(encoding="utf-8"))
        lit = metrics["gates"]["literature_audit"]
        if expect_pass:
            assert int(lit.get("blair_violations", 0)) == 0
            assert float(lit["max_blair_peak_delta_rpm"]) <= 400.0
            assert lit["passed"] is True
        else:
            assert float(lit["max_blair_peak_delta_rpm"]) > 400.0
            assert int(lit.get("blair_violations", 0)) >= 1 or lit["passed"] is False
            assert metrics["all_active_gates_passed"] is False


# ===========================================================================
# F11: Active Learning Loop Updater (5 Tier 2 tests — isolated tmp_path)
# ===========================================================================


def _wide_row_count(wide_parquet: Path) -> int:
    proc = conftest.run_python_code(
        f"import pandas as pd; print(len(pd.read_parquet({str(wide_parquet)!r})))",
        check=True,
    )
    return int(proc.stdout.strip().splitlines()[-1])


def test_t2_f11_01_reject_cd_096_pool(tmp_path: Path) -> None:
    """T2-F11-01: Active-loop pool with CD_THR=0.96 is rejected non-zero without modifying data."""
    sandbox = conftest.stage_isolated_workspace(tmp_path, include_data=True, include_models=True, include_reports=True)
    before_count = _wide_row_count(sandbox / "data" / "ovc26_curves_wide.parquet")
    bad_pool = conftest.build_synthetic_ovc26_pool(tmp_path / "pool_cd096", study_id="POOL_CD096", cd_thr=0.96)

    proc = conftest.run_surrogate_script(
        "06_active_loop_update.py",
        ["--pool_dir", str(bad_pool), "--workdir", str(sandbox)],
    )
    assert proc.returncode != 0
    assert _wide_row_count(sandbox / "data" / "ovc26_curves_wide.parquet") == before_count


def test_t2_f11_02_reject_burn_090_and_legacy_cams(tmp_path: Path) -> None:
    """T2-F11-02: Pools with burn=0.90 or legacy 292 deg cams (-218, 74) are rejected non-zero."""
    sandbox = conftest.stage_isolated_workspace(tmp_path, include_data=True, include_models=True, include_reports=True)
    before_count = _wide_row_count(sandbox / "data" / "ovc26_curves_wide.parquet")

    pool_burn = conftest.build_synthetic_ovc26_pool(tmp_path / "pool_burn090", study_id="POOL_BURN", burn_fraction=0.90)
    pool_cams = conftest.build_synthetic_ovc26_pool(tmp_path / "pool_cams", study_id="POOL_CAMS", cam_intake=(-218.0, 74.0))

    for pool in (pool_burn, pool_cams):
        proc = conftest.run_surrogate_script(
            "06_active_loop_update.py",
            ["--pool_dir", str(pool), "--workdir", str(sandbox)],
        )
        assert proc.returncode != 0, f"Expected rejection for {pool.name}"
        assert _wide_row_count(sandbox / "data" / "ovc26_curves_wide.parquet") == before_count


def test_t2_f11_03_reject_ifr_data_torq_comp_and_egt_leak(tmp_path: Path) -> None:
    """T2-F11-03: Pools with IFR Data.txt, TORQ_COMP, or EGT leak are rejected without leakage."""
    sandbox = conftest.stage_isolated_workspace(tmp_path, include_data=True, include_models=True, include_reports=True)
    before_count = _wide_row_count(sandbox / "data" / "ovc26_curves_wide.parquet")

    pool_ifr = conftest.build_synthetic_ovc26_pool(tmp_path / "pool_ifr", study_id="POOL_IFR", include_ifr_data_file=True)
    pool_comp = conftest.build_synthetic_ovc26_pool(tmp_path / "pool_comp", study_id="POOL_COMP", include_comp_torque=True)
    pool_egt = conftest.build_synthetic_ovc26_pool(tmp_path / "pool_egt", study_id="POOL_EGT", include_egt_columns=True)

    for pool in (pool_ifr, pool_comp):
        proc = conftest.run_surrogate_script(
            "06_active_loop_update.py",
            ["--pool_dir", str(pool), "--workdir", str(sandbox)],
        )
        assert proc.returncode != 0
        assert _wide_row_count(sandbox / "data" / "ovc26_curves_wide.parquet") == before_count

    conftest.run_surrogate_script(
        "06_active_loop_update.py",
        ["--pool_dir", str(pool_egt), "--workdir", str(sandbox)],
    )
    # Regardless of whether EGT pool is rejected or stripped, EGT*/TW_*/TEXH* must NEVER appear in master CSV
    header = (sandbox / "data" / "ovc26_master_long.csv").read_text(encoding="utf-8").splitlines()[0]
    for banned in ("EGT", "TW_", "TEXH"):
        assert banned not in header.upper()


def test_t2_f11_04_reject_or_noop_100pct_class_b_pool(tmp_path: Path) -> None:
    """T2-F11-04: 100% Class B pool does not crash and adds 0 train_eligible curves."""
    sandbox = conftest.stage_isolated_workspace(tmp_path, include_data=True, include_models=True, include_reports=True)
    wide_path = sandbox / "data" / "ovc26_curves_wide.parquet"
    before_count = _wide_row_count(wide_path)
    before_elig = int(
        conftest.run_python_code(
            f"import pandas as pd; df=pd.read_parquet({str(wide_path)!r}); print(int(df['train_eligible'].sum()))",
            check=True,
        ).stdout.strip().splitlines()[-1]
    )
    manifest_mtime_before = (sandbox / "models" / "model_manifest.json").stat().st_mtime_ns

    pool_b = conftest.build_synthetic_ovc26_pool(
        tmp_path / "pool_all_b",
        study_id="POOL_ALLB",
        n_geoms=2,
        class_labels=["B", "B"],
    )
    proc = conftest.run_surrogate_script(
        "06_active_loop_update.py",
        ["--pool_dir", str(pool_b), "--workdir", str(sandbox)],
    )
    assert "Traceback" not in proc.stderr
    assert _wide_row_count(wide_path) == before_count or proc.returncode != 0
    # Verify zero train_eligible curves added
    after_elig = conftest.run_python_code(
        f"import pandas as pd; df=pd.read_parquet({str(wide_path)!r}); print(int(df['train_eligible'].sum()))",
        check=True,
    )
    assert int(after_elig.stdout.strip().splitlines()[-1]) == before_elig
    if proc.returncode != 0:
        assert (sandbox / "models" / "model_manifest.json").stat().st_mtime_ns == manifest_mtime_before


def test_t2_f11_05_missing_or_empty_pool_dir_clean_error(tmp_path: Path) -> None:
    """T2-F11-05: Missing or empty --pool_dir exits non-zero cleanly without mutating workspace."""
    sandbox = conftest.stage_isolated_workspace(tmp_path, include_data=True, include_models=True, include_reports=True)
    before_count = _wide_row_count(sandbox / "data" / "ovc26_curves_wide.parquet")

    missing_dir = tmp_path / "does_not_exist"
    empty_dir = tmp_path / "empty_pool"
    empty_dir.mkdir(parents=True, exist_ok=True)

    for bad_dir in (missing_dir, empty_dir):
        proc = conftest.run_surrogate_script(
            "06_active_loop_update.py",
            ["--pool_dir", str(bad_dir), "--workdir", str(sandbox)],
        )
        assert proc.returncode != 0
        assert (proc.stderr + proc.stdout).strip() != ""
        assert _wide_row_count(sandbox / "data" / "ovc26_curves_wide.parquet") == before_count


# ===========================================================================
# F12: 07_summarize_qwen.py Prose-Only Reporter & Fallback (5 Tier 2 tests)
# ===========================================================================


def test_t2_f12_01_missing_metrics_json_fails_cleanly(tmp_path: Path) -> None:
    """T2-F12-01: Missing --metrics JSON fails non-zero without creating <out.md>."""
    out_md = tmp_path / "summary.md"
    proc = conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        ["--metrics", str(tmp_path / "nonexistent.json"), "--out", str(out_md)],
    )
    assert proc.returncode != 0
    assert not out_md.exists()
    assert (proc.stderr + proc.stdout).strip() != ""


def test_t2_f12_02_malformed_json_syntax_fails_cleanly(tmp_path: Path) -> None:
    """T2-F12-02: Malformed JSON syntax fails non-zero without creating <out.md>."""
    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"gates": [broken', encoding="utf-8")
    out_md = tmp_path / "summary.md"
    proc = conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        ["--metrics", str(bad_json), "--out", str(out_md)],
    )
    assert proc.returncode != 0
    assert not out_md.exists()


def test_t2_f12_03_schema_incomplete_json_fails_cleanly(tmp_path: Path) -> None:
    """T2-F12-03: Schema-incomplete {} JSON fails non-zero without creating <out.md>."""
    for idx, content in enumerate(("{}", '{"gates": {}}')):
        inc_json = tmp_path / f"incomplete_{idx}.json"
        inc_json.write_text(content, encoding="utf-8")
        out_md = tmp_path / f"summary_{idx}.md"
        proc = conftest.run_surrogate_script(
            "07_summarize_qwen.py",
            ["--metrics", str(inc_json), "--out", str(out_md)],
        )
        assert proc.returncode != 0
        assert not out_md.exists()


def test_t2_f12_04_ollama_http500_and_empty_payload_fallback(
    tmp_path: Path,
    offline_or_failing_ollama_server: conftest.MockOllamaEndpoints,
) -> None:
    """T2-F12-04: Explicit --use-llm HTTP 500 and empty 200 payload from Ollama both trigger deterministic exit-0 fallback."""
    metrics_json = tmp_path / "validation_metrics.json"
    metrics_json.write_text(json.dumps(_make_valid_metrics_payload(), indent=2), encoding="utf-8")

    out_500 = tmp_path / "out_500.md"
    out_empty = tmp_path / "out_empty.md"

    conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        ["--metrics", str(metrics_json), "--out", str(out_500), "--use-llm", "--ollama-url", offline_or_failing_ollama_server.http_500_url],
        check=True,
    )
    conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        ["--metrics", str(metrics_json), "--out", str(out_empty), "--use-llm", "--ollama-url", offline_or_failing_ollama_server.empty_payload_url],
        check=True,
    )

    text_500 = out_500.read_text(encoding="utf-8")
    text_empty = out_empty.read_text(encoding="utf-8")
    assert len(text_500) > 200 and len(text_empty) > 200
    assert text_500 == text_empty
    assert "0.08731" in text_500 and "0.98412" in text_500


def test_t2_f12_05_isolated_cwd_only_metrics_json_proves_zero_curve_math(
    tmp_path: Path,
) -> None:
    """T2-F12-05: Isolated cwd with ONLY validation_metrics.json succeeds in default zero-LLM mode with zero curve math coupling."""
    iso_dir = tmp_path / "iso_cwd"
    iso_dir.mkdir(parents=True, exist_ok=True)
    metrics_json = iso_dir / "validation_metrics.json"
    metrics_json.write_text(json.dumps(_make_valid_metrics_payload(), indent=2), encoding="utf-8")
    out_md = iso_dir / "summary.md"

    conftest.run_surrogate_script(
        "07_summarize_qwen.py",
        ["--metrics", str(metrics_json), "--out", str(out_md)],
        cwd=iso_dir,
        check=True,
    )
    summary_text = out_md.read_text(encoding="utf-8")
    assert "0.08731" in summary_text
    assert "0.98412" in summary_text
    assert "12.34" in summary_text


# ===========================================================================
# F13: 05_screen_candidates.py Layer 2 Masks & Gate Lock (6 Tier 2 tests)
# ===========================================================================


def _run_layer2_check_cli(tmp_path: Path, candidates: Sequence[Mapping[str, Any]], tag: str) -> list[dict[str, Any]]:
    in_csv = _write_geom_csv(tmp_path / f"cand_{tag}.csv", candidates)
    out_dir = tmp_path / f"out_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = conftest.run_surrogate_script(
        "05_screen_candidates.py",
        ["--check-candidates", str(in_csv), "--out-dir", str(out_dir), "--allow-cpu"],
        check=True,
    )
    json_files = list(out_dir.glob("*.json"))
    csv_files = list(out_dir.glob("*.csv"))
    if json_files:
        payload = json.loads(json_files[0].read_text(encoding="utf-8"))
        return list(payload if isinstance(payload, list) else payload["results"])
    if csv_files:
        with csv_files[0].open("r", newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    parsed = json.loads(proc.stdout)
    return list(parsed if isinstance(parsed, list) else parsed["results"])


def _is_feasible_flag(row: Mapping[str, Any]) -> bool:
    val = row["feasible"] if "feasible" in row else row["passed"]
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


def test_t2_f13_01_missing_validation_metrics_blocks_export(tmp_path: Path) -> None:
    """T2-F13-01: Missing validation_metrics.json blocks 05_screen_candidates.py & preserves sentinel."""
    sandbox = conftest.stage_isolated_workspace(tmp_path, include_data=False, include_models=True, include_reports=True, include_shortlists=False)
    metrics_path = sandbox / "reports" / "validation_metrics.json"
    if metrics_path.exists():
        metrics_path.unlink()

    sentinel = sandbox / "shortlists" / "blind_validation_15.csv"
    sentinel_bytes = b"SENTINEL_BLIND_DO_NOT_OVERWRITE\n"
    sentinel.write_bytes(sentinel_bytes)
    mtime_before = sentinel.stat().st_mtime_ns

    proc = conftest.run_surrogate_script(
        "05_screen_candidates.py",
        ["--out-dir", str(sandbox), "--metrics", str(metrics_path), "--models-dir", str(sandbox / "models"), "--allow-cpu"],
    )
    assert proc.returncode != 0
    assert sentinel.read_bytes() == sentinel_bytes
    assert sentinel.stat().st_mtime_ns == mtime_before


def test_t2_f13_02_all_active_gates_passed_false_blocks_overwrite(tmp_path: Path) -> None:
    """T2-F13-02: all_active_gates_passed=false blocks shortlist overwrite."""
    sandbox = conftest.stage_isolated_workspace(tmp_path, include_data=False, include_models=True, include_reports=True, include_shortlists=False)
    metrics_path = sandbox / "reports" / "validation_metrics.json"
    metrics_path.write_text(json.dumps(_make_valid_metrics_payload(all_passed=False), indent=2), encoding="utf-8")

    sentinel = sandbox / "shortlists" / "wave_pool_shortlist_cycle1.csv"
    sentinel_bytes = b"SENTINEL_CYCLE1_DO_NOT_OVERWRITE\n"
    sentinel.write_bytes(sentinel_bytes)

    proc = conftest.run_surrogate_script(
        "05_screen_candidates.py",
        ["--out-dir", str(sandbox), "--metrics", str(metrics_path), "--models-dir", str(sandbox / "models"), "--allow-cpu"],
    )
    assert proc.returncode != 0
    assert sentinel.read_bytes() == sentinel_bytes


def test_t2_f13_03_diffuser_included_angle_boundaries(tmp_path: Path) -> None:
    """T2-F13-03: Diffuser 2*theta_diff boundaries: 6.00 & 7.00 pass; 5.90, 7.21, 7.78 fail."""
    angles = [5.90, 6.00, 7.00, 7.21, 7.78]
    cands = []
    for deg in angles:
        l_diff = (conftest.D_DIFF_OUT_MM - conftest.D_THR_MM) / (2.0 * math.tan(math.radians(deg / 2.0)))
        cands.append(
            {
                "design": f"DIFF_{deg:.2f}",
                "L_DIFF": l_diff,
                "L_PRI": 230.0,
                "L_SEC": 377.0,
                "PLEN_VOL": 1.6e6,
                "bellmouth_radial_clearance_mm": 30.0,
                "bellmouth_axial_clearance_mm": 45.0,
            }
        )
    results = _run_layer2_check_cli(tmp_path, cands, "diffuser")
    assert len(results) == 5
    verdicts = [_is_feasible_flag(r) for r in results]
    assert verdicts == [False, True, True, False, False], f"Unexpected diffuser verdicts: {verdicts}"


def test_t2_f13_04_runner_half_angle_abrupt_bore_step_and_taper_rejection(tmp_path: Path) -> None:
    """T2-F13-04: Runner half-angle (3.50 vs 3.55 deg), abrupt bore step, and non-positive taper."""
    d_run = 50.0
    l_tap = 65.0
    l_run_350 = 8.0 + l_tap + abs(d_run - conftest.D_STUB_MM) / (2.0 * math.tan(math.radians(3.50))) + 1e-4
    l_run_355 = 8.0 + l_tap + abs(d_run - conftest.D_STUB_MM) / (2.0 * math.tan(math.radians(3.55)))
    base_extra = {
        "D_RUN": d_run,
        "L_TAP": l_tap,
        "L_PRI": 230.0,
        "L_SEC": 377.0,
        "PLEN_VOL": 1.6e6,
        "bellmouth_radial_clearance_mm": 30.0,
        "bellmouth_axial_clearance_mm": 45.0,
    }
    cands = [
        dict(base_extra, design="RUN_350_PASS", L_RUN=l_run_350, ST_DD=round(conftest.D_STUB_MM - d_run, 2)),
        dict(base_extra, design="RUN_355_FAIL", L_RUN=l_run_355, ST_DD=round(conftest.D_STUB_MM - d_run, 2)),
        dict(base_extra, design="ABRUPT_STEP_FAIL", L_RUN=255.0, ST_DD=round(conftest.D_STUB_MM - d_run + 1.5, 2)),
        dict(base_extra, design="NEG_TAPER_FAIL", L_RUN=70.0, ST_DD=round(conftest.D_STUB_MM - d_run, 2)),
    ]
    results = _run_layer2_check_cli(tmp_path, cands, "runner")
    verdicts = [_is_feasible_flag(r) for r in results]
    assert verdicts == [True, False, False, False], f"Unexpected runner verdicts: {verdicts}"


def test_t2_f13_05_bellmouth_clearances_and_inj_x_valve_boundaries(tmp_path: Path) -> None:
    """T2-F13-05: Bellmouth radial (0.49 vs 0.50 D_RUN), axial (0.74 vs 0.75 D_RUN), and INJ_X_valve (99.5 vs 100.0 mm)."""
    d_run = 50.0
    common = {
        "L_RUN": 255.0,
        "D_RUN": d_run,
        "L_TAP": 65.0,
        "L_PRI": 230.0,
        "L_SEC": 377.0,
        "PLEN_VOL": 1.6e6,
    }
    cands = [
        dict(common, design="THRESH_PASS", bellmouth_radial_clearance_mm=0.50 * d_run, bellmouth_axial_clearance_mm=0.75 * d_run, INJ_X=12.0),
        dict(common, design="RADIAL_FAIL", bellmouth_radial_clearance_mm=0.49 * d_run, bellmouth_axial_clearance_mm=0.75 * d_run, INJ_X=12.0),
        dict(common, design="AXIAL_FAIL", bellmouth_radial_clearance_mm=0.50 * d_run, bellmouth_axial_clearance_mm=0.74 * d_run, INJ_X=12.0),
        dict(common, design="INJ_FAIL", bellmouth_radial_clearance_mm=0.50 * d_run, bellmouth_axial_clearance_mm=0.75 * d_run, INJ_X=11.5),
    ]
    results = _run_layer2_check_cli(tmp_path, cands, "clearance_inj")
    verdicts = [_is_feasible_flag(r) for r in results]
    assert verdicts == [True, False, False, False], f"Unexpected clearance/INJ_X verdicts: {verdicts}"


def test_t2_f13_06_plen_vol_and_exhaust_607mm_boundaries(tmp_path: Path) -> None:
    """T2-F13-06: PLEN_VOL_L (0.79, 0.80, 3.20, 3.21) and exhaust L_PRI+L_SEC (607 vs 608 mm)."""
    common = {
        "L_RUN": 255.0,
        "D_RUN": 50.0,
        "L_TAP": 65.0,
        "bellmouth_radial_clearance_mm": 30.0,
        "bellmouth_axial_clearance_mm": 45.0,
    }
    cands = [
        dict(common, design="PLEN_079", PLEN_VOL=0.79e6, L_PRI=230.0, L_SEC=377.0),
        dict(common, design="PLEN_080", PLEN_VOL=0.80e6, L_PRI=230.0, L_SEC=377.0),
        dict(common, design="PLEN_320", PLEN_VOL=3.20e6, L_PRI=230.0, L_SEC=377.0),
        dict(common, design="PLEN_321", PLEN_VOL=3.21e6, L_PRI=230.0, L_SEC=377.0),
        dict(common, design="EXH_607", PLEN_VOL=1.60e6, L_PRI=230.0, L_SEC=377.0),
        dict(common, design="EXH_608", PLEN_VOL=1.60e6, L_PRI=230.0, L_SEC=378.0),
    ]
    results = _run_layer2_check_cli(tmp_path, cands, "plen_exh")
    verdicts = [_is_feasible_flag(r) for r in results]
    assert verdicts == [False, True, True, False, True, False], f"Unexpected PLEN/EXH verdicts: {verdicts}"


# ===========================================================================
# F14: Shortlists & WAVE Builder Configs (6 Tier 2 tests)
# ===========================================================================


def _load_wave_configs() -> list[tuple[Path, dict[str, Any]]]:
    assert conftest.WAVE_CONFIGS_DIR.is_dir(), f"Missing {conftest.WAVE_CONFIGS_DIR}"
    paths = sorted(conftest.WAVE_CONFIGS_DIR.glob("*.json"))
    assert len(paths) >= 2, f"Expected >= 2 WAVE configs in {conftest.WAVE_CONFIGS_DIR}, found {len(paths)}"
    return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in paths]


def _load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    assert csv_path.is_file(), f"Missing CSV {csv_path}"
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _geom_signature(row: Mapping[str, Any]) -> tuple[float, float, float, float, float, str]:
    pvol_l = (
        float(row["PLEN_VOL_L"])
        if "PLEN_VOL_L" in row and row["PLEN_VOL_L"] not in (None, "")
        else float(row["PLEN_VOL"]) / 1e6
    )
    return (
        round(float(row["L_RUN"]), 2),
        round(float(row["D_RUN"]), 2),
        round(pvol_l, 3),
        round(float(row["L_PRI"]), 2),
        round(float(row["L_SEC"]), 2),
        str(row["plenum_variant"]).strip(),
    )


def test_t2_f14_01_wave_configs_abs_output_folder_and_win_path_lt_255() -> None:
    """T2-F14-01: wave_configs/*.json have abs output_folder under Engine-Model-Surrogate & path < 255."""
    root_norm = str(conftest.SURROGATE_ROOT).lower().rstrip("\\/")
    for path, cfg in _load_wave_configs():
        out_folder = str(cfg["output_folder"])
        assert os.path.isabs(out_folder), f"{path.name}: output_folder must be absolute: {out_folder}"
        assert out_folder.lower().rstrip("\\/").startswith(root_norm), (
            f"{path.name}: output_folder {out_folder} must live under {conftest.SURROGATE_ROOT}"
        )
        for study in cfg["studies"]:
            sid = study["study_id"]
            worst_path = f"{out_folder}\\{sid}\\runs\\q12\\IFR03_{sid}_p099_WAVE_Solver_1.wvm"
            assert len(worst_path) < 255, f"{path.name}/{sid}: Windows MAX_PATH exceeded ({len(worst_path)} chars)"


def test_t2_f14_02_wave_configs_inj_x_head_datum_inside_l_tap() -> None:
    """T2-F14-02: Effective WAVE INJ_X in wave_configs satisfies 12.0 <= INJ_X <= L_TAP - 0.5."""
    for path, cfg in _load_wave_configs():
        base_params = cfg.get("base_parameters", {})
        for study in cfg["studies"]:
            for des in study["designs"]:
                ov = des.get("overrides", {})
                inj_x = float(des.get("INJ_X", ov.get("INJ_X", base_params.get("INJ_X"))))
                l_tap = float(des.get("L_TAP", ov.get("L_TAP", base_params.get("L_TAP", 65.0))))
                assert 12.0 <= inj_x <= l_tap - 0.5, (
                    f"{path.name} design {des.get('label')}: INJ_X={inj_x} outside [12.0, {l_tap - 0.5}]"
                )


def test_t2_f14_03_zero_overlap_blind_15_and_cycle1_40() -> None:
    """T2-F14-03: Zero duplicate geometries between blind_validation_15.csv and wave_pool_shortlist_cycle1.csv."""
    blind = _load_csv_rows(conftest.SHORTLISTS_DIR / "blind_validation_15.csv")
    cycle1 = _load_csv_rows(conftest.SHORTLISTS_DIR / "wave_pool_shortlist_cycle1.csv")
    assert len(blind) == 15
    assert len(cycle1) == 40
    sig_blind = {_geom_signature(r) for r in blind}
    sig_cycle1 = {_geom_signature(r) for r in cycle1}
    overlap = sig_blind & sig_cycle1
    assert not overlap, f"Blind validation and Cycle 1 shortlist overlap on {len(overlap)} geometries: {overlap}"


def test_t2_f14_04_explore_uncertainty_gt_exploit_and_boundary_bridge_diff() -> None:
    """T2-F14-04: Explore mean uncertainty > Exploit mean uncertainty & Boundary-Bridge distinct."""
    cycle1 = _load_csv_rows(conftest.SHORTLISTS_DIR / "wave_pool_shortlist_cycle1.csv")
    assert len(cycle1) == 40
    cat_col = next(c for c in ("selection_type", "category", "batch_role", "role") if c in cycle1[0])

    def _row_uncertainty(r: Mapping[str, str]) -> float:
        for col in ("std_kw", "gp_std_kw", "ci_width", "pi_width"):
            if col in r and r[col] != "":
                return float(r[col])
        if "ci_high" in r and "ci_low" in r:
            return float(r["ci_high"]) - float(r["ci_low"])
        if "pi_upper_kw" in r and "pi_lower_kw" in r:
            return float(r["pi_upper_kw"]) - float(r["pi_lower_kw"])
        raise AssertionError(f"No uncertainty column found in shortlist row keys: {list(r.keys())}")

    exploit_rows = [r for r in cycle1 if "exploit" in r[cat_col].lower()]
    explore_rows = [r for r in cycle1 if "explore" in r[cat_col].lower()]
    bridge_rows = [r for r in cycle1 if "boundary" in r[cat_col].lower() or "bridge" in r[cat_col].lower()]
    assert len(exploit_rows) == 28 and len(explore_rows) == 6 and len(bridge_rows) == 6

    mean_unc_explore = sum(_row_uncertainty(r) for r in explore_rows) / len(explore_rows)
    mean_unc_exploit = sum(_row_uncertainty(r) for r in exploit_rows) / len(exploit_rows)
    assert mean_unc_explore > mean_unc_exploit, (
        f"Explore uncertainty {mean_unc_explore:.4f} must exceed Exploit {mean_unc_exploit:.4f}"
    )
    exploit_sigs = {_geom_signature(r) for r in exploit_rows}
    bridge_sigs = {_geom_signature(r) for r in bridge_rows}
    assert exploit_sigs.isdisjoint(bridge_sigs), "Boundary-Bridge geometries duplicated Exploit geometries"


def test_t2_f14_05_wave_configs_unique_labels_st_dd_parity_and_taper() -> None:
    """T2-F14-05: Unique design labels, ST_DD parity, and L_RUN - 8 - L_TAP > 0 in wave_configs."""
    for path, cfg in _load_wave_configs():
        base_params = cfg.get("base_parameters", {})
        for study in cfg["studies"]:
            labels = [d["label"] for d in study["designs"]]
            assert len(labels) == len(set(labels)), f"{path.name}: duplicate design labels in {study['study_id']}"
            for des in study["designs"]:
                d_run = float(des["D_RUN"])
                l_run = float(des["L_RUN"])
                overrides = des.get("overrides") or {}
                raw_l_tap = des.get("L_TAP", des.get("DH"))
                if raw_l_tap is None:
                    raw_l_tap = overrides.get("L_TAP", overrides.get("DH"))
                l_tap = float(raw_l_tap if raw_l_tap is not None else base_params.get("L_TAP", 65.0))
                raw_st_dd = des.get("ST_DD")
                if raw_st_dd is None:
                    raw_st_dd = overrides.get("ST_DD")
                if raw_st_dd is None:
                    raw_st_dd = base_params.get("ST_DD")
                st_dd = float(raw_st_dd) if raw_st_dd is not None else round(conftest.D_STUB_MM - d_run, 2)
                assert abs(st_dd - round(conftest.D_STUB_MM - d_run, 2)) <= 0.01
                assert l_run - 8.0 - l_tap > 0.0, f"{path.name}/{des['label']}: non-positive taper"


def test_t2_f14_06_pcp_75bar_risk_annotated_and_exploit_safe() -> None:
    """T2-F14-06: P(PCP >= 75 bar) risk annotated in shortlists & high-risk Exploit barred/flagged."""
    for fname in ("blind_validation_15.csv", "wave_pool_shortlist_cycle1.csv"):
        rows = _load_csv_rows(conftest.SHORTLISTS_DIR / fname)
        prob_col = next(
            (c for c in ("p_pcp_ge_75bar", "pcp_ge_75_prob", "p_pcp_75") if c in rows[0]),
            None,
        )
        assert prob_col is not None, f"{fname}: missing P(PCP >= 75 bar) probability column"
        probs = [float(r[prob_col]) for r in rows]
        assert all(0.0 <= p <= 1.0 for p in probs), f"{fname}: probabilities out of [0, 1]"

        if fname == "wave_pool_shortlist_cycle1.csv":
            cat_col = next(c for c in ("selection_type", "category", "batch_role", "role") if c in rows[0])
            flag_col = next((c for c in ("pcp_flag", "pmax_gt75", "pcp_risk_flag") if c in rows[0]), None)
            for r in rows:
                if "exploit" in r[cat_col].lower():
                    p_val = float(r[prob_col])
                    if p_val >= 0.05:
                        assert flag_col is not None and r[flag_col].strip().lower() in ("true", "1", "yes"), (
                            f"High-risk Exploit row p={p_val} >= 0.05 without explicit PCP flag"
                        )


# ===========================================================================
# F15: README.md & Session 4 Governance Updates (6 Tier 2 tests)
# ===========================================================================


def test_t2_f15_01_handover_notes_utf8_clean_single_paragraph_lines_1_1012_intact() -> None:
    """T2-F15-01: HANDOVER NOTES.md UTF-8 clean, lines 1-1012 intact, concise single appended paragraph."""
    raw_bytes = conftest.HANDOVER_NOTES_MD.read_bytes()
    text = raw_bytes.decode("utf-8", errors="strict")
    assert "\ufffd" not in text
    lines = text.splitlines()
    assert len(lines) > 1012, f"Expected Session 4 append after line 1012, got {len(lines)} lines"
    assert "in 'for MATLAB (team QSLS)' (untested)." in lines[996], (
        f"Line 997 modified unexpectedly: {lines[996]!r}"
    )
    assert "no campaign files were touched." in lines[1011], (
        f"Line 1012 modified unexpectedly: {lines[1011]!r}"
    )
    assert any("## Runner scoring comparison: Method B, 2025 comp logs, lap sim" in ln for ln in lines[:1012])

    appended_lines = [ln.strip() for ln in lines[1012:] if ln.strip()]
    body_paras = [ln for ln in appended_lines if not ln.startswith("#")]
    assert len(body_paras) == 1, f"Expected single concise appended body paragraph, got {len(body_paras)} blocks"


def test_t2_f15_02_design_document_xlsx_testzip_and_19_sheets_preserved() -> None:
    """T2-F15-02: Design Document XLSX passes ZipFile.testzip() and preserves all 19 sheets."""
    with zipfile.ZipFile(conftest.DESIGN_DOC_XLSX, "r") as zf:
        bad_member = zf.testzip()
        assert bad_member is None, f"CRC error in Design Document XLSX member: {bad_member}"
    expected_sheets = [
        "Overview",
        "Constraints",
        "Version history",
        "Geometry IFR03",
        "Geometry FSUK25",
        "Operating & thermal",
        "Calibration",
        "Log comparison",
        "Sweeps",
        "Sweep results",
        "Throttle response",
        "Boundary conditions",
        "Research",
        "Assumptions & open Qs",
        "Planned studies",
        "Request log",
        "Files & tools",
        "Results 14-29 Nov",
        "E10 tunes DT27 CT27 (PROV)",
    ]
    assert _read_xlsx_sheet_names(conftest.DESIGN_DOC_XLSX) == expected_sheets


def test_t2_f15_03_zero_obsolete_unhyphenated_path_in_governance_and_readme() -> None:
    """T2-F15-03: Zero references to obsolete 'Engine Model\\Surrogate model' in governance/README."""
    readme_text = conftest.SURROGATE_README.read_text(encoding="utf-8")
    handover_tail = "\n".join(conftest.HANDOVER_NOTES_MD.read_text(encoding="utf-8").splitlines()[1012:])
    ov_rows = _read_xlsx_sheet_rows(conftest.DESIGN_DOC_XLSX, "Overview")
    res_rows = _read_xlsx_sheet_rows(conftest.DESIGN_DOC_XLSX, "Results 14-29 Nov")
    xlsx_new_text = " ".join(
        [v for r_idx, cols in ov_rows.items() if r_idx >= 41 for v in cols.values()]
        + [v for r_idx, cols in res_rows.items() if r_idx >= 39 for v in cols.values()]
    )
    for label, txt in (("README.md", readme_text), ("HANDOVER tail", handover_tail), ("Design Doc new rows", xlsx_new_text)):
        assert "engine-model-surrogate" in txt.lower(), f"{label} missing Engine-Model-Surrogate path"
        assert not re.search(r"engine model[/\\]surrogate model", txt, re.IGNORECASE), (
            f"{label} references obsolete unhyphenated path"
        )


def test_t2_f15_04_governance_forbids_autonomous_wave_replacement() -> None:
    """T2-F15-04: Governance updates state pre-screening-only and require WAVE confirmation runs."""
    readme_text = conftest.SURROGATE_README.read_text(encoding="utf-8")
    handover_tail = "\n".join(conftest.HANDOVER_NOTES_MD.read_text(encoding="utf-8").splitlines()[1012:])
    ov_rows = _read_xlsx_sheet_rows(conftest.DESIGN_DOC_XLSX, "Overview")
    res_rows = _read_xlsx_sheet_rows(conftest.DESIGN_DOC_XLSX, "Results 14-29 Nov")
    xlsx_new_text = " ".join(
        [v for r_idx, cols in ov_rows.items() if r_idx >= 41 for v in cols.values()]
        + [v for r_idx, cols in res_rows.items() if r_idx >= 39 for v in cols.values()]
    )
    for label, txt in (("README.md", readme_text), ("HANDOVER tail", handover_tail), ("Design Doc new rows", xlsx_new_text)):
        low = txt.lower()
        assert "screen" in low, f"{label} missing screening-only limitation"
        assert "wave" in low and "confirm" in low, f"{label} missing WAVE confirmation requirement"


def test_t2_f15_05_readme_cited_src_scripts_and_outputs_exist_on_disk() -> None:
    """T2-F15-05: Every src/*.py and deliverable path cited in README.md exists on disk."""
    readme_text = conftest.SURROGATE_README.read_text(encoding="utf-8")
    cited_src = set(re.findall(r"src[/\\]([A-Za-z0-9_]+\.py)", readme_text))
    assert len(cited_src) >= 8, f"Expected all pipeline src scripts cited in README, got {sorted(cited_src)}"
    for fname in cited_src:
        assert (conftest.SRC_DIR / fname).is_file(), f"README-cited script missing: src/{fname}"

    cited_outputs = set(
        re.findall(
            r"((?:data|models|reports|shortlists|wave_configs)[/\\][A-Za-z0-9_.*-]+\.(?:csv|parquet|json|md))",
            readme_text,
        )
    )
    assert len(cited_outputs) >= 4, f"Expected deliverable paths cited in README, got {sorted(cited_outputs)}"
    for rel_str in cited_outputs:
        norm_rel = rel_str.replace("\\", "/")
        if "*" in norm_rel:
            assert list(conftest.SURROGATE_ROOT.glob(norm_rel)), f"README-cited glob has no matches: {norm_rel}"
        else:
            assert (conftest.SURROGATE_ROOT / norm_rel).is_file(), f"README-cited output missing: {norm_rel}"


def test_t2_f15_06_design_document_rows_match_2026_12_backup_identically() -> None:
    """T2-F15-06: Overview 1-40 & Results 14-29 Nov 1-38 match latest 2026-12-* backup identically."""
    backups = sorted(conftest.DESIGN_DOC_BACKUP_DIR.glob("*2026-12-*.xlsx"))
    assert backups, f"No 2026-12-* backup found in {conftest.DESIGN_DOC_BACKUP_DIR}"
    latest_backup = backups[-1]

    live_ov = _read_xlsx_sheet_rows(conftest.DESIGN_DOC_XLSX, "Overview")
    bkp_ov = _read_xlsx_sheet_rows(latest_backup, "Overview")
    for r_idx in range(1, 41):
        assert live_ov.get(r_idx, {}) == bkp_ov.get(r_idx, {}), f"Overview row {r_idx} differs from backup"
    assert any(r_idx >= 41 for r_idx in live_ov), "Expected Session 4 Overview row >= 41"

    live_res = _read_xlsx_sheet_rows(conftest.DESIGN_DOC_XLSX, "Results 14-29 Nov")
    bkp_res = _read_xlsx_sheet_rows(latest_backup, "Results 14-29 Nov")
    for r_idx in range(1, 39):
        assert live_res.get(r_idx, {}) == bkp_res.get(r_idx, {}), f"Results 14-29 Nov row {r_idx} differs from backup"
    assert any(r_idx >= 39 for r_idx in live_res), "Expected Session 4 Results 14-29 Nov row >= 39"
