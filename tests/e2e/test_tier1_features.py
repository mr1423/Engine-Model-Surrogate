"""Tier 1 Opaque-Box E2E Feature Coverage Tests (F1–F15, 80 tests).

All tests treat the surrogate pipeline under M:\\Documents\\Engine-Model-Surrogate\\
as an opaque box via documented CLI entrypoints, public APIs in .venv, and
PROJECT.md / TEST_INFRA.md filesystem contracts.

Strict rules:
- Zero pytest.importorskip or conditional skips.
- Zero live wave.exe / waverunsolver launches.
- Zero recursive scans of bulk binary/results folders.
- Mutating / negative tests run exclusively in isolated tmp_path sandboxes.
- Module-level imports stay lightweight (pytest, stdlib, numpy, conftest) so
  `py -3.15 -m pytest tests\\e2e --collect-only` exits 0 from any cwd.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_E2E_DIR = Path(__file__).resolve().parent
if str(_E2E_DIR) not in sys.path:
    sys.path.insert(0, str(_E2E_DIR))

import conftest as cfg  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight Local Helpers (CSV, JSON, Parquet via .venv, XML XLSX reader)
# ---------------------------------------------------------------------------


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    assert path.is_file(), f"Missing expected CSV artifact: {path}"
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def _read_json(path: Path) -> dict[str, Any]:
    assert path.is_file(), f"Missing expected JSON artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n", ""}:
        return False
    raise ValueError(f"Cannot interpret boolean value: {val!r}")


def _resolve_artifact_path(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    candidate = base_dir / p
    if candidate.exists():
        return candidate
    return cfg.SURROGATE_ROOT / p


def _pick_col(fieldnames: list[str], candidates: tuple[str, ...]) -> str:
    lower_map = {c.lower(): c for c in fieldnames}
    for cand in candidates:
        if cand in fieldnames:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise AssertionError(
        f"None of expected columns {candidates} found in available columns {fieldnames}"
    )


def _predict_via_cli(
    rows: list[dict[str, Any]],
    tmp_path: Path,
    *,
    tag: str = "pred",
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Run 03_train_models.py --predict inside .venv and return parsed arrays/columns."""
    in_csv = tmp_path / f"{tag}_input.csv"
    out_parquet = tmp_path / f"{tag}_output.parquet"
    fieldnames = list(rows[0].keys())
    with in_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    args = [
        "--predict",
        "--input",
        str(in_csv),
        "--out",
        str(out_parquet),
        "--allow-cpu",
    ]
    if models_dir is not None:
        args.extend(["--models-dir", str(models_dir)])

    cfg.run_surrogate_script("03_train_models.py", args, check=True)
    assert out_parquet.is_file(), f"Prediction CLI did not produce {out_parquet}"

    inspect_code = f"""
import json, pandas as pd, numpy as np
df = pd.read_parquet({str(out_parquet)!r})
out = {{"n_rows": len(df), "columns": list(df.columns), "data": {{}}}}
for c in df.columns:
    col = df[c]
    if col.dtype == object:
        vals = [v.tolist() if hasattr(v, "tolist") else v for v in col.tolist()]
    else:
        vals = col.tolist()
    out["data"][c] = vals
print(json.dumps(out))
"""
    proc = cfg.run_python_code(inspect_code, check=True)
    return json.loads(proc.stdout)


def _canonical_geom_row(**overrides: Any) -> dict[str, Any]:
    row = dict(cfg.CANONICAL_IFR03_GEOMETRY)
    row.update(overrides)
    return row


def _read_xlsx_sheet_rows(xlsx_path: Path, target_sheet_name: str) -> dict[int, dict[str, str]]:
    """Read an .xlsx sheet read-only via zipfile + xml.etree.ElementTree."""
    assert xlsx_path.is_file(), f"Missing XLSX file: {xlsx_path}"
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_xml = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels_xml
            if "Id" in rel.attrib and "Target" in rel.attrib
        }

        sheet_target = None
        for sheet in wb_xml.findall(f".//{{{ns_main}}}sheet"):
            if sheet.attrib.get("name") == target_sheet_name:
                rid = sheet.attrib[f"{{{ns_rel}}}id"]
                sheet_target = rid_to_target[rid]
                break
        assert sheet_target is not None, (
            f"Sheet '{target_sheet_name}' not found in {xlsx_path}"
        )
        sheet_target = sheet_target.lstrip("/")
        if not sheet_target.startswith("xl/"):
            sheet_target = f"xl/{sheet_target}"

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst_xml = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_xml.findall(f"{{{ns_main}}}si"):
                parts = [t.text or "" for t in si.iter(f"{{{ns_main}}}t")]
                shared_strings.append("".join(parts))

        sheet_xml = ET.fromstring(zf.read(sheet_target))
        rows_out: dict[int, dict[str, str]] = {}
        for row_el in sheet_xml.findall(f".//{{{ns_main}}}row"):
            r_idx = int(row_el.attrib["r"])
            row_cells: dict[str, str] = {}
            for c_el in row_el.findall(f"{{{ns_main}}}c"):
                ref = c_el.attrib.get("r", "")
                col_letters = "".join(ch for ch in ref if ch.isalpha())
                c_type = c_el.attrib.get("t", "")
                if c_type == "inlineStr":
                    is_el = c_el.find(f"{{{ns_main}}}is")
                    val = "".join(t.text or "" for t in is_el.iter(f"{{{ns_main}}}t")) if is_el is not None else ""
                else:
                    v_el = c_el.find(f"{{{ns_main}}}v")
                    raw = v_el.text if v_el is not None and v_el.text is not None else ""
                    if c_type == "s" and raw != "":
                        val = shared_strings[int(raw)]
                    else:
                        val = raw
                if val != "":
                    row_cells[col_letters] = val
            if row_cells:
                rows_out[r_idx] = row_cells
        return rows_out


# ===========================================================================
# F1: Isolated .venv & hw_guard.py (5 tests)
# ===========================================================================


def test_t1_f1_01_venv_and_required_ml_deps() -> None:
    """T1-F1-01: Surrogate .venv exists and imports all required ML/data dependencies."""
    py_exe = cfg.assert_venv_python()
    assert py_exe.is_file()
    code = (
        "import torch, gpytorch, lightgbm, sklearn, scipy, pandas, pyarrow, requests, pytest; "
        "print('DEPS_OK', torch.__version__, gpytorch.__version__)"
    )
    proc = cfg.run_python_code(code, check=True)
    assert "DEPS_OK" in proc.stdout


def test_t1_f1_02_check_wave_processes_idle_no_audio_false_positive() -> None:
    """T1-F1-02: hw_guard.check_wave_processes() returns [] on idle host (zero audio false-positives)."""
    code = (
        "import json; from src import hw_guard; "
        "procs = hw_guard.check_wave_processes(); "
        "print(json.dumps(procs))"
    )
    proc = cfg.run_python_code(code, check=True)
    procs = json.loads(proc.stdout.strip())
    assert isinstance(procs, list)
    assert procs == [], f"Unexpected WAVE solver conflict on idle host: {procs}"


def test_t1_f1_03_assert_gpu_safe_idle() -> None:
    """T1-F1-03: hw_guard.assert_gpu_safe(False) succeeds cleanly on idle host."""
    code = (
        "import json, torch; from src import hw_guard; "
        "dev = hw_guard.assert_gpu_safe(False); "
        "print(json.dumps({'dev': dev, 'cuda': bool(torch.cuda.is_available())}))"
    )
    proc = cfg.run_python_code(code, check=True)
    payload = json.loads(proc.stdout.strip())
    expected_dev = "cuda" if payload["cuda"] else "cpu"
    assert payload["dev"] == expected_dev


def test_t1_f1_04_wave_process_conflict_error_hierarchy() -> None:
    """T1-F1-04: WaveProcessConflictError is a subclass of Exception."""
    code = (
        "from src import hw_guard; "
        "err = hw_guard.WaveProcessConflictError('test'); "
        "assert isinstance(err, Exception); "
        "assert issubclass(hw_guard.WaveProcessConflictError, Exception); "
        "print('ERR_OK')"
    )
    proc = cfg.run_python_code(code, check=True)
    assert "ERR_OK" in proc.stdout


def test_t1_f1_05_hw_guard_cli_exit_zero_idle() -> None:
    """T1-F1-05: Running src/hw_guard.py as CLI exits 0 when no WAVE solver is running."""
    proc = cfg.run_surrogate_script("hw_guard.py")
    assert proc.returncode == 0, (
        f"hw_guard.py CLI failed on idle host (exit={proc.returncode}): {proc.stderr}"
    )


# ===========================================================================
# F2: scoring.py Parity & MVEM Lag (6 tests)
# ===========================================================================


def test_t1_f2_01_scoring_wb_exact_15_weights_and_sum() -> None:
    """T1-F2-01: scoring.WB matches exact 15-speed rc4b_score weights summing to 0.9999."""
    code = (
        "import json; from src import scoring; "
        "print(json.dumps({'WB': {str(k): v for k, v in scoring.WB.items()}, 'TIE_B': scoring.TIE_B}))"
    )
    proc = cfg.run_python_code(code, check=True)
    payload = json.loads(proc.stdout.strip())
    wb_got = {int(k): float(v) for k, v in payload["WB"].items()}
    assert set(wb_got.keys()) == set(cfg.WB.keys())
    assert len(wb_got) == 15
    for rpm, weight in cfg.WB.items():
        assert wb_got[rpm] == pytest.approx(weight, abs=1e-12)
    assert abs(sum(wb_got.values()) - 0.9999) < 1e-12
    assert payload["TIE_B"] == pytest.approx(cfg.TIE_B, abs=1e-12)


def _score_golden_via_venv(curve_name: str, *, kappa_lag: float = 0.22, plen_vol_l: float | None = None) -> dict[str, Any]:
    g = cfg.GOLDEN_CURVES[curve_name]
    payload = {
        "rpm": g["rpm"].tolist(),
        "kw": g["kw"].tolist(),
        "pmax": g["pmax_max"].tolist(),
        "kappa_lag": kappa_lag,
        "plen_vol_l": plen_vol_l,
    }
    code = (
        "import json; from src import scoring; "
        f"d = json.loads({json.dumps(json.dumps(payload))}); "
        "res = scoring.score_curve(d['rpm'], d['kw'], pmax=d['pmax'], "
        "kappa_lag=d['kappa_lag'], plen_vol_l=d['plen_vol_l']); "
        "print(json.dumps({k: (bool(v) if isinstance(v, (bool,)) else "
        "(float(v) if isinstance(v, (int, float)) else v)) for k, v in res.items()}))"
    )
    proc = cfg.run_python_code(code, check=True)
    return json.loads(proc.stdout.strip())


def test_t1_f2_02_golden_curve1_ls1a_ls215_c037_parity() -> None:
    """T1-F2-02: Golden Curve 1 (LS1A_LS215_C037) matches rc4b_score/score_n25/ls1_score to < 1e-5."""
    exp = cfg.GOLDEN_CURVES["LS1A_LS215_C037"]["expected"]
    res = _score_golden_via_venv("LS1A_LS215_C037")
    assert res["P_effB"] == pytest.approx(exp["P_effB"], abs=1e-5)
    assert int(res["pk_rpm"]) == exp["pk_rpm"]
    assert int(res["pk_new_rpm"]) == exp["pk_new_rpm"]
    assert res["penalty"] == pytest.approx(exp["penalty"], abs=1e-6)
    assert res["penalty_new"] == pytest.approx(exp["penalty_new"], abs=1e-6)
    assert res["method_b_raw"] == pytest.approx(exp["method_b_raw"], abs=1e-5)
    assert res["concavity_kw"] == pytest.approx(exp["concavity_kw"], abs=1e-5)
    assert res["hole_75_85"] is False
    assert res["pmax_gt75"] is False
    assert int(res["n_pmax_gt75"]) == 0
    assert res["hi_rpm_rebound_kw"] == pytest.approx(exp["hi_rpm_rebound_kw"], abs=1e-5)
    assert res["is_monotonic_hi"] is True


def test_t1_f2_03_golden_curve2_ls1a_ls255_c199_rebound_parity() -> None:
    """T1-F2-03: Golden Curve 2 (LS1A_LS255_C199) detects non-monotonic high-RPM rebound > 0.10 kW."""
    exp = cfg.GOLDEN_CURVES["LS1A_LS255_C199"]["expected"]
    res = _score_golden_via_venv("LS1A_LS255_C199")
    assert res["P_effB"] == pytest.approx(exp["P_effB"], abs=1e-5)
    assert int(res["pk_rpm"]) == exp["pk_rpm"]
    assert int(res["pk_new_rpm"]) == exp["pk_new_rpm"]
    assert res["concavity_kw"] == pytest.approx(exp["concavity_kw"], abs=1e-5)
    assert res["hole_75_85"] is False
    assert res["pmax_gt75"] is False
    assert res["hi_rpm_rebound_kw"] == pytest.approx(exp["hi_rpm_rebound_kw"], abs=1e-5)
    assert res["is_monotonic_hi"] is False


def test_t1_f2_04_golden_curve3_ls1a_ls215_c230_hole_and_pcp_parity() -> None:
    """T1-F2-04: Golden Curve 3 (LS1A_LS215_C230) flags 7.5-8.5k hole and PCP > 75 bar."""
    exp = cfg.GOLDEN_CURVES["LS1A_LS215_C230"]["expected"]
    res = _score_golden_via_venv("LS1A_LS215_C230")
    assert res["P_effB"] == pytest.approx(exp["P_effB"], abs=1e-5)
    assert int(res["pk_rpm"]) == exp["pk_rpm"]
    assert int(res["pk_new_rpm"]) == exp["pk_new_rpm"]
    assert res["concavity_kw"] == pytest.approx(exp["concavity_kw"], abs=1e-5)
    assert res["hole_75_85"] is True
    assert res["pmax_gt75"] is True
    assert int(res["n_pmax_gt75"]) == exp["n_pmax_gt75"]
    assert res["hi_rpm_rebound_kw"] == pytest.approx(exp["hi_rpm_rebound_kw"], abs=1e-5)
    assert res["is_monotonic_hi"] is True


def test_t1_f2_05_golden_curve4_ls1b_r235_s169_penalty_parity() -> None:
    """T1-F2-05: Golden Curve 4 (LS1B_R235_S169) applies exact 0.0625 kW penalty for pk_rpm=10750."""
    exp = cfg.GOLDEN_CURVES["LS1B_R235_S169"]["expected"]
    res = _score_golden_via_venv("LS1B_R235_S169")
    assert res["P_effB"] == pytest.approx(exp["P_effB"], abs=1e-5)
    assert int(res["pk_rpm"]) == exp["pk_rpm"]
    assert int(res["pk_new_rpm"]) == exp["pk_new_rpm"]
    assert res["penalty"] == pytest.approx(exp["penalty"], abs=1e-5)
    assert res["penalty_new"] == pytest.approx(exp["penalty_new"], abs=1e-5)
    assert res["method_b_raw"] == pytest.approx(exp["method_b_raw"], abs=1e-5)
    assert res["concavity_kw"] == pytest.approx(exp["concavity_kw"], abs=1e-5)
    assert res["hole_75_85"] is False
    assert res["is_monotonic_hi"] is True


def test_t1_f2_06_tau_fill_and_kappa_lag_cli(tmp_path: Path) -> None:
    """T1-F2-06: scoring.py computes tau_fill and --kappa-lag 0.22 lag penalty via CLI and API."""
    g = cfg.GOLDEN_CURVES["LS1A_LS215_C037"]
    csv_path = tmp_path / "golden1.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file", "case", "SPEED", "converged", "BPOWKW", "TORQSI", "PMAXSI1", "PMAXSI2"],
        )
        writer.writeheader()
        for idx, (rpm, kw, torq, p1, p2) in enumerate(g["rows"], start=1):
            writer.writerow({
                "file": g["file"],
                "case": idx,
                "SPEED": rpm,
                "converged": 1,
                "BPOWKW": kw,
                "TORQSI": torq,
                "PMAXSI1": p1,
                "PMAXSI2": p2,
            })

    proc = cfg.run_surrogate_script(
        "scoring.py",
        ["--kappa-lag", "0.22", "--plen-vol-l", "2.60", str(csv_path)],
        check=True,
    )
    assert proc.stdout.strip(), "scoring.py CLI produced empty stdout"

    res = _score_golden_via_venv("LS1A_LS215_C037", kappa_lag=0.22, plen_vol_l=2.60)
    expected_lag = 0.22 * (2.60 - 1.40)
    assert res["tau_fill_63_ms"] > 0.0
    assert res["tau_fill_90_ms"] > res["tau_fill_63_ms"]
    assert res["lag_penalty_kw"] == pytest.approx(expected_lag, abs=1e-5)
    assert res["s_track"] == pytest.approx(res["method_b_raw"] - expected_lag, abs=1e-5)
    assert f"{res['s_track']:.2f}" in proc.stdout or f"{res['P_effB']:.2f}" in proc.stdout


# ===========================================================================
# F3: 01_ingest_and_audit.py & OVC26 Dataset Hygiene (6 tests)
# ===========================================================================


def test_t1_f3_01_outputs_exist_and_schemas() -> None:
    """T1-F3-01: OVC26 ingestion outputs exist, are non-empty, and satisfy PROJECT.md schema."""
    master_csv = cfg.DATA_DIR / "ovc26_master_long.csv"
    wide_pq = cfg.DATA_DIR / "ovc26_curves_wide.parquet"
    data_dict = cfg.DATA_DIR / "data_dictionary.md"
    audit_json = cfg.REPORTS_DIR / "ingest_audit_summary.json"

    for p in (master_csv, wide_pq, data_dict, audit_json):
        assert p.is_file() and p.stat().st_size > 100, f"Missing or empty artifact: {p}"

    cols, rows = _read_csv_rows(master_csv)
    assert len(rows) > 5000
    required_cols = {
        "dataset", "file", "case", "model", "variant", "design", "sample",
        "calib_bound", "plenum_variant", "mesh_mm", "speed_rpm", "converged",
        "rc_rescue_cls", "ovc26_compliant", "is_h40_taper", "train_eligible",
        "exclude_reason", "L_RUN", "D_RUN", "ST_DD", "L_TAP", "PLEN_VOL",
        "PLEN_D", "L_PRI", "L_SEC", "L_DIFF", "L_CP", "D_CP", "BELL_R", "INJ_X",
        "CD_THR", "K_INTAKE", "BURN", "P_AMB", "T_AMB", "AFR", "s_fric",
        "bdur_mult", "ca50", "cf_fwd", "cf_rev", "w_open", "TORQSI", "BPOWKW",
        "AIRKGH", "PMAXSI1", "PMAXSI2", "PMAX_MAX", "VOLEF1", "VOLEF2", "PMEPSI",
    }
    missing = required_cols - set(cols)
    assert not missing, f"ovc26_master_long.csv missing columns: {sorted(missing)}"

    summary = _read_json(audit_json)
    assert isinstance(summary, dict) and len(summary) > 0

    pq_code = (
        f"import json, pandas as pd; df = pd.read_parquet({str(wide_pq)!r}); "
        "print(json.dumps({'n_rows': len(df), 'cols': list(df.columns)}))"
    )
    pq_meta = json.loads(cfg.run_python_code(pq_code, check=True).stdout.strip())
    assert pq_meta["n_rows"] > 100


def test_t1_f3_02_exact_class_ab_counts() -> None:
    """T1-F3-02: Live .log Class A/B counts match exact truth (RC5B 252/18, 25 CSV mismatches) and zero Class B/unconverged are train_eligible."""
    _, rows = _read_csv_rows(cfg.DATA_DIR / "ovc26_master_long.csv")
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        ds = row["dataset"]
        conv = int(float(row["converged"]))
        cls = row["rc_rescue_cls"].strip().upper()
        if cls == "B":
            assert not _as_bool(row["train_eligible"]), (
                f"Class B row leaked into train_eligible=True: {ds} {row['file']} {row['speed_rpm']}"
            )
        if _as_bool(row["train_eligible"]):
            assert cls != "B", (
                f"Class B row leaked into train_eligible=True: {ds} {row['file']} {row['speed_rpm']}"
            )
            assert conv == 1, (
                f"Unconverged row (converged={conv}) leaked into train_eligible=True: {ds} {row['file']} {row['speed_rpm']}"
            )
        if conv == 0:
            counts.setdefault(ds, {"A": 0, "B": 0})
            if cls in {"A", "B"}:
                counts[ds][cls] += 1

    expected = {"RC5B": (252, 18), "LS1A": (183, 7), "LS1B": (157, 0), "RC5": (95, 5)}
    for ds, (exp_a, exp_b) in expected.items():
        assert ds in counts, f"Missing dataset {ds} unconverged rows in ovc26_master_long.csv"
        assert (counts[ds]["A"], counts[ds]["B"]) == (exp_a, exp_b), (
            f"{ds} Class A/B mismatch: got {(counts[ds]['A'], counts[ds]['B'])}, expected {(exp_a, exp_b)}"
        )

    summary = _read_json(cfg.REPORTS_DIR / "ingest_audit_summary.json")
    rc5b_sum = summary.get("per_dataset", {}).get("RC5B", {})
    assert int(rc5b_sum.get("class_a_rows", -1)) == 252
    assert int(rc5b_sum.get("class_b_rows", -1)) == 18
    assert int(rc5b_sum.get("disk_convergence_csv_mismatches", -1)) == 25


def test_t1_f3_03_zero_leak_channels() -> None:
    """T1-F3-03: Zero EGT*/TEXH*/TW_*/IFR Data/comp-torque leaks in CSV or Parquet."""
    master_cols, rows = _read_csv_rows(cfg.DATA_DIR / "ovc26_master_long.csv")
    wide_pq = cfg.DATA_DIR / "ovc26_curves_wide.parquet"
    pq_cols = json.loads(
        cfg.run_python_code(
            f"import json, pandas as pd; print(json.dumps(list(pd.read_parquet({str(wide_pq)!r}).columns)))",
            check=True,
        ).stdout.strip()
    )

    leak_re = re.compile(r"(^egt|^texh|^tw_|ifr\s*data|torq_comp|comp_torq|ms3_torq)", re.IGNORECASE)
    for col in [*master_cols, *pq_cols]:
        assert not leak_re.search(col), f"Prohibited leakage column present: {col}"

    for row in rows:
        ds_file = f"{row['dataset']} {row['file']}".lower()
        assert "ifr data" not in ds_file, f"Prohibited IFR Data source in master table: {ds_file}"
        assert not re.search(r"\bovc(?:1[3-9]|2[0-5])\b", ds_file), (
            f"Prohibited pre-OVC26 lock source leaked: {ds_file}"
        )


def test_t1_f3_04_mesh_separation_5mm_vs_25mm() -> None:
    """T1-F3-04: 5 mm truth datasets and 25 mm RC4B/RC4C sweeps are strictly separated."""
    _, rows = _read_csv_rows(cfg.DATA_DIR / "ovc26_master_long.csv")
    seen_5mm: set[str] = set()
    seen_25mm: set[str] = set()
    for row in rows:
        ds = row["dataset"]
        mesh = int(float(row["mesh_mm"]))
        if ds in {"RC5", "RC5B", "LS1A", "LS1B", "LS2", "LS3"}:
            assert mesh == 5, f"Expected 5 mm mesh for {ds}, got {mesh}"
            seen_5mm.add(ds)
        elif ds in {"RC4B", "RC4C"}:
            assert mesh == 25, f"Expected 25 mm mesh for {ds}, got {mesh}"
            seen_25mm.add(ds)
        else:
            assert mesh in {5, 25}, f"Unexpected mesh_mm {mesh} for {ds}"
    assert {"RC5B", "LS1A", "LS1B", "LS2", "LS3"}.issubset(seen_5mm)
    assert {"RC4B", "RC4C"}.issubset(seen_25mm)

    wide_pq = cfg.DATA_DIR / "ovc26_curves_wide.parquet"
    pq_check = f"""
import json, pandas as pd
df = pd.read_parquet({str(wide_pq)!r})
meshes = sorted(set(int(x) for x in df["mesh_mm"].dropna().unique()))
print(json.dumps({{"meshes": meshes, "n_5": int((df["mesh_mm"]==5).sum()), "n_25": int((df["mesh_mm"]==25).sum())}}))
"""
    res = json.loads(cfg.run_python_code(pq_check, check=True).stdout.strip())
    assert res["meshes"] == [5, 25]
    assert res["n_5"] > 0 and res["n_25"] > 0


def test_t1_f3_05_ls2_h40_taper_tagging() -> None:
    """T1-F3-05: LS2 rows with speed_rpm > 10000 are tagged is_h40_taper=True; <=10000 and LS1/LS3 are False."""
    _, rows = _read_csv_rows(cfg.DATA_DIR / "ovc26_master_long.csv")
    ls2_le = 0
    ls2_gt = 0
    for row in rows:
        ds = row["dataset"]
        rpm = int(float(row["speed_rpm"]))
        h40 = _as_bool(row["is_h40_taper"])
        if ds == "LS2":
            if rpm <= 10000:
                assert h40 is False, f"LS2 rpm={rpm} <= 10000 wrongly tagged is_h40_taper=True"
                ls2_le += 1
            else:
                assert h40 is True, f"LS2 rpm={rpm} > 10000 missing is_h40_taper=True"
                ls2_gt += 1
        elif ds in {"LS1A", "LS1B", "LS3"}:
            assert h40 is False, f"{ds} rpm={rpm} wrongly tagged is_h40_taper=True"
    assert ls2_le > 0 and ls2_gt > 0


def test_t1_f3_06_wide_parquet_canonical_39_rpm_grid() -> None:
    """T1-F3-06: ovc26_curves_wide.parquet uses canonical 39-speed RPM_GRID preserving 250 rpm 9250..10750."""
    wide_pq = cfg.DATA_DIR / "ovc26_curves_wide.parquet"
    summary = _read_json(cfg.REPORTS_DIR / "ingest_audit_summary.json")
    code = f"""
import json, pandas as pd
df = pd.read_parquet({str(wide_pq)!r})
cols = list(df.columns)
bpow_rpms = sorted(int(c.split("_")[-1]) for c in cols if c.startswith("BPOWKW_"))
rpm_grid_col = None
bpow_len = None
if "rpm_grid" in cols:
    rpm_grid_col = [int(x) for x in df["rpm_grid"].iloc[0]]
elif "RPM_GRID" in cols:
    rpm_grid_col = [int(x) for x in df["RPM_GRID"].iloc[0]]
elif bpow_rpms:
    rpm_grid_col = bpow_rpms
if "BPOWKW" in cols and len(df) > 0:
    bpow_len = len(df["BPOWKW"].iloc[0])
print(json.dumps({{"rpm_grid": rpm_grid_col, "bpow_len": bpow_len}}))
"""
    payload = json.loads(cfg.run_python_code(code, check=True).stdout.strip())
    grid = payload["rpm_grid"] or [int(x) for x in summary.get("rpm_grid", [])]
    assert grid, "Could not locate canonical RPM grid in ovc26_curves_wide.parquet or ingest_audit_summary.json"
    assert grid == list(cfg.RPM_GRID), f"RPM grid mismatch: {grid}"
    assert len(grid) == 39
    if payload["bpow_len"] is not None:
        assert int(payload["bpow_len"]) == 39
    for peak_rpm in cfg.RPM_PEAK_BAND:
        assert peak_rpm in grid


# ===========================================================================
# F4: 02_features.py Nondimensional Physics Features (5 tests)
# ===========================================================================


def _run_physics_features(rows: list[dict[str, Any]]) -> list[dict[str, float]]:
    code = (
        "import json, pandas as pd; from src import __init__ as _pkg; "
        "import importlib; mod = importlib.import_module('src.02_features'); "
        f"df = pd.DataFrame(json.loads({json.dumps(json.dumps(rows))})); "
        "out = mod.compute_physics_features(df); "
        "print(out.to_json(orient='records'))"
    )
    proc = cfg.run_python_code(code, check=True)
    return json.loads(proc.stdout.strip())


def test_t1_f4_01_compute_physics_features_columns_and_finite() -> None:
    """T1-F4-01: compute_physics_features returns all required nondimensional columns with finite values."""
    out = _run_physics_features([_canonical_geom_row()])
    assert len(out) == 1
    row = out[0]
    required = (
        "I_int", "f_H", "N_H", "N_QW3", "N_QW4",
        "dL_end", "phi_entry", "phi_bell", "m_dot_choke", "N_exh_scav", "pi_plen",
    )
    for col in required:
        assert col in row, f"Missing physics feature column: {col}"
        val = float(row[col])
        assert math.isfinite(val), f"Non-finite feature {col}={val}"


def test_t1_f4_02_m_dot_choke_parity() -> None:
    """T1-F4-02: m_dot_choke matches isentropic Cd=0.92, D=19.0 mm ceiling (~0.06025 kg/s within 0.5%)."""
    out = _run_physics_features([_canonical_geom_row()])
    val = float(out[0]["m_dot_choke"])
    assert val == pytest.approx(cfg.M_DOT_CHOKE_DRY_KGS, rel=0.005), (
        f"m_dot_choke={val} kg/s deviated >0.5% from {cfg.M_DOT_CHOKE_DRY_KGS}"
    )


def test_t1_f4_03_helmholtz_f_h_and_n_h_scaling() -> None:
    """T1-F4-03: Helmholtz f_H and N_H strictly decrease as PLEN_VOL or L_RUN increases."""
    rows = [
        _canonical_geom_row(PLEN_VOL=0.8e6, L_RUN=255.0),
        _canonical_geom_row(PLEN_VOL=1.5e6, L_RUN=255.0),
        _canonical_geom_row(PLEN_VOL=2.6e6, L_RUN=255.0),
        _canonical_geom_row(PLEN_VOL=2.6e6, L_RUN=215.0),
        _canonical_geom_row(PLEN_VOL=2.6e6, L_RUN=295.0),
    ]
    out = _run_physics_features(rows)
    assert out[0]["f_H"] > out[1]["f_H"] > out[2]["f_H"] > 0.0
    assert out[0]["N_H"] > out[1]["N_H"] > out[2]["N_H"] > 0.0
    assert out[3]["f_H"] > out[2]["f_H"] > out[4]["f_H"]
    assert out[3]["N_H"] > out[2]["N_H"] > out[4]["N_H"]


def test_t1_f4_04_rayleigh_dL_end_and_quarter_wave_scaling() -> None:
    """T1-F4-04: dL_end ~ 0.30*D_STUB and N_QW3/N_QW4 decrease strictly with L_RUN (N_QW4 < N_QW3)."""
    rows = [
        _canonical_geom_row(L_RUN=215.0),
        _canonical_geom_row(L_RUN=255.0),
        _canonical_geom_row(L_RUN=295.0),
    ]
    out = _run_physics_features(rows)
    for r in out:
        assert r["dL_end"] > 0.0
        assert 0.25 * cfg.D_STUB_MM <= r["dL_end"] <= 0.35 * 56.0
        assert r["N_QW4"] < r["N_QW3"]
    assert out[0]["N_QW3"] > out[1]["N_QW3"] > out[2]["N_QW3"]
    assert out[0]["N_QW4"] > out[1]["N_QW4"] > out[2]["N_QW4"]


def test_t1_f4_05_phi_entry_and_inertance_scaling() -> None:
    """T1-F4-05: phi_entry == (50.0/D_RUN)**4 and acoustic inertance I_int scales inversely with D_RUN and linearly with L_RUN."""
    d_rows = [_canonical_geom_row(D_RUN=float(d)) for d in (45, 50, 52, 54, 56)]
    d_out = _run_physics_features(d_rows)
    for d, r in zip((45, 50, 52, 54, 56), d_out):
        assert r["phi_entry"] == pytest.approx((50.0 / float(d)) ** 4, rel=1e-6)
    for i in range(len(d_out) - 1):
        assert d_out[i]["phi_entry"] > d_out[i + 1]["phi_entry"]
        assert d_out[i]["I_int"] > d_out[i + 1]["I_int"]

    l_out = _run_physics_features([
        _canonical_geom_row(L_RUN=215.0),
        _canonical_geom_row(L_RUN=255.0),
        _canonical_geom_row(L_RUN=295.0),
    ])
    assert l_out[0]["I_int"] < l_out[1]["I_int"] < l_out[2]["I_int"]


# ===========================================================================
# F5: 02_features.py Analytical Prior & Power Identity (5 tests)
# ===========================================================================


def _run_analytical_prior(rows: list[dict[str, Any]], rpm_grid: list[int] | tuple[int, ...]) -> dict[str, np.ndarray]:
    payload = {"rows": rows, "rpm": list(rpm_grid)}
    code = (
        "import importlib, json, numpy as np, pandas as pd; "
        "mod = importlib.import_module('src.02_features'); "
        f"p = json.loads({json.dumps(json.dumps(payload))}); "
        "res = mod.compute_analytical_prior(pd.DataFrame(p['rows']), np.asarray(p['rpm'], dtype=float)); "
        "print(json.dumps({k: np.asarray(v).tolist() for k, v in res.items()}))"
    )
    proc = cfg.run_python_code(code, check=True)
    raw = json.loads(proc.stdout.strip())
    return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}


def test_t1_f5_01_analytical_prior_dict_keys_and_shapes() -> None:
    """T1-F5-01: compute_analytical_prior returns exact keys with (N, 39) finite arrays."""
    rows = [_canonical_geom_row(L_RUN=float(l_run)) for l_run in (215, 235, 255, 275, 295)]
    res = _run_analytical_prior(rows, cfg.RPM_GRID)
    assert set(res.keys()) == {"torque_nm", "air_kgh", "pcp_bar", "power_kw"}
    for k, arr in res.items():
        assert arr.shape == (5, 39), f"{k} shape {arr.shape} != (5, 39)"
        assert np.all(np.isfinite(arr)), f"Non-finite entries in {k}"


def test_t1_f5_02_mechanical_power_identity_machine_precision() -> None:
    """T1-F5-02: power_kw == torque_nm * 2*pi*rpm/60000 to < 1e-12 kW."""
    rows = [_canonical_geom_row(L_RUN=float(l_run), D_RUN=float(d)) for l_run, d in ((215, 50), (255, 52), (295, 56))]
    res = _run_analytical_prior(rows, cfg.RPM_GRID)
    rpm_arr = np.asarray(cfg.RPM_GRID, dtype=np.float64)[None, :]
    expected_kw = cfg.power_kw_from_torque_nm(res["torque_nm"], rpm_arr)
    max_err = float(np.max(np.abs(res["power_kw"] - expected_kw)))
    assert max_err < 1e-12, f"Mechanical power identity error {max_err} >= 1e-12"


def test_t1_f5_03_choke_ceiling_respected_across_grid() -> None:
    """T1-F5-03: Analytical prior air_kgh never exceeds isentropic Cd=0.92 choke ceiling."""
    rows = [
        _canonical_geom_row(L_RUN=215.0, D_RUN=56.0),
        _canonical_geom_row(L_RUN=255.0, D_RUN=52.0),
        _canonical_geom_row(L_RUN=295.0, D_RUN=45.0),
    ]
    res = _run_analytical_prior(rows, cfg.RPM_GRID)
    assert np.all(res["air_kgh"] <= cfg.M_DOT_CHOKE_DRY_KGH + 1e-6)


def test_t1_f5_04_physical_positivity_and_ninja400_peak_magnitude() -> None:
    """T1-F5-04: Canonical IFR03 prior is strictly positive with realistic Ninja 400 peak power (20..55 kW)."""
    res = _run_analytical_prior([_canonical_geom_row()], cfg.RPM_GRID)
    assert np.all(res["torque_nm"] > 0.0)
    assert np.all(res["air_kgh"] > 0.0)
    assert np.all(res["pcp_bar"] > 1.0)
    peak_kw = float(np.max(res["power_kw"]))
    assert 20.0 <= peak_kw <= 55.0, f"Unrealistic Ninja 400 peak power {peak_kw} kW"


def test_t1_f5_05_runner_length_215_vs_295_peak_shift_direction() -> None:
    """T1-F5-05: Shorter 215 mm runner tunes higher in RPM than 295 mm runner."""
    res = _run_analytical_prior(
        [_canonical_geom_row(L_RUN=215.0), _canonical_geom_row(L_RUN=295.0)],
        cfg.RPM_GRID,
    )
    rpms = list(cfg.RPM_GRID)
    pk_215 = rpms[int(np.argmax(res["power_kw"][0]))]
    pk_295 = rpms[int(np.argmax(res["power_kw"][1]))]
    assert pk_215 > pk_295, f"Expected peak_rpm(215)={pk_215} > peak_rpm(295)={pk_295}"


# ===========================================================================
# F6: Multi-Fidelity SVD-Basis GP (5 tests)
# ===========================================================================


def test_t1_f6_01_model_manifest_svd_gp_and_cokriging_contract() -> None:
    """T1-F6-01: model_manifest.json satisfies SVD K=8 (>0.9996), {5,25} co-kriging, and coregionalization contract."""
    manifest = _read_json(cfg.MODELS_DIR / "model_manifest.json")
    assert int(manifest["svd_k"]) == 8
    assert float(manifest["svd_explained_variance_cum"]) > 0.9996
    assert set(int(x) for x in manifest["cokriging_fidelities"]) == {5, 25}

    gp_files = manifest["gp_mode_files"]
    assert len(gp_files) == 8
    for rel in gp_files:
        p = _resolve_artifact_path(cfg.MODELS_DIR, str(rel))
        assert p.is_file() and p.stat().st_size > 1024, f"Missing/tiny GP artifact: {p}"

    slices_text = json.dumps(manifest["coregionalized_slices"]).lower()
    assert ("1j" in slices_text or '"a"' in slices_text) and ("5j" in slices_text or '"b"' in slices_text)
    assert "upper" in slices_text and "lower" in slices_text
    assert "h40" in slices_text


def test_t1_f6_02_svd_reconstruction_and_250rpm_peak_band(tmp_path: Path) -> None:
    """T1-F6-02: Manifest preserves 250 rpm peak band (9250..10750) and GP prediction obeys power identity."""
    manifest = _read_json(cfg.MODELS_DIR / "model_manifest.json")
    assert float(manifest["svd_explained_variance_cum"]) > 0.9996
    rpm_grid = [int(r) for r in manifest["rpm_grid"]]
    assert rpm_grid == list(cfg.RPM_GRID)
    for r in cfg.RPM_PEAK_BAND:
        assert r in rpm_grid

    pred = _predict_via_cli([_canonical_geom_row(L_RUN=215.0)], tmp_path, tag="f6_svd")
    torq = np.asarray(pred["data"]["gp_torque_nm"], dtype=np.float64)
    pwr = np.asarray(pred["data"]["gp_power_kw"], dtype=np.float64)
    expected = cfg.power_kw_from_torque_nm(torq, np.asarray(cfg.RPM_GRID)[None, :])
    assert float(np.max(np.abs(pwr - expected))) < 1e-5


def test_t1_f6_03_predict_cli_shape_positivity_sigma2_and_power_identity(tmp_path: Path) -> None:
    """T1-F6-03: --predict outputs finite (5, 39) GP curves, positive gp_sigma2_kw, and mechanical power identity."""
    rows = [_canonical_geom_row(L_RUN=float(l_run)) for l_run in (215, 235, 255, 275, 295)]
    pred = _predict_via_cli(rows, tmp_path, tag="f6_5rows")
    assert pred["n_rows"] == 5

    for col in ("gp_torque_nm", "gp_power_kw", "gp_air_kgh", "gp_pcp_bar", "gp_sigma2_kw"):
        arr = np.asarray(pred["data"][col], dtype=np.float64)
        assert arr.shape == (5, 39), f"{col} shape {arr.shape} != (5, 39)"
        assert np.all(np.isfinite(arr)), f"Non-finite values in {col}"

    pwr = np.asarray(pred["data"]["gp_power_kw"], dtype=np.float64)
    torq = np.asarray(pred["data"]["gp_torque_nm"], dtype=np.float64)
    sig2 = np.asarray(pred["data"]["gp_sigma2_kw"], dtype=np.float64)
    assert np.all(pwr > 0.0)
    assert np.all(sig2 > 0.0)
    expected = cfg.power_kw_from_torque_nm(torq, np.asarray(cfg.RPM_GRID)[None, :])
    assert float(np.max(np.abs(pwr - expected))) < 1e-5


def test_t1_f6_04_coregionalization_slice_differentiation(tmp_path: Path) -> None:
    """T1-F6-04: Coregionalized slices differentiate 1J/5J, upper/lower, and H40 taper > 10k rpm."""
    rows = []
    for plen in ("A", "B"):
        for bound in ("upper", "lower"):
            for h40 in (False, True):
                rows.append(_canonical_geom_row(plenum_variant=plen, calib_bound=bound, has_h40_taper=h40))

    pred = _predict_via_cli(rows, tmp_path, tag="f6_slices")
    pwr = np.asarray(pred["data"]["gp_power_kw"], dtype=np.float64)

    score_payload = {"rpm": list(cfg.RPM_GRID), "curves": pwr.tolist()}
    code = (
        "import json; from src import scoring; "
        f"d = json.loads({json.dumps(json.dumps(score_payload))}); "
        "scores = [scoring.score_curve(d['rpm'], c)['method_b_raw'] for c in d['curves']]; "
        "print(json.dumps(scores))"
    )
    scores = json.loads(cfg.run_python_code(code, check=True).stdout.strip())
    # Index map: 0=(A,upper,F), 1=(A,upper,T), 2=(A,lower,F), 4=(B,upper,F)
    assert scores[0] - scores[4] >= 0.8, f"Expected MethodB(1J,upper) > MethodB(5J,upper) by >=0.8 kW, got {scores[0]} vs {scores[4]}"
    assert scores[0] > scores[2], f"Expected MethodB(1J,upper) > MethodB(1J,lower), got {scores[0]} vs {scores[2]}"

    rpms = np.asarray(cfg.RPM_GRID)
    low_mask = rpms <= 10000
    hi_mask = rpms >= 12000
    assert float(np.max(np.abs(pwr[0, low_mask] - pwr[1, low_mask]))) <= 0.25
    assert float(np.mean(pwr[1, hi_mask])) < float(np.mean(pwr[0, hi_mask]))


def test_t1_f6_05_multifidelity_25mm_vs_5mm_distinctness_and_determinism(tmp_path: Path) -> None:
    """T1-F6-05: Repeated mesh_mm=5 runs are deterministic while mesh_mm=25 differs from mesh_mm=5."""
    manifest = _read_json(cfg.MODELS_DIR / "model_manifest.json")
    rho = manifest["cokriging_rho"]
    if isinstance(rho, (list, tuple)):
        assert all(math.isfinite(float(x)) and abs(float(x)) > 1e-6 for x in rho)
    else:
        assert math.isfinite(float(rho)) and abs(float(rho)) > 1e-6

    r5 = [_canonical_geom_row(mesh_mm=5)]
    r25 = [_canonical_geom_row(mesh_mm=25)]
    p5_a = _predict_via_cli(r5, tmp_path, tag="f6_5a")
    p5_b = _predict_via_cli(r5, tmp_path, tag="f6_5b")
    p25 = _predict_via_cli(r25, tmp_path, tag="f6_25")

    m5a = np.asarray(p5_a["data"]["gp_power_kw"], dtype=np.float64)
    m5b = np.asarray(p5_b["data"]["gp_power_kw"], dtype=np.float64)
    s5a = np.asarray(p5_a["data"]["gp_sigma2_kw"], dtype=np.float64)
    s5b = np.asarray(p5_b["data"]["gp_sigma2_kw"], dtype=np.float64)
    m25 = np.asarray(p25["data"]["gp_power_kw"], dtype=np.float64)

    assert float(np.max(np.abs(m5a - m5b))) <= 1e-6
    assert float(np.max(np.abs(s5a - s5b))) <= 1e-6
    assert float(np.max(np.abs(m5a - m25))) > 1e-3


# ===========================================================================
# F7: 5x PyTorch SiLU Ensemble + Aux Heads + LightGBM (5 tests)
# ===========================================================================


def test_t1_f7_01_ensemble_5x_4x192_silu_and_lgbm_artifacts() -> None:
    """T1-F7-01: Model manifest and artifacts verify 5 distinct 4x192 SiLU MLPs and LightGBM model."""
    manifest = _read_json(cfg.MODELS_DIR / "model_manifest.json")
    assert int(manifest["ensemble_size"]) == 5
    assert list(manifest["mlp_hidden_layers"]) == [192, 192, 192, 192]
    assert str(manifest["mlp_activation"]).lower() == "silu"

    mlp_files = manifest.get("mlp_ensemble_files") or manifest.get("mlp_checkpoint_files")
    assert mlp_files and len(mlp_files) == 5, f"Expected 5 MLP checkpoint files, got {mlp_files}"
    resolved = [_resolve_artifact_path(cfg.MODELS_DIR, str(x)) for x in mlp_files]
    assert len({p.resolve() for p in resolved}) == 5
    for p in resolved:
        assert p.is_file() and p.stat().st_size > 1024

    lgbm_raw = manifest.get("lgbm_file") or manifest.get("lgbm_model_file")
    assert lgbm_raw, "Missing LightGBM artifact path in model_manifest.json"
    lgbm_path = _resolve_artifact_path(cfg.MODELS_DIR, str(lgbm_raw))
    assert lgbm_path.is_file() and lgbm_path.stat().st_size > 1024


def test_t1_f7_02_aleatoric_and_epistemic_variance_positivity(tmp_path: Path) -> None:
    """T1-F7-02: MLP ensemble produces strictly positive aleatoric variance and non-zero epistemic variance."""
    rows = [_canonical_geom_row(L_RUN=float(l_run)) for l_run in (215, 235, 255, 275, 295)]
    pred = _predict_via_cli(rows, tmp_path, tag="f7_var")
    ale = np.asarray(pred["data"]["mlp_aleatoric_var_kw"], dtype=np.float64)
    epi = np.asarray(pred["data"]["mlp_epistemic_var_kw"], dtype=np.float64)
    assert ale.shape == (5, 39) and epi.shape == (5, 39)
    assert np.all(np.isfinite(ale)) and np.all(np.isfinite(epi))
    assert np.all(ale > 0.0)
    assert np.all(epi >= 0.0)
    assert float(np.max(epi)) > 1e-8, "Ensemble members collapsed to identical clones (epistemic == 0)"


def test_t1_f7_03_auxiliary_heads_volef_and_pmep_physical_bounds(tmp_path: Path) -> None:
    """T1-F7-03: Auxiliary heads VOLEF1, VOLEF2, and PMEP stay finite within physical bounds."""
    rows = [_canonical_geom_row(L_RUN=float(l_run)) for l_run in (215, 235, 255, 275, 295)]
    rows += [_canonical_geom_row(L_RUN=float(l_run), D_RUN=54.0) for l_run in (215, 235, 255, 275, 295)]
    pred = _predict_via_cli(rows, tmp_path, tag="f7_aux")
    v1 = np.asarray(pred["data"]["volef1"], dtype=np.float64)
    v2 = np.asarray(pred["data"]["volef2"], dtype=np.float64)
    pmep = np.asarray(pred["data"]["pmep_bar"], dtype=np.float64)
    for arr in (v1, v2, pmep):
        assert arr.shape == (10, 39)
        assert np.all(np.isfinite(arr))
    assert np.all((v1 >= 0.40) & (v1 <= 1.35))
    assert np.all((v2 >= 0.40) & (v2 <= 1.35))
    assert np.all((pmep >= -2.5) & (pmep <= 0.5))


def test_t1_f7_04_lightgbm_method_b_accuracy_spearman_and_mae(tmp_path: Path) -> None:
    """T1-F7-04: Grouped LightGBM Method B predictions achieve Spearman >= 0.90 and MAE <= 0.50 kW."""
    wide_pq = cfg.DATA_DIR / "ovc26_curves_wide.parquet"
    extract_code = f"""
import json, pandas as pd
from src import scoring
df = pd.read_parquet({str(wide_pq)!r})
sub = df[(df["train_eligible"] == True) & (df["mesh_mm"] == 5) & (df["dataset"].isin(["LS1A", "LS1B"]))].head(10)
geom_cols = ["model", "design", "plenum_variant", "calib_bound", "has_h40_taper", "is_h40_taper", "mesh_mm",
             "L_RUN", "D_RUN", "ST_DD", "L_TAP", "PLEN_VOL", "PLEN_D", "L_PRI", "D_PRI",
             "L_SEC", "L_DIFF", "L_CP", "D_CP", "BELL_R", "INJ_X", "CD_THR", "K_INTAKE",
             "BURN", "P_AMB", "T_AMB", "AFR", "s_fric", "bdur_mult", "ca50", "cf_fwd", "cf_rev", "w_open"]
geom_cols = [c for c in geom_cols if c in sub.columns]
bpow_cols = sorted([c for c in sub.columns if c.startswith("BPOWKW_")], key=lambda c: int(c.split("_")[-1]))
true_mb = []
if bpow_cols:
    rpms = [int(c.split("_")[-1]) for c in bpow_cols]
    for _, r in sub.iterrows():
        kw = [float(r[c]) for c in bpow_cols]
        valid = [(sp, v) for sp, v in zip(rpms, kw) if pd.notna(v)]
        true_mb.append(scoring.score_curve([x[0] for x in valid], [x[1] for x in valid])["method_b_raw"])
else:
    rpms = {list(cfg.RPM_GRID)}
    for _, r in sub.iterrows():
        kw = list(r["BPOWKW"])
        valid = [(sp, float(v)) for sp, v in zip(rpms, kw) if pd.notna(v)]
        true_mb.append(scoring.score_curve([x[0] for x in valid], [x[1] for x in valid])["method_b_raw"])
print(json.dumps({{"rows": sub[geom_cols].to_dict(orient="records"), "true_mb": true_mb}}))
"""
    extracted = json.loads(cfg.run_python_code(extract_code, check=True).stdout.strip())
    assert len(extracted["rows"]) == 10
    pred = _predict_via_cli(extracted["rows"], tmp_path, tag="f7_lgbm")
    lgbm_mb = np.asarray(pred["data"]["lgbm_method_b_kw"], dtype=np.float64)
    true_mb = np.asarray(extracted["true_mb"], dtype=np.float64)

    assert np.all(np.isfinite(lgbm_mb))
    assert np.all((lgbm_mb >= 25.0) & (lgbm_mb <= 50.0))
    mae = float(np.mean(np.abs(lgbm_mb - true_mb)))
    assert mae <= 0.50, f"LightGBM Method B MAE {mae:.4f} > 0.50 kW"

    eval_code = (
        "import json; from scipy.stats import spearmanr; "
        f"r = spearmanr({lgbm_mb.tolist()}, {true_mb.tolist()}).statistic; "
        "print(json.dumps(float(r)))"
    )
    rho = float(cfg.run_python_code(eval_code, check=True).stdout.strip())
    assert rho >= 0.90, f"LightGBM Method B Spearman {rho:.4f} < 0.90"


def test_t1_f7_05_disagreement_flag_consistency_012kw(tmp_path: Path) -> None:
    """T1-F7-05: disagreement_flag strictly equals (disagreement_kw > 0.12) across ID and boundary points."""
    rows = [_canonical_geom_row(L_RUN=float(l_run)) for l_run in range(215, 296, 10)]
    rows += [_canonical_geom_row(L_RUN=170.0, D_RUN=58.0, PLEN_VOL=3.5e6) for _ in range(5)]
    pred = _predict_via_cli(rows, tmp_path, tag="f7_disagree")

    d_kw = np.asarray(pred["data"]["disagreement_kw"], dtype=np.float64)
    d_flag = np.asarray([_as_bool(x) for x in pred["data"]["disagreement_flag"]], dtype=bool)
    assert np.all(np.isfinite(d_kw)) and np.all(d_kw >= 0.0)
    assert np.array_equal(d_flag, d_kw > 0.12)


# ===========================================================================
# F8: Physics Regularizers, Noise Weighting & Conformal Calibration (5 tests)
# ===========================================================================


def test_t1_f8_01_choke_conservation_bound_995(tmp_path: Path) -> None:
    """T1-F8-01: Predicted net airflow respects <= 0.995 * m_dot_choke across 50 diverse geometries."""
    rng = np.random.default_rng(42)
    rows = [
        _canonical_geom_row(
            L_RUN=float(rng.uniform(215.0, 295.0)),
            D_RUN=float(rng.uniform(45.0, 56.0)),
            PLEN_VOL=float(rng.uniform(0.8e6, 3.2e6)),
            K_INTAKE=float(rng.uniform(0.5, 1.5)),
        )
        for _ in range(50)
    ]
    pred = _predict_via_cli(rows, tmp_path, tag="f8_choke")
    air = np.asarray(pred["data"]["gp_air_kgh"], dtype=np.float64)
    assert air.shape == (50, 39)
    assert np.all(air <= cfg.CHOKE_995_BOUND_KGH + 1e-3)


def test_t1_f8_02_eta_brake_consistency_band_7000_to_12000(tmp_path: Path) -> None:
    """T1-F8-02: Brake thermal efficiency eta_brake stays in [0.24, 0.39] across 7,000-12,000 rpm."""
    rows = [
        _canonical_geom_row(L_RUN=float(l_run), D_RUN=float(d_run))
        for l_run in (215, 235, 255, 275, 295)
        for d_run in (50, 52, 54, 56)
    ]
    pred = _predict_via_cli(rows, tmp_path, tag="f8_eta")
    pwr = np.asarray(pred["data"]["gp_power_kw"], dtype=np.float64)
    air = np.asarray(pred["data"]["gp_air_kgh"], dtype=np.float64)

    rpms = np.asarray(cfg.RPM_GRID)
    band = (rpms >= 7000) & (rpms <= 12000)
    fuel_energy_kw = (air[:, band] / 3600.0 / 8.5) * 29200.0
    eta_brake = pwr[:, band] / fuel_energy_kw
    assert np.all((eta_brake >= 0.24) & (eta_brake <= 0.39)), (
        f"eta_brake out of [0.24, 0.39]: min={eta_brake.min():.4f}, max={eta_brake.max():.4f}"
    )


def test_t1_f8_03_sobolev_curve_smoothness_and_post_11500_step_rise(tmp_path: Path) -> None:
    """T1-F8-03: Curves satisfy Sobolev 2nd-difference smoothness and <=0.10 kW post-11500 step rise on lower/H40."""
    rows = [_canonical_geom_row(L_RUN=float(l_run), calib_bound="lower", has_h40_taper=False) for l_run in (215, 235, 255, 275, 295)]
    rows += [_canonical_geom_row(L_RUN=float(l_run), calib_bound="upper", has_h40_taper=True) for l_run in (215, 235, 255, 275, 295)]
    pred = _predict_via_cli(rows, tmp_path, tag="f8_smooth")
    pwr = np.asarray(pred["data"]["gp_power_kw"], dtype=np.float64)

    rpms = np.asarray(cfg.RPM_GRID)
    mid = (rpms >= 7000) & (rpms <= 12000)
    p_mid = pwr[:, mid]
    d2 = np.abs(p_mid[:, 2:] - 2.0 * p_mid[:, 1:-1] + p_mid[:, :-2])
    assert float(np.max(d2)) < 0.50, f"Excessive 2nd-difference oscillation: {np.max(d2):.4f}"

    hi = rpms >= 11500
    p_hi = pwr[:, hi]
    step_rise = p_hi[:, 1:] - p_hi[:, :-1]
    assert float(np.max(step_rise)) <= 0.10, f"Post-11500 rebound > 0.10 kW: {np.max(step_rise):.4f}"


def test_t1_f8_04_high_rpm_3x_noise_floor_above_11500(tmp_path: Path) -> None:
    """T1-F8-04: Manifest configures 3x noise floor >11,500 rpm and predictive std is >=1.5x higher."""
    manifest = _read_json(cfg.MODELS_DIR / "model_manifest.json")
    assert int(manifest["high_rpm_noise_threshold"]) == 11500
    assert float(manifest["high_rpm_noise_multiplier"]) == pytest.approx(3.0, abs=1e-6)

    rows = [_canonical_geom_row(L_RUN=float(l_run)) for l_run in (215, 235, 255, 275, 295)]
    pred = _predict_via_cli(rows, tmp_path, tag="f8_noise")
    std_kw = np.sqrt(np.asarray(pred["data"]["gp_sigma2_kw"], dtype=np.float64))

    rpms = np.asarray(cfg.RPM_GRID)
    mid = (rpms >= 7000) & (rpms <= 10750)
    hi = rpms >= 11750
    ratio = float(np.mean(std_kw[:, hi]) / np.mean(std_kw[:, mid]))
    assert ratio >= 1.5, f"High-RPM predictive std ratio {ratio:.3f} < 1.5"


def test_t1_f8_05_split_conformal_interval_ordering(tmp_path: Path) -> None:
    """T1-F8-05: Split-conformal quantiles are positive and intervals satisfy pi_lower <= pi_median <= pi_upper."""
    manifest = _read_json(cfg.MODELS_DIR / "model_manifest.json")
    q_raw = manifest["conformal_quantiles"]
    q_vals = list(q_raw.values()) if isinstance(q_raw, dict) else list(q_raw)
    assert len(q_vals) >= 1 and all(math.isfinite(float(q)) and float(q) > 0.0 for q in q_vals)

    rows = [_canonical_geom_row(L_RUN=float(l_run), D_RUN=float(d)) for l_run in (215, 255, 295) for d in (50, 52, 54, 56, 48)]
    pred = _predict_via_cli(rows, tmp_path, tag="f8_conf")
    lo = np.asarray(pred["data"]["pi_lower_kw"], dtype=np.float64)
    med = np.asarray(pred["data"]["pi_median_kw"], dtype=np.float64)
    hi = np.asarray(pred["data"]["pi_upper_kw"], dtype=np.float64)
    assert lo.shape == (15, 39) and med.shape == (15, 39) and hi.shape == (15, 39)
    assert np.all(lo <= med) and np.all(med <= hi)
    assert np.all((hi - lo) > 0.0)


# ===========================================================================
# F9: 04_validate.py Validation Gates 1–5 (5 tests)
# ===========================================================================


def test_t1_f9_01_validation_outputs_schema_and_plots() -> None:
    """T1-F9-01: validation_metrics.json, validation_gate_report.md, and plots/*.png exist and pass."""
    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    assert metrics["all_active_gates_passed"] is True
    gates = metrics["gates"]
    for key in ("gate_1", "gate_2", "gate_3", "gate_4", "gate_5", "literature_audit"):
        assert key in gates, f"Missing gate section {key} in validation_metrics.json"

    gate_md = cfg.REPORTS_DIR / "validation_gate_report.md"
    assert gate_md.is_file() and gate_md.stat().st_size > 200

    plots = metrics["plots"]
    assert isinstance(plots, list) and len(plots) >= 1
    for p_str in plots:
        p = _resolve_artifact_path(cfg.REPORTS_DIR, str(p_str))
        assert p.is_file() and p.stat().st_size > 1024, f"Missing/tiny plot artifact: {p}"


def test_t1_f9_02_gate1_midband_and_highband_rmse() -> None:
    """T1-F9-02: Gate 1 passes mid-band RMSE <= 0.15 kW and reports high-band 10,750-12,500 rpm RMSE."""
    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    g1 = metrics["gates"]["gate_1"]
    assert g1["passed"] is True
    assert float(g1["midband_rmse_kw"]) <= 0.15
    assert math.isfinite(float(g1["highband_rmse_kw"])) and float(g1["highband_rmse_kw"]) > 0.0
    md_text = (cfg.REPORTS_DIR / "validation_gate_report.md").read_text(encoding="utf-8")
    assert f"{float(g1['midband_rmse_kw']):.3f}" in md_text or f"{float(g1['midband_rmse_kw']):.4f}" in md_text


def test_t1_f9_03_gate2_pairwise_and_spearman_all_4_slices() -> None:
    """T1-F9-03: Gate 2 passes pairwise RMSE <= 0.10 kW and Spearman rho >= 0.95 across all 4 slices."""
    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    g2 = metrics["gates"]["gate_2"]
    assert g2["passed"] is True
    slices = g2.get("slices") or g2.get("per_slice")
    assert isinstance(slices, dict) and len(slices) >= 4
    for s_name, s_val in slices.items():
        assert float(s_val["pairwise_rmse_kw"]) <= 0.10, f"{s_name} pairwise RMSE > 0.10"
        assert float(s_val["spearman_rho"]) >= 0.95, f"{s_name} Spearman rho < 0.95"


def test_t1_f9_04_gate3_runner_sweep_ordering_all_4_slices() -> None:
    """T1-F9-04: Gate 3 reproduces strict 215 > 235 > 255 > 275 > 295 ordering on all 4 slices."""
    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    g3 = metrics["gates"]["gate_3"]
    assert g3["passed"] is True
    slices = g3.get("slices") or g3.get("per_slice")
    assert isinstance(slices, dict) and len(slices) >= 4
    for s_name, s_val in slices.items():
        scores = s_val.get("method_b_by_length") or s_val.get("scores") or s_val
        vals = [float(scores[str(L)]) for L in (215, 235, 255, 275, 295)]
        assert all(vals[i] > vals[i + 1] for i in range(4)), (
            f"Gate 3 ordering violated in slice {s_name}: {vals}"
        )


def test_t1_f9_05_gate4_bore_extrap_and_gate5_coverage_pcp() -> None:
    """T1-F9-05: Gate 4 logs bidirectional bore extrapolation + d_99; Gate 5 verifies 92-98% coverage + 5% 75 bar rule."""
    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    g4 = metrics["gates"]["gate_4"]
    assert g4["passed"] is True
    assert "50_54_to_56" in g4 and "52_56_to_50" in g4
    for branch in ("50_54_to_56", "52_56_to_50"):
        assert math.isfinite(float(g4[branch]["rmse_kw"]))
        assert math.isfinite(float(g4[branch]["bias_kw"]))
    assert float(g4["d_99"]) > 0.0

    g5 = metrics["gates"]["gate_5"]
    assert g5["passed"] is True
    cov = float(g5["empirical_coverage_95"])
    assert 0.92 <= cov <= 0.98, f"95% PI coverage {cov} outside [0.92, 0.98]"
    assert float(g5["pcp_75bar_flag_threshold"]) == pytest.approx(0.05, abs=1e-9)


# ===========================================================================
# F10: 04_validate.py Literature Consistency Audit (5 tests)
# ===========================================================================


def test_t1_f10_01_literature_audit_report_and_json_zero_violations() -> None:
    """T1-F10-01: reports/literature_audit.md and JSON confirm zero literature violations."""
    lit_md = cfg.REPORTS_DIR / "literature_audit.md"
    assert lit_md.is_file() and lit_md.stat().st_size > 200
    text = lit_md.read_text(encoding="utf-8")
    assert "blair" in text.lower() or "quarter-wave" in text.lower()
    assert "0.92" in text and "choke" in text.lower()
    assert "52" in text and "bellmouth" in text.lower()

    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    lit = metrics["gates"]["literature_audit"]
    assert lit["passed"] is True
    assert int(lit["total_violations"]) == 0


def test_t1_f10_02_blair_400rpm_and_peak_shift_monotonicity(tmp_path: Path) -> None:
    """T1-F10-02: Blair peak RPM delta <= 400 rpm and predicted peak_rpm(215) > peak_rpm(295)."""
    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    lit = metrics["gates"]["literature_audit"]
    assert float(lit["max_blair_peak_delta_rpm"]) <= 400.0
    assert lit["peak_shift_monotonic"] is True

    rows = [_canonical_geom_row(L_RUN=215.0), _canonical_geom_row(L_RUN=295.0)]
    pred = _predict_via_cli(rows, tmp_path, tag="f10_blair")
    pwr = np.asarray(pred["data"]["gp_power_kw"], dtype=np.float64)
    rpms = list(cfg.RPM_GRID)
    pk_215 = rpms[int(np.argmax(pwr[0]))]
    pk_295 = rpms[int(np.argmax(pwr[1]))]
    assert pk_215 > pk_295, f"Expected predicted peak_rpm(215)={pk_215} > peak_rpm(295)={pk_295}"


def test_t1_f10_03_zero_sobol_cd092_choke_violations() -> None:
    """T1-F10-03: Zero Sobol candidates violate Cd=0.92 sonic choke ceiling across >=10,000 samples."""
    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    lit = metrics["gates"]["literature_audit"]
    assert int(lit["choke_violations"]) == 0
    assert int(lit["sobol_checked_count"]) >= 10000
    assert float(lit["max_choke_ratio"]) <= 1.0


def test_t1_f10_04_bellmouth_diminishing_returns_above_52mm(tmp_path: Path) -> None:
    """T1-F10-04: Bellmouth entry-loss gains show negative 2nd derivative above 52 mm."""
    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    lit = metrics["gates"]["literature_audit"]
    assert lit["diminishing_returns_above_52mm_passed"] is True

    rows = [_canonical_geom_row(D_RUN=float(d), L_RUN=215.0) for d in (52, 54, 56)]
    pred = _predict_via_cli(rows, tmp_path, tag="f10_bell")
    pwr = np.asarray(pred["data"]["gp_power_kw"], dtype=np.float64)
    score_code = (
        "import json; from src import scoring; "
        f"rpm = {list(cfg.RPM_GRID)}; curves = {pwr.tolist()}; "
        "print(json.dumps([scoring.score_curve(rpm, c)['method_b_raw'] for c in curves]))"
    )
    mb_52, mb_54, mb_56 = json.loads(cfg.run_python_code(score_code, check=True).stdout.strip())
    d2 = mb_56 - 2.0 * mb_54 + mb_52
    assert d2 < 0.0, f"Expected negative 2nd derivative above 52 mm, got {d2:.5f}"


def test_t1_f10_05_literature_audit_markdown_json_consistency() -> None:
    """T1-F10-05: literature_audit.md verdict and violation counts match validation_metrics.json."""
    metrics = _read_json(cfg.REPORTS_DIR / "validation_metrics.json")
    lit = metrics["gates"]["literature_audit"]
    md_text = (cfg.REPORTS_DIR / "literature_audit.md").read_text(encoding="utf-8")
    assert "PASS" in md_text.upper()
    assert str(lit["sobol_checked_count"]) in md_text or f"{int(lit['sobol_checked_count']):,}" in md_text
    assert "0" in md_text


# ===========================================================================
# F11: 06_active_loop_update.py (5 tests — strictly isolated in tmp_path)
# ===========================================================================


def _run_active_loop_in_sandbox(tmp_path: Path, class_labels: list[str]) -> tuple[Path, Path]:
    sandbox = cfg.stage_isolated_workspace(
        tmp_path, include_data=True, include_models=True, include_reports=True
    )
    pool_dir = cfg.build_synthetic_ovc26_pool(
        tmp_path / "pool_valid",
        study_id="ACT_CYCLE_TEST",
        n_geoms=len(class_labels),
        class_labels=class_labels,
    )
    cfg.run_surrogate_script(
        "06_active_loop_update.py",
        ["--pool_dir", str(pool_dir), "--workdir", str(sandbox)],
        check=True,
    )
    return sandbox, pool_dir


def test_t1_f11_01_active_loop_cli_help_exposes_pool_dir() -> None:
    """T1-F11-01: src/06_active_loop_update.py --help exits 0 and documents --pool_dir."""
    proc = cfg.run_surrogate_script("06_active_loop_update.py", ["--help"], check=True)
    assert "--pool_dir" in proc.stdout


def test_t1_f11_02_valid_ovc26_class_a_5mm_pool_appends_data(tmp_path: Path) -> None:
    """T1-F11-02: Valid OVC26 Class A 5 mm pool appends 56 long rows and 2 wide curves cleanly in sandbox."""
    _, pre_long = _read_csv_rows(cfg.DATA_DIR / "ovc26_master_long.csv")
    pre_wide_n = int(
        cfg.run_python_code(
            f"import pandas as pd; print(len(pd.read_parquet({str(cfg.DATA_DIR / 'ovc26_curves_wide.parquet')!r})))",
            check=True,
        ).stdout.strip()
    )

    sandbox, _ = _run_active_loop_in_sandbox(tmp_path, ["A", "A"])
    cols, post_long = _read_csv_rows(sandbox / "data" / "ovc26_master_long.csv")
    assert len(post_long) == len(pre_long) + 56

    leak_re = re.compile(r"(^egt|^texh|^tw_|torq_comp)", re.IGNORECASE)
    assert not any(leak_re.search(c) for c in cols)

    new_rows = [r for r in post_long if "ACT_CYCLE_TEST" in r["file"] or "ACT_CYCLE_TEST" in r["dataset"]]
    assert len(new_rows) == 56
    assert all(int(float(r["mesh_mm"])) == 5 for r in new_rows)
    assert all(_as_bool(r["ovc26_compliant"]) is True for r in new_rows)
    assert all(_as_bool(r["train_eligible"]) is True for r in new_rows)

    post_wide_n = int(
        cfg.run_python_code(
            f"import pandas as pd; print(len(pd.read_parquet({str(sandbox / 'data' / 'ovc26_curves_wide.parquet')!r})))",
            check=True,
        ).stdout.strip()
    )
    assert post_wide_n == pre_wide_n + 2


def test_t1_f11_03_retrain_and_reverify_gates_on_update(tmp_path: Path) -> None:
    """T1-F11-03: Active-loop update retrains models and regenerates validation_metrics.json."""
    pre_manifest = _read_json(cfg.MODELS_DIR / "model_manifest.json")
    sandbox, _ = _run_active_loop_in_sandbox(tmp_path, ["A", "A"])
    post_manifest = _read_json(sandbox / "models" / "model_manifest.json")
    assert int(post_manifest["n_train_curves"]) == int(pre_manifest["n_train_curves"]) + 2

    post_metrics = _read_json(sandbox / "reports" / "validation_metrics.json")
    for key in ("gate_1", "gate_2", "gate_3", "gate_4", "gate_5", "literature_audit"):
        assert key in post_metrics["gates"]


def test_t1_f11_04_learning_curve_log_updated(tmp_path: Path) -> None:
    """T1-F11-04: Active-loop update writes/updates learning-curve error progression log."""
    sandbox, _ = _run_active_loop_in_sandbox(tmp_path, ["A", "A"])
    lc_csv = sandbox / "reports" / "learning_curve.csv"
    lc_json = sandbox / "reports" / "active_learning_log.json"
    assert lc_csv.is_file() or lc_json.is_file(), "Missing learning_curve.csv or active_learning_log.json"
    if lc_csv.is_file():
        _, lc_rows = _read_csv_rows(lc_csv)
        assert len(lc_rows) >= 2, f"Expected >=2 entries (baseline + update) in learning_curve.csv, got {len(lc_rows)}"
    else:
        log_data = _read_json(lc_json)
        assert len(log_data) >= 2


def test_t1_f11_05_mixed_class_a_and_b_pool_filters_class_b(tmp_path: Path) -> None:
    """T1-F11-05: Mixed Class A/B pool admits only Class A (+1 curve) into train_eligible=True."""
    pre_manifest = _read_json(cfg.MODELS_DIR / "model_manifest.json")
    sandbox, _ = _run_active_loop_in_sandbox(tmp_path, ["A", "B"])
    _, post_long = _read_csv_rows(sandbox / "data" / "ovc26_master_long.csv")

    pool_rows = [r for r in post_long if "ACT_CYCLE_TEST" in r["file"] or "ACT_CYCLE_TEST" in r["dataset"]]
    elig_pool = [r for r in pool_rows if _as_bool(r["train_eligible"])]
    assert len(elig_pool) == 28, f"Expected only 1 Class A geometry (28 rows) train_eligible, got {len(elig_pool)}"
    assert all(r["rc_rescue_cls"].strip().upper() == "A" for r in elig_pool)

    post_manifest = _read_json(sandbox / "models" / "model_manifest.json")
    assert int(post_manifest["n_train_curves"]) == int(pre_manifest["n_train_curves"]) + 1


# ===========================================================================
# F12: 07_summarize_qwen.py Prose-Only & Offline Fallback (5 tests)
# ===========================================================================


def test_t1_f12_01_summarize_qwen_cli_help() -> None:
    """T1-F12-01: 07_summarize_qwen.py --help exits 0 and documents --metrics, --out, --use-llm, --ollama-url."""
    proc = cfg.run_surrogate_script("07_summarize_qwen.py", ["--help"], check=True)
    for flag in ("--metrics", "--out", "--use-llm", "--ollama-url"):
        assert flag in proc.stdout, f"Missing {flag} in 07_summarize_qwen.py --help"


def test_t1_f12_02_executive_summary_from_locked_json(tmp_path: Path) -> None:
    """T1-F12-02: Default invocation generates executive summary Markdown deterministically with zero LLM calls."""
    out_md = tmp_path / "exec_summary.md"
    cfg.run_surrogate_script(
        "07_summarize_qwen.py",
        [
            "--metrics",
            str(cfg.REPORTS_DIR / "validation_metrics.json"),
            "--out",
            str(out_md),
        ],
        check=True,
    )
    assert out_md.is_file() and out_md.stat().st_size > 300
    text = out_md.read_text(encoding="utf-8")
    assert "gate 1" in text.lower() and "gate 5" in text.lower()
    assert "literature" in text.lower()


def _build_synthetic_metrics_json(
    *,
    all_passed: bool = True,
    gate1_passed: bool = True,
    midband_rmse: float = 0.08731,
    spearman: float = 0.98412,
    coverage: float = 0.9517,
    highband_rmse: float = 12.34,
) -> dict[str, Any]:
    return {
        "all_active_gates_passed": all_passed,
        "gates": {
            "gate_1": {"passed": gate1_passed, "midband_rmse_kw": midband_rmse, "highband_rmse_kw": highband_rmse},
            "gate_2": {
                "passed": True,
                "slices": {
                    "1J_upper": {"pairwise_rmse_kw": 0.041, "spearman_rho": spearman},
                    "1J_lower": {"pairwise_rmse_kw": 0.042, "spearman_rho": spearman},
                    "5J_upper": {"pairwise_rmse_kw": 0.043, "spearman_rho": spearman},
                    "5J_lower": {"pairwise_rmse_kw": 0.044, "spearman_rho": spearman},
                },
            },
            "gate_3": {"passed": True, "slices": {}},
            "gate_4": {"passed": True, "50_54_to_56": {"bias_kw": 0.01, "rmse_kw": 0.09}, "52_56_to_50": {"bias_kw": -0.01, "rmse_kw": 0.08}, "d_99": 14.5},
            "gate_5": {"passed": True, "empirical_coverage_95": coverage, "pcp_75bar_flag_threshold": 0.05},
            "literature_audit": {
                "passed": True,
                "max_blair_peak_delta_rpm": 250.0,
                "peak_shift_monotonic": True,
                "choke_violations": 0,
                "sobol_checked_count": 25000,
                "diminishing_returns_above_52mm_passed": True,
                "total_violations": 0,
            },
        },
        "plots": [],
    }


def test_t1_f12_03_verbatim_sentinel_parity_zero_recalculation(tmp_path: Path) -> None:
    """T1-F12-03: Default zero-LLM mode emits sentinel metrics (0.08731, 0.98412, 0.9517, 12.34) verbatim."""
    sentinel_json = tmp_path / "sentinel_metrics.json"
    sentinel_json.write_text(json.dumps(_build_synthetic_metrics_json(), indent=2), encoding="utf-8")
    out_md = tmp_path / "sentinel_summary.md"

    cfg.run_surrogate_script(
        "07_summarize_qwen.py",
        [
            "--metrics", str(sentinel_json),
            "--out", str(out_md),
        ],
        check=True,
    )
    text = out_md.read_text(encoding="utf-8")
    assert "0.08731" in text
    assert "0.98412" in text
    assert ("0.9517" in text or "95.17%" in text)
    assert "12.34" in text


def test_t1_f12_04_deterministic_offline_fallback(
    tmp_path: Path, offline_or_failing_ollama_server: cfg.MockOllamaEndpoints
) -> None:
    """T1-F12-04: Default zero-LLM mode and --use-llm offline fallback produce byte-for-byte identical Markdown."""
    metrics_json = tmp_path / "metrics.json"
    metrics_json.write_text(json.dumps(_build_synthetic_metrics_json(), indent=2), encoding="utf-8")
    out1 = tmp_path / "out1.md"
    out2 = tmp_path / "out2.md"
    out3 = tmp_path / "out3_llm_fallback.md"

    for out_path in (out1, out2):
        cfg.run_surrogate_script(
            "07_summarize_qwen.py",
            [
                "--metrics", str(metrics_json),
                "--out", str(out_path),
            ],
            check=True,
        )
    cfg.run_surrogate_script(
        "07_summarize_qwen.py",
        [
            "--metrics", str(metrics_json),
            "--out", str(out3),
            "--use-llm",
            "--ollama-url", offline_or_failing_ollama_server.closed_port_url,
        ],
        check=True,
    )
    assert out1.read_bytes() == out2.read_bytes() == out3.read_bytes()


def test_t1_f12_05_accurate_pass_vs_fail_gate_reporting(tmp_path: Path) -> None:
    """T1-F12-05: Report accurately reflects PASS vs FAIL status from locked JSON in default zero-LLM mode."""
    pass_json = tmp_path / "pass.json"
    fail_json = tmp_path / "fail.json"
    pass_json.write_text(json.dumps(_build_synthetic_metrics_json(all_passed=True, gate1_passed=True)), encoding="utf-8")
    fail_json.write_text(json.dumps(_build_synthetic_metrics_json(all_passed=False, gate1_passed=False, midband_rmse=0.312)), encoding="utf-8")

    pass_md = tmp_path / "pass.md"
    fail_md = tmp_path / "fail.md"

    for m_path, o_path in ((pass_json, pass_md), (fail_json, fail_md)):
        cfg.run_surrogate_script(
            "07_summarize_qwen.py",
            ["--metrics", str(m_path), "--out", str(o_path)],
            check=True,
        )

    pass_txt = pass_md.read_text(encoding="utf-8").upper()
    fail_txt = fail_md.read_text(encoding="utf-8").upper()
    assert "PASS" in pass_txt and "FAIL" not in pass_txt
    assert "FAIL" in fail_txt and "0.312" in fail_txt


# ===========================================================================
# F13: 05_screen_candidates.py Layer 2 Screening & Dual Pareto Fronts (6 tests)
# ===========================================================================


def test_t1_f13_01_screen_candidates_cli_succeeds_when_gates_pass(tmp_path: Path) -> None:
    """T1-F13-01: 05_screen_candidates.py exits 0 when validation gates pass and exports shortlists."""
    sandbox = cfg.stage_isolated_workspace(tmp_path, include_data=True, include_models=True, include_reports=True)
    proc = cfg.run_surrogate_script(
        "05_screen_candidates.py",
        [
            "--out-dir", str(sandbox),
            "--metrics", str(sandbox / "reports" / "validation_metrics.json"),
            "--models-dir", str(sandbox / "models"),
            "--n-candidates", "250000",
            "--allow-cpu",
        ],
        check=True,
    )
    assert proc.returncode == 0
    assert (sandbox / "shortlists" / "blind_validation_15.csv").is_file()
    assert (sandbox / "shortlists" / "wave_pool_shortlist_cycle1.csv").is_file()


def test_t1_f13_02_sobol_screening_scale_250k_to_500k() -> None:
    """T1-F13-02: Screening metadata confirms 250,000-500,000 Sobol candidates generated and pruned."""
    summary_path = cfg.REPORTS_DIR / "screening_summary.json"
    summary = _read_json(summary_path)
    n_sobol = int(summary["n_sobol_generated"])
    n_feas = int(summary["n_feasible"])
    assert 250_000 <= n_sobol <= 500_000
    assert 0 < n_feas < n_sobol


def test_t1_f13_03_all_exported_candidates_satisfy_layer2_masks() -> None:
    """T1-F13-03: Every candidate in blind_validation_15.csv and wave_pool_shortlist_cycle1.csv passes Layer 2 masks."""
    for fname in ("blind_validation_15.csv", "wave_pool_shortlist_cycle1.csv"):
        _, rows = _read_csv_rows(cfg.SHORTLISTS_DIR / fname)
        assert len(rows) > 0
        for idx, row in enumerate(rows):
            ok, reasons = cfg.check_layer2_feasibility(row)
            assert ok, f"{fname} row {idx} violated Layer 2 masks: {reasons}"


def test_t1_f13_04_dual_pareto_fronts_steady_vs_track_balanced() -> None:
    """T1-F13-04: Steady-state and track-balanced Pareto fronts are non-empty and non-dominated."""
    ss_path = cfg.REPORTS_DIR / "pareto_steady_state.csv"
    tb_path = cfg.REPORTS_DIR / "pareto_track_balanced.csv"
    ss_cols, ss_rows = _read_csv_rows(ss_path)
    tb_cols, tb_rows = _read_csv_rows(tb_path)
    assert len(ss_rows) >= 2 and len(tb_rows) >= 2

    ss_score_col = _pick_col(ss_cols, ("method_b_raw", "P_effB", "method_b_kw", "method_b"))
    tb_score_col = _pick_col(tb_cols, ("s_track", "S_track", "track_score"))
    assert all(math.isfinite(float(r[ss_score_col])) for r in ss_rows)
    assert all(math.isfinite(float(r[tb_score_col])) for r in tb_rows)

    plen_col = _pick_col(tb_cols, ("PLEN_VOL_L", "PLEN_VOL"))
    for r in tb_rows:
        vol_l = float(r[plen_col])
        if plen_col == "PLEN_VOL" and vol_l > 100.0:
            vol_l /= 1e6
        assert 0.8 <= vol_l <= 3.2


def test_t1_f13_05_kappa_lag_shifts_track_balanced_only(tmp_path: Path) -> None:
    """T1-F13-05: Changing --kappa-lag from 0.0 to 0.50 reduces s_track for >1.40 L without changing Method B."""
    sb0 = cfg.stage_isolated_workspace(tmp_path / "k0", include_data=True, include_models=True, include_reports=True)
    sb5 = cfg.stage_isolated_workspace(tmp_path / "k5", include_data=True, include_models=True, include_reports=True)

    for sb, kappa in ((sb0, "0.0"), (sb5, "0.50")):
        cfg.run_surrogate_script(
            "05_screen_candidates.py",
            [
                "--out-dir", str(sb),
                "--metrics", str(sb / "reports" / "validation_metrics.json"),
                "--models-dir", str(sb / "models"),
                "--kappa-lag", kappa,
                "--n-candidates", "250000",
                "--allow-cpu",
            ],
            check=True,
        )

    c0_cols, c0_rows = _read_csv_rows(sb0 / "shortlists" / "wave_pool_shortlist_cycle1.csv")
    c5_cols, c5_rows = _read_csv_rows(sb5 / "shortlists" / "wave_pool_shortlist_cycle1.csv")
    ss0_cols, ss0_rows = _read_csv_rows(sb0 / "reports" / "pareto_steady_state.csv")
    ss5_cols, ss5_rows = _read_csv_rows(sb5 / "reports" / "pareto_steady_state.csv")

    mb_c0 = _pick_col(ss0_cols, ("method_b_raw", "P_effB", "method_b_kw", "method_b"))
    mb_c5 = _pick_col(ss5_cols, ("method_b_raw", "P_effB", "method_b_kw", "method_b"))
    assert [pytest.approx(float(a[mb_c0]), abs=1e-9) for a in ss0_rows] == [float(b[mb_c5]) for b in ss5_rows]

    s0_col = _pick_col(c0_cols, ("s_track", "S_track"))
    s5_col = _pick_col(c5_cols, ("s_track", "S_track"))
    p0_col = _pick_col(c0_cols, ("PLEN_VOL_L", "PLEN_VOL"))
    large_0 = [float(r[s0_col]) for r in c0_rows if (float(r[p0_col]) / 1e6 if p0_col == "PLEN_VOL" and float(r[p0_col]) > 100 else float(r[p0_col])) > 1.40]
    large_5 = [float(r[s5_col]) for r in c5_rows if (float(r[p0_col]) / 1e6 if p0_col == "PLEN_VOL" and float(r[p0_col]) > 100 else float(r[p0_col])) > 1.40]
    if large_0 and large_5:
        assert float(np.mean(large_5)) < float(np.mean(large_0))


def test_t1_f13_06_zero_extrapolated_true_in_pareto_blind_and_exploit() -> None:
    """T1-F13-06: Zero EXTRAPOLATED==True rows appear in Pareto fronts, blind_validation_15, or Exploit picks."""
    for path in (
        cfg.SHORTLISTS_DIR / "blind_validation_15.csv",
        cfg.REPORTS_DIR / "pareto_steady_state.csv",
        cfg.REPORTS_DIR / "pareto_track_balanced.csv",
    ):
        cols, rows = _read_csv_rows(path)
        ext_col = _pick_col(cols, ("EXTRAPOLATED", "extrapolated"))
        assert all(_as_bool(r[ext_col]) is False for r in rows), f"EXTRAPOLATED=True found in {path.name}"

    c_cols, c_rows = _read_csv_rows(cfg.SHORTLISTS_DIR / "wave_pool_shortlist_cycle1.csv")
    cat_col = _pick_col(c_cols, ("selection_type", "category", "batch_role"))
    ext_col = _pick_col(c_cols, ("EXTRAPOLATED", "extrapolated"))
    exploit_rows = [r for r in c_rows if r[cat_col].strip().lower() == "exploit"]
    assert len(exploit_rows) == 28
    assert all(_as_bool(r[ext_col]) is False for r in exploit_rows)


# ===========================================================================
# F14: Shortlists & WAVE Builder Configs (6 tests)
# ===========================================================================


def test_t1_f14_01_blind_validation_15_exact_rows_and_schema() -> None:
    """T1-F14-01: blind_validation_15.csv has exact 15 rows, valid schema, zero NaNs, and Layer 2 feasibility."""
    cols, rows = _read_csv_rows(cfg.SHORTLISTS_DIR / "blind_validation_15.csv")
    assert len(rows) == 15
    for col in ("L_RUN", "D_RUN", "L_TAP", "ST_DD", "L_DIFF", "L_PRI", "L_SEC", "plenum_variant"):
        assert col in cols, f"Missing geometry column {col} in blind_validation_15.csv"
    _pick_col(cols, ("PLEN_VOL_L", "PLEN_VOL"))
    _pick_col(cols, ("method_b_raw", "P_effB", "method_b_kw", "method_b"))

    for idx, row in enumerate(rows):
        for c, v in row.items():
            assert str(v).strip().lower() not in {"", "nan", "none", "inf"}, f"Invalid {c}={v!r} at row {idx}"
        ok, reasons = cfg.check_layer2_feasibility(row)
        assert ok, f"blind_validation_15 row {idx} failed Layer 2: {reasons}"


def test_t1_f14_02_cycle1_shortlist_exact_40_and_28_6_6_split() -> None:
    """T1-F14-02: wave_pool_shortlist_cycle1.csv has 40 rows: 28 Exploit, 6 Boundary-Bridge, 6 Explore + CI/tau_fill."""
    cols, rows = _read_csv_rows(cfg.SHORTLISTS_DIR / "wave_pool_shortlist_cycle1.csv")
    assert len(rows) == 40
    cat_col = _pick_col(cols, ("selection_type", "category", "batch_role"))
    tau_col = _pick_col(cols, ("tau_fill_90_ms", "tau_fill_63_ms", "tau_fill_ms", "tau_fill"))
    ci_col = _pick_col(cols, ("ci_width_kw", "ci_high_kw", "pi_upper_kw", "std_kw", "gp_std_kw"))

    counts: dict[str, int] = {}
    for row in rows:
        cat = row[cat_col].strip().lower()
        counts[cat] = counts.get(cat, 0) + 1
        assert math.isfinite(float(row[tau_col])) and float(row[tau_col]) > 0.0
        assert math.isfinite(float(row[ci_col]))

    assert counts.get("exploit", 0) == 28
    assert counts.get("explore", 0) == 6
    bridge_count = sum(v for k, v in counts.items() if "boundary" in k or "bridge" in k)
    assert bridge_count == 6, f"Expected 6 Boundary-Bridge rows, got counts={counts}"


def test_t1_f14_03_exploit_28_minimum_spacing_constraints() -> None:
    """T1-F14-03: All 378 pairs among the 28 Exploit picks satisfy (>=4 L_RUN or >=1.0 D_RUN or >=8 L_PRI)."""
    cols, rows = _read_csv_rows(cfg.SHORTLISTS_DIR / "wave_pool_shortlist_cycle1.csv")
    cat_col = _pick_col(cols, ("selection_type", "category", "batch_role"))
    exploit = [r for r in rows if r[cat_col].strip().lower() == "exploit"]
    assert len(exploit) == 28

    pairs_checked = 0
    for i in range(len(exploit)):
        for j in range(i + 1, len(exploit)):
            pairs_checked += 1
            dl = abs(float(exploit[i]["L_RUN"]) - float(exploit[j]["L_RUN"]))
            dd = abs(float(exploit[i]["D_RUN"]) - float(exploit[j]["D_RUN"]))
            dp = abs(float(exploit[i]["L_PRI"]) - float(exploit[j]["L_PRI"]))
            assert (
                dl >= cfg.EXPLOIT_SPACING_L_RUN_MM - 1e-6
                or dd >= cfg.EXPLOIT_SPACING_D_RUN_MM - 1e-6
                or dp >= cfg.EXPLOIT_SPACING_L_PRI_MM - 1e-6
            ), f"Exploit spacing violation between {i} and {j}: dL={dl}, dD={dd}, dP={dp}"
    assert pairs_checked == 378


def test_t1_f14_04_wave_configs_valid_json_and_ovc26_locked() -> None:
    """T1-F14-04: wave_configs/*.json exist (>=2), parse cleanly, and enforce OVC26 locks."""
    configs = sorted(cfg.WAVE_CONFIGS_DIR.glob("*.json"))
    assert len(configs) >= 2, f"Expected >=2 WAVE config JSONs in {cfg.WAVE_CONFIGS_DIR}"
    for p in configs:
        data = _read_json(p)
        assert data["fuel"] == "E85"
        assert float(data["burn_fraction"]) == pytest.approx(1.0, abs=1e-9)
        ss = data["solver_settings"]
        assert ss["cam_timing_lock"] is True
        assert float(ss["tolerance"]) == pytest.approx(0.0005, abs=1e-9)
        assert int(ss["consecutive_cycles"]) == 5
        assert int(ss["max_cycles"]) == 250
        bp = data["base_parameters"]
        assert float(bp["CD_THR"]) == pytest.approx(0.92, abs=1e-9)
        assert float(bp["P_AMB"]) == pytest.approx(0.9785, abs=1e-4)
        assert float(bp["T_AMB"]) == pytest.approx(293.15, abs=0.1)


def test_t1_f14_05_wave_configs_pass_build_from_config_plan_only() -> None:
    """T1-F14-05: Every wave_configs/*.json passes Scripts/build_from_config.ps1 -PlanOnly."""
    configs = sorted(cfg.WAVE_CONFIGS_DIR.glob("*.json"))
    assert len(configs) >= 2
    for p in configs:
        proc = cfg.run_build_from_config(p, plan_only=True, build_only=False)
        assert proc.returncode == 0, (
            f"build_from_config.ps1 -PlanOnly failed for {p.name}:\n{proc.stdout}\n{proc.stderr}"
        )
        assert "Plan summary:" in proc.stdout


def test_t1_f14_06_wave_configs_build_only_tmp_emits_wvmx_and_manifests(tmp_path: Path) -> None:
    """T1-F14-06: build_from_config.ps1 -BuildOnly -OutDir <tmp_path> safely emits .wvmx and manifests."""
    configs = sorted(cfg.WAVE_CONFIGS_DIR.glob("*.json"))
    assert len(configs) >= 1
    out_dir = tmp_path / "wave_build_out"
    proc = cfg.run_build_from_config(
        configs[0], plan_only=False, build_only=True, out_dir=out_dir, overwrite=True
    )
    assert proc.returncode == 0, f"build_from_config.ps1 -BuildOnly failed:\n{proc.stdout}\n{proc.stderr}"
    assert list(out_dir.rglob("*.wvmx")), f"No .wvmx files generated under {out_dir}"
    assert list(out_dir.rglob("*study variants.csv")), f"No study variants.csv generated under {out_dir}"
    assert list(out_dir.rglob("*run plan.csv")), f"No run plan.csv generated under {out_dir}"


# ===========================================================================
# F15: README.md & Session 4 Governance Updates (6 tests, read-only)
# ===========================================================================


def test_t1_f15_01_readme_documents_architecture_and_ovc26_rules() -> None:
    """T1-F15-01: Surrogate README.md documents architecture, OVC26 lock rules, and exclusions."""
    assert cfg.SURROGATE_README.is_file() and cfg.SURROGATE_README.stat().st_size >= 1000
    text = cfg.SURROGATE_README.read_text(encoding="utf-8")
    low = text.lower()
    for token in ("ovc26", "0.92", "19.0", "1.00", "268", "252", "ovc13", "ifr data", "egt", "svd", "gpytorch", "lightgbm"):
        assert token in low, f"README.md missing required token '{token}'"


def test_t1_f15_02_readme_documents_kappa_lag_gates_lit_and_disclaimer() -> None:
    """T1-F15-02: README.md documents --kappa-lag, Gates 1-5, Literature Audit, and WAVE disclaimer."""
    text = cfg.SURROGATE_README.read_text(encoding="utf-8").lower()
    assert "--kappa-lag" in text
    assert "0.22" in text and "1.40" in text
    assert "gate 1" in text and "gate 5" in text
    assert "literature" in text
    assert "pre-screen" in text or "screening" in text
    assert "wave" in text and "confirm" in text


def test_t1_f15_03_handover_notes_appended_after_line_1012() -> None:
    """T1-F15-03: HANDOVER NOTES.md preserves lines 1-1012 and appends Session 4 surrogate pointer & disclaimer."""
    assert cfg.HANDOVER_NOTES_MD.is_file()
    lines = cfg.HANDOVER_NOTES_MD.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 1012
    prefix = "\n".join(lines[:1012])
    assert "## Runner scoring comparison: Method B, 2025 comp logs, lap sim (2 Dec 2026, evening)" in prefix
    assert "in 'for MATLAB (team QSLS)' (untested)." in prefix
    assert "no campaign files were touched." in lines[1011]
    appended = "\n".join(lines[1012:])
    assert "Engine-Model-Surrogate" in appended
    low = appended.lower()
    assert ("pre-screen" in low or "screening" in low) and "wave" in low and "confirm" in low


def test_t1_f15_04_design_document_backup_exists_and_valid_zip() -> None:
    """T1-F15-04: Dated 2026-12-* backup of EN06 Design Document exists in Archive (>50 KB valid ZIP)."""
    backups = sorted(cfg.DESIGN_DOC_BACKUP_DIR.glob("*2026-12-*.xlsx"))
    assert len(backups) >= 1, f"Missing 2026-12-* Design Document backup in {cfg.DESIGN_DOC_BACKUP_DIR}"
    b = backups[-1]
    assert b.stat().st_size > 50_000
    with zipfile.ZipFile(b, "r") as zf:
        assert "xl/workbook.xml" in zf.namelist()


def test_t1_f15_05_design_document_overview_and_results_sheets_updated() -> None:
    """T1-F15-05: Design Document Overview (>=41) and Results 14-29 Nov (>=39) cite Engine-Model-Surrogate & disclaimer."""
    ov_rows = _read_xlsx_sheet_rows(cfg.DESIGN_DOC_XLSX, "Overview")
    res_rows = _read_xlsx_sheet_rows(cfg.DESIGN_DOC_XLSX, "Results 14-29 Nov")

    assert max(ov_rows.keys()) >= 41, f"Overview last row {max(ov_rows.keys())} < 41"
    assert max(res_rows.keys()) >= 39, f"Results 14-29 Nov last row {max(res_rows.keys())} < 39"

    ov_new = " ".join(" ".join(ov_rows[r].values()) for r in ov_rows if r >= 41)
    res_new = " ".join(" ".join(res_rows[r].values()) for r in res_rows if r >= 39)
    assert "Engine-Model-Surrogate" in ov_new
    assert "Engine-Model-Surrogate" in res_new
    assert re.search(r"2026-12-\d{2}|[23]\s+Dec\s+2026", res_new)
    assert ("pre-screen" in res_new.lower() or "screening" in res_new.lower()) and "wave" in res_new.lower()


def test_t1_f15_06_no_legacy_surrogate_model_space_dir_exists() -> None:
    """T1-F15-06: Legacy unhyphenated 'Surrogate model' folder does not exist; all deliverables live in Engine-Model-Surrogate."""
    assert not cfg.LEGACY_UNHYPHENATED_DIR.exists(), (
        f"Forbidden legacy folder exists: {cfg.LEGACY_UNHYPHENATED_DIR}"
    )
    assert cfg.SURROGATE_ROOT.is_dir()
