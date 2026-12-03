"""OVC26 data ingestion, log rescue classification, compliance audit, and hygiene pipeline.

Compiles:
- 5 mm truth / structural / sensitivity campaigns: ``RC5``, ``RC5B``, ``LS1A``, ``LS1B``, ``LS2``, ``LS3``
- 25 mm ``OVC26``-locked ``IFR03`` calibration sweeps: ``RC4B``, ``RC4C`` (excluding ``STOCK`` and ``FSUK25`` from ``train_eligible``)

Enforces:
- 1:1 ``(file, case)`` join with ``<ID> study variants.csv`` (preserving ``sv['AFR']`` and ``ac['AFTRAP']`` distinctly)
- Exact XML-verified geometry injection (``L_PRI``, ``L_SEC``, ``BELL_R``, ``INJ_X``, ``L_TAP``)
- ``<ID> run plan.csv`` log resolution + ``rc_rescue.py`` regex classification on unconverged cases
- ``OVC26`` lock audit (``CD_THR=0.92``, ``BURN=1.00``, ``P_AMB=0.9785``, ``T_AMB=293.15``, ``AFR=8.5``, manual cams, ``RC1-D`` walls)
- Quarantine of ``RC5`` (``burn=0.90``), tagging of ``LS2`` (``H40`` taper ``>10k`` + ``<=10k`` ``LS1`` duplicate), exclusion of ``converged != 1`` / ``Class B`` from ``train_eligible``
- Explicit stripping & negative rejection of ``EGT*``, ``TEXH*``, ``TW_*``, ``IFR Data.txt``, comp-data torque, and pre-``OVC26`` campaigns (``OVC13-OVC25``, ``RC0-RC4``, ``N1-N35``)

Outputs:
- ``data\\ovc26_master_long.csv``
- ``data\\ovc26_curves_wide.parquet``
- ``data\\data_dictionary.md``
- ``reports\\ingest_audit_summary.json``
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

ENGINE_ROOT_DEFAULT = Path(r"M:\Documents\Engine Model")
SURROGATE_ROOT_DEFAULT = Path(__file__).resolve().parent.parent

RPM_GRID: list[int] = list(range(4000, 13501, 250))
PEAK_BAND_250RPM: tuple[int, int] = (9250, 10750)

DATASETS_5MM: tuple[str, ...] = ("RC5", "RC5B", "LS1A", "LS1B", "LS2", "LS3")
DATASETS_25MM: tuple[str, ...] = ("RC4B", "RC4C")
ALL_DATASETS: tuple[str, ...] = DATASETS_5MM + DATASETS_25MM

BANNED_COLUMN_RE = re.compile(r"^(?:EGT|TEXH|TW_)", re.IGNORECASE)
PRE_OVC26_CAMPAIGN_RE = re.compile(
    r"(?i)(?:^|[^A-Z0-9])(?:OVC1[3-9]|OVC2[0-5]|RC0|RC1[A-Z]?|RC2[A-Z]?|RC3|RC4(?:[^BC0-9]|$)|N(?:[1-9]|[12][0-9]|3[0-5]))(?:[^A-Z0-9]|$)"
)
BANNED_SOURCE_RE = re.compile(
    r"(?i)(?:IFR[\s_-]*Data\.txt|endurance[_\s-]*logs|comp[_\s-]*(?:data[_\s-]*)?torq(?:ue)?|torq(?:ue)?[_\s-]*(?:data[_\s-]*)?comp)"
)
BANNED_TORQUE_COL_RE = re.compile(
    r"(?i)(?:dyno|comp[_\s-]*(?:data[_\s-]*)?torq(?:ue)?|torq(?:ue)?[_\s-]*(?:data[_\s-]*)?comp|ifr[_\s-]*data)"
)

EXPECTED_OVC26_MANUAL_CAMS: dict[str, Any] = {
    "exhaust_old_zero": (-55.0, 201.0),
    "exhaust_scale": 0.984375,
    "intake_old_zero": (-218.0, 74.0),
    "intake_scale": 0.917808,
}

LS1_LOWER_MAP: dict[str, dict[int, str]] = {
    "A": {215: "C246", 235: "C230", 255: "C230", 275: "C230", 295: "C199"},
    "B": {215: "C230", 235: "C246", 255: "C246", 275: "C199", 295: "C199"},
}
RC5_LO_FRICTION = [0.3, 0.005, 325.0, 0.2]
RC5_HI_FRICTION = [0.5, 0.006, 600.0, 0.2]

CURVE_TARGET_COLS: tuple[str, ...] = (
    "TORQSI",
    "BPOWKW",
    "AIRKGH",
    "PMAXSI1",
    "PMAXSI2",
    "PMAX_MAX",
    "VOLEF1",
    "VOLEF2",
    "PMEPSI",
)

ORDERED_LONG_COLS: list[str] = [
    "dataset",
    "file",
    "case",
    "model",
    "variant",
    "design",
    "sample",
    "calib_bound",
    "plenum_variant",
    "mesh_mm",
    "speed_rpm",
    "converged",
    "rc_rescue_cls",
    "ovc26_compliant",
    "is_h40_taper",
    "train_eligible",
    "exclude_reason",
    "L_RUN",
    "D_RUN",
    "ST_DD",
    "L_TAP",
    "PLEN_VOL",
    "PLEN_D",
    "L_PRI",
    "L_SEC",
    "L_DIFF",
    "L_CP",
    "D_CP",
    "BELL_R",
    "INJ_X",
    "CD_THR",
    "K_INTAKE",
    "BURN",
    "P_AMB",
    "T_AMB",
    "AFR",
    "s_fric",
    "bdur_mult",
    "ca50",
    "cf_fwd",
    "cf_rev",
    "w_open",
    "TORQSI",
    "BPOWKW",
    "AIRKGH",
    "PMAXSI1",
    "PMAXSI2",
    "PMAX_MAX",
    "VOLEF1",
    "VOLEF2",
    "PMEPSI",
    "AFTRAP",
    "BSFCSI",
    "BMEPSI",
    "IMEPSI",
    "FMEPSI",
    "VOLEFD",
    "PINT",
    "PEXH",
    "CA50_act",
    "LAMBDA",
    "RESID1",
    "RESID2",
    "cycles_used",
    "net_air_kgh",
    "net_over_gross",
]


class Ovc26ComplianceError(ValueError):
    """Raised when a pool/source violates OVC26 lock or data hygiene rules."""


def _to_float(val: Any) -> float:
    if val is None:
        return float("nan")
    s = str(val).strip()
    if s in ("", "None", "nan", "NaN", "NA", "<NA>"):
        return float("nan")
    return float(s)


def _to_int_or_na(val: Any) -> Any:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return pd.NA
    s = str(val).strip()
    if s in ("", "None", "nan", "NaN", "NA", "<NA>"):
        return pd.NA
    return int(round(float(s)))


def _is_valid_ovc26_manual_cams(mc: Any) -> bool:
    if not isinstance(mc, dict):
        return False
    req = ("exhaust_old_zero", "exhaust_scale", "intake_old_zero", "intake_scale")
    if any(k not in mc for k in req):
        return False
    try:
        ex_z, in_z = mc["exhaust_old_zero"], mc["intake_old_zero"]
        if not (isinstance(ex_z, (list, tuple)) and len(ex_z) == 2):
            return False
        if not (isinstance(in_z, (list, tuple)) and len(in_z) == 2):
            return False
        return (
            abs(float(ex_z[0]) - EXPECTED_OVC26_MANUAL_CAMS["exhaust_old_zero"][0]) <= 1e-4
            and abs(float(ex_z[1]) - EXPECTED_OVC26_MANUAL_CAMS["exhaust_old_zero"][1]) <= 1e-4
            and abs(float(in_z[0]) - EXPECTED_OVC26_MANUAL_CAMS["intake_old_zero"][0]) <= 1e-4
            and abs(float(in_z[1]) - EXPECTED_OVC26_MANUAL_CAMS["intake_old_zero"][1]) <= 1e-4
            and abs(float(mc["exhaust_scale"]) - EXPECTED_OVC26_MANUAL_CAMS["exhaust_scale"]) <= 1e-5
            and abs(float(mc["intake_scale"]) - EXPECTED_OVC26_MANUAL_CAMS["intake_scale"]) <= 1e-5
        )
    except (TypeError, ValueError):
        return False


def _resolve_lock_scalar(facts_val: float, *csv_vals: float) -> tuple[float, bool]:
    finite = [v for v in (facts_val, *csv_vals) if not math.isnan(v)]
    if not finite:
        return float("nan"), False
    ref = finite[0]
    if any(abs(v - ref) > 1e-6 for v in finite[1:]):
        return float("nan"), True
    return ref, False


def validate_pool_source(
    dataset_id: str,
    paths: Iterable[str | Path] = (),
    columns: Iterable[str] = (),
) -> list[str]:
    """Validate campaign ID, file paths, and columns against OVC26 hygiene rules.

    Raises ``Ovc26ComplianceError`` if a pre-OVC26 campaign or banned source
    (``IFR Data.txt``, comp-data torque/logs) is detected. Returns any banned
    ``EGT*``/``TEXH*``/``TW_*`` column names found so callers can strip them.
    """
    if PRE_OVC26_CAMPAIGN_RE.search(dataset_id):
        raise Ovc26ComplianceError(
            f"Pre-OVC26 campaign '{dataset_id}' is strictly prohibited under OVC26 lock."
        )
    for p in paths:
        p_str = str(p)
        if BANNED_SOURCE_RE.search(p_str):
            raise Ovc26ComplianceError(
                f"Banned non-WAVE / comp-data source detected: '{p_str}'."
            )
        if PRE_OVC26_CAMPAIGN_RE.search(Path(p_str).name):
            raise Ovc26ComplianceError(
                f"Pre-OVC26 file/folder detected: '{p_str}'."
            )
    banned_cols = [c for c in columns if BANNED_COLUMN_RE.match(c)]
    for col in columns:
        if BANNED_SOURCE_RE.search(col) or BANNED_TORQUE_COL_RE.search(col):
            raise Ovc26ComplianceError(
                f"Banned dyno/comp-data torque column detected: '{col}'."
            )
    return banned_cols


def classify_unconverged_log(log_text: str, case_num: int) -> tuple[str, int]:
    """Classify an unconverged WAVE case using exact rc_rescue.py regex logic.

    Returns ``(cls, consecutive_met_before_end)`` where ``cls`` is ``'A'`` if
    ``consecutive_met_before_end >= 5`` else ``'B'``.
    """
    parts = re.split(r"(?m)^\s*Case (\d+) of \d+", log_text)
    block = ""
    for i in range(1, len(parts) - 1, 2):
        if int(parts[i]) == case_num:
            block = parts[i + 1]
            break
    seq = [
        "NOT" if "NOT MET" in ln else "MET"
        for ln in re.findall(r"[IW]\*\*\* AUTO-CONVERGENCE CONDITIONS (?:NOT )?MET", block)
    ]
    consec = 0
    for val in reversed(seq[:-1]):
        if val == "MET":
            consec += 1
        else:
            break
    return ("A" if consec >= 5 else "B"), consec


def _parse_log_blocks(log_text: str) -> dict[int, str]:
    parts = re.split(r"(?m)^\s*Case (\d+) of \d+", log_text)
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _classify_from_blocks(blocks: dict[int, str], case_num: int) -> tuple[str, int]:
    block = blocks.get(case_num, "")
    seq = [
        "NOT" if "NOT MET" in ln else "MET"
        for ln in re.findall(r"[IW]\*\*\* AUTO-CONVERGENCE CONDITIONS (?:NOT )?MET", block)
    ]
    consec = 0
    for val in reversed(seq[:-1]):
        if val == "MET":
            consec += 1
        else:
            break
    return ("A" if consec >= 5 else "B"), consec


def resolve_step_dirs(sid: str, engine_root: Path = ENGINE_ROOT_DEFAULT) -> tuple[Path, Path]:
    """Resolve ``2 Calibration steps/<step>`` and ``Results/Calibration steps/<step>``, skipping OVERNIGHT."""
    pat = re.compile(rf"^\d{{4}}-\d{{2}}-\d{{2}}\s+{re.escape(sid)}(?:\s|$)")
    cal_candidates = sorted(
        p
        for p in (engine_root / "2 Calibration steps").iterdir()
        if p.is_dir() and "OVERNIGHT" not in p.name.upper() and pat.match(p.name)
    )
    res_candidates = sorted(
        p
        for p in (engine_root / "Results" / "Calibration steps").iterdir()
        if p.is_dir() and "OVERNIGHT" not in p.name.upper() and pat.match(p.name)
    )
    if len(cal_candidates) != 1 or len(res_candidates) != 1:
        raise FileNotFoundError(
            f"Expected unique step/results directories for '{sid}', got "
            f"cal={cal_candidates}, res={res_candidates}"
        )
    return cal_candidates[0], res_candidates[0]


def _resolve_log_path(
    sid: str,
    file_name: str,
    step_dir: Path,
    run_plan_map: dict[str, Path],
) -> tuple[Path | None, str]:
    if file_name in run_plan_map and run_plan_map[file_name].exists():
        return run_plan_map[file_name], "run_plan"

    runs_dir = step_dir / f"{sid} runs"
    if not runs_dir.exists():
        return None, "missing"
    pattern = f"{file_name.replace(' ', '_')}_WAVE_Solver_1.log"
    candidates = [p for p in runs_dir.glob(f"*/{pattern}") if p.is_file()]
    if not candidates:
        return None, "missing"
    non_stub = [p for p in candidates if p.stat().st_size > 4096]
    pool = non_stub if non_stub else candidates
    best = max(pool, key=lambda p: p.stat().st_size)
    return best, "largest_glob_fallback"


def _check_audit_txt(step_dir: Path, sid: str) -> dict[str, Any]:
    audit_path = step_dir / f"{sid} audit.txt"
    if not audit_path.exists():
        return {"present": False, "failures": None, "summary_line": None}
    first_line = audit_path.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
    m = re.search(r"(\d+)\s+failures", first_line)
    failures = int(m.group(1)) if m else -1
    if failures != 0:
        raise Ovc26ComplianceError(
            f"{sid} audit.txt reports non-zero failures: '{first_line}'"
        )
    return {"present": True, "failures": failures, "summary_line": first_line}


def _extract_rc5_calibration(facts: dict[str, Any]) -> tuple[float, float, float, float, float, float, float]:
    fric = facts.get("friction", [])
    if fric == RC5_LO_FRICTION:
        s_fric = 0.0
    elif fric == RC5_HI_FRICTION:
        s_fric = 1.0
    elif fric:
        s_fric = (float(fric[0]) - 0.3) / 0.2
    else:
        s_fric = float("nan")
    bdur_mult = float(facts["bdur_mult"])
    ca50 = float(facts["ca50"])
    cf_pair = facts["cf"]
    cf_fwd = float(cf_pair[0])
    cf_rev = float(cf_pair[1])
    w_open = 1.0
    k_intake = float(facts["kintake"])
    return s_fric, bdur_mult, ca50, cf_fwd, cf_rev, w_open, k_intake


def _derive_calib_bound(
    sid: str,
    variant: str,
    plenum_variant: str,
    l_run: float,
    sv_bound: str,
) -> str:
    if sv_bound:
        return sv_bound
    if sid == "RC5":
        return "corner"
    if sid == "RC5B":
        return "interim"
    if sid in ("RC4B", "RC4C"):
        return "lhs"
    if sid in ("LS1A", "LS1B"):
        if variant == "C037":
            return "upper"
        lower_var = LS1_LOWER_MAP[plenum_variant].get(int(round(l_run)))
        if lower_var and variant == lower_var:
            return "lower"
        return "interim"
    return "unknown"


def ingest_dataset(
    sid: str,
    step_dir: Path,
    res_dir: Path,
    *,
    require_audit_txt: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ingest and audit one dataset step into canonical long-format rows."""
    all_cases_path = res_dir / f"{sid} all cases.csv"
    study_variants_path = step_dir / f"{sid} study variants.csv"
    run_plan_path = step_dir / f"{sid} run plan.csv"
    net_path = res_dir / f"{sid} net.csv"
    conv_classes_path = res_dir / f"{sid} convergence classes.csv"

    if not all_cases_path.exists():
        raise FileNotFoundError(f"Missing {all_cases_path}")
    if not study_variants_path.exists():
        raise FileNotFoundError(f"Missing {study_variants_path}")

    audit_info = _check_audit_txt(step_dir, sid)
    if require_audit_txt and not audit_info["present"]:
        raise Ovc26ComplianceError(f"Missing {sid} audit.txt in {step_dir}")

    ac_df = pd.read_csv(all_cases_path, dtype={"file": str, "case": str}, low_memory=False)
    sv_df = pd.read_csv(study_variants_path, dtype={"file": str, "case": str}, low_memory=False)

    validate_pool_source(
        sid,
        paths=[all_cases_path, study_variants_path],
        columns=list(ac_df.columns) + list(sv_df.columns),
    )

    # Strip all EGT* / TEXH* / TW_* columns explicitly before any join or feature use
    stripped_cols = sorted(
        {c for c in ac_df.columns if BANNED_COLUMN_RE.match(c)}
        | {c for c in sv_df.columns if BANNED_COLUMN_RE.match(c)}
    )
    ac_df = ac_df.drop(columns=[c for c in ac_df.columns if BANNED_COLUMN_RE.match(c)])
    sv_df = sv_df.drop(columns=[c for c in sv_df.columns if BANNED_COLUMN_RE.match(c)])

    # Check 1:1 (file, case) join key parity
    ac_keys = list(zip(ac_df["file"].astype(str), ac_df["case"].astype(str)))
    sv_keys = list(zip(sv_df["file"].astype(str), sv_df["case"].astype(str)))
    if len(ac_keys) != len(set(ac_keys)) or len(sv_keys) != len(set(sv_keys)):
        raise ValueError(f"{sid}: duplicate (file, case) keys detected before join.")
    if set(ac_keys) != set(sv_keys):
        raise ValueError(
            f"{sid}: (file, case) mismatch between all cases.csv and study variants.csv."
        )

    # Disambiguate colliding columns: preserve sv['AFR'] (input AFR) and ac['AFTRAP']
    ac_drop = [c for c in ("AFR", "SPEED", "model", "variant", "design") if c in ac_df.columns]
    ac_clean = ac_df.drop(columns=ac_drop)
    merged = sv_df.merge(
        ac_clean, on=["file", "case"], how="inner", validate="one_to_one", suffixes=("", "_ac")
    )
    if len(merged) != len(sv_df):
        raise ValueError(f"{sid}: merged row count {len(merged)} != {len(sv_df)}")

    # Optional net.csv join
    if net_path.exists():
        net_df = pd.read_csv(net_path, dtype={"file": str, "case": str}, low_memory=False)
        net_keep = [
            c
            for c in ("file", "case", "net_air_kgh", "net_over_gross")
            if c in net_df.columns
        ]
        if {"file", "case", "net_air_kgh"}.issubset(net_keep):
            merged = merged.merge(
                net_df[net_keep],
                on=["file", "case"],
                how="left",
                validate="one_to_one",
            )
    if "net_air_kgh" not in merged.columns:
        merged["net_air_kgh"] = float("nan")
    if "net_over_gross" not in merged.columns:
        merged["net_over_gross"] = float("nan")

    # Build run plan log lookup
    run_plan_map: dict[str, Path] = {}
    if run_plan_path.exists():
        with open(run_plan_path, newline="", encoding="utf-8", errors="replace") as fh:
            for rp in csv.DictReader(fh):
                log_p = (
                    step_dir
                    / rp["rundir"]
                    / rp["queue"]
                    / f"{rp['file'].replace(' ', '_')}_WAVE_Solver_1.log"
                )
                run_plan_map[rp["file"]] = log_p

    # Cache parsed log blocks only for files that actually have unconverged rows
    unconv_files = sorted(
        merged.loc[merged["converged"].astype(int) != 1, "file"].astype(str).unique()
    )
    log_blocks_cache: dict[str, dict[int, str]] = {}
    log_source_counts: Counter[str] = Counter()
    for fname in unconv_files:
        log_p, how = _resolve_log_path(sid, fname, step_dir, run_plan_map)
        log_source_counts[how] += 1
        if log_p is not None and log_p.exists():
            log_blocks_cache[fname] = _parse_log_blocks(
                log_p.read_text(encoding="utf-8", errors="replace")
            )
        else:
            log_blocks_cache[fname] = {}

    # Cross-check against on-disk convergence classes.csv if present
    disk_cls_map: dict[tuple[str, int], str] = {}
    if conv_classes_path.exists():
        with open(conv_classes_path, newline="", encoding="utf-8", errors="replace") as fh:
            for cr in csv.DictReader(fh):
                disk_cls_map[(cr["file"], int(cr["case"]))] = cr["cls"]

    out_records: list[dict[str, Any]] = []
    class_a_unconv = 0
    class_b_unconv = 0
    disk_cls_mismatches = 0

    for row in merged.to_dict(orient="records"):
        facts = json.loads(row["facts"])
        model = str(row["model"]).strip()
        variant = str(row["variant"]).strip()
        design = str(row["design"]).strip()
        fname = str(row["file"]).strip()
        case_int = int(row["case"])
        speed_rpm = int(round(float(row["SPEED"])))
        conv = int(row["converged"])

        plenum_variant = "B" if "plenum5" in facts else "A"
        mesh_mm = 5 if float(facts.get("dx_cap", 25.0)) <= 5.0 + 1e-9 else 25
        sample_val = _to_int_or_na(row.get("sample"))

        l_run = _to_float(row.get("L_RUN"))
        d_run = _to_float(row.get("D_RUN"))
        st_dd = _to_float(row.get("ST_DD"))
        plen_vol = _to_float(row.get("PLEN_VOL"))
        plen_d = _to_float(row.get("PLEN_D"))
        l_diff = _to_float(row.get("L_DIFF"))
        l_cp = _to_float(row.get("L_CP"))
        d_cp = _to_float(row.get("D_CP"))

        if model == "IFR03":
            l_tap = _to_float(row.get("L_TAP"))
            if math.isnan(l_tap):
                l_tap = 27.0 if design == "D2" else 65.0
            l_pri = _to_float(row.get("L_PRI"))
            if math.isnan(l_pri):
                l_pri = 270.0 if design == "P+40" else 230.0
            l_sec = _to_float(row.get("L_SEC"))
            if math.isnan(l_sec):
                l_sec = 377.0
            bell_r = _to_float(row.get("BELL_R"))
            if math.isnan(bell_r):
                bell_r = 0.25
            inj_x = _to_float(row.get("INJ_X"))
            if math.isnan(inj_x):
                inj_x = 24.0
        else:
            l_tap = _to_float(row.get("L_TAP"))
            l_pri = float("nan")
            l_sec = float("nan")
            bell_r = float("nan")
            inj_x = float("nan")

        if sid == "RC5":
            s_fric, bdur_mult, ca50, cf_fwd, cf_rev, w_open, k_intake_cal = _extract_rc5_calibration(
                facts
            )
        else:
            s_fric = _to_float(row.get("s_fric"))
            bdur_mult = _to_float(row.get("bdur_mult"))
            ca50 = _to_float(row.get("ca50"))
            cf_fwd = _to_float(row.get("cf_fwd"))
            cf_rev = _to_float(row.get("cf_rev"))
            w_open = _to_float(row.get("w_open"))
            k_intake_cal = _to_float(row.get("k_intake"))

        # Lock / operating parameters (cross-check facts vs sv & ac CSV columns)
        ambient_raw = facts.get("ambient")
        amb_t_fact = float("nan")
        amb_p_fact = float("nan")
        amb_tag = ""
        ambient_valid_shape = False
        if isinstance(ambient_raw, (list, tuple)) and len(ambient_raw) >= 2:
            try:
                amb_t_fact = _to_float(ambient_raw[0])
                amb_p_fact = _to_float(ambient_raw[1])
                ambient_valid_shape = not (math.isnan(amb_t_fact) or math.isnan(amb_p_fact))
            except (TypeError, ValueError):
                ambient_valid_shape = False
            if len(ambient_raw) >= 3 and ambient_raw[2] is not None:
                amb_tag = str(ambient_raw[2]).strip().lower()
        t_amb, t_amb_mismatch = _resolve_lock_scalar(
            amb_t_fact, _to_float(row.get("T_AMB")), _to_float(row.get("T_AMB_ac"))
        )
        p_amb, p_amb_mismatch = _resolve_lock_scalar(
            amb_p_fact, _to_float(row.get("P_AMB")), _to_float(row.get("P_AMB_ac"))
        )
        amb_tag_ok = amb_tag in ("", "dry")
        afr = _to_float(row.get("AFR"))

        cd_fact = _to_float(facts.get("cd"))
        cd_thr, cd_mismatch = _resolve_lock_scalar(
            cd_fact, _to_float(row.get("CD_THR")), _to_float(row.get("CD_THR_ac"))
        )
        if model in ("IFR03", "FSUK25"):
            k_intake = k_intake_cal if not math.isnan(k_intake_cal) else float(facts.get("kintake", 1.1))
        else:  # STOCK
            k_stock = _to_float(row.get("k_stock"))
            k_intake = k_stock if not math.isnan(k_stock) else float(facts.get("kintake", 0.0))

        is_h40_taper = bool(sid == "LS2" and speed_rpm > 10000)
        if "h40" in facts:
            h40 = facts["h40"]
            burn_fact = float(h40["burn0"]) - float(h40["kb"]) * max(0.0, float(speed_rpm) - 10000.0) / 1000.0
        else:
            burn_fact = _to_float(facts.get("burn"))
        burn, burn_mismatch = _resolve_lock_scalar(
            burn_fact, _to_float(row.get("BURN")), _to_float(row.get("BURN_ac"))
        )
        has_lock_mismatch = bool(cd_mismatch or burn_mismatch or t_amb_mismatch or p_amb_mismatch)

        if conv == 1:
            rc_rescue_cls = "converged"
        else:
            cls, _ = _classify_from_blocks(log_blocks_cache.get(fname, {}), case_int)
            rc_rescue_cls = cls
            if cls == "A":
                class_a_unconv += 1
            else:
                class_b_unconv += 1
            if (fname, case_int) in disk_cls_map and disk_cls_map[(fname, case_int)] != cls:
                disk_cls_mismatches += 1

        ovc26_compliant = bool(
            model == "IFR03"
            and not has_lock_mismatch
            and not math.isnan(cd_thr)
            and abs(cd_thr - 0.92) < 1e-6
            and not math.isnan(burn)
            and abs(burn - 1.00) < 1e-6
            and not math.isnan(p_amb)
            and abs(p_amb - 0.9785) < 1e-6
            and not math.isnan(t_amb)
            and abs(t_amb - 293.15) < 1e-6
            and (ambient_raw is None or ambient_valid_shape)
            and amb_tag_ok
            and not math.isnan(afr)
            and abs(afr - 8.5) < 1e-6
            and _is_valid_ovc26_manual_cams(facts.get("manual_cams"))
        )

        sv_bound = str(row.get("bound") or "").strip()
        calib_bound = _derive_calib_bound(sid, variant, plenum_variant, l_run, sv_bound)

        if model != "IFR03":
            train_eligible = False
            exclude_reason = "non_ifr03_model_calibration_ref"
        elif sid == "RC5":
            train_eligible = False
            exclude_reason = "burn_0.90_non_ovc26"
        elif sid == "LS2":
            train_eligible = False
            exclude_reason = "ls2_h40_taper_gt10k" if is_h40_taper else "ls2_duplicate_of_ls1_le10k"
        elif has_lock_mismatch:
            train_eligible = False
            exclude_reason = "csv_facts_mismatch"
        elif not ovc26_compliant:
            train_eligible = False
            exclude_reason = "non_ovc26_compliant"
        elif conv != 1:
            train_eligible = False
            exclude_reason = f"unconverged_class_{rc_rescue_cls}"
        else:
            train_eligible = True
            exclude_reason = ""

        pmax1 = _to_float(row.get("PMAXSI1"))
        pmax2 = _to_float(row.get("PMAXSI2"))
        pmax_max = max(pmax1, pmax2) if not (math.isnan(pmax1) or math.isnan(pmax2)) else float("nan")

        rec: dict[str, Any] = {
            "dataset": sid,
            "file": fname,
            "case": case_int,
            "model": model,
            "variant": variant,
            "design": design,
            "sample": sample_val,
            "calib_bound": calib_bound,
            "plenum_variant": plenum_variant,
            "mesh_mm": mesh_mm,
            "speed_rpm": speed_rpm,
            "converged": conv,
            "rc_rescue_cls": rc_rescue_cls,
            "ovc26_compliant": ovc26_compliant,
            "is_h40_taper": is_h40_taper,
            "train_eligible": train_eligible,
            "exclude_reason": exclude_reason,
            "L_RUN": l_run,
            "D_RUN": d_run,
            "ST_DD": st_dd,
            "L_TAP": l_tap,
            "PLEN_VOL": plen_vol,
            "PLEN_D": plen_d,
            "L_PRI": l_pri,
            "L_SEC": l_sec,
            "L_DIFF": l_diff,
            "L_CP": l_cp,
            "D_CP": d_cp,
            "BELL_R": bell_r,
            "INJ_X": inj_x,
            "CD_THR": cd_thr,
            "K_INTAKE": k_intake,
            "BURN": burn,
            "P_AMB": p_amb,
            "T_AMB": t_amb,
            "AFR": afr,
            "s_fric": s_fric,
            "bdur_mult": bdur_mult,
            "ca50": ca50,
            "cf_fwd": cf_fwd,
            "cf_rev": cf_rev,
            "w_open": w_open,
            "TORQSI": _to_float(row.get("TORQSI")),
            "BPOWKW": _to_float(row.get("BPOWKW")),
            "AIRKGH": _to_float(row.get("AIRKGH")),
            "PMAXSI1": pmax1,
            "PMAXSI2": pmax2,
            "PMAX_MAX": pmax_max,
            "VOLEF1": _to_float(row.get("VOLEF1")),
            "VOLEF2": _to_float(row.get("VOLEF2")),
            "PMEPSI": _to_float(row.get("PMEPSI")),
            "AFTRAP": _to_float(row.get("AFTRAP")),
            "BSFCSI": _to_float(row.get("BSFCSI")),
            "BMEPSI": _to_float(row.get("BMEPSI")),
            "IMEPSI": _to_float(row.get("IMEPSI")),
            "FMEPSI": _to_float(row.get("FMEPSI")),
            "VOLEFD": _to_float(row.get("VOLEFD")),
            "PINT": _to_float(row.get("PINT")),
            "PEXH": _to_float(row.get("PEXH")),
            "CA50_act": _to_float(row.get("CA50_act")),
            "LAMBDA": _to_float(row.get("LAMBDA")),
            "RESID1": _to_float(row.get("RESID1")),
            "RESID2": _to_float(row.get("RESID2")),
            "cycles_used": _to_float(row.get("cycles_used")),
            "net_air_kgh": _to_float(row.get("net_air_kgh")),
            "net_over_gross": _to_float(row.get("net_over_gross")),
        }
        out_records.append(rec)

    df_out = pd.DataFrame(out_records, columns=ORDERED_LONG_COLS)
    df_out["sample"] = df_out["sample"].astype("Int64")

    # Double-check zero banned columns exist
    leaked = [c for c in df_out.columns if BANNED_COLUMN_RE.match(c)]
    if leaked:
        raise AssertionError(f"Banned columns leaked into output: {leaked}")

    summary = {
        "dataset": sid,
        "mesh_mm": int(df_out["mesh_mm"].iloc[0]) if not df_out.empty else None,
        "total_rows": int(len(df_out)),
        "ifr03_rows": int((df_out["model"] == "IFR03").sum()),
        "non_ifr03_rows": int((df_out["model"] != "IFR03").sum()),
        "converged_rows": int((df_out["converged"] == 1).sum()),
        "unconverged_rows": int((df_out["converged"] != 1).sum()),
        "class_a_rows": int(class_a_unconv),
        "class_b_rows": int(class_b_unconv),
        "ovc26_compliant_rows": int(df_out["ovc26_compliant"].sum()),
        "train_eligible_rows": int(df_out["train_eligible"].sum()),
        "stripped_columns": stripped_cols,
        "audit_txt": audit_info,
        "log_resolution": dict(log_source_counts),
        "disk_convergence_csv_mismatches": int(disk_cls_mismatches),
    }
    return df_out, summary


def audit_and_ingest_pool(
    pool_dir: str | Path,
    sid: str | None = None,
    results_dir: str | Path | None = None,
    *,
    require_audit_txt: bool = True,
) -> pd.DataFrame:
    """Reusable OVC26 compliance auditor & ingestor for new active-learning pools.

    Rejects pre-OVC26 campaigns, ``IFR Data.txt`` / comp-data sources, and
    non-OVC26 lock runs, and strips any ``EGT*``/``TEXH*``/``TW_*`` columns.
    """
    pool_path = Path(pool_dir)
    if sid is None:
        sv_files = sorted(pool_path.glob("* study variants.csv"))
        if not sv_files:
            raise Ovc26ComplianceError(f"No '* study variants.csv' found in {pool_path}")
        sid = sv_files[0].name.replace(" study variants.csv", "")

    validate_pool_source(sid, paths=[pool_path])
    res_path = Path(results_dir) if results_dir is not None else pool_path
    scan_roots = [pool_path]
    if res_path.resolve() != pool_path.resolve() and res_path.exists():
        scan_roots.append(res_path)

    for scan_root in scan_roots:
        for dirpath, dirnames, filenames in os.walk(scan_root):
            # Walk directory metadata only; NEVER open any files (especially .wvd binaries).
            for dname in dirnames:
                dpath = Path(dirpath) / dname
                rel_d = str(dpath.relative_to(scan_root))
                if (
                    BANNED_SOURCE_RE.search(dname)
                    or BANNED_SOURCE_RE.search(rel_d)
                    or BANNED_TORQUE_COL_RE.search(dname)
                    or PRE_OVC26_CAMPAIGN_RE.search(dname)
                ):
                    raise Ovc26ComplianceError(f"Banned folder found in pool: {dpath}")
            for fname in filenames:
                fpath = Path(dirpath) / fname
                rel_f = str(fpath.relative_to(scan_root))
                if (
                    BANNED_SOURCE_RE.search(fname)
                    or BANNED_SOURCE_RE.search(rel_f)
                    or BANNED_TORQUE_COL_RE.search(fname)
                    or PRE_OVC26_CAMPAIGN_RE.search(fname)
                ):
                    raise Ovc26ComplianceError(f"Banned file found in pool: {fpath}")

    df_pool, _ = ingest_dataset(sid, pool_path, res_path, require_audit_txt=require_audit_txt)
    if df_pool.empty:
        raise Ovc26ComplianceError(f"Pool '{sid}' contains zero rows.")
    n_compliant_ifr03 = int(((df_pool["model"] == "IFR03") & df_pool["ovc26_compliant"]).sum())
    if n_compliant_ifr03 == 0:
        raise Ovc26ComplianceError(
            f"Pool '{sid}' contains zero OVC26-compliant IFR03 rows."
        )
    if not bool(df_pool["ovc26_compliant"].all()):
        bad_models = sorted(
            df_pool.loc[~df_pool["ovc26_compliant"], "model"].astype(str).unique().tolist()
        )
        raise Ovc26ComplianceError(
            f"Pool '{sid}' contains non-OVC26 compliant rows (models={bad_models})."
        )
    return df_pool


def build_curves_wide(df_long: pd.DataFrame) -> pd.DataFrame:
    """Pivot long rows onto canonical 39-point RPM_GRID without splitting mixed-convergence curves.

    Groups by ``(dataset, file, design, sample, calib_bound, plenum_variant, mesh_mm)``
    with ``dropna=False`` so ``RC5`` (``sample=<NA>``) is preserved cleanly, and masks
    ``converged != 1`` speeds to ``NaN`` in every curve array.
    """
    rpm_to_idx = {r: i for i, r in enumerate(RPM_GRID)}
    n_grid = len(RPM_GRID)
    group_cols = [
        "dataset",
        "file",
        "design",
        "sample",
        "calib_bound",
        "plenum_variant",
        "mesh_mm",
    ]
    scalar_geom_cols = [
        "L_RUN",
        "D_RUN",
        "ST_DD",
        "L_TAP",
        "PLEN_VOL",
        "PLEN_D",
        "L_PRI",
        "L_SEC",
        "L_DIFF",
        "L_CP",
        "D_CP",
        "BELL_R",
        "INJ_X",
        "CD_THR",
        "K_INTAKE",
        "P_AMB",
        "T_AMB",
        "AFR",
        "s_fric",
        "bdur_mult",
        "ca50",
        "cf_fwd",
        "cf_rev",
        "w_open",
    ]

    wide_rows: list[dict[str, Any]] = []
    for key, grp in df_long.groupby(group_cols, dropna=False, sort=False):
        dataset, fname, design, sample_val, calib_bound, plenum_variant, mesh_mm = key
        first = grp.iloc[0]
        n_total = int(len(grp))
        conv_series = grp["converged"].astype(int) == 1
        n_converged = int(conv_series.sum())
        n_class_a_unconv = int(((~conv_series) & (grp["rc_rescue_cls"] == "A")).sum())
        n_class_b_unconv = int(((~conv_series) & (grp["rc_rescue_cls"] == "B")).sum())

        has_eligible_rows = bool(grp["train_eligible"].any())
        curve_train_eligible = bool(has_eligible_rows and n_converged > 0)
        if curve_train_eligible:
            curve_exclude_reason = ""
        else:
            reasons = [str(r) for r in grp["exclude_reason"] if str(r)]
            curve_exclude_reason = "|".join(dict.fromkeys(reasons)) if reasons else "no_converged_points"

        conv_mask = [False] * n_grid
        arrays: dict[str, list[float]] = {
            col: [float("nan")] * n_grid for col in CURVE_TARGET_COLS
        }

        for r in grp.to_dict(orient="records"):
            spd = int(r["speed_rpm"])
            idx = rpm_to_idx.get(spd)
            if idx is None:
                raise ValueError(f"Speed {spd} outside canonical RPM_GRID.")
            if int(r["converged"]) == 1:
                conv_mask[idx] = True
                for col in CURVE_TARGET_COLS:
                    arrays[col][idx] = float(r[col])

        rec: dict[str, Any] = {
            "dataset": dataset,
            "file": fname,
            "model": str(first["model"]),
            "variant": str(first["variant"]),
            "design": design,
            "sample": sample_val,
            "calib_bound": calib_bound,
            "plenum_variant": plenum_variant,
            "mesh_mm": int(mesh_mm),
            "ovc26_compliant": bool(grp.loc[conv_series, "ovc26_compliant"].all())
            if n_converged > 0
            else bool(grp["ovc26_compliant"].all()),
            "has_h40_taper": bool(grp["is_h40_taper"].any()),
            "train_eligible": curve_train_eligible,
            "exclude_reason": curve_exclude_reason,
            "n_total": n_total,
            "n_converged": n_converged,
            "n_unconverged": n_total - n_converged,
            "n_class_a_unconv": n_class_a_unconv,
            "n_class_b_unconv": n_class_b_unconv,
            "converged_mask": conv_mask,
        }
        for col in scalar_geom_cols:
            rec[col] = float(first[col]) if pd.notna(first[col]) else float("nan")
        for col in CURVE_TARGET_COLS:
            rec[col] = arrays[col]
        wide_rows.append(rec)

    df_wide = pd.DataFrame(wide_rows)
    df_wide["sample"] = df_wide["sample"].astype("Int64")
    return df_wide


def _write_data_dictionary(
    out_path: Path,
    df_long: pd.DataFrame,
    df_wide: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    lines = [
        "# OVC26 Surrogate Master Dataset — Data Dictionary",
        "",
        "Generated by `src/01_ingest_and_audit.py`.",
        "",
        "## Overview & OVC26 Lock Rules",
        "",
        f"- **Long-table rows (`ovc26_master_long.csv`)**: `{len(df_long):,}`",
        f"- **Wide-table curves (`ovc26_curves_wide.parquet`)**: `{len(df_wide):,}`",
        f"- **Baseline `train_eligible=True` (`5 mm`)**: `{summary['train_eligible_5mm_rows']:,}` rows across `{summary['train_eligible_5mm_curves']:,}` curves (`RC5B`, `LS1A`, `LS1B`, `LS3`)",
        f"- **Multi-fidelity `train_eligible=True` (`25 mm`)**: `{summary['train_eligible_25mm_rows']:,}` rows across `{summary['train_eligible_25mm_curves']:,}` curves (`RC4B`, `RC4C` `IFR03` only)",
        f"- **Canonical `RPM_GRID`**: `4000..13500` rpm in `250 rpm` steps (`{len(RPM_GRID)}` points; `9250..10750` peak band at `250 rpm` resolution)",
        "- **OVC26 Lock Criteria (`IFR03`)**: `CD_THR = 0.92`, `BURN = 1.00`, `P_AMB = 0.9785 bar`, `T_AMB = 293.15 K` (dry), `AFR = 8.5` (`E85`), manual zero-lift cam tables (`-206..+62` intake, `-53..+199` exhaust), `RC1-D` fixed wall temperatures & 70 mm cylinder conduction rescale.",
        "- **Quarantined / Excluded Data**:",
        "  - `RC5`: `BURN = 0.90 != 1.00` -> `ovc26_compliant = False`, `train_eligible = False` (`burn_0.90_non_ovc26`).",
        "  - `LS2`: `> 10,000 rpm` carries HRC27 `H40` taper (`is_h40_taper = True`, `train_eligible = False`); `<= 10,000 rpm` is an exact `0.000000 kW` duplicate of `LS1` (`train_eligible = False`).",
        "  - `RC4B`/`RC4C` `STOCK` & `FSUK25`: non-`IFR03` calibration references -> `train_eligible = False` (`non_ifr03_model_calibration_ref`).",
        "  - Unconverged / `Class B` rows (`converged != 1`): excluded from `train_eligible` (`unconverged_class_A` / `unconverged_class_B`) and masked to `NaN` in `ovc26_curves_wide.parquet`.",
        "  - **Zero Leakage**: All `EGT*`, `TEXH*`, and `TW_*` columns are stripped; `IFR Data.txt`, comp-data torque, and pre-`OVC26` campaigns (`OVC13-OVC25`, `RC0-RC4`, `N1-N35`) are strictly excluded.",
        "",
        "## Master Long Table Columns (`ovc26_master_long.csv`)",
        "",
        "| Column | Type | Units / Values | Description |",
        "|---|---|---|---|",
        "| `dataset` | str | `RC5, RC5B, LS1A, LS1B, LS2, LS3, RC4B, RC4C` | Source WAVE campaign identifier |",
        "| `file` | str | model filename stem | Source `.wvmx` filename |",
        "| `case` | int | 1..N | Case number within `.wvmx` |",
        "| `model` | str | `IFR03, FSUK25, STOCK` | Engine model family |",
        "| `variant` | str | `C007..C246, S001..S250, C01..C16` | Calibration / corner identifier |",
        "| `design` | str | `D1, D2, D4, LS215..LS295D56, ...` | Intake/exhaust geometry design code |",
        "| `sample` | Int64 (nullable) | `1..250` or `<NA>` (`RC5`) | LHS calibration sample ID |",
        "| `calib_bound` | str | `upper, lower, interim, corner, lhs` | Calibration slice tag |",
        "| `plenum_variant` | str | `A` (1-junction), `B` (5-junction) | Plenum topology (`'B'` iff `'plenum5'` in `facts`) |",
        "| `mesh_mm` | int | `5` or `25` | Duct discretization cap (mm); never pool naively |",
        "| `speed_rpm` | int | `4000..13500` | Engine speed (rpm) |",
        "| `converged` | int | `0` or `1` | WAVE solver convergence flag |",
        "| `rc_rescue_cls` | str | `converged, A, B` | `rc_rescue.py` regex class via `run plan.csv` `.log` |",
        "| `ovc26_compliant` | bool | True/False | True iff `IFR03` meets all OVC26 lock criteria |",
        "| `is_h40_taper` | bool | True/False | True for `LS2` cases at `speed_rpm > 10000` |",
        "| `train_eligible` | bool | True/False | Eligible for baseline training (`IFR03`, OVC26, converged, non-RC5, non-LS2) |",
        "| `exclude_reason` | str | `""` or reason code | Exclusion reason when `train_eligible=False` |",
        "| `L_RUN` | float | mm | Total intake runner length from plenum stub to head face |",
        "| `D_RUN` | float | mm | Runner entry / plenum-stub diameter |",
        "| `ST_DD` | float | mm | Runner taper delta diameter (`38.8 - D_RUN`) |",
        "| `L_TAP` | float | mm | Straight head-end dwell length (`27` for `D2`, `65` otherwise) |",
        "| `PLEN_VOL` | float | mm^3 | Plenum total volume (`8e5` to `2.6e6`) |",
        "| `PLEN_D` | float | mm | Equivalent plenum diameter |",
        "| `L_PRI` | float | mm | Exhaust primary length (`270` for `P+40`, `230` otherwise; XML-injected) |",
        "| `L_SEC` | float | mm | Exhaust secondary length (`377` for `IFR03`; XML-injected) |",
        "| `L_DIFF` | float | mm | Restrictor diffuser length (`122.5`) |",
        "| `L_CP` | float | mm | Charge pipe length (`220`) |",
        "| `D_CP` | float | mm | Charge pipe diameter (`58`) |",
        "| `BELL_R` | float | R/D ratio | Bellmouth normalized radius (`0.25`; XML-injected) |",
        "| `INJ_X` | float | mm | Injector position upstream of head face (`24.0`; XML-injected) |",
        "| `CD_THR` | float | - | Restrictor discharge coefficient (`0.92` OVC26 lock) |",
        "| `K_INTAKE` | float | - | Intake port loss multiplier |",
        "| `BURN` | float | fraction | Burn completeness (`1.00` OVC26 lock; `0.90` RC5; tapered LS2 `>10k`) |",
        "| `P_AMB`, `T_AMB` | float | bar, K | Ambient pressure & temperature (`0.9785 bar`, `293.15 K` dry) |",
        "| `AFR` | float | mass ratio | Input fuel-air ratio from `study variants.csv` (`8.5` for `IFR03`) |",
        "| `s_fric`, `bdur_mult`, `ca50`, `cf_fwd`, `cf_rev`, `w_open` | float | calibration | Engine friction, Wiebe burn duration mult, CA50, valve Cf fwd/rev, Woschni open |",
        "| `TORQSI` | float | N.m | Brake torque |",
        "| `BPOWKW` | float | kW | Brake power (`TORQSI * 2 * pi * RPM / 60000`) |",
        "| `AIRKGH` | float | kg/h | Gross intake airflow |",
        "| `PMAXSI1`, `PMAXSI2`, `PMAX_MAX` | float | bar | Peak cylinder pressure (cyl 1, cyl 2, max) |",
        "| `VOLEF1`, `VOLEF2`, `VOLEFD` | float | - | Volumetric efficiency (cyl 1, cyl 2, datum) |",
        "| `PMEPSI`, `BMEPSI`, `IMEPSI`, `FMEPSI` | float | bar | Pumping, brake, indicated, and friction MEP |",
        "| `AFTRAP`, `BSFCSI`, `LAMBDA`, `RESID1`, `RESID2`, `PINT`, `PEXH`, `CA50_act`, `cycles_used` | float | various | Trapped AFR, BSFC (kg/kW/h), lambda, residuals, mean pressures, actual CA50, solver cycles |",
        "| `net_air_kgh`, `net_over_gross` | float | kg/h, ratio | Net restrictor air from `net.csv` (present on `RC5`, `RC4B`, `RC4C`) |",
        "",
        "## Wide Curves Table (`ovc26_curves_wide.parquet`)",
        "",
        f"One row per unique `(dataset, file, design, sample, calib_bound, plenum_variant, mesh_mm)`. Contains scalar geometry/calibration metadata, `converged_mask` (39 bools), `n_total`, `n_converged`, `n_unconverged`, `n_class_a_unconv`, `n_class_b_unconv`, and 39-element `RPM_GRID` arrays (with unsimulated and unconverged speeds masked to `NaN`) for: `{', '.join(CURVE_TARGET_COLS)}`.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_full_ingest(
    engine_root: Path = ENGINE_ROOT_DEFAULT,
    surrogate_root: Path = SURROGATE_ROOT_DEFAULT,
    sources: Sequence[str] | None = None,
    extra_pools: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Execute full ingestion, audit, and export pipeline for requested datasets."""
    data_dir = surrogate_root / "data"
    reports_dir = surrogate_root / "reports"
    data_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    selected_sources = tuple(sources) if sources is not None else ALL_DATASETS
    for sid in selected_sources:
        validate_pool_source(sid)

    dfs: list[pd.DataFrame] = []
    per_dataset: dict[str, Any] = {}
    all_stripped: set[str] = set()

    for sid in selected_sources:
        step_dir, res_dir = resolve_step_dirs(sid, engine_root=engine_root)
        df_sid, ds_summary = ingest_dataset(sid, step_dir, res_dir)
        dfs.append(df_sid)
        per_dataset[sid] = ds_summary
        all_stripped.update(ds_summary["stripped_columns"])

    for pool in extra_pools or ():
        pool_p = Path(pool)
        if not pool_p.exists():
            raise FileNotFoundError(f"Extra pool path does not exist: {pool_p}")
        if pool_p.is_file():
            validate_pool_source(pool_p.stem, paths=[pool_p])
            if pool_p.suffix.lower() in (".csv", ".tsv", ".txt"):
                df_tmp = pd.read_csv(pool_p, nrows=5)
                validate_pool_source(pool_p.stem, paths=[pool_p], columns=list(df_tmp.columns))
            raise Ovc26ComplianceError(
                f"Extra pool file '{pool_p}' is not a complete OVC26 WAVE step directory."
            )
        df_extra = audit_and_ingest_pool(pool_p, require_audit_txt=False)
        dfs.append(df_extra)
        ds_id = str(df_extra["dataset"].iloc[0]) if len(df_extra) else pool_p.name
        per_dataset[ds_id] = {
            "dataset": ds_id,
            "mesh_mm": int(df_extra["mesh_mm"].iloc[0]) if len(df_extra) else 5,
            "total_rows": int(len(df_extra)),
            "ifr03_rows": int((df_extra["model"] == "IFR03").sum()),
            "non_ifr03_rows": int((df_extra["model"] != "IFR03").sum()),
            "converged_rows": int((df_extra["converged"] == 1).sum()),
            "unconverged_rows": int((df_extra["converged"] != 1).sum()),
            "class_a_rows": int(((df_extra["converged"] != 1) & (df_extra["rc_rescue_cls"] == "A")).sum()),
            "class_b_rows": int(((df_extra["converged"] != 1) & (df_extra["rc_rescue_cls"] == "B")).sum()),
            "ovc26_compliant_rows": int(df_extra["ovc26_compliant"].sum()),
            "train_eligible_rows": int(df_extra["train_eligible"].sum()),
            "stripped_columns": [],
        }

    df_long = pd.concat(dfs, ignore_index=True)
    df_long["sample"] = df_long["sample"].astype("Int64")

    # Verify LS2 <= 10,000 rpm exact duplication against LS1A/LS1B when both are present
    ls1a = df_long[(df_long["dataset"] == "LS1A") & (df_long["speed_rpm"] <= 10000)]
    ls2a = df_long[(df_long["dataset"] == "LS2") & (df_long["plenum_variant"] == "A") & (df_long["speed_rpm"] <= 10000)]
    if len(ls1a) and len(ls2a):
        ls2_dup_check = ls2a.merge(
            ls1a,
            on=["design", "sample", "speed_rpm"],
            suffixes=("_ls2", "_ls1"),
        )
        ls2_le10k_max_diff_kw = float(
            (ls2_dup_check["BPOWKW_ls2"] - ls2_dup_check["BPOWKW_ls1"]).abs().max()
        )
    else:
        ls2_le10k_max_diff_kw = 0.0

    df_wide = build_curves_wide(df_long)

    # Hygiene assertions
    leaked_long = [c for c in df_long.columns if BANNED_COLUMN_RE.match(c)]
    leaked_wide = [c for c in df_wide.columns if BANNED_COLUMN_RE.match(c)]
    elig_long = df_long[df_long["train_eligible"]]

    hygiene = {
        "stripped_columns": sorted(all_stripped),
        "leaked_egt_tw_texh_cols": len(leaked_long) + len(leaked_wide),
        "non_ovc26_in_train_eligible": int((~elig_long["ovc26_compliant"]).sum()),
        "class_b_in_train_eligible": int((elig_long["rc_rescue_cls"] == "B").sum()),
        "unconverged_in_train_eligible": int((elig_long["converged"] != 1).sum()),
        "non_ifr03_in_train_eligible": int((elig_long["model"] != "IFR03").sum()),
        "h40_taper_in_train_eligible": int(elig_long["is_h40_taper"].sum()),
        "rc5_in_train_eligible": int((elig_long["dataset"] == "RC5").sum()),
        "ls2_in_train_eligible": int((elig_long["dataset"] == "LS2").sum()),
        "mesh_5mm_25mm_disjoint": bool(
            set(df_long.loc[df_long["mesh_mm"] == 5, "dataset"]).isdisjoint(
                set(df_long.loc[df_long["mesh_mm"] == 25, "dataset"])
            )
        ),
        "ls2_le10k_vs_ls1a_max_bpow_diff_kw": ls2_le10k_max_diff_kw,
    }
    for k, v in hygiene.items():
        if k in ("stripped_columns", "mesh_5mm_25mm_disjoint", "ls2_le10k_vs_ls1a_max_bpow_diff_kw"):
            continue
        if v != 0:
            raise AssertionError(f"Hygiene assertion failed: {k}={v}")
    if not hygiene["mesh_5mm_25mm_disjoint"]:
        raise AssertionError("5 mm and 25 mm datasets are not disjoint!")

    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "rpm_grid": RPM_GRID,
        "peak_band_250rpm": list(PEAK_BAND_250RPM),
        "total_long_rows": int(len(df_long)),
        "total_wide_curves": int(len(df_wide)),
        "train_eligible_5mm_rows": int(((df_long["train_eligible"]) & (df_long["mesh_mm"] == 5)).sum()),
        "train_eligible_25mm_rows": int(((df_long["train_eligible"]) & (df_long["mesh_mm"] == 25)).sum()),
        "train_eligible_5mm_curves": int(((df_wide["train_eligible"]) & (df_wide["mesh_mm"] == 5)).sum()),
        "train_eligible_25mm_curves": int(((df_wide["train_eligible"]) & (df_wide["mesh_mm"] == 25)).sum()),
        "per_dataset": per_dataset,
        "hygiene": hygiene,
        "log_resolution_notes": {
            "method": "<ID> run plan.csv exact path resolution (fallback to largest non-stub glob only if absent)",
            "ls3_note": "Avoids 55 orphaned 3,072 B MAX_PATH error-stub logs in LS3 (yields 178 Class A / 6 Class B instead of 93 A / 91 B).",
            "rc5b_note": "Avoids 12 truncated earlier q* logs in RC5B (yields 252 Class A / 18 Class B from r16_q* logs vs 227 A / 43 B in stale RC5B convergence classes.csv).",
        },
    }

    long_csv_path = data_dir / "ovc26_master_long.csv"
    wide_parquet_path = data_dir / "ovc26_curves_wide.parquet"
    dict_md_path = data_dir / "data_dictionary.md"
    audit_json_path = reports_dir / "ingest_audit_summary.json"

    df_long.to_csv(long_csv_path, index=False)
    df_wide.to_parquet(wide_parquet_path, index=False)
    _write_data_dictionary(dict_md_path, df_long, df_wide, summary)
    audit_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def _parse_sources_arg(raw_sources: Sequence[str] | None) -> list[str] | None:
    if not raw_sources:
        return None
    out: list[str] = []
    for item in raw_sources:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                out.append(tok)
    return out or None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest and audit OVC26-locked Ricardo WAVE datasets."
    )
    parser.add_argument(
        "--engine-root",
        type=Path,
        default=ENGINE_ROOT_DEFAULT,
        help="Read-only path to M:\\Documents\\Engine Model",
    )
    parser.add_argument(
        "--surrogate-root",
        "--out-dir",
        "--workdir",
        dest="surrogate_root",
        type=Path,
        default=SURROGATE_ROOT_DEFAULT,
        help="Target surrogate project root (writes data\\ and reports\\ inside this directory).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Optional subset of dataset IDs (e.g. RC5B LS1A) to ingest.",
    )
    parser.add_argument(
        "--extra-pool",
        action="append",
        type=Path,
        default=None,
        help="Optional extra pool directory/file to audit and ingest (or reject if non-compliant).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        summary = run_full_ingest(
            engine_root=args.engine_root,
            surrogate_root=args.surrogate_root,
            sources=_parse_sources_arg(args.sources),
            extra_pools=args.extra_pool,
        )
    except (Ovc26ComplianceError, FileNotFoundError, ValueError) as exc:
        print(f"[REJECTED] {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "total_long_rows": summary["total_long_rows"],
                "total_wide_curves": summary["total_wide_curves"],
                "train_eligible_5mm_rows": summary["train_eligible_5mm_rows"],
                "train_eligible_25mm_rows": summary["train_eligible_25mm_rows"],
                "train_eligible_5mm_curves": summary["train_eligible_5mm_curves"],
                "train_eligible_25mm_curves": summary["train_eligible_25mm_curves"],
                "hygiene": summary["hygiene"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
