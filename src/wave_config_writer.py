"""WAVE 2019.1 campaign and config generator (PLAN.md §1.3, §4.2, §10).

Two generation paths live here, matching the Engine Model scripts (read-only):

1. **IFR03 OVC26 5 mm campaign builder (``rc_ext*.py`` path)** — used for the
   provisional E10 anchor sweep (``wave_configs/e10_anchor/``: 8 training +
   2 holdout LS1/LS3 geometries x E10 upper & lower calibrations = 780 cases).
   Applies all seven calibration parameters (``s_fric``, ``bdur_mult``,
   ``ca50``, ``cf_fwd``, ``cf_rev``, ``w_open``, ``K_INTAKE``), the 5-junction
   plenum (``t_plenum5`` for ``plenum_variant == 'B'``), OVC26 locks, 5 mm mesh
   cap, and ``E10.fue`` + RC6 AFR schedule onto the exact ``IFR03 N27C r006`` +
   ``RC1-D`` base used by the LS1/LS3 E85 twins, and emits ``.wvmx`` models,
   ``* study variants.csv`` (``variant_rows2``), ``* run plan.csv``, and
   ``* build info.json`` without launching WAVE or modifying Engine Model.

2. **``build_from_config.ps1`` JSON shortlist writer (``write_shortlist_config``)**
   — retained for Milestone 2 shortlist JSON exports. Note that
   ``build_from_config.ps1`` only parameterizes ``CA50``/``K_INTAKE`` and does
   not support ``s_fric``, ``bdur_mult``, ``cf_fwd``, ``cf_rev``, ``w_open``, or
   5J plenum ``B``; any full 7-parameter / 5J IFR03 campaign must use path (1).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.surrogate import contracts  # noqa: E402

__all__ = [
    "E10_ANCHOR_DIR",
    "E10_ANCHOR_TRAIN_GEOMETRIES",
    "E10_ANCHOR_HOLDOUT_GEOMETRIES",
    "RC6_E10_AFR_SCHEDULE",
    "CALIB_PARAM_KEYS",
    "load_fuels_config",
    "select_calibration",
    "build_design_entry",
    "build_study",
    "build_campaign_config",
    "build_e10_anchor_configs",
    "write_e10_anchor_configs",
    "write_shortlist_config",
    "main",
]

E10_ANCHOR_DIR: Path = contracts.PROJECT_ROOT / "wave_configs" / "e10_anchor"
ENGINE_SCRIPTS_DIR: Path = (
    contracts.ENGINE_MODEL_ROOT / "Scripts" / "Model build and scoring scripts"
)

# OVC26 common lock (PLAN.md §1.1, TEST_INFRA.md §3.2)
CD_THR: float = contracts.CD_THR
P_AMB_BAR: float = contracts.P_AMB_PA / 1.0e5  # 0.9785 bar
T_AMB_K: float = contracts.T_AMB_K
BURN_FRACTION: float = 1.0
TOLERANCE: float = 0.0005
CONSECUTIVE_CYCLES: int = 5
MAX_CYCLES: int = 250
MAX_PARALLEL_SOLVERS: int = 12
CAM_TIMING_LOCK: bool = True
DX_MESH_MM: int = contracts.TRUTH_MESH_MM
INJ_X_MM: float = 24.0
DEFAULT_EXHAUST: str = "EX_2027_V2_642"
DEFAULT_CAM_PROFILE: str = "central"

# Baseline LS1/LS3 manifold parameters (ovc26_curves_wide.parquet)
DEFAULT_L_PRI_MM: float = 230.0
DEFAULT_L_TAP_MM: float = 65.0
DEFAULT_L_SEC_MM: float = 377.0
DEFAULT_PLEN_VOL_L: float = 2.6
DEFAULT_PLEN_VOL_MM3: float = DEFAULT_PLEN_VOL_L * contracts.PLEN_VOL_MM3_PER_L
DEFAULT_PLEN_D_MM: float = 155.28
DEFAULT_L_DIFF_MM: float = 122.5
DEFAULT_L_CP_MM: float = 220.0
DEFAULT_D_CP_MM: float = 58.0
DEFAULT_BELL_R: float = 0.25
DEFAULT_BELL_K: float = 0.03

CALIB_PARAM_KEYS: tuple[str, ...] = (
    "s_fric",
    "bdur_mult",
    "ca50",
    "cf_fwd",
    "cf_rev",
    "w_open",
    "k_intake",
)

# RC6 E10 AFR schedule (matches rc_ext.afr_e10 on RPM_GRID)
RC6_E10_AFR_SCHEDULE: dict[int, float] = {
    int(rpm): (11.908 if rpm <= 7750 else (12.049 if rpm <= 8250 else 12.189))
    for rpm in contracts.RPM_GRID
}


def _geom_spec(l_run: float, d_run: float, plenum_variant: str) -> dict[str, Any]:
    return {
        "L_RUN": float(l_run),
        "D_RUN": float(d_run),
        "PLEN_VOL": DEFAULT_PLEN_VOL_MM3,
        "L_PRI": DEFAULT_L_PRI_MM,
        "L_TAP": DEFAULT_L_TAP_MM,
        "L_SEC": DEFAULT_L_SEC_MM,
        "plenum_variant": plenum_variant,
        "INJ_X": INJ_X_MM,
    }


# PLAN.md §1.3: 8 training geometries (exact E85 twins from LS1/LS3)
E10_ANCHOR_TRAIN_GEOMETRIES: tuple[dict[str, Any], ...] = (
    _geom_spec(215, 50, "A"),
    _geom_spec(255, 50, "A"),
    _geom_spec(295, 50, "A"),
    _geom_spec(215, 56, "A"),
    _geom_spec(255, 56, "A"),
    _geom_spec(295, 56, "A"),
    _geom_spec(235, 52, "B"),
    _geom_spec(275, 52, "B"),
)

# PLAN.md §1.3: 2 validation holdout geometries (never used for training)
E10_ANCHOR_HOLDOUT_GEOMETRIES: tuple[dict[str, Any], ...] = (
    _geom_spec(235, 54, "A"),
    _geom_spec(255, 50, "B"),
)


def load_fuels_config(path: Path = contracts.FUELS_CONFIG) -> dict[str, Any]:
    """Load fuel descriptors and per-fuel calibration bounds from ``config/fuels.json``."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def select_calibration(
    fuels_cfg: Mapping[str, Any],
    fuel: str,
    bound: str,
    *,
    plenum_variant: str | None = None,
    l_run: float | None = None,
) -> dict[str, Any]:
    """Return a calibration dict (upper or lower) for ``fuel`` from ``fuels_cfg``."""
    fuel_key = fuel.upper()
    if fuel_key not in fuels_cfg:
        raise KeyError(f"Unknown fuel {fuel!r} in fuels config")
    entry = fuels_cfg[fuel_key]
    bound_key = bound.lower()
    if bound_key not in ("upper", "lower"):
        raise ValueError(f"bound must be 'upper' or 'lower', got {bound!r}")

    if bound_key == "lower" and plenum_variant is not None and l_run is not None:
        by_pr = entry.get("lower_by_plenum_and_runner", {})
        lookup = f"{plenum_variant.strip().upper()}|{int(round(float(l_run)))}"
        if lookup in by_pr and "lower_corners" in entry:
            return dict(entry["lower_corners"][by_pr[lookup]])

    return dict(entry["calib"][bound_key])


def _extract_plen_vol_mm3(row: Mapping[str, Any]) -> float:
    if row.get("PLEN_VOL_L") not in (None, ""):
        return float(row["PLEN_VOL_L"]) * contracts.PLEN_VOL_MM3_PER_L
    if row.get("PLEN_VOL") not in (None, ""):
        val = float(row["PLEN_VOL"])
        return val * contracts.PLEN_VOL_MM3_PER_L if val < 100.0 else val
    return DEFAULT_PLEN_VOL_MM3


def build_design_entry(row: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    """Build one geometry design spec with OVC26 checks and leakage IDs."""
    l_run = float(row["L_RUN"])
    d_run = float(row["D_RUN"])
    l_tap = float(row.get("L_TAP", row.get("DH", DEFAULT_L_TAP_MM)))
    l_pri = float(row.get("L_PRI", DEFAULT_L_PRI_MM))
    l_sec = float(row.get("L_SEC", DEFAULT_L_SEC_MM))
    plen_vol_mm3 = _extract_plen_vol_mm3(row)
    plenum_variant = str(row.get("plenum_variant", "A")).strip().upper()
    if plenum_variant not in ("A", "B"):
        raise ValueError(f"Design {label!r}: plenum_variant must be 'A' or 'B', got {plenum_variant!r}")
    inj_x = float(row.get("INJ_X", INJ_X_MM))
    st_dd = round(contracts.D_STUB_MM - d_run, 2)

    if not (12.0 <= inj_x <= l_tap - 0.5):
        raise ValueError(
            f"Design {label!r}: INJ_X={inj_x} outside head-datum collar [12.0, {l_tap - 0.5}]"
        )
    if l_run - 8.0 - l_tap <= 0.0:
        raise ValueError(
            f"Design {label!r}: non-positive taper L_RUN - 8 - L_TAP = {l_run - 8.0 - l_tap}"
        )

    id_frame = pd.DataFrame(
        [
            {
                "L_RUN": l_run,
                "D_RUN": d_run,
                "PLEN_VOL": plen_vol_mm3,
                "L_PRI": l_pri,
                "L_TAP": l_tap,
                "plenum_variant": plenum_variant,
            }
        ]
    )
    geom_id = str(contracts.make_geom_id(id_frame).iloc[0])
    group_id = str(contracts.make_group_id(id_frame).iloc[0])
    plen_d = round(146.87 * (plen_vol_mm3 / 2.2e6) ** (1.0 / 3.0), 2)

    return {
        "label": label,
        "runner_type": "race",
        "L_RUN": l_run,
        "D_RUN": d_run,
        "L_TAP": l_tap,
        "PLEN_VOL": round(plen_vol_mm3, 1),
        "PLEN_D": plen_d,
        "L_SEC": l_sec,
        "ST_DD": st_dd,
        "plenum_variant": plenum_variant,
        "geom_id": geom_id,
        "group_id": group_id,
        "overrides": {
            "L_PRI": l_pri,
            "INJ_X": inj_x,
            "ST_DD": st_dd,
        },
    }


def build_study(
    study_id: str,
    designs: Sequence[dict[str, Any]],
    *,
    fuel: str,
    calib: Mapping[str, Any],
    speeds_rpm: Sequence[int] | None = None,
    exhausts: Sequence[str] = (DEFAULT_EXHAUST,),
    notes: str | None = None,
) -> dict[str, Any]:
    """Build one steady-state study spec carrying all 7 calibration parameters."""
    labels = [d["label"] for d in designs]
    if len(labels) != len(set(labels)):
        raise ValueError(f"Duplicate design labels in study {study_id!r}")

    speeds = [int(s) for s in (contracts.RPM_GRID if speeds_rpm is None else speeds_rpm)]
    study: dict[str, Any] = {
        "study_id": study_id,
        "mode": "steady",
        "runner_type": "race",
        "fuel": fuel,
        "exhausts": list(exhausts),
        "speeds_rpm": speeds,
        "overrides": {
            "CA50": float(calib["ca50"]),
            "K_INTAKE": float(calib["K_INTAKE"]),
        },
        "calibration": {
            "variant": str(calib.get("variant", "")),
            "s_fric": float(calib["s_fric"]),
            "bdur_mult": float(calib["bdur_mult"]),
            "ca50": float(calib["ca50"]),
            "cf_fwd": float(calib["cf_fwd"]),
            "cf_rev": float(calib["cf_rev"]),
            "w_open": float(calib["w_open"]),
            "k_intake": float(calib["K_INTAKE"]),
        },
        "designs": list(designs),
    }
    if notes:
        study["_notes"] = notes
    return study


def _validate_output_folder(output_folder: Path, studies: Sequence[Mapping[str, Any]]) -> str:
    resolved = output_folder.resolve()
    root_norm = str(contracts.PROJECT_ROOT.resolve()).lower().rstrip("\\/")
    out_norm = str(resolved).lower().rstrip("\\/")
    if not resolved.is_absolute() or not out_norm.startswith(root_norm):
        raise ValueError(
            f"output_folder {resolved} must be absolute under {contracts.PROJECT_ROOT}"
        )
    for st in studies:
        sid = str(st["study_id"])
        worst_path = f"{resolved}\\{sid}\\runs\\q12\\IFR03_{sid}_p099_WAVE_Solver_1.wvm"
        if len(worst_path) >= 255:
            raise ValueError(
                f"Worst-case Windows path exceeds 254 chars ({len(worst_path)}): {worst_path}"
            )
    return str(resolved)


def build_campaign_config(
    campaign_id: str,
    campaign_name: str,
    output_folder: Path,
    studies: Sequence[dict[str, Any]],
    *,
    fuel: str = "E10",
    fuel_status: str | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete OVC26-locked campaign specification dict."""
    out_str = _validate_output_folder(output_folder, studies)
    cfg: dict[str, Any] = {
        "campaign_id": campaign_id,
        "campaign_name": campaign_name,
        "output_folder": out_str,
        "fuel": fuel,
        "cam_profile": DEFAULT_CAM_PROFILE,
        "burn_fraction": BURN_FRACTION,
        "solver_settings": {
            "cam_timing_lock": CAM_TIMING_LOCK,
            "tolerance": TOLERANCE,
            "consecutive_cycles": CONSECUTIVE_CYCLES,
            "max_cycles": MAX_CYCLES,
            "max_parallel_solvers": MAX_PARALLEL_SOLVERS,
        },
        "base_parameters": {
            "CD_THR": CD_THR,
            "P_AMB": P_AMB_BAR,
            "T_AMB": T_AMB_K,
            "L_TAP": DEFAULT_L_TAP_MM,
            "L_PRI": DEFAULT_L_PRI_MM,
            "L_SEC": DEFAULT_L_SEC_MM,
            "L_DIFF": DEFAULT_L_DIFF_MM,
            "L_CP": DEFAULT_L_CP_MM,
            "D_CP": DEFAULT_D_CP_MM,
            "BELL_R": DEFAULT_BELL_R,
            "BELL_K": DEFAULT_BELL_K,
            "INJ_X": INJ_X_MM,
            "PLEN_VOL": DEFAULT_PLEN_VOL_MM3,
            "PLEN_D": DEFAULT_PLEN_D_MM,
            "dxi": DX_MESH_MM,
            "dxe": DX_MESH_MM,
        },
        "studies": list(studies),
    }
    if fuel_status:
        cfg["_fuel_status"] = fuel_status
    if extra_meta:
        for k, v in extra_meta.items():
            cfg[k] = v
    return cfg


def _load_rc_modules() -> tuple[Any, Any, Any, Any]:
    """Import Engine Model ``rc_build``/``rc_ext*`` modules read-only (no .pyc writes)."""
    if not ENGINE_SCRIPTS_DIR.is_dir():
        raise FileNotFoundError(f"Engine Model scripts dir not found: {ENGINE_SCRIPTS_DIR}")
    scripts_str = str(ENGINE_SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
    prev_no_bc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        import rc_build as B  # type: ignore[import-not-found]
        import rc_ext as E  # type: ignore[import-not-found]
        import rc_ext2 as X2  # type: ignore[import-not-found]
        import rc_ext4 as X4  # type: ignore[import-not-found]
    finally:
        sys.dont_write_bytecode = prev_no_bc
    return B, E, X2, X4


def _build_ifr03_transforms(
    rc_mods: tuple[Any, Any, Any, Any],
    calib: Mapping[str, Any],
    *,
    fuel: str,
    plenum_variant: str,
    plen_vol_mm3: float,
    mesh_mm: float = float(DX_MESH_MM),
) -> list[Any]:
    """Build the ordered ``rc_ext*`` XML transforms matching LS1/LS3 + RC6 E10."""
    _, E, X2, X4 = rc_mods
    s_fric = float(calib["s_fric"])
    fr = tuple(round(lo + s_fric * (hi - lo), 5) for lo, hi in zip(E.LO_F, E.HI_F))
    transforms: list[Any] = [
        E.t_friction(fr),
        E.t_bdur(float(calib["bdur_mult"])),
        E.t_ca50(float(calib["ca50"])),
        E.t_burn(BURN_FRACTION),
        E.t_cf(float(calib["cf_fwd"]), float(calib["cf_rev"])),
        E.t_woschni(vo=float(calib["w_open"])),
        *X2.ovc26_lock(float(calib["K_INTAKE"])),
    ]
    if fuel.upper() == "E10":
        transforms.append(E.t_e10(None))
    if plenum_variant.upper() == "B":
        transforms.append(X4.t_plenum5(vol=float(plen_vol_mm3)))
    transforms.extend([X2.t_dx_cap(float(mesh_mm)), X2.t_traces()])
    return transforms


def _write_csv_preserve_order(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    keys: list[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_run_plan_csv(path: Path, plan_rows: Sequence[Mapping[str, Any]], sid: str) -> Path:
    rows_out = []
    for row in plan_rows:
        r = dict(row)
        r["rundir"] = f"{sid} runs"
        rows_out.append(r)
    fieldnames = [
        "chunk",
        "queue",
        "study",
        "file",
        "kind",
        "cases",
        "est_min",
        "transient",
        "check_n",
        "rundir",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows_out)
    return path


def _build_e10_anchor_campaign(
    *,
    campaign_id: str,
    campaign_name: str,
    study_prefix: str,
    run_folder_name: str,
    geometries: Sequence[Mapping[str, Any]],
    fuels_cfg: Mapping[str, Any],
    split_role: str,
) -> dict[str, Any]:
    e10_cfg = fuels_cfg["E10"]
    studies: list[dict[str, Any]] = []
    for bound in ("upper", "lower"):
        calib = select_calibration(fuels_cfg, "E10", bound)
        designs = [
            build_design_entry(
                g,
                label=f"LS3{g['plenum_variant']}_R{int(g['L_RUN'])}_D{int(g['D_RUN'])}_{bound}",
            )
            for g in geometries
        ]
        studies.append(
            build_study(
                f"{study_prefix}_{bound}",
                designs,
                fuel="E10",
                calib=calib,
                notes=(
                    f"E10 {bound} bound ({calib.get('variant', bound)}), "
                    "IFR03 RC1-D + OVC26 + 5 mm mesh + E10.fue + RC6 AFR schedule."
                ),
            )
        )

    return build_campaign_config(
        campaign_id,
        campaign_name,
        contracts.PROJECT_ROOT / "wave_configs" / "e10_anchor" / run_folder_name,
        studies,
        fuel="E10",
        fuel_status=str(e10_cfg.get("status", "provisional_placeholder")),
        extra_meta={
            "_builder": "rc_ext_ifr03_ovc26",
            "_base_model": "IFR03 N27C r006 + IFR03 N27A p001 + RC1-D + ovc26_lock",
            "_split_role": split_role,
            "_needs_user_confirmation": bool(e10_cfg.get("needs_user_confirmation", True)),
            "_afr_schedule_rpm_to_afr": {str(k): v for k, v in RC6_E10_AFR_SCHEDULE.items()},
            "_plan_ref": "PLAN.md §1.3 (T-16); do not execute without user approval (D4).",
        },
    )


def build_e10_anchor_configs(
    fuels_path: Path = contracts.FUELS_CONFIG,
) -> dict[str, dict[str, Any]]:
    """Build the E10 anchor-sweep train (624 cases) and holdout (156 cases) specs."""
    fuels_cfg = load_fuels_config(fuels_path)
    return {
        "e10_anchor_train": _build_e10_anchor_campaign(
            campaign_id="E10AT",
            campaign_name="E10 anchor sweep train (8 LS1/LS3 geometries x upper/lower)",
            study_prefix="E10AT",
            run_folder_name="e10_anchor_train",
            geometries=E10_ANCHOR_TRAIN_GEOMETRIES,
            fuels_cfg=fuels_cfg,
            split_role="train",
        ),
        "e10_anchor_holdout": _build_e10_anchor_campaign(
            campaign_id="E10AH",
            campaign_name="E10 anchor sweep validation holdout (2 LS1/LS3 geometries x upper/lower)",
            study_prefix="E10AH",
            run_folder_name="e10_anchor_holdout",
            geometries=E10_ANCHOR_HOLDOUT_GEOMETRIES,
            fuels_cfg=fuels_cfg,
            split_role="holdout",
        ),
    }


def _emit_ifr03_campaign(
    cfg: Mapping[str, Any],
    out_dir: Path,
    rc_mods: tuple[Any, Any, Any, Any],
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Emit ``.wvmx`` models, ``study variants.csv``, ``run plan.csv``, and ``build info.json``."""
    B, _, X2, X4 = rc_mods
    sid = str(cfg["campaign_id"])
    split_role = str(cfg.get("_split_role", ""))
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    plan: list[dict[str, Any]] = []
    variants: list[dict[str, Any]] = []
    written_wvmx: list[Path] = []

    for study in cfg["studies"]:
        calib = study["calibration"]
        calib_for_tr = dict(calib)
        calib_for_tr["K_INTAKE"] = calib["k_intake"]
        speeds = [int(s) for s in study["speeds_rpm"]]
        bound = str(study["study_id"]).split("_")[-1]
        fuel = str(study["fuel"]).upper()

        for d in study["designs"]:
            pv = str(d["plenum_variant"]).upper()
            l_run = float(d["L_RUN"])
            d_run = float(d["D_RUN"])
            plen_vol = float(d["PLEN_VOL"])
            design_key = f"E10A_{pv}_R{int(round(l_run))}_D{int(round(d_run))}"
            B.DESIGNS[design_key] = {
                "L_RUN": l_run,
                "D_RUN": d_run,
                "ST_DD": float(d["ST_DD"]),
                "PLEN_VOL": plen_vol,
                "PLEN_D": float(d["PLEN_D"]),
                "L_PRI": float(d["overrides"]["L_PRI"]),
                "L_TAP": float(d["L_TAP"]),
                "L_SEC": float(d["L_SEC"]),
                "INJ_X": float(d["overrides"]["INJ_X"]),
            }

            transforms = _build_ifr03_transforms(
                rc_mods,
                calib_for_tr,
                fuel=fuel,
                plenum_variant=pv,
                plen_vol_mm3=plen_vol,
                mesh_mm=float(DX_MESH_MM),
            )
            file_stem = f"{sid}{pv} R{int(round(l_run))} D{int(round(d_run))} {bound}"
            wvmx_path = models_dir / f"{file_stem}.wvmx"
            rows, facts, tpl = X2.build_file_wide(
                "IFR03", speeds, [design_key], transforms, str(wvmx_path)
            )
            written_wvmx.append(wvmx_path)

            extra = {
                "fuel": fuel,
                "fuel_status": str(cfg.get("_fuel_status", "")),
                "split_role": split_role,
                "bound": bound,
                "calib_variant": str(calib.get("variant", bound)),
                "plenum_variant": pv,
                "runner": int(round(l_run)),
                "D_RUN_mm": int(round(d_run)),
                "geom_id": str(d["geom_id"]),
                "group_id": str(d["group_id"]),
                "mesh_mm": int(DX_MESH_MM),
                "P_AMB": P_AMB_BAR,
                "T_AMB": T_AMB_K,
                "CD_THR": CD_THR,
                "s_fric": float(calib["s_fric"]),
                "bdur_mult": float(calib["bdur_mult"]),
                "ca50": float(calib["ca50"]),
                "cf_fwd": float(calib["cf_fwd"]),
                "cf_rev": float(calib["cf_rev"]),
                "w_open": float(calib["w_open"]),
                "k_intake": float(calib["k_intake"]),
            }
            variants.extend(
                X2.variant_rows2(
                    file_stem,
                    "IFR03",
                    str(calib.get("variant") or bound),
                    rows,
                    facts,
                    tpl,
                    extra,
                )
            )
            plan.append(
                {
                    "file": file_stem,
                    "kind": "IFR03",
                    "cases": len(rows),
                    "fac": float(X4.FAC5),
                }
            )

    plan_rows, chunk_mins = X2.chunk_plan2(plan)
    _write_run_plan_csv(out_dir / f"{sid} run plan.csv", plan_rows, sid)
    _write_csv_preserve_order(out_dir / f"{sid} study variants.csv", variants)
    build_info = {
        "step": sid,
        "title": cfg["campaign_name"],
        "split_role": split_role,
        "fuel": cfg["fuel"],
        "fuel_status": cfg.get("_fuel_status"),
        "needs_user_confirmation": cfg.get("_needs_user_confirmation", True),
        "base_model": cfg.get("_base_model"),
        "lock": X2.LOCK,
        "files": plan,
        "chunks": len(chunk_mins),
        "chunk_est_min": [round(float(m), 1) for m in chunk_mins],
        "est_total_min": round(float(sum(chunk_mins)), 1),
        "cases": sum(int(p["cases"]) for p in plan),
        "no_solver_launch": True,
    }
    (out_dir / f"{sid} build info.json").write_text(
        json.dumps(build_info, indent=2) + "\n", encoding="utf-8"
    )
    return variants, written_wvmx


def write_e10_anchor_configs(
    out_dir: Path = E10_ANCHOR_DIR,
    fuels_path: Path = contracts.FUELS_CONFIG,
) -> list[Path]:
    """Build and write the E10 anchor-sweep `.wvmx` models and per-case tables.

    Uses Engine Model's ``rc_build``/``rc_ext*`` XML transforms read-only so all
    seven calibration inputs, the 5-junction plenum for variant ``B``, OVC26
    locks, 5 mm mesh cap, and ``E10.fue`` + RC6 AFR schedule are actually
    applied in ``session.xml`` and recorded in ``* study variants.csv``.
    Never launches WAVE or edits files under ``M:\\Documents\\Engine Model``.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Remove stale build_from_config.ps1 JSONs that lacked 5 calib inputs and 5J plenum.
    for stale_name in ("e10_anchor_train.json", "e10_anchor_holdout.json"):
        stale = out_path / stale_name
        if stale.is_file():
            stale.unlink()

    configs = build_e10_anchor_configs(fuels_path=fuels_path)
    rc_mods = _load_rc_modules()

    all_variants: list[dict[str, Any]] = []
    written_paths: list[Path] = []
    manifest_splits: dict[str, Any] = {}

    for split_name, cfg in configs.items():
        split_dir = out_path / split_name
        variants, wvmx_files = _emit_ifr03_campaign(cfg, split_dir, rc_mods)
        sid = str(cfg["campaign_id"])
        all_variants.extend(variants)
        written_paths.extend(
            [
                split_dir / f"{sid} study variants.csv",
                split_dir / f"{sid} run plan.csv",
                split_dir / f"{sid} build info.json",
                *wvmx_files,
            ]
        )
        manifest_splits[split_name] = {
            "campaign_id": sid,
            "split_role": cfg["_split_role"],
            "cases": len(variants),
            "files": len(wvmx_files),
            "study_variants_csv": str((split_dir / f"{sid} study variants.csv").relative_to(out_path)),
            "run_plan_csv": str((split_dir / f"{sid} run plan.csv").relative_to(out_path)),
            "build_info_json": str((split_dir / f"{sid} build info.json").relative_to(out_path)),
        }

    combined_csv = _write_csv_preserve_order(
        out_path / "e10_anchor_study_variants.csv", all_variants
    )
    manifest_path = out_path / "e10_anchor_manifest.json"
    manifest = {
        "plan_ref": "PLAN.md §1.3 (T-16)",
        "builder": "rc_ext_ifr03_ovc26",
        "base_model": "IFR03 N27C r006 + IFR03 N27A p001 + RC1-D + ovc26_lock",
        "fuel": "E10",
        "fuel_status": configs["e10_anchor_train"]["_fuel_status"],
        "needs_user_confirmation": configs["e10_anchor_train"]["_needs_user_confirmation"],
        "total_cases": len(all_variants),
        "combined_study_variants_csv": combined_csv.name,
        "shared_group_id_note": (
            "Holdout (255, 50, B) shares group_id with training (255, 50, A); "
            "any E10 Gate 1 fold must hold out the whole group."
        ),
        "no_solver_launch": True,
        "splits": manifest_splits,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    written_paths.extend([combined_csv, manifest_path])
    return written_paths


def write_shortlist_config(
    rows: pd.DataFrame | Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    campaign_id: str,
    campaign_name: str,
    fuel: str = "E85",
    bounds: Sequence[str] = ("upper", "lower"),
    output_folder: Path | None = None,
    fuels_path: Path = contracts.FUELS_CONFIG,
) -> Path:
    """Write a ``build_from_config.ps1`` JSON config for a candidate shortlist table."""
    records = (
        rows.to_dict(orient="records")
        if isinstance(rows, pd.DataFrame)
        else [dict(r) for r in rows]
    )
    if not records:
        raise ValueError("Shortlist rows must be non-empty")

    fuels_cfg = load_fuels_config(fuels_path)
    fuel_key = fuel.upper()
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    run_folder = output_folder or (contracts.PROJECT_ROOT / "wave_runs" / out_file.stem)

    studies: list[dict[str, Any]] = []
    for bound in bounds:
        calib = select_calibration(fuels_cfg, fuel_key, bound)
        designs = [
            build_design_entry(
                row,
                label=str(row.get("candidate_id") or f"{campaign_id}_{idx + 1:02d}_{bound}"),
            )
            for idx, row in enumerate(records)
        ]
        studies.append(
            build_study(
                f"{campaign_id}_{bound}",
                designs,
                fuel=fuel_key,
                calib=calib,
            )
        )

    cfg = build_campaign_config(
        campaign_id,
        campaign_name,
        run_folder,
        studies,
        fuel=fuel_key,
        fuel_status=str(fuels_cfg[fuel_key].get("status", "")),
    )
    out_file.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return out_file


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to write E10 anchor-sweep WAVE models and variant tables."""
    parser = argparse.ArgumentParser(
        description="Write OVC26-locked IFR03 E10 anchor-sweep models and variant tables."
    )
    parser.add_argument(
        "--e10-anchor",
        action="store_true",
        help="Write the E10 anchor-sweep train and holdout models/tables (780 cases total).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=E10_ANCHOR_DIR,
        help=f"Output directory for E10 anchor artifacts (default: {E10_ANCHOR_DIR}).",
    )
    parser.add_argument(
        "--fuels-config",
        type=Path,
        default=contracts.FUELS_CONFIG,
        help="Path to config/fuels.json.",
    )
    args = parser.parse_args(argv)

    if args.e10_anchor:
        written = write_e10_anchor_configs(out_dir=args.out_dir, fuels_path=args.fuels_config)
        for p in written:
            print(p)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
