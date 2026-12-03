"""Dataset loaders and fuel-pairing utilities for the OVC26 surrogate (PLAN.md §§1–3).

All constants, schemas, ID hashes, and fuel descriptor helpers are imported from
``src.surrogate.contracts``. Source files in ``M:\\Documents\\Engine Model`` are
accessed strictly read-only.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from src.surrogate.contracts import (
    ALL_TARGETS,
    CALIB_COLS,
    CAT_COLS,
    DATA_WIDE,
    DESIGN_COLS,
    FIDELITIES,
    FUEL_COLS,
    FUEL_NAMES,
    FUELS,
    ID_COLS,
    PLEN_VOL_MM3_PER_L,
    RC6_RESULTS_CSV,
    RC6_VARIANTS_CSV,
    RPM_GRID,
    TARGET_SOURCE,
    CurveSet,
    fuel_descriptors,
    make_geom_id,
    make_group_id,
)

RC6_PATHS: tuple[Path, Path] = (RC6_RESULTS_CSV, RC6_VARIANTS_CSV)
_BANNED_COL_RE = re.compile(r"^(?:EGT|TEXH|TW_)", re.IGNORECASE)
_EXTRA_ID_COLS: tuple[str, ...] = ("file", "variant", "design")


def _assert_no_banned_columns(columns: Iterable[str], source_label: str) -> None:
    """Raise ``ValueError`` if any column matches banned EGT/TEXH/TW_ patterns."""
    banned = [str(c) for c in columns if _BANNED_COL_RE.match(str(c))]
    if banned:
        raise ValueError(f"Banned EGT/TEXH/TW_ columns in {source_label}: {banned}")


def _normalize_fuels(fuels: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(fuels, str):
        fuels_t = (fuels,)
    else:
        fuels_t = tuple(str(f) for f in fuels)
    if not fuels_t:
        raise ValueError("fuels must be non-empty")
    unknown = set(fuels_t) - set(FUEL_NAMES)
    if unknown:
        raise ValueError(f"Unknown fuels {sorted(unknown)}; expected subset of {FUEL_NAMES}")
    return fuels_t


def _normalize_meshes(mesh_mm: int | Sequence[int] | None) -> tuple[int, ...] | None:
    if mesh_mm is None:
        return None
    if isinstance(mesh_mm, bool):
        raise ValueError("mesh_mm cannot be a bool")
    if isinstance(mesh_mm, (int, np.integer)):
        meshes = (int(mesh_mm),)
    else:
        meshes = tuple(int(m) for m in mesh_mm)
    if not meshes:
        raise ValueError("mesh_mm sequence must be non-empty")
    unknown = set(meshes) - set(FIDELITIES)
    if unknown:
        raise ValueError(f"Unknown mesh_mm {sorted(unknown)}; expected subset of {FIDELITIES}")
    return meshes


def _wide_df_to_curveset(df: pd.DataFrame) -> CurveSet:
    """Convert a filtered wide-parquet DataFrame into a validated ``CurveSet``."""
    n = len(df)
    r = RPM_GRID.size
    if n == 0:
        empty_ids = pd.DataFrame(columns=list(ID_COLS) + list(_EXTRA_ID_COLS))
        empty_ids["mesh_mm"] = empty_ids["mesh_mm"].astype(np.int64)
        return CurveSet(
            ids=empty_ids,
            X_design=np.empty((0, len(DESIGN_COLS)), dtype=np.float64),
            X_cat=np.empty((0, len(CAT_COLS)), dtype=np.float64),
            X_calib=np.empty((0, len(CALIB_COLS)), dtype=np.float64),
            X_fuel=np.empty((0, len(FUEL_COLS)), dtype=np.float64),
            Y={t: np.empty((0, r), dtype=np.float64) for t in ALL_TARGETS},
            mask={t: np.empty((0, r), dtype=bool) for t in ALL_TARGETS},
            rpm=RPM_GRID.copy(),
        )

    df = df.reset_index(drop=True)
    # Compute IDs before converting PLEN_VOL from mm^3 to L.
    geom_id = make_geom_id(df)
    group_id = make_group_id(df)

    curve_id = pd.Series(
        [
            f"{ds}:{fn}:{var}:{des}"
            for ds, fn, var, des in zip(df["dataset"], df["file"], df["variant"], df["design"])
        ],
        dtype="object",
    )
    fuel_series = df["fuel"].astype(str) if "fuel" in df.columns else pd.Series(["E85"] * n, dtype="object")

    ids = pd.DataFrame(
        {
            "curve_id": curve_id,
            "geom_id": geom_id,
            "group_id": group_id,
            "dataset": df["dataset"].astype(str),
            "mesh_mm": df["mesh_mm"].astype(np.int64),
            "plenum_variant": df["plenum_variant"].astype(str),
            "calib_bound": df["calib_bound"].astype(str),
            "fuel": fuel_series,
            "file": df["file"].astype(str),
            "variant": df["variant"].astype(str),
            "design": df["design"].astype(str),
        }
    )

    x_design = np.column_stack(
        [
            df["L_RUN"].to_numpy(dtype=np.float64),
            df["D_RUN"].to_numpy(dtype=np.float64),
            df["PLEN_VOL"].to_numpy(dtype=np.float64) / PLEN_VOL_MM3_PER_L,
            df["L_PRI"].to_numpy(dtype=np.float64),
            df["L_TAP"].to_numpy(dtype=np.float64),
        ]
    )

    x_cat = np.column_stack(
        [
            (df["plenum_variant"].astype(str) == "B").to_numpy(dtype=np.float64),
            df["has_h40_taper"].astype(bool).to_numpy(dtype=np.float64),
            (df["mesh_mm"].to_numpy(dtype=np.int64) == 25).astype(np.float64),
        ]
    )

    x_calib = df[list(CALIB_COLS)].to_numpy(dtype=np.float64)

    x_fuel = np.empty((n, len(FUEL_COLS)), dtype=np.float64)
    has_afr = "AFR" in df.columns
    for fuel_name, idx in ids.groupby("fuel").groups.items():
        idx_arr = np.asarray(list(idx), dtype=np.int64)
        if has_afr:
            afr_vals = pd.to_numeric(df.loc[idx_arr, "AFR"], errors="coerce").to_numpy(dtype=np.float64)
            afr_vals = np.where(np.isfinite(afr_vals) & (afr_vals > 0), afr_vals, FUELS[fuel_name]["afr_nominal"])
        else:
            afr_vals = np.full(idx_arr.size, FUELS[fuel_name]["afr_nominal"], dtype=np.float64)
        x_fuel[idx_arr] = fuel_descriptors(fuel_name, afr_vals)

    conv = np.vstack(df["converged_mask"].to_numpy()).astype(bool)
    y_dict: dict[str, np.ndarray] = {}
    m_dict: dict[str, np.ndarray] = {}
    for target, src_col in TARGET_SOURCE.items():
        raw = np.vstack(df[src_col].to_numpy()).astype(np.float64)
        m = conv & np.isfinite(raw)
        y_dict[target] = np.where(m, raw, np.nan)
        m_dict[target] = m

    cs = CurveSet(
        ids=ids,
        X_design=x_design,
        X_cat=x_cat,
        X_calib=x_calib,
        X_fuel=x_fuel,
        Y=y_dict,
        mask=m_dict,
        rpm=RPM_GRID.copy(),
    )
    cs.validate()
    return cs


def load_curves(
    path: Path | str = DATA_WIDE,
    *,
    mesh_mm: int | Sequence[int] | None = None,
    fuels: Sequence[str] = ("E85",),
) -> CurveSet:
    """Load ``train_eligible`` OVC26 curves from ``ovc26_curves_wide.parquet``."""
    p = Path(path)
    df = pd.read_parquet(p)
    _assert_no_banned_columns(df.columns, str(p))

    fuels_t = _normalize_fuels(fuels)
    meshes_t = _normalize_meshes(mesh_mm)

    df = df[df["train_eligible"].astype(bool)].copy()
    if len(df) > 0:
        if not df["ovc26_compliant"].astype(bool).all():
            raise ValueError("train_eligible contains non-OVC26 rows")
        if df["has_h40_taper"].astype(bool).any():
            raise ValueError("train_eligible contains H40 taper rows")

    if "fuel" not in df.columns:
        df["fuel"] = "E85"
    else:
        df["fuel"] = df["fuel"].astype(str)

    df = df[df["fuel"].isin(fuels_t)]
    if meshes_t is not None:
        df = df[df["mesh_mm"].isin(meshes_t)]

    return _wide_df_to_curveset(df)


def load_h40(path: Path | str = DATA_WIDE) -> CurveSet:
    """Load H40 combustion-taper curves (``LS2``, ``rpm > 10,000`` only) from ``ovc26_curves_wide.parquet``.

    Speeds ``<= 10,000 rpm`` duplicate ``LS1`` without taper and are masked out
    (``mask[t] = False``, ``Y[t] = NaN``). Curves left with no valid point across
    any target are dropped.
    """
    p = Path(path)
    df = pd.read_parquet(p)
    _assert_no_banned_columns(df.columns, str(p))

    mask = df["has_h40_taper"].astype(bool)
    if "model" in df.columns:
        mask = mask & (df["model"].astype(str) == "IFR03")
    df = df[mask].copy()
    cs = _wide_df_to_curveset(df)
    if len(cs) == 0:
        return cs

    le_10k = cs.rpm <= 10000.0
    keep = np.zeros(len(cs), dtype=bool)
    for t in ALL_TARGETS:
        cs.mask[t][:, le_10k] = False
        cs.Y[t][:, le_10k] = np.nan
        keep |= cs.mask[t].any(axis=1)

    cs = cs.subset(np.flatnonzero(keep))
    cs.validate()
    return cs


def _extract_rc6_calibration(facts: dict[str, Any]) -> tuple[float, float, float, float, float, float, float]:
    """Extract ``CALIB_COLS`` values from an RC6 ``facts`` JSON dictionary."""
    fric = facts.get("friction")
    s_fric = (float(fric[0]) - 0.3) / 0.2 if fric else 0.0
    bdur_mult = float(facts["bdur_mult"])
    ca50 = float(facts["ca50"])
    cf = facts.get("cf", [1.0, 1.0])
    cf_fwd = float(cf[0])
    cf_rev = float(cf[1])
    woschni = facts.get("woschni")
    w_open = float(woschni[0]) if (woschni and woschni[0] is not None) else 1.0
    k_intake = float(facts["kintake"])
    return s_fric, bdur_mult, ca50, cf_fwd, cf_rev, w_open, k_intake


def _validate_rc6_ovc26(v0: pd.Series, facts: dict[str, Any], file_name: str) -> None:
    if str(v0["model"]) != "IFR03":
        raise ValueError(f"RC6 {file_name}: expected model=IFR03, got {v0['model']!r}")
    if not math.isclose(float(facts.get("cd", math.nan)), 0.92, abs_tol=1e-6):
        raise ValueError(f"RC6 {file_name}: cd != 0.92")
    if not math.isclose(float(facts.get("burn", math.nan)), 1.0, abs_tol=1e-6):
        raise ValueError(f"RC6 {file_name}: burn != 1.0")
    amb = facts.get("ambient", [])
    if (
        len(amb) < 3
        or not math.isclose(float(amb[0]), 293.15, abs_tol=1e-4)
        or not math.isclose(float(amb[1]), 0.9785, abs_tol=1e-6)
        or str(amb[2]) != "dry"
    ):
        raise ValueError(f"RC6 {file_name}: invalid OVC26 ambient {amb!r}")
    mc = facts.get("manual_cams", {})
    if (
        not math.isclose(float(mc.get("intake_scale", math.nan)), 0.917808, abs_tol=1e-4)
        or not math.isclose(float(mc.get("exhaust_scale", math.nan)), 0.984375, abs_tol=1e-4)
    ):
        raise ValueError(f"RC6 {file_name}: invalid manual_cams {mc!r}")


def load_rc6(paths: tuple[Path | str, Path | str] = RC6_PATHS) -> CurveSet:
    """Load paired E85/E10 25 mm RC6 curves (read-only) with per-target masks."""
    res_path, var_path = Path(paths[0]), Path(paths[1])
    res_df = pd.read_csv(res_path)
    var_df = pd.read_csv(var_path)
    _assert_no_banned_columns(res_df.columns, str(res_path))
    _assert_no_banned_columns(var_df.columns, str(var_path))

    res_files = set(res_df["file"].astype(str))
    var_files = set(var_df["file"].astype(str))
    if res_files != var_files:
        raise ValueError(f"RC6 file mismatch between results and variants: {res_files ^ var_files}")

    rpm_to_idx = {int(round(r)): i for i, r in enumerate(RPM_GRID)}
    res_groups = {str(k): g for k, g in res_df.groupby("file")}
    var_groups = {str(k): g for k, g in var_df.groupby("file")}

    meta_rows: list[tuple[tuple[int, float, float, str], str, pd.DataFrame, pd.DataFrame, dict[str, Any]]] = []
    for fname in res_files:
        v_sub = var_groups[fname]
        r_sub = res_groups[fname]
        v0 = v_sub.iloc[0]
        facts = json.loads(str(v0["facts"]))
        _validate_rc6_ovc26(v0, facts, fname)
        fuel = str(v0["fuel"])
        ca50 = float(facts["ca50"])
        bdur_mult = float(facts["bdur_mult"])
        sort_key = (0 if fuel == "E85" else 1, ca50, bdur_mult, fname)
        meta_rows.append((sort_key, fname, r_sub, v_sub, facts))

    meta_rows.sort(key=lambda item: item[0])
    n = len(meta_rows)
    r = RPM_GRID.size

    id_records: list[dict[str, Any]] = []
    geom_records: list[dict[str, Any]] = []
    x_design = np.empty((n, len(DESIGN_COLS)), dtype=np.float64)
    x_cat = np.zeros((n, len(CAT_COLS)), dtype=np.float64)
    x_calib = np.empty((n, len(CALIB_COLS)), dtype=np.float64)
    x_fuel = np.empty((n, len(FUEL_COLS)), dtype=np.float64)

    y_dict = {t: np.full((n, r), np.nan, dtype=np.float64) for t in ALL_TARGETS}
    m_dict = {t: np.zeros((n, r), dtype=bool) for t in ALL_TARGETS}

    for c_idx, (_, fname, r_sub, v_sub, facts) in enumerate(meta_rows):
        v0 = v_sub.iloc[0]
        fuel = str(v0["fuel"])
        plenum_variant = "B" if "plenum5" in facts else "A"

        l_run = float(v0["L_RUN"])
        d_run = float(v0["D_RUN"])
        plen_vol_mm3 = float(v0["PLEN_VOL"])
        l_pri_raw = v0["L_PRI"] if "L_PRI" in v0.index else np.nan
        l_pri = float(l_pri_raw) if pd.notna(l_pri_raw) and str(l_pri_raw).strip() != "" else 230.0
        l_tap = float(v0["L_TAP"])

        geom_records.append(
            {
                "L_RUN": l_run,
                "D_RUN": d_run,
                "PLEN_VOL": plen_vol_mm3,
                "L_PRI": l_pri,
                "L_TAP": l_tap,
                "plenum_variant": plenum_variant,
            }
        )
        id_records.append(
            {
                "curve_id": f"RC6:{fname}:{v0['variant']}:{v0['design']}",
                "dataset": "RC6",
                "mesh_mm": 25,
                "plenum_variant": plenum_variant,
                "calib_bound": "rc6_knock",
                "fuel": fuel,
                "file": fname,
                "variant": str(v0["variant"]),
                "design": str(v0["design"]),
            }
        )

        x_design[c_idx] = [l_run, d_run, plen_vol_mm3 / PLEN_VOL_MM3_PER_L, l_pri, l_tap]
        x_cat[c_idx] = [1.0 if plenum_variant == "B" else 0.0, 0.0, 1.0]
        x_calib[c_idx] = _extract_rc6_calibration(facts)

        mean_afr = float(pd.to_numeric(v_sub["AFR"], errors="raise").mean())
        x_fuel[c_idx] = fuel_descriptors(fuel, mean_afr)[0]

        seen_rpms: set[int] = set()
        for _, row in r_sub.iterrows():
            rpm_int = int(round(float(row["SPEED"])))
            if rpm_int not in rpm_to_idx:
                raise ValueError(f"RC6 {fname}: unexpected speed {rpm_int}")
            if rpm_int in seen_rpms:
                raise ValueError(f"RC6 {fname}: duplicate speed {rpm_int}")
            seen_rpms.add(rpm_int)
            if int(row["conv"]) != 1:
                continue
            r_idx = rpm_to_idx[rpm_int]
            torq = float(row["TORQSI"])
            pmax = max(float(row["PMAXSI1"]), float(row["PMAXSI2"]))
            if math.isfinite(torq):
                y_dict["torque_nm"][c_idx, r_idx] = torq
                m_dict["torque_nm"][c_idx, r_idx] = True
            if math.isfinite(pmax):
                y_dict["pcp_bar"][c_idx, r_idx] = pmax
                m_dict["pcp_bar"][c_idx, r_idx] = True

    geom_df = pd.DataFrame(geom_records)
    ids = pd.DataFrame(id_records)
    ids["geom_id"] = make_geom_id(geom_df)
    ids["group_id"] = make_group_id(geom_df)
    ordered_cols = list(ID_COLS) + list(_EXTRA_ID_COLS)
    ids = ids[ordered_cols]

    cs = CurveSet(
        ids=ids,
        X_design=x_design,
        X_cat=x_cat,
        X_calib=x_calib,
        X_fuel=x_fuel,
        Y=y_dict,
        mask=m_dict,
        rpm=RPM_GRID.copy(),
    )
    cs.validate()
    return cs


def pair_fuel_rows(
    cs: CurveSet,
    *,
    fuel_a: str = "E85",
    fuel_b: str = "E10",
    calib_atol: float = 1e-6,
) -> np.ndarray:
    """Return ``(P, 2)`` int64 index pairs matching ``fuel_a`` and ``fuel_b`` rows."""
    cs.validate()
    if fuel_a not in FUEL_NAMES or fuel_b not in FUEL_NAMES:
        raise ValueError(f"Fuels must be in {FUEL_NAMES}; got {fuel_a!r}, {fuel_b!r}")
    if fuel_a == fuel_b:
        raise ValueError("fuel_a and fuel_b must differ")

    fuels = cs.ids["fuel"].astype(str).to_numpy()
    a_all = np.flatnonzero(fuels == fuel_a)
    b_all = np.flatnonzero(fuels == fuel_b)
    if a_all.size == 0 or b_all.size == 0:
        return np.empty((0, 2), dtype=np.int64)

    geoms = cs.ids["geom_id"].astype(str).to_numpy()
    meshes = cs.ids["mesh_mm"].to_numpy(dtype=np.int64)
    h40s = np.rint(cs.X_cat[:, 1]).astype(np.int64)

    def _index_by_key(indices: np.ndarray) -> dict[tuple[str, int, int], list[int]]:
        buckets: dict[tuple[str, int, int], list[int]] = {}
        for idx in indices:
            key = (geoms[idx], int(meshes[idx]), int(h40s[idx]))
            buckets.setdefault(key, []).append(int(idx))
        return buckets

    a_buckets = _index_by_key(a_all)
    b_buckets = _index_by_key(b_all)

    pairs: list[tuple[int, int]] = []
    for key, a_indices in a_buckets.items():
        b_indices = b_buckets.get(key)
        if not b_indices:
            continue
        for pos, i in enumerate(a_indices):
            for prev in a_indices[:pos]:
                if np.allclose(cs.X_calib[i], cs.X_calib[prev], atol=calib_atol, rtol=0.0):
                    raise ValueError(
                        f"Duplicate {fuel_a} calibration row for key {key} at indices {prev} and {i}"
                    )
            matches = [j for j in b_indices if np.allclose(cs.X_calib[i], cs.X_calib[j], atol=calib_atol, rtol=0.0)]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous {fuel_b} matches for {fuel_a} index {i}: {matches}")
            if len(matches) == 1:
                pairs.append((i, matches[0]))

    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    pairs.sort()
    return np.asarray(pairs, dtype=np.int64)


def concat_curvesets(sets: Sequence[CurveSet]) -> CurveSet:
    """Concatenate multiple validated ``CurveSet`` objects along the curve axis."""
    if not sets:
        raise ValueError("concat_curvesets requires at least one CurveSet")
    ref_rpm = sets[0].rpm
    for cs in sets:
        cs.validate()
        if not np.array_equal(cs.rpm, ref_rpm):
            raise ValueError("All CurveSets must share the same rpm grid")

    ids = pd.concat([cs.ids for cs in sets], ignore_index=True)
    x_design = np.concatenate([cs.X_design for cs in sets], axis=0)
    x_cat = np.concatenate([cs.X_cat for cs in sets], axis=0)
    x_calib = np.concatenate([cs.X_calib for cs in sets], axis=0)
    x_fuel = np.concatenate([cs.X_fuel for cs in sets], axis=0)
    y_dict = {t: np.concatenate([cs.Y[t] for cs in sets], axis=0) for t in ALL_TARGETS}
    m_dict = {t: np.concatenate([cs.mask[t] for cs in sets], axis=0) for t in ALL_TARGETS}

    out = CurveSet(
        ids=ids,
        X_design=x_design,
        X_cat=x_cat,
        X_calib=x_calib,
        X_fuel=x_fuel,
        Y=y_dict,
        mask=m_dict,
        rpm=ref_rpm.copy(),
    )
    out.validate()
    return out
