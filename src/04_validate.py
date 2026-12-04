"""Run grouped K-fold validation, Gates 1-5, literature audit, and plots (PLAN §8, TEST_INFRA §3.2 item 6).

CLI:
    python src/04_validate.py [--data-path <parquet>] [--models-dir <dir>]
        [--out-dir <reports_dir>] [--predictions-override <path>]
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import hw_guard, scoring  # noqa: E402
from src.surrogate import contracts as c  # noqa: E402
from src.surrogate import metrics as M, physics, plots  # noqa: E402

if TYPE_CHECKING:
    from src.surrogate.predict import Surrogate

log = logging.getLogger(__name__)

DEFAULT_MODELS = ROOT / "models"
DEFAULT_REPORTS = ROOT / "reports"
BLAIR_DELTA_LIMIT_RPM = 400.0
SOBOL_AUDIT_COUNT = 16384  # >= 10,000 per TEST_INFRA T1-F10-03
MIN_METHOD_B_POINTS = 12
LS1_LENGTHS = (215.0, 235.0, 255.0, 275.0, 295.0)
LS3_BORES = (52.0, 54.0, 56.0)


def _extract_curve_matrix(df: pd.DataFrame, col: str) -> np.ndarray:
    """Extract an (N, 39) float64 matrix from an object-array column or flat col_0..38 columns."""
    if col in df.columns:
        return np.vstack([np.asarray(v, dtype=np.float64) for v in df[col]])
    pref = f"{col}_"
    cols = sorted((k for k in df.columns if k.startswith(pref)), key=lambda s: int(s.split("_")[-1]))
    if len(cols) != c.N_RPM:
        raise KeyError(f"missing curve column {col!r} (or {c.N_RPM} {pref}* columns)")
    return df[cols].to_numpy(dtype=np.float64)


def _slice_key(plenum: str, bound: str) -> str:
    tag = "1J" if str(plenum).strip() == "A" else "5J"
    return f"{tag}_{str(bound).strip()}"


def _evaluate_gate_1(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    mask: np.ndarray,
    fuel_labels: np.ndarray,
    rc6_loco: dict[str, float] | None,
) -> dict[str, Any]:
    """Gate 1: mid-band 7,000-10,500 rpm RMSE <= 0.15 kW on E85; report 10,750-12,500 rpm."""
    stats = M.band_rmse(
        y_true_kw,
        y_pred_kw,
        mask=mask,
        rpm=c.RPM_GRID,
        bands={"midband": c.GATE1_BAND, "highband": c.HIGH_BAND_REPORT},
        fuel=fuel_labels,
    )
    e85 = stats.get("E85", {"midband": float("nan"), "highband": float("nan")})
    mid = float(e85["midband"])
    high = float(e85["highband"])
    passed = bool(np.isfinite(mid) and mid <= c.GATE1_RMSE_KW)
    return {
        "passed": passed,
        "threshold_kw": c.GATE1_RMSE_KW,
        "midband_rmse_kw": mid,
        "highband_rmse_kw": high,
        "per_fuel": {
            "E85": {
                "status": "validated" if passed else "failed",
                "midband_rmse_kw": mid,
                "highband_rmse_kw": high,
                "passed": passed,
            },
            "E10": {
                "status": "not_validated",
                "rc6_loco_rmse": rc6_loco or {},
                "passed": None,
            },
        },
    }


def _evaluate_gate_2(
    y_true_kw: np.ndarray,
    y_pred_kw: np.ndarray,
    mask: np.ndarray,
    plenum: np.ndarray,
    bound: np.ndarray,
    plen_vol_l: np.ndarray,
) -> dict[str, Any]:
    """Gate 2: pairwise Method B RMSE <= 0.10 kW and Spearman >= 0.95 across all 4 (plenum, bound) slices."""
    slices: dict[str, dict[str, Any]] = {}
    all_ok = True
    for plen in ("A", "B"):
        for bnd in ("upper", "lower"):
            key = _slice_key(plen, bnd)
            sel = (plenum == plen) & (bound == bnd)
            if int(np.count_nonzero(sel)) < 2:
                slices[key] = {
                    "pairwise_rmse_kw": float("nan"),
                    "spearman_rho": float("nan"),
                    "n_curves": int(np.count_nonzero(sel)),
                    "passed": False,
                }
                all_ok = False
                continue
            s_true = M.method_b_scores(
                y_true_kw[sel], mask=mask[sel], rpm=c.RPM_GRID,
                plen_vol_l=plen_vol_l[sel], min_points=MIN_METHOD_B_POINTS,
            )
            s_pred = M.method_b_scores(
                y_pred_kw[sel], mask=mask[sel], rpm=c.RPM_GRID,
                plen_vol_l=plen_vol_l[sel], min_points=MIN_METHOD_B_POINTS,
            )
            pw = float(M.pairwise_methodb_rmse_from_scores(s_true, s_pred)["ALL"])
            rho = float(M.spearman_rank(s_true, s_pred)["ALL"])
            n_valid = int(np.count_nonzero(np.isfinite(s_true) & np.isfinite(s_pred)))
            ok = bool(np.isfinite(pw) and np.isfinite(rho) and pw <= 0.10 and rho >= 0.95)
            slices[key] = {
                "pairwise_rmse_kw": pw,
                "spearman_rho": rho,
                "n_curves": n_valid,
                "passed": ok,
            }
            all_ok = all_ok and ok
    return {"passed": bool(all_ok and len(slices) == 4), "slices": slices}


def _evaluate_gate_3(
    df_sweep: pd.DataFrame,
    pred_kw: np.ndarray,
    plen_vol_l: np.ndarray,
) -> dict[str, Any]:
    """Gate 3: strict 215 > 235 > 255 > 275 > 295 Method B ordering on all 4 (plenum, bound) slices."""
    scores = M.method_b_scores(pred_kw, rpm=c.RPM_GRID, plen_vol_l=plen_vol_l)
    slices: dict[str, dict[str, Any]] = {}
    all_ok = True
    for plen in ("A", "B"):
        for bnd in ("upper", "lower"):
            key = _slice_key(plen, bnd)
            by_len: dict[str, float] = {}
            for length in LS1_LENGTHS:
                sel = (
                    (df_sweep["plenum_variant"].astype(str).str.strip() == plen)
                    & (df_sweep["calib_bound"].astype(str).str.strip() == bnd)
                    & np.isclose(df_sweep["L_RUN"].to_numpy(dtype=np.float64), length, atol=1e-3)
                )
                if not sel.any():
                    by_len[str(int(length))] = float("nan")
                else:
                    by_len[str(int(length))] = float(np.nanmean(scores[sel]))
            vals = [by_len[str(int(length))] for length in LS1_LENGTHS]
            ok = bool(all(np.isfinite(vals)) and all(vals[i] > vals[i + 1] for i in range(4)))
            slices[key] = {"method_b_by_length": by_len, "passed": ok}
            all_ok = all_ok and ok
    return {"passed": bool(all_ok and len(slices) == 4), "slices": slices}


def _evaluate_gate_4(
    branches: dict[str, dict[str, Any]],
    d_99: float,
) -> dict[str, Any]:
    """Gate 4: bidirectional bore extrapolation (50-54->56, 52-56->50) and Mahalanobis d_99."""
    ok = bool(np.isfinite(d_99) and d_99 > 0.0)
    for name in ("50_54_to_56", "52_56_to_50"):
        b = branches[name]
        ok = ok and bool(np.isfinite(b["rmse_kw"]) and np.isfinite(b["bias_kw"]) and b["n_curves"] > 0)
    return {
        "passed": ok,
        "50_54_to_56": branches["50_54_to_56"],
        "52_56_to_50": branches["52_56_to_50"],
        "d_99": float(d_99),
    }


def _evaluate_gate_5(
    y_true_kw: np.ndarray,
    pi_lower_kw: np.ndarray,
    pi_upper_kw: np.ndarray,
    mask: np.ndarray,
    p_pcp_ge_75bar: np.ndarray,
    fuel_labels: np.ndarray,
) -> dict[str, Any]:
    """Gate 5: empirical 95% PI coverage in [0.92, 0.98] and 75 bar PCP flag threshold == 0.05."""
    cov_by_fuel = M.coverage(y_true_kw, pi_lower_kw, pi_upper_kw, mask=mask, rpm=c.RPM_GRID, fuel=fuel_labels)
    cov_e85 = float(cov_by_fuel.get("E85", float("nan")))
    lo, hi = c.COVERAGE_TARGET
    cov_ok = bool(np.isfinite(cov_e85) and lo <= cov_e85 <= hi)
    pcp_probs = np.asarray(p_pcp_ge_75bar, dtype=np.float64)
    pcp_ok = bool(np.isfinite(pcp_probs).all())
    flagged = int(np.count_nonzero(pcp_probs >= c.PCP_RISK_PROB))
    return {
        "passed": bool(cov_ok and pcp_ok),
        "empirical_coverage_95": cov_e85,
        "coverage_target": [lo, hi],
        "pcp_75bar_flag_threshold": c.PCP_RISK_PROB,
        "pcp_exceedance_flagged_count": flagged,
        "per_fuel": {f: {"empirical_coverage_95": float(v)} for f, v in cov_by_fuel.items()},
    }


def _sobol_choke_audit(sur: Surrogate | None, extra_air_kgh: np.ndarray | None = None) -> tuple[int, int, int, float]:
    """Check >= 10,000 Sobol design+calib samples (when sur is given) plus curve rows against Cd=0.92 sonic choke."""
    choke_violations = 0
    max_ratio = 0.0
    curve_rows_checked = 0
    if extra_air_kgh is not None and extra_air_kgh.size > 0:
        arr = np.asarray(extra_air_kgh, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            choke_violations += int(np.count_nonzero(finite > c.M_DOT_CHOKE_KGH + 1e-6))
            max_ratio = max(max_ratio, float(np.max(finite) / c.M_DOT_CHOKE_KGH))
            if arr.ndim >= 2:
                curve_rows_checked = int(np.count_nonzero(np.any(np.isfinite(arr), axis=tuple(range(1, arr.ndim)))))
            else:
                curve_rows_checked = int(finite.size)

    sobol_checked = 0
    if sur is not None:
        from scipy.stats import qmc
        from src.surrogate.predict import e85_fuel

        sampler = qmc.Sobol(d=len(c.DESIGN_COLS) + len(c.CALIB_COLS), scramble=True, seed=c.TrainConfig.seed)
        u = sampler.random(SOBOL_AUDIT_COUNT)
        design_cols = [c.SUPPORT_5MM[k] for k in c.DESIGN_COLS]
        calib_cols = [c.INPUT_BOUNDS[k] for k in c.CALIB_COLS]
        lo = np.array([b[0] for b in (*design_cols, *calib_cols)], dtype=np.float64)
        hi = np.array([b[1] for b in (*design_cols, *calib_cols)], dtype=np.float64)
        pts = lo + u * (hi - lo)
        x_design = pts[:, :len(c.DESIGN_COLS)]
        x_calib = pts[:, len(c.DESIGN_COLS):]
        x_cat = np.zeros((SOBOL_AUDIT_COUNT, len(c.CAT_COLS)), dtype=np.float64)
        x_fuel = e85_fuel(SOBOL_AUDIT_COUNT)
        batch_size = 1024
        for start in range(0, SOBOL_AUDIT_COUNT, batch_size):
            end = min(start + batch_size, SOBOL_AUDIT_COUNT)
            pred = sur.predict(
                x_design[start:end], x_cat[start:end], x_calib[start:end], x_fuel[start:end],
                full_uq=False,
            )
            air = pred.mean["air_kgh"]
            choke_violations += int(np.count_nonzero(air > c.M_DOT_CHOKE_KGH + 1e-6))
            max_ratio = max(max_ratio, float(np.max(air) / c.M_DOT_CHOKE_KGH))
        sobol_checked = SOBOL_AUDIT_COUNT
    return choke_violations, sobol_checked, curve_rows_checked, max_ratio


def _evaluate_literature_audit(
    ls1a_df: pd.DataFrame,
    ls1a_power_kw: np.ndarray,
    ls3_df: pd.DataFrame,
    ls3_power_kw: np.ndarray,
    sur: Surrogate | None,
    extra_air_kgh: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit Blair quarter-wave/Helmholtz peak tracking, Cd=0.92 choke, and >52 mm bellmouth curvature."""
    feats_ls1a = physics.compute_physics_features(ls1a_df)
    ref_peak = 0.5 * (feats_ls1a["N_QW3"].to_numpy(dtype=np.float64) + feats_ls1a["N_H"].to_numpy(dtype=np.float64))
    l_runs = ls1a_df["L_RUN"].to_numpy(dtype=np.float64)

    deltas: list[float] = []
    peak_by_len: dict[float, float] = {}
    for length in LS1_LENGTHS:
        sel = np.isclose(l_runs, length, atol=1e-3)
        if not sel.any():
            continue
        p_mean = np.nanmean(ls1a_power_kw[sel], axis=0)
        pk_rpm = float(c.RPM_GRID[int(np.nanargmax(p_mean))])
        peak_by_len[length] = pk_rpm
        deltas.append(float(abs(pk_rpm - float(np.mean(ref_peak[sel])))))

    max_blair_delta = float(max(deltas)) if deltas else float("nan")
    blair_violations = int(sum(1 for d in deltas if d > BLAIR_DELTA_LIMIT_RPM))
    peak_shift_monotonic = bool(
        215.0 in peak_by_len and 295.0 in peak_by_len and peak_by_len[215.0] > peak_by_len[295.0]
    )
    if not peak_shift_monotonic:
        blair_violations += 1

    choke_violations, sobol_count, curve_rows_checked, max_choke_ratio = _sobol_choke_audit(sur, extra_air_kgh=extra_air_kgh)

    ls3_l215 = np.isclose(ls3_df["L_RUN"].to_numpy(dtype=np.float64), 215.0, atol=1e-3)
    ls3_sub_df = ls3_df.loc[ls3_l215] if ls3_l215.any() else ls3_df
    ls3_sub_kw = ls3_power_kw[ls3_l215] if ls3_l215.any() else ls3_power_kw
    mb_ls3 = M.method_b_scores(
        ls3_sub_kw, rpm=c.RPM_GRID,
        plen_vol_l=ls3_sub_df["PLEN_VOL"].to_numpy(dtype=np.float64) / c.PLEN_VOL_MM3_PER_L,
    )
    d_runs = ls3_sub_df["D_RUN"].to_numpy(dtype=np.float64)
    mb_by_bore = {}
    for d in LS3_BORES:
        sel = np.isclose(d_runs, d, atol=1e-3)
        mb_by_bore[d] = float(np.nanmean(mb_ls3[sel])) if sel.any() else float("nan")
    d2_above_52 = mb_by_bore[56.0] - 2.0 * mb_by_bore[54.0] + mb_by_bore[52.0]
    bellmouth_ok = bool(np.isfinite(d2_above_52) and d2_above_52 < 0.0)
    bellmouth_violations = 0 if bellmouth_ok else 1

    total_violations = blair_violations + choke_violations + bellmouth_violations
    passed = bool(total_violations == 0 and np.isfinite(max_blair_delta) and max_blair_delta <= BLAIR_DELTA_LIMIT_RPM)
    return {
        "passed": passed,
        "total_violations": int(total_violations),
        "blair_violations": int(blair_violations),
        "max_blair_peak_delta_rpm": max_blair_delta,
        "peak_shift_monotonic": peak_shift_monotonic,
        "peak_rpm_215": peak_by_len.get(215.0, float("nan")),
        "peak_rpm_295": peak_by_len.get(295.0, float("nan")),
        "choke_violations": int(choke_violations),
        "sobol_checked_count": int(sobol_count),
        "curve_rows_checked": int(curve_rows_checked),
        "audit_scope": "full_model_in_sample" if sur is not None else "predictions_override",
        "max_choke_ratio": float(max_choke_ratio),
        "diminishing_returns_above_52mm_passed": bellmouth_ok,
        "bellmouth_second_diff_kw": float(d2_above_52),
    }


def _canonical_ls1_sweep_df() -> pd.DataFrame:
    rows = []
    for plen in ("A", "B"):
        for bnd in ("upper", "lower"):
            for length in LS1_LENGTHS:
                rows.append({
                    "L_RUN": length, "D_RUN": 50.0, "PLEN_VOL": 2.6e6, "L_PRI": 230.0, "L_TAP": 65.0,
                    "plenum_variant": plen, "calib_bound": bnd, "mesh_mm": 5, "fuel": "E85",
                })
    return pd.DataFrame(rows)


def _canonical_ls3_bore_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "L_RUN": 215.0, "D_RUN": d, "PLEN_VOL": 2.6e6, "L_PRI": 230.0, "L_TAP": 65.0,
            "plenum_variant": "A", "calib_bound": "upper", "mesh_mm": 5, "fuel": "E85",
        }
        for d in LS3_BORES
    ])


def _run_gate3_leave_runner_out(
    full_cs: c.CurveSet,
    cfg: c.TrainConfig,
    device: str,
    ls1_sweep_df: pd.DataFrame | None = None,
    fit_fold_fn: Any = None,
    predict_fn: Any = None,
) -> dict[str, Any]:
    """Evaluate Gate 3 using leave-runner-out folds so each scored L_RUN is held out of training."""
    from src.surrogate import splits, train

    if ls1_sweep_df is None:
        ls1_sweep_df = _canonical_ls1_sweep_df()
    if fit_fold_fn is None:
        fit_fold_fn = train.fit_fold
    if predict_fn is None:
        predict_fn = _predict_df_with_surrogate

    l_run_idx = c.DESIGN_COLS.index("L_RUN")
    l_sweep = ls1_sweep_df["L_RUN"].to_numpy(dtype=np.float64)
    ls1_sweep_kw = np.full((len(ls1_sweep_df), c.N_RPM), np.nan, dtype=np.float64)

    for length in LS1_LENGTHS:
        lro_fold = splits.leave_runner_out(full_cs, length)
        if np.any(np.isclose(full_cs.X_design[lro_fold.train_idx, l_run_idx], length, atol=1e-3)):
            raise AssertionError(f"Leave-runner-out fold for L_RUN={length} leaked target length into training")
        log.info("fitting Gate 3 %s (%d train, %d val)", lro_fold.name, lro_fold.train_idx.size, lro_fold.val_idx.size)
        lro_sur = fit_fold_fn(full_cs, lro_fold, cfg, device)
        sel = np.isclose(l_sweep, length, atol=1e-3)
        kw_sub, _ = predict_fn(lro_sur, ls1_sweep_df.loc[sel].reset_index(drop=True))
        ls1_sweep_kw[sel] = kw_sub
        del lro_sur
        gc.collect()

    plen_vol_l = ls1_sweep_df["PLEN_VOL"].to_numpy(dtype=np.float64) / c.PLEN_VOL_MM3_PER_L
    g3 = _evaluate_gate_3(ls1_sweep_df, ls1_sweep_kw, plen_vol_l)
    g3["evaluation_mode"] = "leave_runner_out"
    return g3


def _predict_df_with_surrogate(sur: Surrogate, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    import importlib
    train_cli = importlib.import_module("src.03_train_models")
    x = train_cli.parse_inputs(df)
    p = sur.predict(**x, full_uq=False)
    return p.power_kw, p.mean["air_kgh"]


def _run_from_override(override_path: Path, models_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    df = pd.read_parquet(override_path) if override_path.suffix == ".parquet" else pd.read_csv(override_path)
    if "fuel" not in df.columns:
        df["fuel"] = "E85"
    if "mesh_mm" not in df.columns:
        df["mesh_mm"] = 5
    if "train_eligible" in df.columns:
        df = df[df["train_eligible"].astype(bool)].reset_index(drop=True)

    y_true_kw = _extract_curve_matrix(df, "BPOWKW")
    y_pred_kw = _extract_curve_matrix(df, "gp_power_kw")
    air_pred = _extract_curve_matrix(df, "gp_air_kgh")
    pi_lo = _extract_curve_matrix(df, "pi_lower_kw")
    pi_hi = _extract_curve_matrix(df, "pi_upper_kw")
    mask = np.isfinite(y_true_kw)

    e85_5mm = (df["mesh_mm"].to_numpy(dtype=np.float64) == 5.0) & (df["fuel"].astype(str) == "E85")
    plenum = df["plenum_variant"].astype(str).str.strip().to_numpy()
    bound = df["calib_bound"].astype(str).str.strip().to_numpy()
    plen_vol_l = df["PLEN_VOL"].to_numpy(dtype=np.float64) / c.PLEN_VOL_MM3_PER_L
    fuels = df["fuel"].astype(str).to_numpy()

    g1 = _evaluate_gate_1(y_true_kw[e85_5mm], y_pred_kw[e85_5mm], mask[e85_5mm], fuels[e85_5mm], rc6_loco=None)
    g2 = _evaluate_gate_2(
        y_true_kw[e85_5mm], y_pred_kw[e85_5mm], mask[e85_5mm],
        plenum[e85_5mm], bound[e85_5mm], plen_vol_l[e85_5mm],
    )

    ls1_mask = e85_5mm & df["dataset"].astype(str).isin(["LS1A", "LS1B"]).to_numpy() & np.isin(bound, ["upper", "lower"])
    g3 = _evaluate_gate_3(df.loc[ls1_mask], y_pred_kw[ls1_mask], plen_vol_l[ls1_mask])
    g3["evaluation_mode"] = "predictions_override"

    branches: dict[str, dict[str, Any]] = {}
    d_run = df["D_RUN"].to_numpy(dtype=np.float64)
    for name, target_bore in (("50_54_to_56", 56.0), ("52_56_to_50", 50.0)):
        sel = e85_5mm & np.isclose(d_run, target_bore, atol=1e-3)
        st = M.band_error_stats(y_true_kw[sel], y_pred_kw[sel], mask=mask[sel], bands={"midband": c.GATE1_BAND})["ALL"]["midband"]
        branches[name] = {"rmse_kw": float(st["rmse"]), "bias_kw": float(st["bias"]), "n_curves": int(np.count_nonzero(sel))}
    d_99 = float(np.percentile(df["mahalanobis_d"].to_numpy(dtype=np.float64), 99))
    g4 = _evaluate_gate_4(branches, d_99)

    pcp_prob = df["p_pcp_ge_75bar"].to_numpy(dtype=np.float64)
    g5 = _evaluate_gate_5(y_true_kw[e85_5mm], pi_lo[e85_5mm], pi_hi[e85_5mm], mask[e85_5mm], pcp_prob[e85_5mm], fuels[e85_5mm])

    ls1a_mask = e85_5mm & (df["dataset"].astype(str) == "LS1A").to_numpy()
    ls3_mask = e85_5mm & (df["dataset"].astype(str) == "LS3").to_numpy()
    lit = _evaluate_literature_audit(
        df.loc[ls1a_mask], y_pred_kw[ls1a_mask],
        df.loc[ls3_mask], y_pred_kw[ls3_mask],
        None, extra_air_kgh=air_pred,
    )
    plot_payload = {
        "y_true_kw": y_true_kw[e85_5mm],
        "y_pred_kw": y_pred_kw[e85_5mm],
        "pi_lower_kw": pi_lo[e85_5mm],
        "pi_upper_kw": pi_hi[e85_5mm],
        "mask": mask[e85_5mm],
        "fuel": fuels[e85_5mm],
        "plen_vol_l": plen_vol_l[e85_5mm],
    }
    gates = {"gate_1": g1, "gate_2": g2, "gate_3": g3, "gate_4": g4, "gate_5": g5, "literature_audit": lit}
    return gates, plot_payload


def _run_rc6_loco(rc6: c.CurveSet, cfg: c.TrainConfig) -> dict[str, float]:
    from src.surrogate import data, fuel as fuel_mod
    from src.surrogate.predict import priors

    pairs = data.pair_fuel_rows(rc6)
    if len(pairs) < 2:
        return {}
    a, b = pairs[:, 0], pairs[:, 1]
    pa, pb = priors(rc6.X_design[a], rc6.X_fuel[a]), priors(rc6.X_design[b], rc6.X_fuel[b])
    mask = {t: rc6.mask[t][a] & rc6.mask[t][b] for t in fuel_mod.GP_TARGETS}
    resid = {t: np.where(mask[t], (rc6.Y[t][b] - rc6.Y[t][a]) - (pb[t] - pa[t]), 0.0) for t in fuel_mod.GP_TARGETS}
    return fuel_mod.leave_one_calibration_out(rc6.X_calib[b], rc6.X_fuel[b], resid, mask, cfg)


def _run_cv(data_path: Path, models_dir: Path, cfg: c.TrainConfig, n_folds: int, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    from src.surrogate import data, splits, train
    from src.surrogate.predict import Surrogate

    cs_main = data.load_curves(data_path)
    cs_h40 = data.load_h40(data_path)
    cs_rc6 = data.load_rc6()
    full_cs = data.concat_curvesets([x for x in (cs_main, cs_h40, cs_rc6) if len(x) > 0])

    n = len(full_cs)
    oof_power = np.full((n, c.N_RPM), np.nan, dtype=np.float64)
    oof_air = np.full((n, c.N_RPM), np.nan, dtype=np.float64)
    oof_lo = np.full((n, c.N_RPM), np.nan, dtype=np.float64)
    oof_hi = np.full((n, c.N_RPM), np.nan, dtype=np.float64)
    oof_d = np.full(n, np.nan, dtype=np.float64)
    oof_pcp = np.full(n, np.nan, dtype=np.float64)

    fuels = full_cs.ids["fuel"].to_numpy().astype(str)
    mesh = full_cs.ids["mesh_mm"].to_numpy(dtype=np.float64)
    ds = full_cs.ids["dataset"].to_numpy().astype(str)
    h40_flag = full_cs.X_cat[:, 1] > 0.5
    e85_5mm = (mesh == 5.0) & (fuels == "E85") & ~h40_flag & (ds != "RC6")

    for fold in splits.grouped_kfold(full_cs, k=n_folds, seed=cfg.seed):
        vi = fold.val_idx[e85_5mm[fold.val_idx]]
        if vi.size == 0:
            continue
        log.info("fitting outer %s (%d train, %d val 5mm E85)", fold.name, fold.train_idx.size, vi.size)
        sur_fold = train.fit_fold(full_cs, fold, cfg, device)
        pred = sur_fold.predict(full_cs.X_design[vi], full_cs.X_cat[vi], full_cs.X_calib[vi], full_cs.X_fuel[vi], full_uq=True)
        oof_power[vi] = pred.power_kw
        oof_air[vi] = pred.mean["air_kgh"]
        oof_lo[vi] = pred.pi_lower_kw
        oof_hi[vi] = pred.pi_upper_kw
        oof_d[vi] = pred.mahalanobis_d
        oof_pcp[vi] = pred.p_pcp_ge_75bar
        del sur_fold, pred
        gc.collect()

    y_true_kw = scoring.brake_power_kw(np.nan_to_num(full_cs.Y["torque_nm"]), c.RPM_GRID[None, :])
    mask = full_cs.mask["torque_nm"]

    rc6_loco = _run_rc6_loco(cs_rc6, cfg)
    g1 = _evaluate_gate_1(y_true_kw[e85_5mm], oof_power[e85_5mm], mask[e85_5mm], fuels[e85_5mm], rc6_loco=rc6_loco)

    plenum = full_cs.ids["plenum_variant"].to_numpy().astype(str)
    bound = full_cs.ids["calib_bound"].to_numpy().astype(str)
    plen_vol_l = full_cs.X_design[:, c.DESIGN_COLS.index("PLEN_VOL")]
    g2 = _evaluate_gate_2(
        y_true_kw[e85_5mm], oof_power[e85_5mm], mask[e85_5mm],
        plenum[e85_5mm], bound[e85_5mm], plen_vol_l[e85_5mm],
    )

    ls1_sweep_df = _canonical_ls1_sweep_df()
    g3 = _run_gate3_leave_runner_out(full_cs, cfg, device, ls1_sweep_df=ls1_sweep_df)
    sur_full = Surrogate.load(models_dir) if (models_dir / "model_manifest.json").is_file() else train.fit(full_cs, cfg, device)

    branches: dict[str, dict[str, Any]] = {}
    for name, tr_bores, te_bore in (("50_54_to_56", [50.0, 52.0, 54.0], 56.0), ("52_56_to_50", [52.0, 54.0, 56.0], 50.0)):
        bfold = splits.bore_extrapolation(full_cs, tr_bores, te_bore)
        bsur = train.fit_fold(full_cs, bfold, cfg, device)
        b_e85_5mm = bfold.val_idx[e85_5mm[bfold.val_idx]]  # excludes H40 and RC6 rows
        bpred = bsur.predict(full_cs.X_design[b_e85_5mm], full_cs.X_cat[b_e85_5mm], full_cs.X_calib[b_e85_5mm], full_cs.X_fuel[b_e85_5mm], full_uq=False)
        st = M.band_error_stats(y_true_kw[b_e85_5mm], bpred.power_kw, mask=mask[b_e85_5mm], bands={"midband": c.GATE1_BAND})["ALL"]["midband"]
        branches[name] = {"rmse_kw": float(st["rmse"]), "bias_kw": float(st["bias"]), "n_curves": int(b_e85_5mm.size)}
    g4 = _evaluate_gate_4(branches, float(sur_full.support.d99))

    g5 = _evaluate_gate_5(y_true_kw[e85_5mm], oof_lo[e85_5mm], oof_hi[e85_5mm], mask[e85_5mm], oof_pcp[e85_5mm], fuels[e85_5mm])

    ls1a_df = ls1_sweep_df[ls1_sweep_df["plenum_variant"] == "A"].reset_index(drop=True)
    ls1a_kw, _ = _predict_df_with_surrogate(sur_full, ls1a_df)
    ls3_df = _canonical_ls3_bore_df()
    ls3_kw, _ = _predict_df_with_surrogate(sur_full, ls3_df)
    lit = _evaluate_literature_audit(ls1a_df, ls1a_kw, ls3_df, ls3_kw, sur_full, extra_air_kgh=oof_air[e85_5mm])

    plot_payload = {
        "y_true_kw": y_true_kw[e85_5mm],
        "y_pred_kw": oof_power[e85_5mm],
        "pi_lower_kw": oof_lo[e85_5mm],
        "pi_upper_kw": oof_hi[e85_5mm],
        "mask": mask[e85_5mm],
        "fuel": fuels[e85_5mm],
        "plen_vol_l": plen_vol_l[e85_5mm],
    }
    gates = {"gate_1": g1, "gate_2": g2, "gate_3": g3, "gate_4": g4, "gate_5": g5, "literature_audit": lit}
    return gates, plot_payload


def format_gate_report_md(metrics: dict[str, Any]) -> str:
    """Format validation_gate_report.md deterministically from validation_metrics.json."""
    g = metrics["gates"]
    g1, g2, g3, g4, g5, lit = g["gate_1"], g["gate_2"], g["gate_3"], g["gate_4"], g["gate_5"], g["literature_audit"]
    verdict = "PASS" if metrics["all_active_gates_passed"] else "FAIL"
    lines = [
        "# Validation Gate Report",
        "",
        f"- **Overall Active Gates Verdict**: **{verdict}** (`all_active_gates_passed={metrics['all_active_gates_passed']}`)",
        "",
        "## Gate 1 — Held-Out 5 mm Power Accuracy",
        f"- Status: **{'PASS' if g1['passed'] else 'FAIL'}**",
        f"- E85 Mid-band (7,000–10,500 rpm) RMSE: `{g1['midband_rmse_kw']:.4f}` kW (limit `<= {g1['threshold_kw']:.2f}` kW)",
        f"- E85 High-band (10,750–12,500 rpm) RMSE: `{g1['highband_rmse_kw']:.4f}` kW",
        f"- E10 Status: `not_validated` (RC6 LOCO RMSE: `{g1['per_fuel']['E10'].get('rc6_loco_rmse', {})}`)",
        "",
        "## Gate 2 — Pairwise Method B & Spearman Rank",
        f"- Status: **{'PASS' if g2['passed'] else 'FAIL'}**",
    ]
    for sname, sv in g2["slices"].items():
        lines.append(f"- `{sname}`: pairwise RMSE `{sv['pairwise_rmse_kw']:.4f}` kW (<= 0.10), Spearman `{sv['spearman_rho']:.4f}` (>= 0.95), n={sv['n_curves']}")
    lines.extend([
        "",
        "## Gate 3 — Runner-Length Ordering (215 > 235 > 255 > 275 > 295)",
        f"- Status: **{'PASS' if g3['passed'] else 'FAIL'}**",
        f"- Evaluation: `{g3.get('evaluation_mode', 'leave_runner_out')}`",
    ])
    for sname, sv in g3["slices"].items():
        sc = sv["method_b_by_length"]
        vals = " > ".join(f"{L}:{sc[L]:.3f}" for L in ("215", "235", "255", "275", "295"))
        lines.append(f"- `{sname}` ({'PASS' if sv['passed'] else 'FAIL'}): {vals}")
    lines.extend([
        "",
        "## Gate 4 — Bidirectional Bore Extrapolation & Support",
        f"- Status: **{'PASS' if g4['passed'] else 'FAIL'}**",
        f"- `50_54_to_56`: RMSE `{g4['50_54_to_56']['rmse_kw']:.4f}` kW, bias `{g4['50_54_to_56']['bias_kw']:.4f}` kW (n={g4['50_54_to_56']['n_curves']})",
        f"- `52_56_to_50`: RMSE `{g4['52_56_to_50']['rmse_kw']:.4f}` kW, bias `{g4['52_56_to_50']['bias_kw']:.4f}` kW (n={g4['52_56_to_50']['n_curves']})",
        f"- Mahalanobis `d_99`: `{g4['d_99']:.4f}`",
        "",
        "## Gate 5 — Conformal 95% Coverage & 75 bar PCP Rule",
        f"- Status: **{'PASS' if g5['passed'] else 'FAIL'}**",
        f"- Empirical 95% PI coverage (E85): `{g5['empirical_coverage_95']:.4f}` (target `[0.92, 0.98]`)",
        f"- 75 bar PCP flag threshold: `{g5['pcp_75bar_flag_threshold']:.2f}` (flagged curves: {g5['pcp_exceedance_flagged_count']})",
        "",
        "## Literature Audit",
        f"- Status: **{'PASS' if lit['passed'] else 'FAIL'}** (total violations: {lit['total_violations']}, scope: `{lit.get('audit_scope', 'full_model_in_sample')}`)",
    ])
    return "\n".join(lines) + "\n"


def format_literature_audit_md(lit: dict[str, Any]) -> str:
    """Format literature_audit.md deterministically from the literature_audit dict."""
    verdict = "PASS" if lit["passed"] else "FAIL"
    scope = lit.get("audit_scope", "full_model_in_sample")
    scope_desc = (
        "Full-model (in-sample) consistency check"
        if scope == "full_model_in_sample"
        else "Predictions-override check (no Sobol sampling run)"
    )
    sobol_note = " (none run; override mode)" if int(lit["sobol_checked_count"]) == 0 else ""
    return "\n".join([
        "# Literature Consistency Audit",
        "",
        f"- **Verdict**: **{verdict}**",
        f"- **Scope**: {scope_desc}",
        f"- **Total Violations**: `{lit['total_violations']}`",
        "",
        "## 1. Blair Quarter-Wave & Helmholtz Peak Tracking",
        f"- Max peak RPM delta vs analytical Blair curve: `{lit['max_blair_peak_delta_rpm']:.1f}` rpm (limit `<= 400.0` rpm)",
        f"- Peak shift monotonic (`peak_rpm(215) > peak_rpm(295)`): `{lit['peak_shift_monotonic']}` ({lit['peak_rpm_215']:.0f} vs {lit['peak_rpm_295']:.0f} rpm)",
        "",
        "## 2. Cd = 0.92 Sonic Choke Ceiling",
        f"- Choke ceiling (`Cd=0.92`, `d=19 mm`): `{c.M_DOT_CHOKE_KGH:.4f}` kg/h",
        f"- Sobol samples checked: `{lit['sobol_checked_count']}`{sobol_note}",
        f"- Curve rows checked: `{lit.get('curve_rows_checked', 0)}`",
        f"- Choke violations: `{lit['choke_violations']}` (max ratio `{lit['max_choke_ratio']:.4f}`)",
        "",
        "## 3. Bellmouth Entry-Loss Diminishing Returns Above 52 mm",
        f"- 2nd difference across `D_RUN` (52, 54, 56 mm) < 0: `{lit['diminishing_returns_above_52mm_passed']}` (`d2 = {lit['bellmouth_second_diff_kw']:.6f}` kW)",
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the engine surrogate against Gates 1-5 and literature checks.")
    parser.add_argument("--data-path", default=str(c.DATA_WIDE))
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS))
    parser.add_argument("--out-dir", default=str(DEFAULT_REPORTS))
    parser.add_argument("--predictions-override", default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="force CPU execution")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--gp-iters", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=c.TrainConfig.max_epochs)
    parser.add_argument("--conformal-folds", type=int, default=c.TrainConfig.conformal_folds)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(args.models_dir)

    if args.predictions_override:
        gates, plot_payload = _run_from_override(Path(args.predictions_override), models_dir)
    else:
        device = "cpu" if args.cpu else hw_guard.assert_gpu_safe(allow_cpu_fallback=args.allow_cpu)
        cfg = dataclasses.replace(
            c.TrainConfig(),
            gp_iters=args.gp_iters,
            max_epochs=args.epochs,
            conformal_folds=args.conformal_folds,
        )
        gates, plot_payload = _run_cv(Path(args.data_path), models_dir, cfg, args.folds, device)

    plot_paths = plots.generate_validation_plots(out_dir / "plots", **plot_payload)
    rel_plots = [p.relative_to(out_dir).as_posix() for p in plot_paths]
    all_passed = bool(all(gates[k]["passed"] for k in ("gate_1", "gate_2", "gate_3", "gate_4", "gate_5", "literature_audit")))
    metrics: dict[str, Any] = {
        "all_active_gates_passed": all_passed,
        "per_fuel": gates["gate_1"]["per_fuel"],
        "gates": gates,
        "plots": rel_plots,
    }

    (out_dir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "validation_gate_report.md").write_text(format_gate_report_md(metrics), encoding="utf-8")
    (out_dir / "literature_audit.md").write_text(format_literature_audit_md(gates["literature_audit"]), encoding="utf-8")
    log.info("validation complete -> %s (all_active_gates_passed=%s)", out_dir, all_passed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
