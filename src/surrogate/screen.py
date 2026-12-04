"""Two-stage design screening (PLAN section 9, TEST_INFRA section 3.2 item 7).

Stage 1 ranks every feasible Sobol candidate with the MLP ensemble mean only.
Stage 2 runs the full surrogate (GP, fuel head, conformal) on a pool of the best,
the most disputed and the most remote candidates. Runnable WAVE configs are not
written here.

Choices where PLAN is silent:
- Exhaust and diffuser dimensions are held at supported values (``FIXED``).
- Candidates use the 1J/5J plenum switch, no H40 taper, 5 mm fidelity.
- Exploit and blind picks rank by track score. PCP risk is annotated
  (``pcp_risk_flag``), not excluded: in the 5 mm truth, calibration C230 exceeds
  75 bar on all 31 of its curves, so a worst-case ban would leave no candidate.
- Steady front: Method B against mean 7,000-9,000 rpm power. Track front: track
  score against 90 % plenum fill time.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from src import scoring
from src.surrogate import contracts as c
from src.surrogate.predict import Surrogate, priors

D_THR_MM = 19.0
D_DIFF_OUT_MM = 32.0
IN_PORT_L_MM = 88.0  # INJ_X (head datum) + this = distance from the intake valve seats
INJ_X_VALVE_MIN_MM = 100.0
DIFFUSER_DEG = (6.0, 7.0)
RUNNER_HALF_ANGLE_MAX_DEG = 3.5
PLEN_L = (0.8, 3.2)
EXHAUST_MAX_MM = 607.0
FIXED = {"L_PRI": 230.0, "L_SEC": 377.0, "L_DIFF": 122.5, "INJ_X": 24.0, "D_PRI": 29.0, "D_SEC": 47.0,
         "L_CP": 220.0, "D_CP": 58.0, "BELL_R": 0.25}
# Sampling box, deliberately a little wider than the training support and the Layer 2 limits.
SOBOL_BOX = {"L_RUN": (150.0, 310.0), "D_RUN": (42.0, 58.0), "PLEN_VOL_L": (0.7, 3.4), "L_TAP": (25.0, 70.0)}
N_EXPLOIT, N_BRIDGE, N_EXPLORE, N_BLIND = 28, 6, 6, 15
POOL_TOP, POOL_SPREAD, POOL_REMOTE = 5000, 2000, 2000
BATCH_STAGE1, BATCH_STAGE2 = 65536, 1024
LOW_BAND = (7000.0, 9000.0)


class ScreeningError(RuntimeError):
    """Screening cannot produce a compliant shortlist."""


# ----- Layer 2 --------------------------------------------------------------
def layer2_reasons(df: pd.DataFrame) -> list[list[str]]:
    """Violated Layer 2 masks per row. ``PLEN_VOL`` in mm^3 unless ``PLEN_VOL_L`` is given."""
    n = len(df)

    def col(name: str) -> np.ndarray | None:
        return pd.to_numeric(df[name], errors="coerce").to_numpy(np.float64) if name in df else None

    def need(name: str) -> np.ndarray:
        v = col(name)
        return np.full(n, FIXED.get(name, np.nan)) if v is None else v

    l_run, d_run, l_tap = need("L_RUN"), need("D_RUN"), need("L_TAP")
    plen = col("PLEN_VOL_L")
    if plen is None:
        plen = need("PLEN_VOL") / c.PLEN_VOL_MM3_PER_L
    l_diff, l_pri, l_sec = need("L_DIFF"), need("L_PRI"), need("L_SEC")
    with np.errstate(divide="ignore", invalid="ignore"):
        diff = np.degrees(2 * np.arctan((D_DIFF_OUT_MM - D_THR_MM) / (2 * l_diff)))
        taper = l_run - 8.0 - l_tap
        half = np.degrees(np.arctan(np.abs(d_run - c.D_STUB_MM) / (2 * taper)))
    tol = 1e-6
    # Each mask is written as "not (inside)" so that NaN inputs are rejected.
    masks = {
        "diffuser_angle": ~((diff >= DIFFUSER_DEG[0] - tol) & (diff <= DIFFUSER_DEG[1] + tol) & (l_diff > 0)),
        "non_positive_taper": ~(taper > 0),
        "runner_half_angle": (taper > 0) & ~(half <= RUNNER_HALF_ANGLE_MAX_DEG + tol),
        "plen_vol": ~((plen >= PLEN_L[0] - tol) & (plen <= PLEN_L[1] + tol)),
        "exhaust_length": ~(l_pri + l_sec <= EXHAUST_MAX_MM + tol),
        "inj_x_valve": ~(need("INJ_X") + IN_PORT_L_MM >= INJ_X_VALVE_MIN_MM - tol),
    }
    st = col("ST_DD")
    if st is not None:
        masks["abrupt_bore_step"] = ~(np.abs(st - (c.D_STUB_MM - d_run)) <= 0.02)
    for name, factor in (("bellmouth_radial_clearance_mm", 0.5), ("bellmouth_axial_clearance_mm", 0.75)):
        v = col(name)
        if v is not None:
            masks[name] = v < factor * d_run - tol
    return [[k for k, m in masks.items() if m[i]] for i in range(n)]


def feasible_mask(df: pd.DataFrame) -> np.ndarray:
    return np.array([not r for r in layer2_reasons(df)], dtype=bool)


def sobol_candidates(n: int, seed: int) -> pd.DataFrame:
    """``n`` scrambled Sobol geometries (unfiltered)."""
    names = list(SOBOL_BOX)
    sampler = qmc.Sobol(d=len(names) + 1, scramble=True, seed=seed)
    u = sampler.random_base2(max(1, math.ceil(math.log2(max(n, 2)))))[:n]
    df = pd.DataFrame({k: SOBOL_BOX[k][0] + u[:, i] * (SOBOL_BOX[k][1] - SOBOL_BOX[k][0])
                       for i, k in enumerate(names)})
    for k in ("L_RUN", "D_RUN", "L_TAP"):
        df[k] = df[k].round(1)
    df["PLEN_VOL"] = (df["PLEN_VOL_L"].round(3) * c.PLEN_VOL_MM3_PER_L).round(0)
    df["PLEN_VOL_L"] = df["PLEN_VOL"] / c.PLEN_VOL_MM3_PER_L
    df["plenum_variant"] = np.where(u[:, -1] < 0.5, "A", "B")
    df["ST_DD"] = (c.D_STUB_MM - df["D_RUN"]).round(4)
    for k, v in FIXED.items():
        df[k] = v
    df.insert(0, "design", [f"SCR_{i:06d}" for i in range(n)])
    return df


# ----- calibrations ---------------------------------------------------------
def calibration_sets(df: pd.DataFrame, fuel_cfg: Mapping[str, Any]) -> list[np.ndarray]:
    """(N, 7) arrays whose worst case is the objective: upper, mapped lower, or all lower corners."""
    n = len(df)
    vec = lambda d: np.array([d[k] for k in c.CALIB_COLS], np.float64)
    calib = fuel_cfg["calib"]
    out = [np.tile(vec(calib["upper"]), (n, 1))]
    corners = fuel_cfg.get("lower_corners")
    mapping = fuel_cfg.get("lower_by_plenum_and_runner", {})
    if not corners:
        return out + [np.tile(vec(calib["lower"]), (n, 1))]
    names = sorted(corners)
    keys = [f"{p}|{l:g}" for p, l in zip(df["plenum_variant"], df["L_RUN"])]
    mapped = np.array([mapping.get(k, "") for k in keys])
    for i, name in enumerate(names):
        # Mapped rows repeat their own corner in every pass, so the worst case is unaffected.
        pick = np.where(mapped == "", name, mapped)
        out.append(np.stack([vec(corners[p]) for p in pick]) if n else np.empty((0, 7)))
        if (mapped != "").all():
            break
    return out


def model_inputs(df: pd.DataFrame, fuel: str, fuels: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(X_design, X_cat, X_fuel)`` for geometry rows."""
    x = np.column_stack([df["L_RUN"], df["D_RUN"], df["PLEN_VOL_L"], df["L_PRI"], df["L_TAP"]]).astype(np.float64)
    cat = np.zeros((len(df), len(c.CAT_COLS)))
    cat[:, 0] = (df["plenum_variant"].to_numpy().astype(str) == "B")
    desc = fuels[fuel]["descriptors"]
    row = c.fuel_descriptors(fuel, float(desc["afr_nominal"])) if "afr_nominal" in desc else \
        c.fuel_descriptors(fuel, c.AFR_E85)
    return x, cat, np.repeat(row, len(df), axis=0)


# ----- scoring --------------------------------------------------------------
def method_b_batch(power_kw: np.ndarray) -> np.ndarray:
    """Vectorised ``scoring.method_b`` raw score for complete curves on ``RPM_GRID``."""
    rpm = c.RPM_GRID
    w = np.zeros(c.N_RPM)
    for r, v in scoring.WB.items():
        w[int(np.argmin(np.abs(rpm - r)))] += v
    band = np.flatnonzero((rpm >= 9000) & (rpm <= 12000))
    peak = rpm[band][np.argmax(power_kw[:, band], axis=1)]
    return power_kw @ w / w.sum() - 0.25 * np.maximum(0.0, (peak - 10500.0) / 1000.0)


def stage1(sur: Surrogate, df: pd.DataFrame, fuel: str, fuels: Mapping[str, Any], device: str,
           batch: int = BATCH_STAGE1) -> tuple[np.ndarray, np.ndarray]:
    """Ensemble-only ``(worst-case Method B, member spread)`` per geometry."""
    sets = calibration_sets(df, fuels[fuel])
    x, cat, xf = model_inputs(df, fuel, fuels)
    worst, spread = np.full(len(df), np.inf), np.zeros(len(df))
    to_kw = torch.tensor(c.RPM_GRID * 2 * np.pi / 60000.0, dtype=torch.float32, device=device)
    i_t = c.PRIOR_TARGETS.index("torque_nm")
    for net in sur.members:
        net.to(device).eval()
    try:
        for lo in range(0, len(df), batch):
            s = slice(lo, lo + batch)
            own = priors(x[s], xf[s])["torque_nm"]
            offset = torch.tensor(own + sur.target_mean["torque_nm"], dtype=torch.float32, device=device)
            for calib in sets:
                inputs = [t.to(device) for t in sur.mlp_inputs(x[s], cat[s], calib[s], xf[s])]
                scores = []
                with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    for net in sur.members:
                        z = net(*inputs)["z"][:, i_t].float()
                        power = (offset + sur.target_std["torque_nm"] * z) * to_kw
                        scores.append(method_b_batch(power.double().cpu().numpy()))
                m = np.stack(scores)
                worst[s] = np.minimum(worst[s], m.mean(0))
                spread[s] = np.maximum(spread[s], m.std(0))
    finally:
        for net in sur.members:
            net.to("cpu")
    return worst, spread


def stage2_pool(worst: np.ndarray, spread: np.ndarray, distance: np.ndarray, supported: np.ndarray) -> np.ndarray:
    """Indices for full UQ: best supported and best overall means, widest spread, farthest."""
    top = lambda v, k: np.argsort(-v, kind="stable")[:k]
    sup = np.flatnonzero(supported)
    parts = [top(worst, POOL_TOP), sup[top(worst[sup], POOL_TOP)], top(spread, POOL_SPREAD),
             top(distance, POOL_REMOTE)]
    return np.unique(np.concatenate(parts))


def stage2(sur: Surrogate, df: pd.DataFrame, fuel: str, fuels: Mapping[str, Any], kappa_lag: float,
           batch: int = BATCH_STAGE2) -> pd.DataFrame:
    """Full surrogate on ``df``; one row per geometry with worst-case columns."""
    sets = calibration_sets(df, fuels[fuel])
    x, cat, xf = model_inputs(df, fuel, fuels)
    n = len(df)
    mb = np.full(n, np.inf)
    low_kw, std, width, pcp, dist, dis = (np.zeros(n) for _ in range(6))
    low_kw[:] = np.inf
    ext = np.zeros(n, bool)
    valid = np.ones(n, bool)
    mid = c.band_mask(*c.GATE1_BAND)
    low = c.band_mask(*LOW_BAND)
    for calib in sets:
        for lo in range(0, n, batch):
            s = slice(lo, lo + batch)
            p = sur.predict(x[s], cat[s], calib[s], xf[s], full_uq=True)
            mb[s] = np.minimum(mb[s], method_b_batch(p.power_kw))
            low_kw[s] = np.minimum(low_kw[s], p.power_kw[:, low].mean(1))
            std[s] = np.maximum(std[s], np.sqrt(p.power_var_kw[:, mid]).mean(1))
            width[s] = np.maximum(width[s], (p.pi_upper_kw - p.pi_lower_kw)[:, mid].mean(1))
            pcp[s] = np.maximum(pcp[s], p.p_pcp_ge_75bar)
            dist[s] = np.maximum(dist[s], p.mahalanobis_d)
            dis[s] = np.maximum(dis[s], p.extra["disagreement_kw"])
            ext[s] |= p.extrapolated
            valid[s] &= p.fuel_validated
    out = df.reset_index(drop=True).copy()
    lag = [scoring.score_curve([7000.0, 7500.0], [0.0, 0.0], kappa_lag=kappa_lag, plen_vol_l=v)
           for v in out["PLEN_VOL_L"]]
    out["fuel"] = fuel
    out["method_b_raw"] = mb
    out["s_track"] = mb - np.array([r["lag_penalty_kw"] for r in lag])
    out["tau_fill_90_ms"] = [r["tau_fill_90_ms"] for r in lag]
    out["low_band_kw"] = low_kw
    out["gp_std_kw"] = std
    out["ci_width_kw"] = width
    out["p_pcp_ge_75bar"] = pcp
    out["pcp_risk_flag"] = pcp >= c.PCP_RISK_PROB
    out["mahalanobis_d"] = dist
    out["extrapolated"] = ext
    out["disagreement_kw"] = dis
    out["fuel_validated"] = valid
    return out


def combine_fuels(tables: Mapping[str, pd.DataFrame], weights: Mapping[str, float] | None) -> pd.DataFrame:
    """Worst case over fuels (or weighted mean of scores); flags are combined pessimistically."""
    names = list(tables)
    if len(names) == 1:
        return tables[names[0]]
    out = tables[names[0]].copy()
    stack = lambda col: np.stack([tables[f][col].to_numpy() for f in names])
    for col in ("method_b_raw", "s_track", "low_band_kw"):
        v = stack(col)
        if weights:
            w = np.array([weights.get(f, 0.0) for f in names])
            out[col] = w @ v / w.sum()
        else:
            out[col] = v.min(0)
    for col in ("gp_std_kw", "ci_width_kw", "p_pcp_ge_75bar", "mahalanobis_d", "disagreement_kw"):
        out[col] = stack(col).max(0)
    out["pcp_risk_flag"] = stack("pcp_risk_flag").any(0)
    out["extrapolated"] = stack("extrapolated").any(0)
    out["fuel_validated"] = stack("fuel_validated").all(0)
    out["fuel"] = "both"
    return out


# ----- selection ------------------------------------------------------------
def pareto_front(df: pd.DataFrame, maximize: str, other: str, other_sign: float) -> pd.DataFrame:
    """Non-dominated rows, maximising ``maximize`` and ``other_sign * other``."""
    a = df[maximize].to_numpy()
    b = other_sign * df[other].to_numpy()
    order = np.lexsort((-b, -a))
    keep, best = [], -np.inf
    for i in order:
        if b[i] > best:
            keep.append(i)
            best = b[i]
    return df.iloc[keep].reset_index(drop=True)


def spaced_pick(df: pd.DataFrame, order: np.ndarray, k: int, taken: list[int]) -> list[int]:
    """First ``k`` of ``order`` that keep the Exploit spacing rule against ``taken`` and each other."""
    geo = df[["L_RUN", "D_RUN", "L_PRI"]].to_numpy(np.float64)
    need = np.array([4.0, 1.0, 8.0]) - 1e-6
    chosen: list[int] = []
    for i in order:
        if len(chosen) == k:
            break
        others = taken + chosen
        if i in others or (others and not (np.abs(geo[others] - geo[i]) >= need).any(axis=1).all()):
            continue
        chosen.append(int(i))
    return chosen


def select_shortlists(df: pd.DataFrame, d99: float) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """``(cycle1, blind15, notes)``. Raises ``ScreeningError`` rather than relaxing a rule."""
    notes: list[str] = []
    supported = ~df["extrapolated"].to_numpy(bool)
    validated = df["fuel_validated"].to_numpy(bool)
    score = df["s_track"].to_numpy()
    std = df["gp_std_kw"].to_numpy()
    by = lambda v, mask: np.flatnonzero(mask)[np.argsort(-v[mask], kind="stable")]
    taken: list[int] = []
    roles: list[str] = []

    def add(idx: list[int], role: str) -> None:
        taken.extend(idx)
        roles.extend([role] * len(idx))

    if validated.any():
        picks = spaced_pick(df, by(score, supported & validated), N_EXPLOIT, taken)
        if len(picks) < N_EXPLOIT:
            raise ScreeningError(f"only {len(picks)} supported candidates meet the spacing rule; "
                                 f"{N_EXPLOIT} Exploit picks are required")
        add(picks, "Exploit")
    else:
        notes.append("fuel not validated: no Exploit picks and no blind set; Boundary-Bridge and Explore only")
    # Explore takes the most uncertain designs first, so it stays above the Exploit uncertainty.
    explore = spaced_pick(df, by(std, np.ones(len(df), bool)), N_EXPLORE, taken)
    add(explore, "Explore")
    near = ~supported & (df["mahalanobis_d"].to_numpy() <= 1.5 * d99)
    bridge = spaced_pick(df, by(score, near), N_BRIDGE, taken)
    if len(bridge) < N_BRIDGE:
        bridge += spaced_pick(df, by(score, ~supported), N_BRIDGE - len(bridge), taken + bridge)
    add(bridge, "Boundary-Bridge")
    if len(explore) < N_EXPLORE or len(bridge) < N_BRIDGE:
        raise ScreeningError(f"too few candidates: Explore {len(explore)}/{N_EXPLORE}, "
                             f"Boundary-Bridge {len(bridge)}/{N_BRIDGE}")
    cycle = df.iloc[taken].copy()
    cycle.insert(1, "selection_type", roles)

    blind: list[int] = []
    if validated.any():
        pool = by(score, supported & validated)
        pool = pool[~np.isin(pool, taken)]
        # Spread over the score range, so the blind set tests ranking and not only the best designs.
        anchors = pool[np.linspace(0, max(len(pool) - 1, 0), min(N_BLIND * 4, len(pool))).astype(int)]
        blind = spaced_pick(df, anchors[::4], N_BLIND, taken)
        blind += spaced_pick(df, pool, N_BLIND - len(blind), taken + blind)
        if len(blind) < N_BLIND:
            raise ScreeningError(f"only {len(blind)} blind candidates available; {N_BLIND} are required")
    blind15 = df.iloc[blind].copy()
    blind15.insert(1, "selection_type", "Blind")
    return cycle.reset_index(drop=True), blind15.reset_index(drop=True), notes


# ----- pipeline -------------------------------------------------------------
def screen(sur: Surrogate, fuels: Mapping[str, Any], *, n_candidates: int, fuel: str = "e85",
           fuel_weights: Mapping[str, float] | None = None, kappa_lag: float = scoring.DEFAULT_KAPPA_LAG,
           seed: int = 20261203, device: str = "cpu") -> dict[str, Any]:
    """Run both stages and select. Nothing is written."""
    names = {"e85": ["E85"], "e10": ["E10"], "both": ["E85", "E10"]}[fuel]
    raw = sobol_candidates(n_candidates, seed)
    feas = raw[feasible_mask(raw)].reset_index(drop=True)
    if feas.empty:
        raise ScreeningError("no feasible candidates")
    s1 = [stage1(sur, feas, f, fuels, device) for f in names]
    worst = np.min([w for w, _ in s1], axis=0)
    if fuel_weights and len(names) > 1:
        w = np.array([fuel_weights.get(f, 0.0) for f in names])
        worst = w @ np.stack([v for v, _ in s1]) / w.sum()
    spread = np.max([s for _, s in s1], axis=0)
    x, cat, xf = model_inputs(feas, names[0], fuels)
    calib = calibration_sets(feas, fuels[names[0]])[0]
    distance, outside = sur.support.extrapolated(x, cat, calib, np.full(len(feas), "E85"), None)
    pool = stage2_pool(worst, spread, distance, ~outside)
    sub = feas.iloc[pool].reset_index(drop=True)
    table = combine_fuels({f: stage2(sur, sub, f, fuels, kappa_lag) for f in names}, fuel_weights)
    front_set = table[~table["extrapolated"]]
    cycle, blind, notes = select_shortlists(table, float(sur.support.d99))
    steady = pareto_front(front_set, "method_b_raw", "low_band_kw", 1.0)
    track = pareto_front(front_set, "s_track", "tau_fill_90_ms", -1.0)
    summary = {"n_sobol_generated": int(len(raw)), "n_feasible": int(len(feas)), "n_stage2_pool": int(len(sub)),
               "n_supported": int(len(front_set)),
               "n_supported_pcp_risk": int(front_set["pcp_risk_flag"].sum()),
               "n_exploit_pcp_risk": int(cycle.loc[cycle["selection_type"] == "Exploit", "pcp_risk_flag"].sum()),
               "fuel": fuel, "fuels": names,
               "fuel_weights": dict(fuel_weights) if fuel_weights else None, "kappa_lag": kappa_lag,
               "seed": seed, "stage1_device": device, "notes": notes}
    return {"cycle1": cycle, "blind": blind, "steady": steady, "track": track, "summary": summary}


def write_outputs(result: Mapping[str, Any], out_dir: str | Path) -> None:
    import json

    root = Path(out_dir)
    for sub in ("shortlists", "reports"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    result["cycle1"].to_csv(root / "shortlists" / "wave_pool_shortlist_cycle1.csv", index=False)
    result["blind"].to_csv(root / "shortlists" / "blind_validation_15.csv", index=False)
    result["steady"].to_csv(root / "reports" / "pareto_steady_state.csv", index=False)
    result["track"].to_csv(root / "reports" / "pareto_track_balanced.csv", index=False)
    (root / "reports" / "screening_summary.json").write_text(json.dumps(result["summary"], indent=2),
                                                            encoding="utf-8")


__all__ = ["ScreeningError", "layer2_reasons", "feasible_mask", "sobol_candidates", "calibration_sets",
           "method_b_batch", "stage1", "stage2", "stage2_pool", "combine_fuels", "pareto_front", "spaced_pick",
           "select_shortlists", "screen", "write_outputs"]
