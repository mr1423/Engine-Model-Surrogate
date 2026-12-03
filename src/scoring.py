"""Canonical scoring, Method B parity, PCP safety, and MVEM throttle-fill lag metrics.

Implements 100% numerical parity with:
- ``Scripts\\Model build and scoring scripts\\rc4b_score.py`` (Method B ``WB``,
  ``interp``, ``TIE_B``, 75 bar ``F1`` / ``n_pmax_gt75``)
- ``Scripts\\Model build and scoring scripts\\score_n25.py`` & ``score_n26.py``
  (``pk_new`` 0.5% peak plateau rule, ``hole_75_85`` concavity > 0.30 kW)
- ``Scripts\\apply_n28_refinements.py`` (``is_true_torque_hole`` slope/baseline filter)
- ``Scripts\\Model build and scoring scripts\\ls1_score.py`` & ``ls1_report.py``
  (high-RPM rebound >= 11,500 rpm, roll-off slope, minimax tie-band rule)
- ``Scripts\\Model build and scoring scripts\\ls2_score.py`` & ``ls3_score.py``
  (post-peak rebound, 7-12k ``hi75`` count)
- ``Research\\Throttle response method.md`` (analytical MVEM ``tau_fill`` and
  configurable ``--kappa-lag``, defaulting to ``0.22`` kW/L above ``1.40`` L).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

WB: dict[int, float] = {
    7000: 0.0456,
    7500: 0.0770,
    8000: 0.0779,
    8500: 0.0936,
    9000: 0.1031,
    9250: 0.0684,
    9500: 0.0686,
    9750: 0.0666,
    10000: 0.0608,
    10250: 0.0647,
    10500: 0.0632,
    10750: 0.0580,
    11000: 0.0740,
    11500: 0.0625,
    12000: 0.0159,
}
TIE_B: float = 0.16
TIE_MINIMAX: tuple[float, float] = (0.35, 0.40)

VD_CM3: float = 399.0
ETA_V_FILL: float = 0.90
V_FIXED_DOWNSTREAM_CM3: float = 527.0
PLEN_REF_L: float = 1.40
DEFAULT_KAPPA_LAG: float = 0.22
PCP_LIMIT_BAR: float = 75.0
REBOUND_TOL_KW: float = 0.10


def brake_power_kw(torque_nm: float | np.ndarray, rpm: float | np.ndarray) -> float | np.ndarray:
    """Deterministic mechanical identity: P_kW = tau_Nm * 2 * pi * RPM / 60000."""
    if isinstance(torque_nm, (int, float)) and isinstance(rpm, (int, float)):
        return float(torque_nm) * 2.0 * math.pi * float(rpm) / 60000.0
    t_arr = np.asarray(torque_nm, dtype=float)
    r_arr = np.asarray(rpm, dtype=float)
    return t_arr * (2.0 * math.pi) * r_arr / 60000.0


def interp_curve(xs: Sequence[float], ys: Sequence[float], x: float) -> float | None:
    """Piecewise linear interpolation without extrapolation (exact rc4b_score.interp)."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    if x < xs[0] or x > xs[-1]:
        return None
    for (a, ya), (b, yb) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if a <= x <= b:
            return float(ya) if b == a else float(ya + (yb - ya) * (x - a) / (b - a))
    return None


def method_b(
    curve: Mapping[float, float],
) -> tuple[float, float, float, float | int | None]:
    """Canonical Method B score matching rc4b_score.method_b line-for-line.

    Returns ``(P_effB, penalty, method_b_raw, pk_rpm)``.
    """
    xs = sorted(curve)
    ys = [curve[x] for x in xs]
    num = 0.0
    den = 0.0
    for r, w in WB.items():
        p = interp_curve(xs, ys, r)
        if p is not None:
            num += w * p
            den += w
    pk = max((x for x in xs if 9000 <= x <= 12000), key=lambda x: curve[x], default=None)
    pen = 0.25 * max(0.0, (pk - 10500) / 1000.0) if pk is not None else 0.0
    if den:
        p_eff = num / den
        return p_eff, pen, p_eff - pen, pk
    return float("nan"), pen, float("nan"), pk


def is_true_torque_hole(
    p_7500: float,
    p_8000: float,
    p_8500: float,
    p_base_8000: float | None = None,
) -> bool:
    """Refined 7.5-8.5k torque-hole detector (exact apply_n28_refinements.py)."""
    local_concavity = 0.5 * (p_7500 + p_8500) - p_8000
    slope_75_80 = p_8000 - p_7500
    if local_concavity <= 0.30:
        return False
    if slope_75_80 < 0.80:
        return True
    if p_base_8000 is not None and p_8000 < (p_base_8000 - 0.15):
        return True
    return False


def minimax_short_runner_passes(
    scores_by_runner_bound: Mapping[tuple[int, str], float],
    tie_band: float = TIE_MINIMAX[0],
    *,
    baseline_runner: int = 255,
    short_runners: Iterable[int] = (215, 235),
) -> list[int]:
    """Return short runners beating baseline on BOTH upper and lower bounds by > tie_band."""
    up_base = scores_by_runner_bound[(baseline_runner, "upper")]
    lo_base = scores_by_runner_bound[(baseline_runner, "lower")]
    passed: list[int] = []
    for run in short_runners:
        if (run, "upper") not in scores_by_runner_bound or (run, "lower") not in scores_by_runner_bound:
            continue
        up_diff = scores_by_runner_bound[(run, "upper")] - up_base
        lo_diff = scores_by_runner_bound[(run, "lower")] - lo_base
        if up_diff > tie_band and lo_diff > tie_band:
            passed.append(run)
    return passed


def score_curve(
    rpm: Sequence[float] | np.ndarray,
    kw: Sequence[float] | np.ndarray,
    pmax: Sequence[float] | np.ndarray | None = None,
    kappa_lag: float = DEFAULT_KAPPA_LAG,
    plen_vol_l: float | None = None,
    v_downstream_cm3: float | None = None,
    *,
    ref_rpm: float = 7000.0,
    rebound_tol: float = REBOUND_TOL_KW,
    p_base_8000: float | None = None,
    min_points: int | None = None,
) -> dict[str, Any]:
    """Compute all canonical Method B, peak-plateau, concavity, PCP, rebound, and lag metrics.

    ``ref_rpm`` defaults to ``7000.0`` (the lowest competition speed in ``WB``,
    representing worst-case corner-exit plenum fill lag).
    """
    rpm_arr = np.asarray(rpm, dtype=float)
    kw_arr = np.asarray(kw, dtype=float)
    if rpm_arr.shape != kw_arr.shape:
        raise ValueError(f"rpm shape {rpm_arr.shape} != kw shape {kw_arr.shape}")

    pmax_arr: np.ndarray | None = None
    if pmax is not None:
        pmax_arr = np.asarray(pmax, dtype=float)
        if pmax_arr.shape != rpm_arr.shape:
            raise ValueError(f"pmax shape {pmax_arr.shape} != rpm shape {rpm_arr.shape}")

    kw_map: dict[float, float] = {}
    pmax_map: dict[float, float] = {}
    for idx in range(len(rpm_arr)):
        r = float(rpm_arr[idx])
        p = float(kw_arr[idx])
        if math.isnan(r) or math.isnan(p):
            continue
        r_key = float(int(round(r))) if abs(r - round(r)) < 1e-6 else r
        kw_map[r_key] = p
        if pmax_arr is not None:
            pm = float(pmax_arr[idx])
            if not math.isnan(pm):
                pmax_map[r_key] = pm

    xs = sorted(kw_map)
    ys = [kw_map[x] for x in xs]

    if min_points is not None and len(xs) < min_points:
        p_eff_b = float("nan")
        penalty = 0.0
        method_b_raw = float("nan")
        pk_rpm: float | int | None = None
    else:
        p_eff_b, penalty, method_b_raw, pk_rpm = method_b(kw_map)

    if pk_rpm is not None and abs(pk_rpm - round(pk_rpm)) < 1e-6:
        pk_rpm_out: int | float | None = int(round(pk_rpm))
    else:
        pk_rpm_out = pk_rpm

    top_9_12 = [(r, kw_map[r]) for r in xs if 9000.0 <= r <= 12000.0]
    if top_9_12:
        max_9_12 = max(p for _, p in top_9_12)
        thresh = max_9_12 * 0.995 if max_9_12 > 0.0 else max_9_12 - 0.005 * abs(max_9_12)
        pk_new_raw = min(r for r, p in top_9_12 if p >= thresh)
        pk_new_rpm: int | float | None = (
            int(round(pk_new_raw)) if abs(pk_new_raw - round(pk_new_raw)) < 1e-6 else pk_new_raw
        )
        penalty_new = 0.25 * max(0.0, (float(pk_new_rpm) - 10500.0) / 1000.0)
    else:
        pk_new_rpm = None
        penalty_new = 0.0

    p75 = interp_curve(xs, ys, 7500.0)
    p80 = interp_curve(xs, ys, 8000.0)
    p85 = interp_curve(xs, ys, 8500.0)
    if p75 is not None and p80 is not None and p85 is not None:
        concavity_kw = 0.5 * (p75 + p85) - p80
        hole_75_85 = bool(concavity_kw > 0.30)
        hole_75_85_refined = bool(is_true_torque_hole(p75, p80, p85, p_base_8000=p_base_8000))
    else:
        concavity_kw = float("nan")
        hole_75_85 = False
        hole_75_85_refined = False

    if pmax_map:
        n_pmax_gt75 = sum(1 for val in pmax_map.values() if val > PCP_LIMIT_BAR)
        n_pmax_gt75_7_12k = sum(
            1 for r, val in pmax_map.items() if 7000.0 <= r <= 12000.0 and val > PCP_LIMIT_BAR
        )
        pmax_gt75 = n_pmax_gt75 > 0
    else:
        n_pmax_gt75 = 0
        n_pmax_gt75_7_12k = 0
        pmax_gt75 = False

    hi = [r for r in xs if r >= 11500.0]
    hi_rpm_rebound_kw = float(max([kw_map[b] - kw_map[a] for a, b in zip(hi, hi[1:])] or [0.0]))
    is_monotonic_hi = bool(hi_rpm_rebound_kw <= rebound_tol)

    p115 = interp_curve(xs, ys, 11500.0)
    p135 = interp_curve(xs, ys, 13500.0)
    hi_rpm_slope_kw_per_1k = (
        (p115 - p135) / 2.0 if p115 is not None and p135 is not None else float("nan")
    )

    xs_7k = [r for r in xs if r >= 7000.0]
    if xs_7k:
        pk7 = max(xs_7k, key=lambda r: kw_map[r])
        tail = [r for r in xs if r >= pk7]
        post_peak_rebound_kw = float(
            max([kw_map[b] - kw_map[a] for a, b in zip(tail, tail[1:])] or [0.0])
        )
    else:
        post_peak_rebound_kw = 0.0

    if v_downstream_cm3 is not None:
        v_cm3: float | None = float(v_downstream_cm3)
    elif plen_vol_l is not None:
        v_cm3 = V_FIXED_DOWNSTREAM_CM3 + 1000.0 * float(plen_vol_l)
    else:
        v_cm3 = None

    if v_cm3 is not None:
        tau_fill_cycles: float | None = v_cm3 / (ETA_V_FILL * VD_CM3)
        tau_fill_63_ms: float | None = 1000.0 * v_cm3 / (
            ETA_V_FILL * VD_CM3 * (float(ref_rpm) / 120.0)
        )
        tau_fill_90_ms: float | None = 2.3 * tau_fill_63_ms
    else:
        tau_fill_cycles = None
        tau_fill_63_ms = None
        tau_fill_90_ms = None

    if plen_vol_l is not None:
        eff_plen_l: float | None = float(plen_vol_l)
    elif v_downstream_cm3 is not None:
        eff_plen_l = (float(v_downstream_cm3) - V_FIXED_DOWNSTREAM_CM3) / 1000.0
    else:
        eff_plen_l = None

    lag_penalty_kw = (
        float(kappa_lag) * max(0.0, eff_plen_l - PLEN_REF_L)
        if eff_plen_l is not None
        else 0.0
    )
    s_track = method_b_raw - lag_penalty_kw if not math.isnan(method_b_raw) else float("nan")

    return {
        "P_effB": p_eff_b,
        "pk_rpm": pk_rpm_out,
        "pk_new_rpm": pk_new_rpm,
        "penalty": penalty,
        "penalty_new": penalty_new,
        "method_b_raw": method_b_raw,
        "hole_75_85": hole_75_85,
        "hole_75_85_refined": hole_75_85_refined,
        "concavity_kw": concavity_kw,
        "pmax_gt75": pmax_gt75,
        "n_pmax_gt75": n_pmax_gt75,
        "n_pmax_gt75_7_12k": n_pmax_gt75_7_12k,
        "hi_rpm_rebound_kw": hi_rpm_rebound_kw,
        "post_peak_rebound_kw": post_peak_rebound_kw,
        "is_monotonic_hi": is_monotonic_hi,
        "hi_rpm_slope_kw_per_1k": hi_rpm_slope_kw_per_1k,
        "tau_fill_cycles": tau_fill_cycles,
        "tau_fill_63_ms": tau_fill_63_ms,
        "tau_fill_90_ms": tau_fill_90_ms,
        "lag_penalty_kw": lag_penalty_kw,
        "s_track": s_track,
    }


def _score_csv_file(
    csv_path: str,
    kappa_lag: float,
    plen_vol_l: float | None,
    ref_rpm: float,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("converged", "1")).strip() != "1":
                continue
            key = (
                row.get("file", ""),
                row.get("design", ""),
                row.get("variant", ""),
            )
            groups.setdefault(key, []).append(row)

    results: list[dict[str, Any]] = []
    for (fname, design, variant), rows in sorted(groups.items()):
        rpms = [float(r["SPEED"]) for r in rows]
        kws = [float(r["BPOWKW"]) for r in rows]
        pmaxs = (
            [max(float(r["PMAXSI1"]), float(r["PMAXSI2"])) for r in rows]
            if "PMAXSI1" in rows[0] and "PMAXSI2" in rows[0]
            else None
        )
        pvol = plen_vol_l
        if pvol is None and rows[0].get("PLEN_VOL"):
            pvol = float(rows[0]["PLEN_VOL"]) / 1e6
        res = score_curve(
            rpms,
            kws,
            pmax=pmaxs,
            kappa_lag=kappa_lag,
            plen_vol_l=pvol,
            ref_rpm=ref_rpm,
        )
        results.append({"file": fname, "design": design, "variant": variant, **res})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score Ricardo WAVE power curves with Method B, PCP safety, and MVEM lag."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=None,
        help="Optional path to a WAVE all-cases CSV file to score.",
    )
    parser.add_argument(
        "--kappa-lag",
        type=float,
        default=DEFAULT_KAPPA_LAG,
        help=f"Track-lag sensitivity in kW/L above {PLEN_REF_L:.2f} L (default: {DEFAULT_KAPPA_LAG}).",
    )
    parser.add_argument(
        "--plen-vol-l",
        type=float,
        default=None,
        help="Optional plenum volume override in litres (e.g., 2.6).",
    )
    parser.add_argument(
        "--ref-rpm",
        type=float,
        default=7000.0,
        help="Reference RPM for tau_fill_63_ms / tau_fill_90_ms (default: 7000.0).",
    )
    args = parser.parse_args(argv)

    if args.csv_path is None:
        print(
            json.dumps(
                {
                    "kappa_lag": args.kappa_lag,
                    "plen_ref_l": PLEN_REF_L,
                    "ref_rpm": args.ref_rpm,
                    "wb_speeds": sorted(WB),
                    "wb_weight_sum": round(sum(WB.values()), 6),
                },
                indent=2,
            )
        )
        return 0

    scored = _score_csv_file(
        args.csv_path,
        kappa_lag=args.kappa_lag,
        plen_vol_l=args.plen_vol_l,
        ref_rpm=args.ref_rpm,
    )
    print(json.dumps(scored, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
