"""Unit tests for src/04_validate.py gate evaluators and report formatters."""
from __future__ import annotations

import importlib
import numpy as np
import pandas as pd
import pytest

from src.surrogate import contracts as c

val = importlib.import_module("src.04_validate")


def test_gate1_pass_and_fail() -> None:
    y_true = np.full((4, c.N_RPM), 30.0)
    mask = np.ones_like(y_true, dtype=bool)
    fuels = np.array(["E85"] * 4)

    g_pass = val._evaluate_gate_1(y_true, y_true + 0.10, mask, fuels, {"torque_nm": 0.5})
    assert g_pass["passed"] is True
    assert g_pass["midband_rmse_kw"] == pytest.approx(0.10, abs=1e-9)
    assert g_pass["per_fuel"]["E10"]["status"] == "not_validated"

    g_fail = val._evaluate_gate_1(y_true, y_true + 0.30, mask, fuels, None)
    assert g_fail["passed"] is False
    assert g_fail["midband_rmse_kw"] == pytest.approx(0.30, abs=1e-9)


def test_gate2_slices_pass_and_fail() -> None:
    rng = np.random.default_rng(7)
    n_per_slice = 5
    y_true = []
    plenum = []
    bound = []
    for plen in ("A", "B"):
        for bnd in ("upper", "lower"):
            for i in range(n_per_slice):
                base = 30.0 + 2.0 * i - 0.1 * ((c.RPM_GRID - 9500.0) / 1000.0) ** 2
                y_true.append(base + rng.normal(0.0, 0.01, size=c.N_RPM))
                plenum.append(plen)
                bound.append(bnd)
    yt = np.asarray(y_true)
    mask = np.ones_like(yt, dtype=bool)
    plen_vol = np.full(len(yt), 2.6)

    g_pass = val._evaluate_gate_2(yt, yt + 0.01, mask, np.array(plenum), np.array(bound), plen_vol)
    assert g_pass["passed"] is True
    assert len(g_pass["slices"]) == 4

    yp_bad = yt.copy()
    yp_bad[0], yp_bad[n_per_slice - 1] = yt[n_per_slice - 1].copy(), yt[0].copy()
    g_fail = val._evaluate_gate_2(yt, yp_bad, mask, np.array(plenum), np.array(bound), plen_vol)
    assert g_fail["passed"] is False


def test_gate3_runner_ordering_pass_and_fail() -> None:
    rows = []
    curves = []
    for plen in ("A", "B"):
        for bnd in ("upper", "lower"):
            for idx, length in enumerate((215.0, 235.0, 255.0, 275.0, 295.0)):
                rows.append({"plenum_variant": plen, "calib_bound": bnd, "L_RUN": length})
                curves.append(np.full(c.N_RPM, 40.0 - 0.5 * idx))
    df = pd.DataFrame(rows)
    kw = np.asarray(curves)
    plen_vol = np.full(len(df), 2.6)

    assert val._evaluate_gate_3(df, kw, plen_vol)["passed"] is True

    kw_swap = kw.copy()
    kw_swap[0], kw_swap[1] = kw[1].copy(), kw[0].copy()
    assert val._evaluate_gate_3(df, kw_swap, plen_vol)["passed"] is False


def test_gate5_coverage_bounds() -> None:
    n = 100
    yt = np.full((n, c.N_RPM), 30.0)
    mask = np.ones_like(yt, dtype=bool)
    fuels = np.array(["E85"] * n)
    pcp_prob = np.full(n, 0.01)

    lo_95 = yt - 1.0
    hi_95 = yt + 1.0
    lo_95[:5] = yt[:5] + 2.0
    hi_95[:5] = yt[:5] + 3.0
    assert val._evaluate_gate_5(yt, lo_95, hi_95, mask, pcp_prob, fuels)["passed"] is True

    lo_85 = lo_95.copy()
    hi_85 = hi_95.copy()
    lo_85[:15] = yt[:15] + 2.0
    hi_85[:15] = yt[:15] + 3.0
    assert val._evaluate_gate_5(yt, lo_85, hi_85, mask, pcp_prob, fuels)["passed"] is False

    assert val._evaluate_gate_5(yt, yt - 1.0, yt + 1.0, mask, pcp_prob, fuels)["passed"] is False


def test_report_markdown_consistency() -> None:
    metrics = {
        "all_active_gates_passed": True,
        "gates": {
            "gate_1": {
                "passed": True, "threshold_kw": 0.15, "midband_rmse_kw": 0.1234, "highband_rmse_kw": 0.2345,
                "per_fuel": {"E85": {"passed": True}, "E10": {"status": "not_validated", "rc6_loco_rmse": {"torque_nm": 0.51}}},
            },
            "gate_2": {"passed": True, "slices": {"1J_upper": {"pairwise_rmse_kw": 0.05, "spearman_rho": 0.99, "n_curves": 5}}},
            "gate_3": {"passed": True, "slices": {"1J_upper": {"passed": True, "method_b_by_length": {"215": 40.0, "235": 39.5, "255": 39.0, "275": 38.5, "295": 38.0}}}},
            "gate_4": {"passed": True, "50_54_to_56": {"rmse_kw": 0.4, "bias_kw": 0.1, "n_curves": 4}, "52_56_to_50": {"rmse_kw": 0.5, "bias_kw": -0.1, "n_curves": 4}, "d_99": 6.4},
            "gate_5": {"passed": True, "empirical_coverage_95": 0.95, "pcp_75bar_flag_threshold": 0.05, "pcp_exceedance_flagged_count": 0},
            "literature_audit": {
                "passed": True, "total_violations": 0, "max_blair_peak_delta_rpm": 250.0, "peak_shift_monotonic": True,
                "peak_rpm_215": 10500.0, "peak_rpm_295": 9000.0, "choke_violations": 0, "sobol_checked_count": 16384,
                "max_choke_ratio": 0.91, "diminishing_returns_above_52mm_passed": True, "bellmouth_second_diff_kw": -0.01,
            },
        },
    }
    gate_md = val.format_gate_report_md(metrics)
    lit_md = val.format_literature_audit_md(metrics["gates"]["literature_audit"])
    assert "0.1234" in gate_md
    assert "PASS" in gate_md
    assert "not_validated" in gate_md
    assert "PASS" in lit_md
    assert "16384" in lit_md
    assert "0.92" in lit_md
