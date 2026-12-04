"""Unit tests for ``src.surrogate.fuel`` (TASKS.md T-13, PLAN section 7.3)."""
from __future__ import annotations

import numpy as np

from src.surrogate import contracts as C
from src.surrogate.fuel import FuelTransfer


def test_fuel_transfer_reverts_to_prior_outside_range() -> None:
    rng = np.random.default_rng(2026)
    rpm = C.RPM_GRID
    mid = (rpm >= 7000.0) & (rpm <= 12000.0)
    n = 6

    # Vary ca50 and bdur_mult (like RC6), keep other calib cols constant
    X_calib = np.tile(np.array([[0.0, 1.0, 8.0, 1.0, 1.0, 1.0, 0.0]], dtype=np.float64), (n, 1))
    X_calib[:, 1] = np.linspace(1.0, 1.3, n)
    X_calib[:, 2] = np.linspace(8.0, 14.0, n)

    afr_sched = np.linspace(11.9, 12.2, n)
    X_fuel = C.fuel_descriptors("E10", afr_sched)

    mask = {
        "torque_nm": np.broadcast_to(mid, (n, C.N_RPM)).copy(),
        "pcp_bar": np.broadcast_to(mid, (n, C.N_RPM)).copy(),
    }
    resid = {
        "torque_nm": np.where(mask["torque_nm"], 1.5 + 0.1 * rng.standard_normal((n, C.N_RPM)), np.nan),
        "pcp_bar": np.where(mask["pcp_bar"], 2.0 + 0.1 * rng.standard_normal((n, C.N_RPM)), np.nan),
    }

    cfg = C.TrainConfig(gp_iters=25, gp_lr=0.08)
    ft = FuelTransfer(cfg=cfg).fit(X_calib, X_fuel, resid, mask, rpm=rpm)

    # Test 2 rows: row 0 inside calib/fuel range, row 1 outside ca50 range
    X_cal_test = X_calib[:2].copy()
    X_cal_test[1, 2] = 6.0  # outside [8.0, 14.0]
    X_fuel_test = X_fuel[:2].copy()
    prior_diff = {
        "torque_nm": np.full((2, C.N_RPM), 1.2, dtype=np.float64),
        "pcp_bar": np.full((2, C.N_RPM), 3.4, dtype=np.float64),
        "air_kgh": np.full((2, C.N_RPM), -4.0, dtype=np.float64),
    }

    mean, var, inside = ft.predict(X_cal_test, X_fuel_test, prior_diff, rpm=rpm)
    assert inside.shape == (2, C.N_RPM)
    assert inside[0, mid].all()
    assert not inside[0, ~mid].any()
    assert not inside[1].any()

    # Outside RC6 range (both out-of-range speeds on row 0 and all speeds on row 1),
    # mean must revert identically to prior_diff and variance must be inflated.
    for t in ("torque_nm", "pcp_bar"):
        assert np.allclose(mean[t][~inside], prior_diff[t][~inside], atol=1e-12)
        assert float(var[t][1].min()) > float(var[t][0, mid].max())

    # Airflow uses prior_diff directly with sd = 0.5 * |air_diff|
    assert np.allclose(mean["air_kgh"], prior_diff["air_kgh"], atol=1e-12)
    assert np.allclose(var["air_kgh"], (0.5 * prior_diff["air_kgh"]) ** 2, atol=1e-12)

    # Serialization round-trip
    ft2 = FuelTransfer.from_state(ft.state(), cfg=cfg)
    mean2, var2, inside2 = ft2.predict(X_cal_test, X_fuel_test, prior_diff, rpm=rpm)
    assert np.array_equal(inside, inside2)
    assert np.allclose(mean["torque_nm"], mean2["torque_nm"], atol=1e-10)
    assert np.allclose(var["pcp_bar"], var2["pcp_bar"], atol=1e-10)
