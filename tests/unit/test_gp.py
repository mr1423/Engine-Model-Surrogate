"""Unit tests for ``src.surrogate.gp`` (TASKS.md T-13, PLAN section 7.2)."""
from __future__ import annotations

import numpy as np
import pytest

from src.surrogate import contracts as C
from src.surrogate.gp import MultiFidelityGP


def test_multifidelity_gp_fit_predict_and_rho_finite() -> None:
    rng = np.random.default_rng(123)
    n25, n5, k = 16, 12, 2
    calib25 = rng.random((n25, len(C.CALIB_COLS)))
    geom25 = np.arange(n25) % 2
    design5 = rng.random((n5, 4))
    calib5 = rng.random((n5, len(C.CALIB_COLS)))
    slice5 = np.arange(n5) % 4

    # Synthetic correlated low/high fidelity coefficients
    f_low_25 = np.sin(2.0 * np.pi * calib25[:, :2])
    f_low_5 = np.sin(2.0 * np.pi * calib5[:, :2])
    coeff25 = f_low_25 + 0.05 * rng.standard_normal((n25, k))
    coeff5 = 1.1 * f_low_5 + 0.3 * design5[:, :2] + 0.03 * rng.standard_normal((n5, k))

    cfg = C.TrainConfig(gp_iters=25, gp_lr=0.08)
    mf = MultiFidelityGP(cfg=cfg, device="cpu").fit(
        calib25=calib25,
        coeff25=coeff25,
        geom25=geom25,
        design5=design5,
        calib5=calib5,
        slice5=slice5,
        coeff5=coeff5,
    )

    rhos = mf.rho
    assert len(rhos) == k
    assert all(np.isfinite(r) for r in rhos)

    # Predict on both 5 mm (fidelity_25=0) and 25 mm (fidelity_25=1)
    n_test = 6
    d_test = rng.random((n_test, 4))
    c_test = rng.random((n_test, len(C.CALIB_COLS)))
    s_test = np.arange(n_test) % 4
    f25 = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
    pred = mf.predict(d_test, c_test, s_test, f25)

    assert set(pred.keys()) == {"mean", "var", "noise"}
    for key in ("mean", "var", "noise"):
        assert pred[key].shape == (n_test, k)
        assert np.isfinite(pred[key]).all()
    assert np.all(pred["var"] >= 0.0)
    assert np.all(pred["noise"] >= 0.0)

    # Round-trip mode_state serialization
    states = [mf.mode_state(i) for i in range(k)]
    restored = MultiFidelityGP.from_mode_states(states, cfg=cfg, device="cpu")
    pred2 = restored.predict(d_test, c_test, s_test, f25)
    assert np.allclose(pred["mean"], pred2["mean"], atol=1e-10)
    assert np.allclose(pred["var"], pred2["var"], atol=1e-10)
