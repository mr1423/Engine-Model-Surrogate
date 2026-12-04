"""Unit tests for ``src.surrogate.basis`` (TASKS.md T-13, PLAN section 7.1)."""
from __future__ import annotations

import numpy as np
import pytest

from src.surrogate import contracts as C
from src.surrogate.basis import CurveBasis


def test_curve_basis_low_rank_recovery_with_missing_nans() -> None:
    rng = np.random.default_rng(42)
    n, r, rank = 40, C.N_RPM, 4
    u = rng.standard_normal((n, rank))
    v = rng.standard_normal((rank, r))
    Z_true = u @ v

    # Mask ~20% of entries and poison them with NaN
    mask = rng.random((n, r)) > 0.20
    mask[:, 0] = True  # ensure every speed has observations
    mask[0, :] = True
    Z_obs = np.where(mask, Z_true, np.nan)
    w = C.rpm_weights()

    basis = CurveBasis(k=rank, max_iter=1000, tol=1e-6).fit(Z_obs, mask, w)
    assert basis.converged_
    assert basis.energy_cum_ is not None
    assert basis.energy_cum_.shape == (rank,)
    assert np.all(np.diff(basis.energy_cum_) >= -1e-12)
    assert basis.energy_cum_[-1] > C.SVD_MIN_ENERGY

    coeffs = basis.transform(Z_obs, mask)
    assert coeffs.shape == (n, rank)
    Z_rec = basis.inverse(coeffs)
    assert Z_rec.shape == (n, r)
    assert np.sqrt(np.mean((Z_rec - Z_true) ** 2)) < 1e-2

    # Orthonormality in weighted space: (V @ V.T) == I_K
    V = basis.components_
    assert V is not None
    assert np.allclose(V @ V.T, np.eye(rank), atol=1e-10)
    assert np.allclose(basis.decode_matrix, V / np.sqrt(w)[None, :], atol=1e-12)


def test_curve_basis_variance_and_serialization() -> None:
    rng = np.random.default_rng(7)
    n, r = 20, 12
    Z = rng.standard_normal((n, r))
    mask = np.ones((n, r), dtype=bool)
    w = np.ones(r, dtype=np.float64)

    basis = CurveBasis(k=4).fit(Z, mask, w)
    c_var = np.full((n, 4), 0.25, dtype=np.float64)
    v_total = basis.inverse_var(c_var, truncation=True)
    v_notrunc = basis.inverse_var(c_var, truncation=False)
    assert v_total.shape == (n, r)
    assert np.all(v_total >= v_notrunc)
    assert np.all(v_notrunc > 0.0)

    restored = CurveBasis.from_dict(basis.to_dict())
    assert np.allclose(restored.decode_matrix, basis.decode_matrix)
    assert np.allclose(restored.energy_cum_, basis.energy_cum_)
    assert np.allclose(restored.resid_var_, basis.resid_var_)

    with pytest.raises(ValueError):
        CurveBasis(k=0)
