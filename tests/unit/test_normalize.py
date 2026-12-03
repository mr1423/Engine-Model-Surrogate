"""Unit tests for src/surrogate/normalize.py (T-06)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.surrogate.contracts import (
    CALIB_COLS,
    DATA_WIDE,
    DESIGN_COLS,
    FUEL_COLS,
    INPUT_BOUNDS,
    N_RPM,
    PLEN_VOL_MM3_PER_L,
    RPM_GRID,
    fuel_descriptors,
    rpm_weights,
)
from src.surrogate.normalize import (
    CONTINUOUS_INPUT_COLS,
    InputScaler,
    TargetScaler,
    fit_target_scalers,
    load_target_scalers,
    save_target_scalers,
)


def test_input_scaler_bounds_and_round_trip(tmp_path: Path) -> None:
    scaler = InputScaler()
    assert scaler.cols == CONTINUOUS_INPUT_COLS

    lo = np.array([INPUT_BOUNDS[c][0] for c in scaler.cols], dtype=np.float64)
    hi = np.array([INPUT_BOUNDS[c][1] for c in scaler.cols], dtype=np.float64)
    mid = 0.5 * (lo + hi)

    assert np.allclose(scaler.transform(lo), 0.0, atol=1e-15)
    assert np.allclose(scaler.transform(hi), 1.0, atol=1e-15)
    assert np.allclose(scaler.transform(mid), 0.5, atol=1e-15)

    rng = np.random.default_rng(42)
    X = lo + rng.uniform(-0.25, 1.25, size=(64, len(scaler.cols))) * (hi - lo)
    U = scaler.transform(X)
    X_rec = scaler.inverse_transform(U)
    assert np.max(np.abs(X_rec - X)) < 1e-12

    df = pd.DataFrame(X, columns=scaler.cols)
    assert np.max(np.abs(scaler.transform(df) - U)) < 1e-15

    # Per-block scaling and transform_blocks
    X_des = X[:, : len(DESIGN_COLS)]
    X_cal = X[:, len(DESIGN_COLS) : len(DESIGN_COLS) + len(CALIB_COLS)]
    X_fue = X[:, len(DESIGN_COLS) + len(CALIB_COLS) :]
    X_cat = np.ones((64, 3), dtype=np.float64)
    cat_out = scaler.transform_blocks(X_des, X_cal, X_fue, X_cat=X_cat)
    assert cat_out.shape == (64, len(scaler.cols) + 3)

    # JSON round-trip
    p = scaler.save(tmp_path / "input_scaler.json")
    loaded = InputScaler.load(p)
    assert np.allclose(loaded.transform(X), U, atol=1e-15)


def test_target_scaler_round_trip_and_nan_safety(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    R = rng.normal(loc=2.5, scale=1.7, size=(40, N_RPM))
    mask = rng.random((40, N_RPM)) > 0.25

    R_nan = R.copy()
    R_nan[~mask] = np.nan

    R_poison = R.copy()
    R_poison[~mask] = np.where(rng.random((~mask).sum()) > 0.5, np.inf, 1e99)

    s_nan = TargetScaler().fit(R_nan, mask=mask)
    s_poison = TargetScaler().fit(R_poison, mask=mask)

    assert np.array_equal(s_nan.mean_, s_poison.mean_)
    assert np.array_equal(s_nan.std_, s_poison.std_)
    assert np.isfinite(s_nan.mean_).all()
    assert np.isfinite(s_nan.std_).all()

    Z = s_nan.transform(R_nan, mask=mask)
    assert np.isnan(Z[~mask]).all()
    assert np.isfinite(Z[mask]).all()

    R_rec = s_nan.inverse_transform(Z, mask=mask)
    assert np.isnan(R_rec[~mask]).all()
    assert np.max(np.abs(R_rec[mask] - R_nan[mask])) < 1e-12

    # Variance unscaling
    var_rec = s_nan.inverse_transform_var(np.ones_like(Z), mask=mask)
    assert np.isnan(var_rec[~mask]).all()
    assert np.allclose(var_rec[mask], np.broadcast_to(s_nan.std_ ** 2, Z.shape)[mask])

    # JSON round-trip
    p = s_nan.save(tmp_path / "target_scaler.json")
    s_loaded = TargetScaler.load(p)
    assert np.allclose(s_loaded.mean_, s_nan.mean_, atol=1e-15)
    assert np.allclose(s_loaded.std_, s_nan.std_, atol=1e-15)


def test_target_scaler_sparse_speeds_and_zero_variance() -> None:
    R = np.full((10, N_RPM), np.nan, dtype=np.float64)
    mask = np.zeros((10, N_RPM), dtype=bool)
    # Only speeds 10..20 observed; speed 15 has constant value (zero variance)
    mask[:, 10:21] = True
    rng = np.random.default_rng(123)
    R[:, 10:21] = rng.normal(0.0, 0.5, size=(10, 11))
    R[:, 15] = 3.14

    scaler = TargetScaler(std_floor=1e-5).fit(R, mask=mask, w=rpm_weights(RPM_GRID))
    assert np.allclose(scaler.mean_[:10], 0.0)
    assert np.allclose(scaler.std_[:10], 1.0)
    assert np.isclose(scaler.std_[15], 1e-5)
    assert np.isfinite(scaler.transform(R, mask=mask)[mask]).all()

    # Row weights (N,)
    row_w = np.linspace(0.5, 2.0, 10)
    scaler_rw = TargetScaler().fit(R, mask=mask, w=row_w)
    assert np.isfinite(scaler_rw.mean_).all()
    assert np.isfinite(scaler_rw.std_).all()


def test_target_scaler_dict_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    res = {"torque_nm": rng.normal(size=(12, N_RPM)), "air_kgh": rng.normal(size=(12, N_RPM))}
    masks = {"torque_nm": np.ones((12, N_RPM), dtype=bool), "air_kgh": np.zeros((12, N_RPM), dtype=bool)}
    res["air_kgh"][~masks["air_kgh"]] = np.nan

    scalers = fit_target_scalers(res, masks)
    p = save_target_scalers(scalers, tmp_path / "all_scalers.json")
    loaded = load_target_scalers(p)
    assert set(loaded) == {"torque_nm", "air_kgh"}
    assert np.allclose(loaded["air_kgh"].mean_, 0.0)
    assert np.allclose(loaded["air_kgh"].std_, 1.0)


@pytest.mark.skipif(not DATA_WIDE.exists(), reason="DATA_WIDE parquet not present")
def test_normalize_real_data_smoke() -> None:
    df = pd.read_parquet(DATA_WIDE)
    te = df[df["train_eligible"]].head(50).copy()
    te["PLEN_VOL"] = te["PLEN_VOL"] / PLEN_VOL_MM3_PER_L
    x_fuel = fuel_descriptors("E85", te["AFR"].to_numpy(dtype=np.float64))
    for i, col in enumerate(FUEL_COLS):
        te[col] = x_fuel[:, i]

    in_scaler = InputScaler()
    U = in_scaler.transform(te)
    assert U.shape == (len(te), len(CONTINUOUS_INPUT_COLS))
    assert np.isfinite(U).all()

    torq = np.vstack(te["TORQSI"].to_numpy()).astype(np.float64)
    mask = np.vstack(te["converged_mask"].to_numpy()).astype(bool)
    t_scaler = TargetScaler().fit(torq, mask=mask)
    Z = t_scaler.transform(torq, mask=mask)
    torq_rec = t_scaler.inverse_transform(Z, mask=mask)
    assert np.max(np.abs(torq_rec[mask] - torq[mask])) < 1e-12
