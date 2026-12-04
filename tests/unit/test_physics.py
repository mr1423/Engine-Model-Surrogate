"""Unit tests for ``src.surrogate.physics`` (TASKS.md T-13, PLAN section 6)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.surrogate import contracts as C
from src.surrogate.data import load_curves
from src.surrogate.physics import (
    compute_analytical_prior,
    compute_physics_features,
    fuel_properties,
)


def _sample_geom_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "L_RUN": [255.0, 220.0],
            "D_RUN": [48.0, 52.0],
            "PLEN_VOL": [1.6e6, 2.2e6],  # mm^3
            "L_PRI": [230.0, 270.0],
            "L_TAP": [50.0, 35.0],
        }
    )


def test_compute_physics_features_columns_and_units() -> None:
    df = _sample_geom_df()
    feats = compute_physics_features(df)
    assert list(feats.columns) == list(C.FEATURE_NAMES)
    assert len(feats) == 2
    assert np.isfinite(feats.to_numpy(dtype=np.float64)).all()

    # Passing PLEN_VOL in litres (< 1e4) must fail loudly.
    bad = df.copy()
    bad["PLEN_VOL"] = [1.6, 2.2]
    with pytest.raises(ValueError, match="PLEN_VOL"):
        compute_physics_features(bad)


def test_prior_power_identity_choke_and_both_fuels() -> None:
    df_e85 = _sample_geom_df()
    df_e85["fuel"] = "E85"
    df_e10 = _sample_geom_df()
    df_e10["fuel"] = "E10"

    p_e85 = compute_analytical_prior(df_e85, C.RPM_GRID)
    p_e10 = compute_analytical_prior(df_e10, C.RPM_GRID)

    for prior in (p_e85, p_e10):
        assert set(prior.keys()) == {"torque_nm", "air_kgh", "pcp_bar", "power_kw"}
        for arr in prior.values():
            assert arr.shape == (2, C.N_RPM)
            assert np.isfinite(arr).all()

        # Mechanical power identity to 1e-9
        expected_kw = prior["torque_nm"] * (2.0 * math.pi * C.RPM_GRID[None, :] / 60000.0)
        assert np.max(np.abs(prior["power_kw"] - expected_kw)) < 1e-9

        # Isentropic sonic choke cap
        assert np.all(prior["air_kgh"] <= C.choke_mass_flow_kgh() + 1e-12)
        assert np.all(prior["air_kgh"] > 0.0)
        assert np.all(prior["pcp_bar"] > 0.0)

    # E10 has higher energy per kg air at nominal AFR than E85 (or distinct fuel properties)
    fp_e85 = fuel_properties(df_e85)
    fp_e10 = fuel_properties(df_e10)
    assert not np.allclose(fp_e85["lhv"], fp_e10["lhv"])
    assert not np.allclose(p_e85["torque_nm"], p_e10["torque_nm"])


def test_prior_finite_for_all_46_geometries_both_fuels() -> None:
    cs = load_curves()
    df_unique = pd.DataFrame(cs.X_design, columns=list(C.DESIGN_COLS))
    df_unique["geom_id"] = cs.ids["geom_id"].to_numpy()
    df_unique = df_unique.drop_duplicates(subset=["geom_id"]).reset_index(drop=True)
    assert len(df_unique) == 46

    # Convert PLEN_VOL from litres (X_design) to mm^3 (physics.py unit)
    df_unique["PLEN_VOL"] = df_unique["PLEN_VOL"] * C.PLEN_VOL_MM3_PER_L

    for fuel in ("E85", "E10"):
        df_f = df_unique.copy()
        df_f["fuel"] = fuel
        feats = compute_physics_features(df_f)
        assert list(feats.columns) == list(C.FEATURE_NAMES)
        assert np.isfinite(feats.to_numpy(dtype=np.float64)).all()

        prior = compute_analytical_prior(df_f, C.RPM_GRID)
        for key in ("torque_nm", "air_kgh", "pcp_bar", "power_kw"):
            assert prior[key].shape == (46, C.N_RPM)
            assert np.isfinite(prior[key]).all()
        expected_kw = prior["torque_nm"] * (2.0 * math.pi * C.RPM_GRID[None, :] / 60000.0)
        assert np.max(np.abs(prior["power_kw"] - expected_kw)) < 1e-9
        assert np.all(prior["air_kgh"] <= C.choke_mass_flow_kgh() + 1e-12)
