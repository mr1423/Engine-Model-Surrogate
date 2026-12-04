"""Integration tests for Milestone 3 surrogate models & prediction (TASKS.md T-13, PLAN section 7)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.surrogate import contracts as C
from src.surrogate.data import load_curves
from src.surrogate.predict import Surrogate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def test_m3_surrogate_load_and_predict_shapes_and_fuel_flags() -> None:
    manifest_path = MODELS_DIR / "model_manifest.json"
    assert manifest_path.exists(), f"Missing trained manifest at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "svd_k" in manifest
    assert manifest["ensemble_size"] == 5

    surrogate = Surrogate.load(MODELS_DIR)
    cs = load_curves()
    # Take 2 distinct 5 mm rows for E85 and duplicate them as E10
    idx5 = np.where(cs.X_cat[:, 2] == 0.0)[0][:2]
    X_design = np.vstack([cs.X_design[idx5], cs.X_design[idx5]])
    X_cat = np.vstack([cs.X_cat[idx5], cs.X_cat[idx5]])
    X_calib = np.vstack([cs.X_calib[idx5], cs.X_calib[idx5]])
    X_fuel = np.vstack([
        C.fuel_descriptors("E85", np.full(2, C.AFR_E85)),
        C.fuel_descriptors("E10", np.full(2, C.FUELS["E10"]["afr_nominal"])),
    ])

    n = len(X_design)
    assert n == 4

    pred = surrogate.predict(X_design, X_cat, X_calib, X_fuel, full_uq=True)
    for target in C.ALL_TARGETS:
        assert target in pred.mean
        assert pred.mean[target].shape == (n, C.N_RPM)
        assert np.isfinite(pred.mean[target]).all()
        assert pred.var_epistemic[target].shape == (n, C.N_RPM)
        assert pred.var_aleatoric[target].shape == (n, C.N_RPM)
        assert np.all(pred.var_epistemic[target] >= 0.0)
        assert np.all(pred.var_aleatoric[target] >= 0.0)

    assert pred.power_kw.shape == (n, C.N_RPM)
    assert pred.power_var_kw.shape == (n, C.N_RPM)
    expected_kw = pred.mean["torque_nm"] * (2.0 * math.pi * C.RPM_GRID[None, :] / 60000.0)
    assert np.max(np.abs(pred.power_kw - expected_kw)) < 1e-9

    assert pred.pi_lower_kw is not None and pred.pi_upper_kw is not None
    assert pred.pi_lower_kw.shape == (n, C.N_RPM)
    assert pred.pi_upper_kw.shape == (n, C.N_RPM)
    assert np.all(pred.pi_lower_kw <= pred.pi_upper_kw)

    assert pred.mahalanobis_d.shape == (n,)
    assert np.isfinite(pred.mahalanobis_d).all()
    assert pred.extrapolated.shape == (n,) and pred.extrapolated.dtype == bool
    assert pred.p_pcp_ge_75bar is not None and pred.p_pcp_ge_75bar.shape == (n,)

    # E85 rows (0, 1) validated; E10 rows (2, 3) NOT validated
    assert pred.fuel_validated.shape == (n,)
    assert pred.fuel_validated.dtype == bool
    assert np.array_equal(pred.fuel_validated, np.array([True, True, False, False]))

    # Fast mode (full_uq=False) skips conformal PIs
    pred_fast = surrogate.predict(X_design, X_cat, X_calib, X_fuel, full_uq=False)
    assert pred_fast.pi_lower_kw is None
    assert pred_fast.pi_upper_kw is None
    assert pred_fast.power_kw.shape == (n, C.N_RPM)
    assert np.array_equal(pred_fast.fuel_validated, np.array([True, True, False, False]))
