"""Integration tests for Milestone 2 physics & feature pipeline (TASKS.md T-13, PLAN section 6)."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.surrogate import contracts as C
from src.surrogate.data import load_curves
from src.surrogate.physics import compute_analytical_prior, compute_physics_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_m2_physics_all_46_geometries_e85_and_e10() -> None:
    cs = load_curves()
    df = pd.DataFrame(cs.X_design, columns=list(C.DESIGN_COLS))
    df["geom_id"] = cs.ids["geom_id"].to_numpy()
    df = df.drop_duplicates(subset=["geom_id"]).reset_index(drop=True)
    assert len(df) == 46
    df["PLEN_VOL"] = df["PLEN_VOL"] * C.PLEN_VOL_MM3_PER_L

    for fuel in ("E85", "E10"):
        df_f = df.copy()
        df_f["fuel"] = fuel
        feats = compute_physics_features(df_f)
        assert list(feats.columns) == list(C.FEATURE_NAMES)
        assert np.isfinite(feats.to_numpy(dtype=np.float64)).all()

        prior = compute_analytical_prior(df_f, C.RPM_GRID)
        expected_kw = prior["torque_nm"] * (2.0 * math.pi * C.RPM_GRID[None, :] / 60000.0)
        assert np.max(np.abs(prior["power_kw"] - expected_kw)) < 1e-9
        assert np.all(prior["air_kgh"] <= C.choke_mass_flow_kgh() + 1e-12)


def test_m2_features_cli_smoke(tmp_path: Path) -> None:
    cs = load_curves()
    df_in = pd.DataFrame(cs.X_design[:10], columns=list(C.DESIGN_COLS))
    df_in["PLEN_VOL"] = df_in["PLEN_VOL"] * C.PLEN_VOL_MM3_PER_L
    df_in["fuel"] = "E85"
    in_path = tmp_path / "geoms.csv"
    df_in.to_csv(in_path, index=False)

    out_path = tmp_path / "features_out.parquet"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "src" / "02_features.py"),
            "--input",
            str(in_path),
            "--out",
            str(out_path),
            "--prior",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"02_features.py failed:\n{proc.stderr}"
    assert out_path.exists()
    df_out = pd.read_parquet(out_path)
    assert len(df_out) == 10
    for col in C.FEATURE_NAMES:
        assert col in df_out.columns
        assert np.isfinite(df_out[col].to_numpy(dtype=np.float64)).all()
