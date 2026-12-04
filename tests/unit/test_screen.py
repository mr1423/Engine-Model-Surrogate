"""Unit tests for ``src.surrogate.screen`` and the 05 gate lock (T-18)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import scoring
from src.surrogate import contracts as c
from src.surrogate import screen as sc

cli = importlib.import_module("src.05_screen_candidates")
ROOT = Path(__file__).resolve().parents[2]
FUELS = json.loads((ROOT / "config" / "fuels.json").read_text(encoding="utf-8"))


def test_method_b_batch_matches_canonical_scorer() -> None:
    rng = np.random.default_rng(3)
    kw = 30.0 + rng.normal(0.0, 2.0, size=(20, c.N_RPM))
    want = [scoring.score_curve(c.RPM_GRID, row)["method_b_raw"] for row in kw]
    assert np.allclose(sc.method_b_batch(kw), want, atol=1e-10)


def test_layer2_boundaries_and_nan_rejected() -> None:
    base = {"L_RUN": 255.0, "D_RUN": 50.0, "L_TAP": 65.0, "PLEN_VOL": 1.6e6}
    rows = [base, dict(base, PLEN_VOL=3.21e6), dict(base, INJ_X=11.5), dict(base, L_SEC=378.0),
            dict(base, L_RUN=np.nan), dict(base, L_RUN=70.0)]
    df = pd.DataFrame([{**sc.FIXED, **r} for r in rows])
    assert sc.feasible_mask(df).tolist() == [True, False, False, False, False, False]


def test_sobol_candidates_deterministic_and_pruned() -> None:
    a, b = sc.sobol_candidates(3000, 1), sc.sobol_candidates(3000, 1)
    pd.testing.assert_frame_equal(a, b)
    n = int(sc.feasible_mask(a).sum())
    assert 0 < n < len(a) == 3000


def test_calibration_sets_cover_mapping_and_corners() -> None:
    df = pd.DataFrame({"plenum_variant": ["A", "A"], "L_RUN": [215.0, 222.2]})
    sets = sc.calibration_sets(df, FUELS["E85"])
    assert len(sets) == 4
    lower = np.stack(sets[1:])
    ca = c.CALIB_COLS.index("ca50")
    assert np.allclose(lower[:, 0, ca], FUELS["E85"]["lower_corners"]["C246"]["ca50"])
    assert len(set(lower[:, 1, ca])) == 3
    assert len(sc.calibration_sets(df, FUELS["E10"])) == 2


def _table(n: int = 400, validated: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    ext = np.arange(n) % 4 == 0
    return pd.DataFrame({
        "design": [f"d{i}" for i in range(n)], "L_RUN": rng.uniform(215, 295, n),
        "D_RUN": rng.uniform(45, 56, n), "L_PRI": 230.0, "s_track": rng.normal(30, 1, n),
        "gp_std_kw": rng.uniform(0.1, 1.0, n), "pcp_risk_flag": np.arange(n) % 7 == 0,
        "extrapolated": ext, "fuel_validated": validated, "mahalanobis_d": np.where(ext, 7.0, 2.0),
    })


def test_shortlists_split_spacing_and_safety() -> None:
    cycle, blind, notes = sc.select_shortlists(_table(), 6.0)
    counts = cycle["selection_type"].value_counts()
    assert counts.to_dict() == {"Exploit": 28, "Explore": 6, "Boundary-Bridge": 6}
    assert len(blind) == 15 and not notes
    exploit = cycle[cycle["selection_type"] == "Exploit"]
    assert not exploit["extrapolated"].any() and not blind["extrapolated"].any()
    assert "pcp_risk_flag" in cycle and "pcp_risk_flag" in blind
    assert not set(cycle["design"]) & set(blind["design"])
    assert cycle.loc[cycle["selection_type"] == "Explore", "gp_std_kw"].mean() > exploit["gp_std_kw"].mean()
    geo = pd.concat([cycle, blind])[["L_RUN", "D_RUN", "L_PRI"]].to_numpy()
    for i in range(len(geo)):
        near = (np.abs(geo[i + 1:] - geo[i]) >= np.array([4.0, 1.0, 8.0]) - 1e-6).any(axis=1)
        assert near.all()


def test_unvalidated_fuel_gets_no_exploit_and_too_few_raises() -> None:
    cycle, blind, notes = sc.select_shortlists(_table(validated=False), 6.0)
    assert "Exploit" not in set(cycle["selection_type"]) and blind.empty and notes
    with pytest.raises(sc.ScreeningError, match="Exploit"):
        sc.select_shortlists(_table(30), 6.0)


def test_pareto_front_is_non_dominated() -> None:
    df = pd.DataFrame({"a": [3.0, 2.0, 1.0, 2.0], "t": [30.0, 20.0, 10.0, 25.0]})
    assert sc.pareto_front(df, "a", "t", -1.0)["a"].tolist() == [3.0, 2.0, 1.0]


@pytest.mark.parametrize("content", [None, "{bad", '{"all_active_gates_passed": false}',
                                     '{"all_active_gates_passed": "true"}'])
def test_gate_lock_blocks_and_preserves_files(tmp_path: Path, content: str | None) -> None:
    metrics = tmp_path / "m.json"
    if content is not None:
        metrics.write_text(content, encoding="utf-8")
    sentinel = tmp_path / "shortlists" / "blind_validation_15.csv"
    sentinel.parent.mkdir()
    sentinel.write_bytes(b"KEEP")
    assert cli.main(["--metrics", str(metrics), "--out-dir", str(tmp_path), "--allow-cpu"]) != 0
    assert sentinel.read_bytes() == b"KEEP"


@pytest.mark.skipif(not (ROOT / "models" / "model_manifest.json").is_file(), reason="needs local models/")
def test_end_to_end_with_real_models(tmp_path: Path) -> None:
    metrics = tmp_path / "m.json"
    metrics.write_text('{"all_active_gates_passed": true}', encoding="utf-8")
    args = ["--metrics", str(metrics), "--out-dir", str(tmp_path), "--n-candidates", "4000", "--allow-cpu"]
    assert cli.main(args) == 0
    summary = json.loads((tmp_path / "reports" / "screening_summary.json").read_text(encoding="utf-8"))
    assert 0 < summary["n_feasible"] < summary["n_sobol_generated"] == 4000
    assert len(pd.read_csv(tmp_path / "shortlists" / "wave_pool_shortlist_cycle1.csv")) == 40
    assert len(pd.read_csv(tmp_path / "shortlists" / "blind_validation_15.csv")) == 15
    for name in ("pareto_steady_state.csv", "pareto_track_balanced.csv"):
        front = pd.read_csv(tmp_path / "reports" / name)
        assert len(front) >= 2 and not front["extrapolated"].any()
