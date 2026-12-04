"""Unit tests for the active-learning updater (T-19), with training and validation faked."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "e2e"))

import conftest as e2e  # noqa: E402

from src.surrogate import active_loop as al  # noqa: E402


@pytest.fixture()
def work(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    (root / "data").mkdir(parents=True)
    for name in (al.LONG_NAME, al.WIDE_NAME):
        shutil.copy2(ROOT / "data" / name, root / "data" / name)
    for sub, name in (("models", "model_manifest.json"), ("reports", "validation_metrics.json")):
        (root / sub).mkdir()
        (root / sub / name).write_text(json.dumps({"n_train_curves": 10, "gates": {}}), encoding="utf-8")
    return root


def _snapshot(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha1(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def _retrain(stage: Path) -> None:
    (stage / "models" / "model_manifest.json").write_text('{"n_train_curves": 12}', encoding="utf-8")


def _validate(stage: Path) -> None:
    (stage / "reports" / "validation_metrics.json").write_text(
        '{"all_active_gates_passed": false, "gates": {"gate_1": {"passed": false}}}', encoding="utf-8")


def test_valid_pool_appends_retrains_and_logs(work: Path, tmp_path: Path) -> None:
    pool = e2e.build_synthetic_ovc26_pool(tmp_path / "pool", study_id="AL_UNIT", n_geoms=2,
                                          class_labels=["A", "B"])
    old_long = (work / "data" / al.LONG_NAME).read_bytes()
    n_wide = len(pd.read_parquet(work / "data" / al.WIDE_NAME))
    summary = al.update(pool, work, _retrain, _validate)
    assert summary["updated"] and summary["train_eligible_added"] == 1
    assert summary["added_but_unused_l_pri"] == 1  # the fixture uses 327 mm
    assert (work / "data" / al.LONG_NAME).read_bytes().startswith(old_long)
    wide = pd.read_parquet(work / "data" / al.WIDE_NAME)
    assert len(wide) == n_wide + 2
    assert int(wide[wide["dataset"] == "AL_UNIT"]["train_eligible"].sum()) == 1
    curve = pd.read_csv(work / "reports" / "learning_curve.csv")
    assert curve["stage"].tolist() == ["baseline", "update"]
    assert curve["n_train_curves"].tolist() == [10, 12]
    assert not (work / al.STAGING).exists()
    with pytest.raises(al.PoolError, match="already present"):
        al.update(pool, work, _retrain, _validate)


@pytest.mark.parametrize("kwargs", [{"cd_thr": 0.96}, {"burn_fraction": 0.9}, {"cam_intake": (-218.0, 74.0)},
                                    {"include_ifr_data_file": True}, {"include_comp_torque": True},
                                    {"dx_cap": 25.0}])
def test_bad_pool_changes_nothing(work: Path, tmp_path: Path, kwargs: dict) -> None:
    pool = e2e.build_synthetic_ovc26_pool(tmp_path / "pool", study_id="AL_BAD", **kwargs)
    before = _snapshot(work)
    with pytest.raises((al.PoolError, al.ingest.Ovc26ComplianceError)):
        al.update(pool, work, _retrain, _validate)
    assert _snapshot(work) == before


def test_failed_validation_and_class_b_only_change_nothing(work: Path, tmp_path: Path) -> None:
    before = _snapshot(work)
    good = e2e.build_synthetic_ovc26_pool(tmp_path / "good", study_id="AL_FAIL")

    def broken(stage: Path) -> None:
        raise al.PoolError("validation crashed")

    with pytest.raises(al.PoolError, match="crashed"):
        al.update(good, work, _retrain, broken)
    only_b = e2e.build_synthetic_ovc26_pool(tmp_path / "b", study_id="AL_ONLYB", class_labels=["B", "B"])
    assert al.update(only_b, work, _retrain, _validate)["updated"] is False
    assert _snapshot(work) == before
    with pytest.raises(al.PoolError, match="missing or empty"):
        al.update(tmp_path / "nowhere", work, _retrain, _validate)
