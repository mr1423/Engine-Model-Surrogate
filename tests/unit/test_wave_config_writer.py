"""Unit tests for ``src.wave_config_writer`` and ``wave_configs/e10_anchor/`` (TASKS.md T-16)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src import wave_config_writer as wcw
from src.surrogate import contracts as C
from src.surrogate.data import load_curves

BUILD_CONFIG_PS1 = C.ENGINE_MODEL_ROOT / "Scripts" / "build_from_config.ps1"


def _run_plan_only(config_path: Path) -> subprocess.CompletedProcess[str]:
    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(BUILD_CONFIG_PS1),
        "-Config",
        str(config_path),
        "-PlanOnly",
    ]
    return subprocess.run(
        cmd,
        cwd=str(C.ENGINE_MODEL_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )


def _count_cases(cfg: dict) -> int:
    return sum(len(st["designs"]) * len(st["speeds_rpm"]) for st in cfg["studies"])


def test_e10_anchor_geometries_and_e85_twins() -> None:
    configs = wcw.build_e10_anchor_configs()
    train_cfg = configs["e10_anchor_train"]
    hold_cfg = configs["e10_anchor_holdout"]

    train_designs = train_cfg["studies"][0]["designs"]
    hold_designs = hold_cfg["studies"][0]["designs"]
    assert len(train_designs) == 8
    assert len(hold_designs) == 2

    train_tuples = {(d["plenum_variant"], d["L_RUN"], d["D_RUN"]) for d in train_designs}
    hold_tuples = {(d["plenum_variant"], d["L_RUN"], d["D_RUN"]) for d in hold_designs}
    assert train_tuples == {
        ("A", 215.0, 50.0),
        ("A", 255.0, 50.0),
        ("A", 295.0, 50.0),
        ("A", 215.0, 56.0),
        ("A", 255.0, 56.0),
        ("A", 295.0, 56.0),
        ("B", 235.0, 52.0),
        ("B", 275.0, 52.0),
    }
    assert hold_tuples == {("A", 235.0, 54.0), ("B", 255.0, 50.0)}

    train_geoms = {d["geom_id"] for d in train_designs}
    hold_geoms = {d["geom_id"] for d in hold_designs}
    assert train_geoms.isdisjoint(hold_geoms)

    # Note: PLAN §1.3 puts (255, 50, A) in train and (255, 50, B) in holdout;
    # they have distinct geom_id (plenum A vs B) but share group_id by PLAN §2.
    train_groups = {d["group_id"] for d in train_designs}
    hold_groups = {d["group_id"] for d in hold_designs}
    assert len(train_groups & hold_groups) == 1

    # Every E10 anchor geometry has an exact 5 mm E85 twin in ovc26_curves_wide.parquet.
    cs_e85 = load_curves(mesh_mm=5, fuels=("E85",))
    e85_geoms = set(cs_e85.ids["geom_id"])
    e85_groups = set(cs_e85.ids["group_id"])
    for d in train_designs + hold_designs:
        assert d["geom_id"] in e85_geoms
        assert d["group_id"] in e85_groups


def test_e10_anchor_calibrations_and_case_counts() -> None:
    fuels_cfg = wcw.load_fuels_config()
    configs = wcw.build_e10_anchor_configs()
    train_cfg = configs["e10_anchor_train"]
    hold_cfg = configs["e10_anchor_holdout"]

    assert _count_cases(train_cfg) == 624
    assert _count_cases(hold_cfg) == 156
    assert _count_cases(train_cfg) + _count_cases(hold_cfg) == 780

    for cfg in (train_cfg, hold_cfg):
        assert cfg["_fuel_status"] == fuels_cfg["E10"]["status"]
        assert cfg["_needs_user_confirmation"] is True
        assert [st["study_id"].split("_")[-1] for st in cfg["studies"]] == ["upper", "lower"]
        for st in cfg["studies"]:
            bound = st["study_id"].split("_")[-1]
            expected = fuels_cfg["E10"]["calib"][bound]
            cal = st["calibration"]
            assert cal["ca50"] == pytest.approx(expected["ca50"])
            assert cal["k_intake"] == pytest.approx(expected["K_INTAKE"])
            assert cal["bdur_mult"] == pytest.approx(expected["bdur_mult"])
            assert cal["s_fric"] == pytest.approx(expected["s_fric"])
            assert cal["cf_fwd"] == pytest.approx(expected["cf_fwd"])
            assert cal["cf_rev"] == pytest.approx(expected["cf_rev"])
            assert cal["w_open"] == pytest.approx(expected["w_open"])
            assert np.array_equal(np.asarray(st["speeds_rpm"], dtype=np.float64), C.RPM_GRID)


def test_e10_anchor_study_variants_carry_all_7_calibs_and_plenum_b() -> None:
    import pandas as pd

    manifest_path = wcw.E10_ANCHOR_DIR / "e10_anchor_manifest.json"
    combined_csv = wcw.E10_ANCHOR_DIR / "e10_anchor_study_variants.csv"
    assert manifest_path.is_file()
    assert combined_csv.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["fuel"] == "E10"
    assert manifest["total_cases"] == 780
    assert manifest["no_solver_launch"] is True
    assert manifest["splits"]["e10_anchor_train"]["cases"] == 624
    assert manifest["splits"]["e10_anchor_holdout"]["cases"] == 156

    df = pd.read_csv(combined_csv)
    assert len(df) == 780
    assert (df["split_role"] == "train").sum() == 624
    assert (df["split_role"] == "holdout").sum() == 156
    assert set(df["plenum_variant"]) == {"A", "B"}
    # 2 train + 1 holdout plenum B geometries x 2 bounds x 39 speeds = 234 rows
    assert (df["plenum_variant"] == "B").sum() == 234
    assert (df["mesh_mm"] == 5).all()
    assert (df["fuel"] == "E10").all()
    assert np.allclose(df["P_AMB"], 0.9785, atol=1e-4)
    assert np.allclose(df["T_AMB"], 293.15, atol=0.1)
    assert np.allclose(df["CD_THR"], 0.92, atol=1e-9)

    fuels_cfg = wcw.load_fuels_config()
    for bound in ("upper", "lower"):
        sub = df[df["bound"] == bound]
        assert len(sub) == 390
        expected = fuels_cfg["E10"]["calib"][bound]
        assert np.allclose(sub["s_fric"], expected["s_fric"])
        assert np.allclose(sub["bdur_mult"], expected["bdur_mult"])
        assert np.allclose(sub["ca50"], expected["ca50"])
        assert np.allclose(sub["cf_fwd"], expected["cf_fwd"])
        assert np.allclose(sub["cf_rev"], expected["cf_rev"])
        assert np.allclose(sub["w_open"], expected["w_open"])
        assert np.allclose(sub["k_intake"], expected["K_INTAKE"])
        sample_facts = json.loads(sub["facts"].iloc[0])
        assert sample_facts["fuel"] == "E10"
        assert sample_facts["dx_cap"] == 5.0
        assert sample_facts["ca50"] == pytest.approx(expected["ca50"])
        assert sample_facts["bdur_mult"] == pytest.approx(expected["bdur_mult"])
        assert sample_facts["kintake"] == pytest.approx(expected["K_INTAKE"])
        assert sample_facts["cf"] == pytest.approx([expected["cf_fwd"], expected["cf_rev"]])
        assert sample_facts["woschni"][0] == pytest.approx(expected["w_open"])


def test_e10_anchor_wvmx_models_exist_and_plenum_b_applied() -> None:
    import zipfile

    train_models = list((wcw.E10_ANCHOR_DIR / "e10_anchor_train" / "models").glob("*.wvmx"))
    hold_models = list((wcw.E10_ANCHOR_DIR / "e10_anchor_holdout" / "models").glob("*.wvmx"))
    assert len(train_models) == 16
    assert len(hold_models) == 4

    plenum_a = wcw.E10_ANCHOR_DIR / "e10_anchor_holdout" / "models" / "E10AHA R235 D54 upper.wvmx"
    plenum_b = wcw.E10_ANCHOR_DIR / "e10_anchor_holdout" / "models" / "E10AHB R255 D50 upper.wvmx"
    for p in (plenum_a, plenum_b):
        assert p.is_file()
        with zipfile.ZipFile(p, "r") as zf:
            xml = zf.read("session.xml").decode("utf-8", errors="replace")
        assert "E10.fue" in xml or "E10" in xml
        assert len(xml) > 1000
    with zipfile.ZipFile(plenum_a, "r") as zfa, zipfile.ZipFile(plenum_b, "r") as zfb:
        xml_a = zfa.read("session.xml").decode("utf-8", errors="replace")
        xml_b = zfb.read("session.xml").decode("utf-8", errors="replace")
    assert xml_a != xml_b


def test_shortlist_writer_and_validation_guards(tmp_path: Path) -> None:
    out_file = tmp_path / "shortlist_test.json"
    out_folder = C.PROJECT_ROOT / "wave_runs" / "tmp_shortlist_unit_test"
    rows = [
        {"candidate_id": "cand_01", "L_RUN": 255.0, "D_RUN": 52.0, "PLEN_VOL_L": 2.6, "plenum_variant": "A"},
        {"candidate_id": "cand_02", "L_RUN": 275.0, "D_RUN": 50.0, "PLEN_VOL_L": 2.6, "plenum_variant": "B"},
    ]
    written = wcw.write_shortlist_config(
        rows,
        out_file,
        campaign_id="T16TEST",
        campaign_name="Shortlist test",
        fuel="E85",
        output_folder=out_folder,
    )
    assert written.is_file()
    cfg = json.loads(written.read_text(encoding="utf-8"))
    assert cfg["fuel"] == "E85"
    assert _count_cases(cfg) == 2 * 2 * 39

    with pytest.raises(ValueError, match="INJ_X"):
        wcw.build_design_entry({"L_RUN": 235, "D_RUN": 50, "L_TAP": 65, "INJ_X": 64.9}, label="bad_inj")
    with pytest.raises(ValueError, match="taper"):
        wcw.build_design_entry({"L_RUN": 70, "D_RUN": 50, "L_TAP": 65}, label="bad_taper")
    with pytest.raises(ValueError, match="must be absolute under"):
        wcw.build_campaign_config("BAD", "bad", Path("C:/not_under_repo"), cfg["studies"])
