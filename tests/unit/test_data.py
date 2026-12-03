"""Unit tests for ``src.surrogate.data`` (TASKS.md T-04)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.surrogate import contracts as C
from src.surrogate.data import (
    RC6_PATHS,
    concat_curvesets,
    load_curves,
    load_h40,
    load_rc6,
    pair_fuel_rows,
)

_BANNED_RE = re.compile(r"^(?:EGT|TEXH|TW_)", re.IGNORECASE)


def test_load_curves_all_and_by_mesh() -> None:
    cs_all = load_curves()
    cs_all.validate()
    assert len(cs_all) == 1231
    assert set(cs_all.ids["fuel"]) == {"E85"}
    assert set(cs_all.ids["dataset"]) == {"RC5B", "LS1A", "LS1B", "LS3", "RC4B", "RC4C"}
    assert cs_all.ids["curve_id"].is_unique
    assert np.all((cs_all.X_design[:, 2] >= 0.8) & (cs_all.X_design[:, 2] <= 2.6))

    cs_5 = load_curves(mesh_mm=5)
    cs_5.validate()
    assert len(cs_5) == 231
    assert np.all(cs_5.X_cat[:, 2] == 0.0)

    cs_25 = load_curves(mesh_mm=25)
    cs_25.validate()
    assert len(cs_25) == 1000
    assert np.all(cs_25.X_cat[:, 2] == 1.0)

    cs_e10_empty = load_curves(fuels=("E10",))
    cs_e10_empty.validate()
    assert len(cs_e10_empty) == 0


def test_no_train_eligible_false_and_no_banned_columns(tmp_path: Path) -> None:
    for cs in (load_curves(), load_h40(), load_rc6()):
        assert not any(_BANNED_RE.match(c) for c in cs.ids.columns)

    df_raw = pd.read_parquet(C.DATA_WIDE).head(10).copy()
    df_inelig = df_raw.copy()
    df_inelig["train_eligible"] = False
    p_inelig = tmp_path / "inelig.parquet"
    df_inelig.to_parquet(p_inelig, index=False)
    cs_empty = load_curves(path=p_inelig)
    assert len(cs_empty) == 0

    for bad_col in ("EGT_PRIMARY_OUT_1", "TW_PLENUM", "TEXH"):
        df_bad = df_raw.copy()
        df_bad[bad_col] = 500.0
        p_bad = tmp_path / f"bad_{bad_col}.parquet"
        df_bad.to_parquet(p_bad, index=False)
        with pytest.raises(ValueError, match="Banned"):
            load_curves(path=p_bad)
        with pytest.raises(ValueError, match="Banned"):
            load_h40(path=p_bad)

    res_df = pd.read_csv(RC6_PATHS[0]).head(15).copy()
    var_df = pd.read_csv(RC6_PATHS[1]).head(15).copy()
    res_df["TW_EX"] = 600.0
    p_res = tmp_path / "rc6_bad_res.csv"
    p_var = tmp_path / "rc6_var.csv"
    res_df.to_csv(p_res, index=False)
    var_df.to_csv(p_var, index=False)
    with pytest.raises(ValueError, match="Banned"):
        load_rc6(paths=(p_res, p_var))


def test_1j_and_5j_share_group_id_but_differ_in_geom_id() -> None:
    cs_5 = load_curves(mesh_mm=5)

    ls1a_idx = np.flatnonzero(cs_5.ids["dataset"].to_numpy() == "LS1A")
    ls1b_idx = np.flatnonzero(cs_5.ids["dataset"].to_numpy() == "LS1B")
    ls1a = cs_5.subset(ls1a_idx)
    ls1b = cs_5.subset(ls1b_idx)
    assert len(set(ls1a.ids["group_id"])) == 5
    assert set(ls1a.ids["group_id"]) == set(ls1b.ids["group_id"])
    assert set(ls1a.ids["geom_id"]).isdisjoint(set(ls1b.ids["geom_id"]))

    ls3 = cs_5.subset(np.flatnonzero(cs_5.ids["dataset"].to_numpy() == "LS3"))
    ls3_a = set(ls3.ids.loc[ls3.ids["plenum_variant"] == "A", "group_id"])
    ls3_b = set(ls3.ids.loc[ls3.ids["plenum_variant"] == "B", "group_id"])
    assert len(ls3_a) == 15
    assert ls3_a == ls3_b


def test_load_h40(tmp_path: Path) -> None:
    h40 = load_h40()
    h40.validate()
    assert len(h40) == 20
    assert set(h40.ids["dataset"]) == {"LS2"}
    assert np.all(h40.X_cat[:, 1] == 1.0)

    le_10k = h40.rpm <= 10000.0
    for t in C.ALL_TARGETS:
        assert not h40.mask[t][:, le_10k].any()
        assert np.isnan(h40.Y[t][:, le_10k]).all()
    assert int(h40.mask["torque_nm"].sum()) == 250

    ls1a_groups = set(
        load_curves(mesh_mm=5).ids.loc[lambda d: d["dataset"] == "LS1A", "group_id"]
    )
    assert set(h40.ids["group_id"]) == ls1a_groups

    # Curves with no valid points above 10,000 rpm are dropped
    df_raw = pd.read_parquet(C.DATA_WIDE)
    df_h40 = df_raw[df_raw["has_h40_taper"].astype(bool)].head(2).copy().reset_index(drop=True)
    gt_10k = C.RPM_GRID > 10000.0
    m0 = np.array(df_h40.loc[0, "converged_mask"], dtype=bool)
    m0[gt_10k] = False
    df_h40.at[0, "converged_mask"] = m0.tolist()
    p_drop = tmp_path / "h40_drop.parquet"
    df_h40.to_parquet(p_drop, index=False)
    cs_sub = load_h40(path=p_drop)
    cs_sub.validate()
    assert len(cs_sub) == 1

    # All curves empty above 10,000 rpm -> empty CurveSet
    m1 = np.array(df_h40.loc[1, "converged_mask"], dtype=bool)
    m1[gt_10k] = False
    df_h40.at[1, "converged_mask"] = m1.tolist()
    p_empty = tmp_path / "h40_empty.parquet"
    df_h40.to_parquet(p_empty, index=False)
    cs_empty = load_h40(path=p_empty)
    cs_empty.validate()
    assert len(cs_empty) == 0


def test_load_rc6_and_pair_fuel_rows() -> None:
    raw_res = pd.read_csv(RC6_PATHS[0])
    assert int((raw_res["fuel"] == "E85").sum()) == 90
    assert int((raw_res["fuel"] == "E10").sum()) == 90

    rc6 = load_rc6()
    rc6.validate()
    assert len(rc6) == 12
    assert int((rc6.ids["fuel"] == "E85").sum()) == 6
    assert int((rc6.ids["fuel"] == "E10").sum()) == 6

    # D1 in RC6 must match D1 in RC5B on both geom_id and group_id
    cs_5 = load_curves(mesh_mm=5)
    d1_rc5b = cs_5.ids.loc[(cs_5.ids["dataset"] == "RC5B") & (cs_5.ids["design"] == "D1")].iloc[0]
    assert set(rc6.ids["geom_id"]) == {d1_rc5b["geom_id"]}
    assert set(rc6.ids["group_id"]) == {d1_rc5b["group_id"]}

    # RC6 has no airflow or aux targets
    for absent_target in ("air_kgh", "volef1", "volef2", "pmep_bar"):
        assert not rc6.mask[absent_target].any()
        assert np.isnan(rc6.Y[absent_target]).all()

    # Torque and PCP masks match converged 7-12k points (86 E85, 89 E10)
    e85_mask = (rc6.ids["fuel"] == "E85").to_numpy()
    e10_mask = (rc6.ids["fuel"] == "E10").to_numpy()
    assert int(rc6.mask["torque_nm"][e85_mask].sum()) == 86
    assert int(rc6.mask["torque_nm"][e10_mask].sum()) == 89
    assert np.array_equal(rc6.mask["torque_nm"], rc6.mask["pcp_bar"])

    # Fuel descriptors: E85 lambda = 8.5 / 9.7879, E10 uses curve-mean AFR
    assert np.allclose(rc6.X_fuel[e85_mask, 1], 8.5 / C.FUELS["E85"]["stoich_afr"], atol=1e-9)
    raw_var = pd.read_csv(RC6_PATHS[1])
    e10_mean_afr = float(raw_var.loc[raw_var["fuel"] == "E10", "AFR"].mean())
    assert np.allclose(rc6.X_fuel[e10_mask, 1], e10_mean_afr / C.FUELS["E10"]["stoich_afr"], atol=1e-9)

    # 1:1 pairing
    pairs = pair_fuel_rows(rc6)
    assert pairs.shape == (6, 2)
    assert pairs.dtype == np.int64
    assert len(set(pairs[:, 0])) == 6
    assert len(set(pairs[:, 1])) == 6
    for i, j in pairs:
        assert rc6.ids.loc[i, "fuel"] == "E85"
        assert rc6.ids.loc[j, "fuel"] == "E10"
        assert rc6.ids.loc[i, "geom_id"] == rc6.ids.loc[j, "geom_id"]
        assert np.allclose(rc6.X_calib[i], rc6.X_calib[j], atol=1e-9)

    # Empty pairing on E85-only CurveSet
    empty_pairs = pair_fuel_rows(cs_5)
    assert empty_pairs.shape == (0, 2)
    assert empty_pairs.dtype == np.int64

    # Duplicate key within same fuel raises ValueError
    dup = concat_curvesets([rc6, rc6.subset(np.array([0]))])
    with pytest.raises(ValueError, match="Duplicate"):
        pair_fuel_rows(dup)


def test_concat_curvesets() -> None:
    cs_5 = load_curves(mesh_mm=5)
    rc6 = load_rc6()
    combined = concat_curvesets([cs_5, rc6])
    combined.validate()
    assert len(combined) == len(cs_5) + len(rc6)
    assert set(combined.ids["fuel"]) == {"E85", "E10"}
