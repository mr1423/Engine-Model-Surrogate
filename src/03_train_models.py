"""Train the surrogate, or predict with a trained one (TEST_INFRA section 3.2 item 5).

Calibration rule: ``calib_bound`` ``upper`` / ``lower`` selects the complete
calibration set from ``config/fuels.json`` for the row's fuel. Any other bound
(``interim``, ``lhs``, ``custom``, ``rc6_knock``) or no bound uses the seven
numeric calibration columns.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import hw_guard  # noqa: E402
from src.surrogate import contracts as c  # noqa: E402

BOUNDS_FROM_CONFIG = ("upper", "lower")
BOUNDS_NUMERIC = ("interim", "lhs", "custom", "rc6_knock")
DEFAULT_MODELS = ROOT / "models"


def _flag(value: object) -> bool:
    text = str(value).strip().lower()
    if text in ("true", "1", "1.0"):
        return True
    if text in ("false", "0", "0.0", "", "nan", "none"):
        return False
    raise ValueError(f"invalid boolean {value!r}")


def _numbers(df: pd.DataFrame, name: str, default: float | None) -> np.ndarray:
    if name not in df.columns:
        if default is None:
            raise ValueError(f"missing required column {name!r}")
        return np.full(len(df), default, dtype=np.float64)
    out = pd.to_numeric(df[name], errors="coerce").to_numpy(np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"column {name!r} has missing or non-finite values")
    return out


def parse_inputs(df: pd.DataFrame, fuels_config: Path = c.FUELS_CONFIG) -> dict[str, np.ndarray]:
    """Validate prediction rows (data-file units) and build the model inputs."""
    n = len(df)
    config = json.loads(Path(fuels_config).read_text(encoding="utf-8"))
    design = np.column_stack([
        _numbers(df, "L_RUN", None), _numbers(df, "D_RUN", None),
        _numbers(df, "PLEN_VOL", None) / c.PLEN_VOL_MM3_PER_L,
        _numbers(df, "L_PRI", 230.0), _numbers(df, "L_TAP", 65.0)]).reshape(n, len(c.DESIGN_COLS))
    if (design <= 0).any():
        raise ValueError("geometry inputs must be positive")
    text = lambda name, default: (df[name].astype(str).str.strip().to_numpy() if name in df.columns
                                  else np.full(n, default, dtype=object))
    plenum = text("plenum_variant", "A")
    if bad := sorted(set(plenum) - {"A", "B"}):
        raise ValueError(f"unknown plenum_variant {bad}")
    fuel = text("fuel", "E85")
    if bad := sorted(set(fuel) - set(c.FUEL_NAMES)):
        raise ValueError(f"unknown fuel {bad}")
    mesh = _numbers(df, "mesh_mm", 5.0)
    if bad := sorted(set(mesh) - {5.0, 25.0}):
        raise ValueError(f"unsupported mesh_mm {bad}")
    h40_col = next((x for x in ("has_h40_taper", "is_h40_taper") if x in df.columns), None)
    h40 = np.array([_flag(v) for v in df[h40_col]]) if h40_col else np.zeros(n, dtype=bool)
    cat = np.column_stack([plenum == "B", h40, mesh == 25]).astype(np.float64).reshape(n, len(c.CAT_COLS))

    given = {k: _numbers(df, k, np.nan) if k in df.columns else None for k in c.CALIB_COLS}
    bound = text("calib_bound", "")
    calib = np.zeros((n, len(c.CALIB_COLS)))
    for i in range(n):
        b = str(bound[i])
        if b in BOUNDS_FROM_CONFIG:
            entry = config[fuel[i]]
            chosen = entry["calib"][b]
            if b == "lower" and "lower_by_plenum_and_runner" in entry:
                key = f"{plenum[i]}|{int(round(design[i, 0]))}"
                if key in entry["lower_by_plenum_and_runner"]:
                    chosen = entry["lower_corners"][entry["lower_by_plenum_and_runner"][key]]
            calib[i] = [chosen[k] for k in c.CALIB_COLS]
        elif b in BOUNDS_NUMERIC or b == "":
            missing = [k for k in c.CALIB_COLS if given[k] is None]
            if missing:
                raise ValueError(f"calib_bound {b!r} needs numeric columns {missing}")
            calib[i] = [given[k][i] for k in c.CALIB_COLS]
        else:
            raise ValueError(f"unknown calib_bound {b!r}")

    x_fuel = np.zeros((n, len(c.FUEL_COLS)))
    afr = pd.to_numeric(df["AFR"], errors="coerce").to_numpy(np.float64) if "AFR" in df.columns else np.full(n, np.nan)
    for i in range(n):
        value = afr[i] if np.isfinite(afr[i]) and fuel[i] == "E85" else c.FUELS[fuel[i]]["afr_nominal"]
        x_fuel[i] = c.fuel_descriptors(fuel[i], value)[0]
    ambient = np.column_stack([_numbers(df, "P_AMB", c.P_AMB_PA / 1e5), _numbers(df, "T_AMB", c.T_AMB_K)])
    return {"X_design": design, "X_cat": cat, "X_calib": calib, "X_fuel": x_fuel,
            "ambient": ambient.reshape(n, 2)}


def run_predict(args: argparse.Namespace) -> int:
    import torch

    from src.surrogate.predict import Surrogate

    torch.set_num_threads(min(4, torch.get_num_threads()))
    src = Path(args.input)
    df = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
    x = parse_inputs(df)
    p = Surrogate.load(args.models_dir).predict(**x)
    curves = {
        "gp_torque_nm": p.mean["torque_nm"], "gp_power_kw": p.power_kw, "gp_air_kgh": p.mean["air_kgh"],
        "gp_pcp_bar": p.mean["pcp_bar"], "gp_sigma2_kw": p.power_var_kw,
        "mlp_power_kw": p.extra["mlp_power_kw"], "mlp_aleatoric_var_kw": p.extra["mlp_aleatoric_var_kw"],
        "mlp_epistemic_var_kw": p.extra["mlp_epistemic_var_kw"], "volef1": p.mean["volef1"],
        "volef2": p.mean["volef2"], "pmep_bar": p.mean["pmep_bar"], "pi_lower_kw": p.pi_lower_kw,
        "pi_median_kw": p.power_kw, "pi_upper_kw": p.pi_upper_kw,
    }
    out = df.reset_index(drop=True).copy()
    for name, arr in curves.items():
        out[name] = pd.Series([row.tolist() for row in arr], dtype=object)
    scalars = {"lgbm_method_b_kw": p.extra["lgbm_method_b_kw"], "disagreement_kw": p.extra["disagreement_kw"],
               "disagreement_flag": p.extra["disagreement_flag"], "mahalanobis_d": p.mahalanobis_d,
               "extrapolated": p.extrapolated, "p_pcp_ge_75bar": p.p_pcp_ge_75bar,
               "fuel_validated": p.fuel_validated}
    for name, arr in scalars.items():
        out[name] = arr
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.suffix == ".csv":
        out.to_csv(dst, index=False)
    else:
        out.to_parquet(dst, index=False)
    print(f"predicted {len(out)} rows -> {dst}")
    return 0


def run_train(args: argparse.Namespace) -> int:
    device = hw_guard.assert_gpu_safe(allow_cpu_fallback=args.allow_cpu)
    from src.surrogate import data, train

    changes = {"svd_k": args.svd_k, "gp_iters": args.gp_iters, "max_epochs": args.epochs,
               "conformal_folds": args.conformal_folds}
    cfg = dataclasses.replace(c.TrainConfig(), **changes)
    path = Path(args.data_path)
    manifest = train.fit_all(data.load_curves(path), data.load_h40(path), data.load_rc6(), cfg, device,
                             args.models_dir)
    info = json.loads(manifest.read_text(encoding="utf-8"))
    print(f"trained on {info['n_train_curves']} curves ({device}) -> {manifest}")
    if info["svd_explained_variance_cum"] <= c.SVD_MIN_ENERGY:
        print(f"WARNING: SVD energy {info['svd_explained_variance_cum']:.5f} <= {c.SVD_MIN_ENERGY} at "
              f"K={info['svd_k']}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train or run the engine surrogate.")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--out")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS))
    parser.add_argument("--data-path", default=str(c.DATA_WIDE))
    parser.add_argument("--allow-cpu", action="store_true", help="train on the CPU while WAVE is running")
    parser.add_argument("--svd-k", type=int, default=c.SVD_K)
    parser.add_argument("--gp-iters", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=c.TrainConfig.max_epochs)
    parser.add_argument("--conformal-folds", type=int, default=c.TrainConfig.conformal_folds)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        if args.predict:
            if not args.input or not args.out:
                parser.error("--predict needs --input and --out")
            return run_predict(args)
        return run_train(args)
    except (ValueError, KeyError, FileNotFoundError, hw_guard.WaveProcessConflictError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
