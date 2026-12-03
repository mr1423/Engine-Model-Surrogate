"""CLI over ``src.surrogate.physics``: features and analytical prior for a geometry table.

Usage: ``python src\\02_features.py --input geoms.csv --out features.parquet [--prior]``
Input units match ``data\\ovc26_curves_wide.parquet`` (PLEN_VOL in mm^3).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.surrogate.contracts import RPM_GRID  # noqa: E402
from src.surrogate.physics import compute_analytical_prior, compute_physics_features  # noqa: E402

__all__ = ["compute_physics_features", "compute_analytical_prior", "main"]


def read_table(path: Path) -> pd.DataFrame:
    """Read a .csv or .parquet file by suffix."""
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"unsupported file type: {path.suffix}")


def write_table(df: pd.DataFrame, path: Path) -> None:
    """Write a .csv or .parquet file by suffix, creating parent directories."""
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".parquet"):
        raise ValueError(f"unsupported file type: {path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_parquet(path, index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Physics features and analytical prior.")
    parser.add_argument("--input", type=Path, required=True, help="Geometry .csv or .parquet")
    parser.add_argument("--out", type=Path, required=True, help="Output .csv or .parquet")
    parser.add_argument("--prior", action="store_true", help="Add prior curves on the 39-speed grid")
    args = parser.parse_args(argv)

    try:
        df = read_table(args.input).reset_index(drop=True)
        feats = compute_physics_features(df)
        out = pd.concat([df.drop(columns=feats.columns, errors="ignore"), feats], axis=1)
        if args.prior:
            for name, arr in compute_analytical_prior(df, RPM_GRID).items():
                cols = pd.DataFrame(arr, columns=[f"prior_{name}_{int(r)}" for r in RPM_GRID])
                out = pd.concat([out, cols], axis=1)
        write_table(out, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print(f"[OK] {len(out)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
