"""Gate-locked two-stage screening CLI (PLAN section 9, TEST_INFRA section 3.2 item 7)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def gates_passed(metrics_path: Path) -> tuple[bool, str]:
    """Export is allowed only when the metrics file says every active gate passed."""
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"cannot read {metrics_path}: {exc}"
    if not isinstance(payload, dict) or payload.get("all_active_gates_passed") is not True:
        return False, f"all_active_gates_passed is not true in {metrics_path}"
    return True, ""


def parse_weights(text: str | None) -> dict[str, float] | None:
    if not text:
        return None
    out = {k.strip().upper(): float(v) for k, v in (p.split("=") for p in text.split(","))}
    if not set(out) <= {"E85", "E10"} or min(out.values()) < 0 or sum(out.values()) <= 0:
        raise ValueError(f"bad --fuel-weights {text!r}")
    return out


def check_candidates(csv_path: Path, out_dir: Path) -> int:
    import pandas as pd

    from src.surrogate.screen import layer2_reasons

    df = pd.read_csv(csv_path)
    results = [{"design": str(d), "feasible": not r, "reasons": r}
               for d, r in zip(df.get("design", df.index), layer2_reasons(df))]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "layer2_check.json").write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Screen Sobol candidates with the validated surrogate.")
    p.add_argument("--kappa-lag", type=float, default=0.22)
    p.add_argument("--n-candidates", type=int, default=262144)
    p.add_argument("--fuel", choices=("e85", "e10", "both"), default="e85")
    p.add_argument("--fuel-weights", help="e.g. e85=0.5,e10=0.5 (default: worst case)")
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--out-dir", type=Path, default=ROOT)
    p.add_argument("--metrics", type=Path, default=ROOT / "reports" / "validation_metrics.json")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p.add_argument("--fuels-config", type=Path, default=ROOT / "config" / "fuels.json")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--check-candidates", type=Path, help="only apply the Layer 2 masks to this CSV")
    args = p.parse_args(argv)

    if args.check_candidates:
        return check_candidates(args.check_candidates, args.out_dir)
    ok, why = gates_passed(args.metrics)
    if not ok:
        print(f"export blocked: {why}", file=sys.stderr)
        return 2
    from src.hw_guard import WaveProcessConflictError, assert_gpu_safe

    try:
        device = assert_gpu_safe(allow_cpu_fallback=args.allow_cpu)
    except WaveProcessConflictError as exc:
        print(str(exc), file=sys.stderr)
        return 3

    import torch

    from src.surrogate import screen as sc
    from src.surrogate.predict import Surrogate

    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        fuels = json.loads(args.fuels_config.read_text(encoding="utf-8"))
        result = sc.screen(Surrogate.load(args.models_dir), fuels, n_candidates=args.n_candidates,
                           fuel=args.fuel, fuel_weights=parse_weights(args.fuel_weights),
                           kappa_lag=args.kappa_lag, seed=args.seed, device=device)
    except (sc.ScreeningError, FileNotFoundError, ValueError) as exc:
        print(f"screening failed: {exc}", file=sys.stderr)
        return 4
    sc.write_outputs(result, args.out_dir)
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
