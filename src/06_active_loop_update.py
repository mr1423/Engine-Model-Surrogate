"""Active-learning pool update CLI (TEST_INFRA section 3.2 item 8)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Audit a new OVC26 5 mm pool, append it, retrain and re-verify gates.")
    p.add_argument("--pool_dir", type=Path, required=True)
    p.add_argument("--workdir", type=Path, default=ROOT, help="folder holding data/, models/ and reports/")
    p.add_argument("--allow-cpu", action="store_true", help="run on the CPU while WAVE is running")
    p.add_argument("--epochs", type=int)
    p.add_argument("--gp-iters", type=int)
    p.add_argument("--conformal-folds", type=int)
    args = p.parse_args(argv)

    from src.hw_guard import WaveProcessConflictError, assert_gpu_safe
    from src.surrogate import active_loop as al

    extra = {k: v for k, v in (("epochs", args.epochs), ("gp_iters", args.gp_iters),
                               ("conformal_folds", args.conformal_folds)) if v is not None}
    retrain, validate = al.default_steps(args.allow_cpu, extra)

    def guarded_retrain(stage: Path) -> None:
        assert_gpu_safe(allow_cpu_fallback=args.allow_cpu)
        retrain(stage)

    try:
        summary = al.update(args.pool_dir, args.workdir, guarded_retrain, validate)
    except WaveProcessConflictError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except (al.PoolError, al.ingest.Ovc26ComplianceError, FileNotFoundError, ValueError) as exc:
        print(f"pool rejected, nothing changed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    if summary["added_but_unused_l_pri"]:
        print(f"warning: {summary['added_but_unused_l_pri']} added curves have L_PRI != "
              f"{al.SUPPORTED_L_PRI:g} mm and are not used in training", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
