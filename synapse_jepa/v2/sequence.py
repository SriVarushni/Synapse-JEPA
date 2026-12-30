"""Resumable Phase 2 first-session commands. The held-out split has no CLI entry point."""

import argparse
from pathlib import Path
from time import perf_counter, time

import torch
import yaml

from ..experiment_io import write_json
from .cache import GridCache, preflight
from .folds import create_manifest, partition
from .guard import DEVELOPMENT
from .repair import r1


CONFIG = Path("configs/v2/phase2.yaml")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("folds", "preflight", "r1", "r0", "r2", "r3", "r4", "r5", "r6", "r7", "dry-run"))
    parser.add_argument("--batch", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--pilot3", action="store_true", help="Use exploratory repeat-1 folds 0–2; keep outputs separate")
    args = parser.parse_args()
    if args.pilot3 and args.stage not in {"r2", "r3", "r4", "r5", "r6", "r7"}:
        parser.error("--pilot3 applies only to R2–R7")
    pilot_folds = [(1, 0), (1, 1), (1, 2)] if args.pilot3 else None
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    protocol = yaml.safe_load(Path(settings["dataset_protocol"]).read_text(encoding="utf-8"))
    # Full-batch 768-D L-BFGS is faster with one CPU thread on the owner's laptop; GPU
    # attentive fits are launched serially to keep VRAM use predictable.
    torch.set_num_threads(1 if args.stage in {"r2", "r3", "r4", "r5", "r6", "r7"} else 4)
    torch.backends.cudnn.benchmark = False
    if args.stage == "dry-run":
        print("C1–C8 checks -> R1 training repair gate")
        for i, conditions in enumerate(settings["r0_batches"], 1):
            print(f"R0 batch {i}: {len(conditions)} conditions, approx. {len(conditions)*5} minutes: {conditions}")
        print("R2 -> freeze F* -> R3–R7 -> G1 (conditional P3) -> separate owner approval before test")
    elif args.stage == "folds":
        print(create_manifest(protocol, settings))
    elif args.stage == "preflight":
        print(preflight(protocol, settings))
    elif args.stage == "r1":
        r1(protocol, settings, CONFIG)
    elif args.stage == "r2":
        from .cv_analysis import r2
        r2(protocol, settings, pilot_folds=pilot_folds)
    elif args.stage in ("r3", "r4", "r5", "r6", "r7"):
        from .cv_analysis import run_remaining
        run_remaining(protocol, settings, args.stage, pilot_folds=pilot_folds)
    else:
        comparison = Path("reports/v2/r1_validation_comparison.csv")
        if not comparison.is_file():
            raise PermissionError("Complete the R1 seed-37 training gate before bulk R0")
        start, wall = perf_counter(), time()
        cache = GridCache(protocol, settings)
        data = {split: partition(protocol, split) for split in DEVELOPMENT}
        records = []
        for kind, count, recovery in settings["r0_batches"][args.batch-1]:
            grid = 4 if recovery == "grid4" else 2
            for split, (cubes, _, ids) in data.items():
                records.append(cache.extract(split, cubes, ids, kind, count,
                                             "none" if recovery == "grid4" else recovery, grid))
            write_json(Path(f"reports/v2/r0_batch{args.batch}_progress.json"),
                       {"records": records, "wall_seconds": perf_counter()-start,
                        "wall_clock_seconds": time()-wall,
                        "suspected_suspend": any(r["suspected_suspend"] for r in records)})
        print(f"R0 batch {args.batch} complete", flush=True)


if __name__ == "__main__":
    main()
