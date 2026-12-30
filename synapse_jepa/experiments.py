"""Sequential D2 experiment entry point."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"))
    parser.add_argument("--stage", choices=("smoke", "pilot", "final"), required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--variant", choices=("positioned", "no_position", "reverse_observed"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_plan.yaml"))
    args = parser.parse_args()
    if args.experiment == "E0":
        from .e0_matrix import run_e0
        run_e0(args.config, args.stage, args.seed)
    elif args.experiment == "E1":
        from .supervised import run_e1
        run_e1(args.config, args.stage, args.seed)
    elif args.experiment == "E10":
        from .adapter import run_adapter
        run_adapter(args.config, args.stage, args.seed)
    else:
        from .frozen_experiment import run_frozen
        variant = args.variant or ("no_position" if args.experiment == "E7" else "positioned")
        if args.experiment != "E7" and variant != "positioned":
            parser.error("Depth-order variants are available only for E7")
        run_frozen(args.experiment, args.config, args.stage, args.seed, variant)


if __name__ == "__main__":
    main()