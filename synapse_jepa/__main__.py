"""Runnable setup, audit and experiment entry points."""

import argparse
import json
from pathlib import Path

from .environment import cuda_smoke, environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    env = commands.add_parser("env")
    env.add_argument("--cuda", action="store_true")
    commands.add_parser("download")
    audit = commands.add_parser("audit")
    smoke = commands.add_parser("vjepa-smoke")
    smoke.add_argument("--config", type=Path, default=Path("configs/vjepa_smoke.yaml"))
    baseline = commands.add_parser("e0")
    baseline.add_argument("--mode", choices=("smoke", "pilot"), required=True)
    for command in (audit, baseline):
        command.add_argument("--config", type=Path, default=Path("configs/protocol_v1.yaml"))
    args = parser.parse_args()
    if args.command == "env":
        result = environment()
        if args.cuda:
            result["cuda_smoke"] = cuda_smoke()
        save_json(Path("logs/environment.json"), result)
        print(json.dumps(result.get("cuda_smoke", result), indent=2))
        return

    if args.command == "vjepa-smoke":
        from .vjepa_smoke import run
        run(args.config)
        return

    from .data import download, verify
    if args.command == "download":
        print(f"{download()} SHA-256 {verify()}")
        return

    import yaml
    protocol = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.command == "audit":
        from .audit import audit
        result = audit(protocol, verify())
        save_json(Path("data/manifests/audit.json"), result)
        Path("data/manifests/sha256.txt").write_text(
            f"{result['sha256']}  data/raw/synapsemnist3d.npz\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2))
    else:
        from .baseline import run
        folder = run(protocol, args.config, args.mode)
        print((folder / "metrics.csv").read_text(encoding="utf-8"), end="")
        print(f"Run artifacts: {folder}")


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
