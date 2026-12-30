"""Run D2 stages one subprocess at a time with resumable completed-run selection."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

from .data import digest
from .experiment_io import read_configs
from .report_sequence import make_report

PRIMARY = Path("configs/experiment_plan.yaml")
RUNS = Path("artifacts/runs")


@dataclass(frozen=True)
class Job:
    method: str
    stage: str
    seed: int
    config: Path = PRIMARY
    variant: str = ""

    def run(self):
        fingerprint = digest(self.config)[:8]
        prefix = f"{self.method.lower()}-{self.stage}-seed{self.seed}-{fingerprint}-"
        for candidate in sorted(RUNS.glob(f"{prefix}*"), reverse=True):
            if not (candidate / "resources.json").exists() or not (candidate / "predictions.csv").exists():
                continue
            meta = json.loads((candidate / "environment.json").read_text(encoding="utf-8"))
            if self.variant and self.variant != meta.get("variant"):
                continue
            print(f"Verified existing completed run: {candidate}", flush=True)
            return
        log = Path("logs") / f"sequence-{self.method.lower()}-{self.stage}-{self.seed}-{fingerprint}{self.variant}.txt"
        print(f"Starting {self.method} {self.stage} seed {self.seed} {self.variant}", flush=True)
        command = [sys.executable, "-u", "-m", "synapse_jepa.experiments", self.method,
                   "--stage", self.stage, "--seed", str(self.seed), "--config", str(self.config)]
        if self.variant:
            command.extend(["--variant", self.variant])
        with log.open("a", encoding="utf-8") as stream:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding="utf-8", errors="replace") as process:
                for line in process.stdout:
                    stream.write(line)
                    stream.flush()
                    print(line, end="", flush=True)
                if process.wait():
                    raise RuntimeError(f"{self.method} {self.stage} failed. See {log}.")
        make_report()


def queue(phase):
    plan, _ = read_configs(PRIMARY)
    seed = plan["seed"]
    if phase == "pilot-tail":
        return [
            Job("E6", "smoke", seed), Job("E6", "pilot", seed),
            Job("E7", "pilot", seed, variant="no_position"),
            Job("E7", "pilot", seed, variant="reverse_observed"),
        ]
    if phase == "core":
        return [Job(f"E{index}", "final", current, variant="no_position" if index == 7 else "")
                for index in range(8) for current in plan["confirmatory_seeds"]]
    if phase == "sensitivity":
        return [Job(method, "pilot", seed, config=Path("configs") / f"sensitivity_{arm}.yaml")
                for arm in ("protocol_8_frames", "protocol_64", "256px") for method in ("E3", "E6")]
    return [
        Job("E8", "pilot", seed), Job("E9", "smoke", seed), Job("E9", "pilot", seed),
        Job("E10", "smoke", seed), Job("E10", "pilot", seed),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot-tail", "core", "sensitivity", "optional"))
    args = parser.parse_args()
    for job in queue(args.phase):
        job.run()
    print(f"Completed {args.phase}: {make_report()}", flush=True)