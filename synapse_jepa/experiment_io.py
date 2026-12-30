"""Run provenance and tabular outputs shared by sequential experiments."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import numpy as np
import yaml

from .data import dataset_path, digest, load_split, verify_protocol_dataset
from .environment import environment


def read_configs(path):
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    protocol_path = Path(plan["protocol"])
    return plan, yaml.safe_load(protocol_path.read_text(encoding="utf-8"))


def read_partitions(protocol, seed, *, limit=None, splits=("train", "val")):
    data = {}
    with np.load(dataset_path(protocol), allow_pickle=False) as archive:
        for split in splits:
            cubes, labels = load_split(archive, split, protocol)
            rows = np.arange(len(labels))
            if limit is not None and limit < len(rows):
                random = np.random.default_rng(seed)
                positives = round(limit * labels.mean())
                rows = np.sort(np.concatenate([
                    random.choice(np.flatnonzero(labels == 0), limit - positives, replace=False),
                    random.choice(np.flatnonzero(labels == 1), positives, replace=False),
                ]))
            data[split] = cubes[rows], labels[rows], rows
    return data


def start_run(experiment, stage, seed, config_path, plan, **extras):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    sha = digest(config_path)
    folder = Path("artifacts/runs") / f"{experiment.lower()}-{stage}-seed{seed}-{sha[:8]}-{stamp}"
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_bytes(config_path.read_bytes())
    protocol_bytes = Path(plan["protocol"]).read_bytes()
    (folder / "protocol.yaml").write_bytes(protocol_bytes)
    protocol = yaml.safe_load(protocol_bytes)
    meta = {
        **environment(), "stage": stage, "experiment": experiment, "seed": seed,
        "config_sha256": sha, "dataset_sha256": verify_protocol_dataset(protocol),
        "study_arm": plan.get("study_arm", "core"),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        **extras,
    }
    write_json(folder / "environment.json", meta)
    return folder


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)