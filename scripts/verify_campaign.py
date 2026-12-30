"""Independently verify campaign metrics against predictions and frozen run records."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.stats import rankdata
import yaml


RUNS = Path("artifacts/runs")
LOCK = Path("research/heldout_lock.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def condition(row):
    return (row["experiment"], row.get("probe", "cnn"), int(row["seed"]), row["split"],
            row["gap_type"], float(row["missing_fraction"]))


def check(condition_expected, predictions):
    measured = condition_expected
    if len(predictions) != measured["n"]:
        raise ValueError("Prediction count differs from metrics")
    if len({row["sample_id"] for row in predictions}) != len(predictions):
        raise ValueError("Duplicate prediction IDs in an evaluation condition")
    labels = np.array([int(row["true_label"]) for row in predictions])
    values = np.array([float(row["p_excitatory"]) for row in predictions])
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Invalid probabilities")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    auc = (rankdata(values)[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    if not np.isclose(auc, measured["auroc"], atol=1e-12, rtol=0):
        raise ValueError("Independent rank AUROC differs from the stored value")
    return {row["sample_id"]: int(row["true_label"]) for row in predictions}


def audit_run(folder, sizes):
    prediction_file = folder / "predictions.csv"
    metrics = read(folder / "metrics.json")
    by_condition = defaultdict(list)
    for row in table(prediction_file):
        by_condition[condition(row)].append(row)
    if len(by_condition) != len(metrics):
        raise ValueError(f"Unexpected number of metric conditions in {folder}")
    labels_by_split = {}
    for metric in metrics:
        key = condition(metric)
        if metric["n"] != sizes[metric["split"]]:
            raise ValueError(f"Unexpected split size in {folder}")
        labels = check(metric, by_condition[key])
        prior = labels_by_split.setdefault(metric["split"], labels)
        if prior != labels:
            raise ValueError(f"Unpaired IDs or inconsistent labels within {folder}")
    return len(metrics), labels_by_split


def independent_interval(folder, plan):
    predictions = defaultdict(dict)
    for row in table(folder / "predictions.csv"):
        if (row["experiment"] in ("E3", "E6") and row["gap_type"] == "central"
                and int(row["missing_groups"]) == plan["primary_missing_groups"]):
            key = (row["experiment"], int(row["seed"]))
            predictions[key][row["sample_id"]] = (int(row["true_label"]), float(row["p_excitatory"]))
    ids = sorted(next(iter(predictions.values())))
    labels = np.array([next(iter(predictions.values()))[id_][0] for id_ in ids])
    scores = {key: np.array([mapping[id_][1] for id_ in ids]) for key, mapping in predictions.items()}
    by_class = [np.flatnonzero(labels == int(cls)) for cls in (0, 1)]
    positive_n = len(by_class[1])
    offset = positive_n * (positive_n + 1) / 2
    denominator = positive_n * len(by_class[0])
    rng = np.random.default_rng(plan["held_out"]["bootstrap_seed"])
    effects = []
    for _ in range(plan["held_out"]["bootstrap_replicates"]):
        selection = np.concatenate([rng.choice(indices, len(indices), replace=True) for indices in by_class])
        positive = labels[selection] == 1
        delta_sum = 0
        for seed in plan["confirmatory_seeds"]:
            auc = []
            for method in ("E3", "E6"):
                rank = rankdata(scores[method, seed][selection])
                auc.append((rank[positive].sum() - offset) / denominator)
            delta_sum += auc[1] - auc[0]
        effects.append(delta_sum / len(plan["confirmatory_seeds"]))
    return np.percentile(effects, [2.5, 97.5]).tolist()


def report():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--core-only", action="store_true")
    scope.add_argument("--heldout-only", action="store_true")
    args = parser.parse_args()
    frozen = read(LOCK)
    if sha(Path(frozen["config"])) != frozen["config_sha256"]:
        raise ValueError("Locked config changed")
    if sha(Path("configs/protocol_v1.yaml")) != frozen["protocol_sha256"]:
        raise ValueError("Locked sampling protocol changed")
    subprocess.run(["git", "ls-files", "--error-unmatch", str(LOCK)], check=True, capture_output=True)
    plan = yaml.safe_load(Path(frozen["config"]).read_text(encoding="utf-8"))
    required = {(f"E{i}", seed) for i in range(8) for seed in plan["confirmatory_seeds"]}
    if {(r["method"], r["seed"]) for r in frozen["runs"]} != required or len(frozen["runs"]) != len(required):
        raise ValueError("Unexpected locked method/seed roster")
    original = {}
    for split in ("train", "val", "test"):
        rows = table(Path("data/manifests") / f"{split}.csv")
        original[split] = {row["sample_id"]: int(row["class"]) for row in rows}
    matrix_rows = 0
    for run in frozen["runs"]:
        path = Path(run["run"])
        if sha(path / "metrics.json") != run["validation_metrics_sha256"]:
            raise ValueError(f"Validation metrics changed in {path}")
        for file, expected in run["checkpoint_sha256"].items():
            if sha(path / file) != expected:
                raise ValueError(f"Checkpoint hash mismatch in {path}")
        n, labels = audit_run(path, {"train": 1230, "val": 177})
        if labels != {k: original[k] for k in ("train", "val")}:
            raise ValueError(f"Official train/validation partition mismatch in {path}")
        matrix_rows += n
    result = {"locked_runs": len(frozen["runs"]), "full_validation_and_train_metric_rows_checked": matrix_rows}
    if args.core_only:
        print(json.dumps(result, indent=2))
        return

    heldout = RUNS / f"heldout-{sha(LOCK)[:12]}"
    finished = read(heldout / "complete.json")
    if finished["lock_sha256"] != sha(LOCK):
        raise ValueError("Held-out result does not match the lock")
    test_rows, labels = audit_run(heldout, {"test": 352})
    if labels != {"test": original["test"]}:
        raise ValueError("Official test partition mismatch")
    effect = read(heldout / "primary_effect.json")
    primary = [row for row in read(heldout / "metrics.json") if row["gap_type"] == "central"
               and row["missing_groups"] == 2 and row["experiment"] in ("E3", "E6")]
    per_seed = {}
    for seed in plan["confirmatory_seeds"]:
        both = {row["experiment"]: row["auroc"] for row in primary if row["seed"] == seed}
        per_seed[str(seed)] = both["E6"] - both["E3"]
    if not np.isclose(np.mean(list(per_seed.values())), effect["delta_auroc"], atol=1e-12, rtol=0):
        raise ValueError("Reported primary effect differs from independently checked AUROCs")
    if effect["paired_n"] != 352 or effect["bootstrap_replicates"] != plan["held_out"]["bootstrap_replicates"]:
        raise ValueError("Bootstrap cohort or replicate count mismatch")
    if test_rows != 168:
        raise ValueError("Unexpected number of held-out method/seed/mask/probe combinations")
    bootstrap = independent_interval(heldout, plan)
    if not np.allclose(bootstrap, effect["delta_ci_95"], atol=1e-12, rtol=0):
        raise ValueError("Paired confidence interval differs from the independent computation")
    result.update({"held_out_metric_rows_checked": test_rows, "primary_effect_by_seed": per_seed,
                   "independently_recomputed_paired_interval": bootstrap})
    if args.heldout_only:
        print(json.dumps(result, indent=2))
        return
    optional = {}
    for method in ("E8", "E9", "E10"):
        candidates = [path for path in RUNS.glob(f"{method.lower()}-pilot-seed17-*")
                      if (path / "resources.json").exists()]
        if not candidates:
            raise ValueError(f"Missing validation pilot for {method}")
        chosen = sorted(candidates)[-1]
        n, _ = audit_run(chosen, {"train": 96, "val": 96})
        optional[method] = {"metrics_recomputed": n, "run": str(chosen)}
    sensitivities = {}
    for config in Path("configs").glob("sensitivity_*.yaml"):
        frozen_hash = sha(config)
        for method in ("E3", "E6"):
            paths = sorted(path for path in RUNS.glob(f"{method.lower()}-pilot-seed17-{frozen_hash[:8]}-*")
                           if (path / "resources.json").exists())
            if not paths:
                raise ValueError(f"Missing {method} sensitivity run for {config}")
            n, _ = audit_run(paths[-1], {"train": 96, "val": 96})
            sensitivities[f"{method}/{config.stem}"] = {"metrics_recomputed": n, "run": str(paths[-1])}
    noise = sorted(path for path in RUNS.glob("noise-sensitivity-*") if (path / "resources.json").exists())
    if not noise:
        raise ValueError("Missing observed-plane noise sensitivity")
    noise_n, _ = audit_run(noise[-1], {"val": 96})
    if noise_n != 18:
        raise ValueError("Unexpected observed-plane noise sensitivity condition count")
    result.update({"optional_pilots": optional, "sensitivity_pilots": sensitivities,
                   "noise_sensitivity": {"metrics_recomputed": noise_n, "run": str(noise[-1])}})
    output = Path("reports/sequence/verification.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    report()