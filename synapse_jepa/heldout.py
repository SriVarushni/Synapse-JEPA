"""Lock validation-selected checkpoints, then evaluate the official holdout once."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .baseline import metrics, sigmoid
from .data import digest, sample_id, verify
from .e0_matrix import feature_matrix
from .experiment_io import read_configs, read_partitions, write_csv, write_json
from .feature_cache import FrozenCache
from .frozen_experiment import condition_list, probe_scores
from .latent import DepthPredictor, recover
from .masks import depth_mask, frame_indices
from .probes import AttentionProbe, LinearProbe, recover_linear
from .supervised import SynapseCNN, predict

METHODS = tuple(f"E{index}" for index in range(8))
LOCK = Path("research/heldout_lock.json")


def source_tree():
    return subprocess.check_output(["git", "rev-parse", "HEAD:synapse_jepa"], text=True).strip()


def names(experiment, plan):
    if experiment == "E0":
        return [f"e0-{count}.npz" for count in plan["central_missing_groups"]]
    if experiment == "E1":
        return ["best.pt"]
    if experiment == "E2":
        return ["attentive-best.pt", "linear-best.pt"]
    if experiment in ("E6", "E7"):
        return ["attentive-best.pt", "predictor-best.pt"]
    return ["attentive-best.pt"]


def lock(config_path):
    if LOCK.exists():
        raise FileExistsError(f"Existing held-out lock: {LOCK}")
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "synapse_jepa", str(config_path)], text=True
    ).strip()
    if changes:
        raise RuntimeError("Commit the evaluation code and plan before locking the held-out run")
    plan, protocol = read_configs(config_path)
    sha = digest(config_path)
    records = []
    for method in METHODS:
        for seed in plan["confirmatory_seeds"]:
            prefix = f"{method.lower()}-final-seed{seed}-{sha[:8]}-"
            runs = sorted(Path("artifacts/runs").glob(f"{prefix}*"))
            eligible = [p for p in runs if (p / "resources.json").exists()]
            if not eligible:
                raise RuntimeError(f"Missing full validation run for {method}, seed {seed}")
            run = eligible[-1]
            provenance = json.loads((run / "environment.json").read_text(encoding="utf-8"))
            if provenance["config_sha256"] != sha or provenance["seed"] != seed:
                raise ValueError("Validation provenance differs from protocol lock")
            results = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            if not any(r["split"] == "val" and r["n"] == protocol["dataset"]["expected_counts"]["val"]
                       for r in results):
                raise ValueError(f"Expected complete validation partition in {run}")
            params = {name: digest(run / name) for name in names(method, plan)}
            records.append({"method": method, "seed": seed, "run": str(run),
                            "checkpoint_sha256": params,
                            "validation_metrics_sha256": digest(run / "metrics.json"),
                            "variant": provenance.get("variant", "positioned")})
    frozen = {"code_tree": source_tree(), "config": str(config_path),
              "config_sha256": sha, "protocol_sha256": digest(Path(plan["protocol"])),
              "dataset_sha256": verify(), "threshold": plan["classification_threshold"],
              "primary_endpoint": plan["held_out"]["primary_comparison"], "runs": records}
    write_json(LOCK, frozen)
    print(f"Locked {len(records)} validation-selected runs in {LOCK}", flush=True)


def evaluate_e0(entry, plan, protocol, images):
    folder = Path(entry["run"])
    for count in plan["central_missing_groups"]:
        x = feature_matrix(images, protocol, count)
        with np.load(folder / f"e0-{count}.npz") as model:
            prior = float(model["prior"])
            baseline = np.random.default_rng([entry["seed"], 2])
            yield "observed_logistic", "central", count, sigmoid(
                (x - model["mean"]) / model["scale"] @ model["coefficients"] + model["intercept"]
            )
            yield "majority_prior", "central", count, np.full(len(images), prior)
            yield "stratified_random", "central", count, baseline.binomial(1, prior, size=len(images))


def evaluate_e1(entry, plan, protocol, images):
    axis = protocol["sampling"]["axis"]
    frames = protocol["sampling"]["frames"]
    tubelet = protocol["sampling"]["tubelet"]
    indices = frame_indices(protocol["dataset"]["shape"][axis], frames)
    clips = torch.from_numpy(np.moveaxis(images, axis + 1, 1)[:, indices].copy()).cuda()
    model = SynapseCNN().cuda()
    model.load_state_dict(torch.load(Path(entry["run"]) / "best.pt", weights_only=True))
    for count in plan["central_missing_groups"]:
        keep = torch.from_numpy(~np.repeat(depth_mask(frames // tubelet, count), tubelet)).cuda()
        yield "cnn", "central", count, predict(model, clips, keep, plan["training"]["batch_size"])


def evaluate_frozen(entry, plan, cache, images, rows):
    method = entry["method"]
    folder = Path(entry["run"])
    settings = plan["training"]
    batch = settings["batch_size"]
    conditions = condition_list(method, "final", plan)
    if method in ("E3", "E5", "E6"):
        conditions.extend([(kind, count) for kind in ("interior", "scattered", "offcenter") for count in (2, 4)])
    model = AttentionProbe(768, cache.groups, plan["probe_width"]).cuda()
    model.load_state_dict(torch.load(folder / "attentive-best.pt", weights_only=True))
    linear = None
    if method == "E2":
        linear = LinearProbe(768).cuda()
        linear.load_state_dict(torch.load(folder / "linear-best.pt", weights_only=True))
    predictor = None
    if method in ("E6", "E7"):
        p = plan["predictor"]
        variant = entry["variant"]
        predictor = DepthPredictor(768, cache.groups, p["width"], p["layers"], p["heads"],
                                   p["ff_dim"], p["dropout"], use_position=variant != "no_position").cuda()
        predictor.load_state_dict(torch.load(folder / "predictor-best.pt", weights_only=True))
    for kind, count in conditions:
        x, missing = cache.get("test", images, rows, kind, count,
                               recovery="pixel" if method == "E4" and count else "none")
        x, missing = F.normalize(x, dim=-1).cuda(), missing.cuda()
        visible = ~missing if method in ("E2", "E3") else torch.ones_like(missing)
        if method == "E5":
            x = recover_linear(x, missing)
        elif predictor is not None:
            x = recover(predictor, x, missing, batch, entry["variant"])
        yield "attentive", kind, count, probe_scores(model, x, missing, visible, batch)
        if linear is not None:
            yield "linear", kind, count, probe_scores(linear, x, missing, visible, batch)


def paired_effect(plan, predictions):
    seeds = plan["confirmatory_seeds"]
    primary = plan["primary_missing_groups"]
    grouped = {}
    for row in predictions:
        if (row["experiment"] in ("E3", "E6") and row["gap_type"] == "central"
                and row["missing_groups"] == primary):
            grouped.setdefault((row["experiment"], row["seed"]), []).append(row)
    for values in grouped.values():
        values.sort(key=lambda value: value["sample_id"])
    ids = [row["sample_id"] for row in grouped["E3", seeds[0]]]
    labels = np.array([row["true_label"] for row in grouped["E3", seeds[0]]])
    scores = {}
    for key, values in grouped.items():
        if [row["sample_id"] for row in values] != ids or not np.array_equal(
                labels, [row["true_label"] for row in values]):
            raise ValueError("Prediction IDs or labels do not pair across experiments")
        scores[key] = np.array([row["p_excitatory"] for row in values])
    threshold = plan["classification_threshold"]

    def delta(index, seed):
        return (metrics(labels[index], scores["E6", seed][index], threshold)["auroc"]
                - metrics(labels[index], scores["E3", seed][index], threshold)["auroc"])

    whole = np.arange(len(labels))
    estimates = [delta(whole, seed) for seed in seeds]
    classes = [np.flatnonzero(labels == c) for c in (0, 1)]
    rng = np.random.default_rng(plan["held_out"]["bootstrap_seed"])
    values = []
    for _ in range(plan["held_out"]["bootstrap_replicates"]):
        sample = np.concatenate([rng.choice(rows, len(rows), replace=True) for rows in classes])
        values.append(np.mean([delta(sample, seed) for seed in seeds]))
    return {"delta_auroc": float(np.mean(estimates)), "delta_ci_95": np.percentile(values, [2.5, 97.5]).tolist(),
            "per_seed": dict(zip(seeds, estimates)), "paired_n": len(labels),
            "bootstrap_replicates": len(values),
            "interval_scope": "sample-level paired stratified bootstrap conditional on this one-neuron dataset"}


def evaluate(config_path):
    lock_data = json.loads(LOCK.read_text(encoding="utf-8"))
    plan, protocol = read_configs(config_path)
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "synapse_jepa", str(config_path), plan["protocol"]],
        text=True,
    ).strip()
    if (changes or source_tree() != lock_data["code_tree"] or digest(config_path) != lock_data["config_sha256"]
            or digest(Path(plan["protocol"])) != lock_data["protocol_sha256"]
            or verify() != lock_data["dataset_sha256"]):
        raise ValueError("Dataset, code or configuration differs from the held-out lock")
    destination = Path("artifacts/runs") / f"heldout-{digest(LOCK)[:12]}"
    if (destination / "complete.json").exists():
        raise FileExistsError("Held-out benchmark already completed for this lock")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    start = perf_counter()
    images, labels, rows = read_partitions(protocol, plan["seed"], splits=("test",))["test"]
    cache = FrozenCache(plan, protocol, lock_data["dataset_sha256"])
    destination.mkdir(parents=True, exist_ok=True)
    threshold = plan["classification_threshold"]
    groups = cache.groups
    predictions, summaries = [], []
    for entry in lock_data["runs"]:
        method, seed = entry["method"], entry["seed"]
        print(f"Held-out {method}, seed {seed}", flush=True)
        folder = Path(entry["run"])
        if any(digest(folder / name) != sha for name, sha in entry["checkpoint_sha256"].items()):
            raise ValueError("Checkpoint file changed after validation lock")
        chunk = destination / f"{method.lower()}-seed{seed}.json"
        if chunk.exists():
            result = json.loads(chunk.read_text(encoding="utf-8"))
            predictions.extend(result["predictions"])
            summaries.extend(result["metrics"])
            continue
        if method == "E0":
            scores_for_method = evaluate_e0(entry, plan, protocol, images)
        elif method == "E1":
            scores_for_method = evaluate_e1(entry, plan, protocol, images)
        else:
            scores_for_method = evaluate_frozen(entry, plan, cache, images, rows)
        current, metrics_rows = [], []
        for probe, kind, count, scores in scores_for_method:
            info = {"experiment": method, "probe": probe, "seed": seed, "split": "test",
                    "gap_type": kind if count else "clean", "missing_groups": count,
                    "missing_fraction": count / groups}
            metrics_rows.append({**info, **metrics(labels, scores, threshold)})
            for i, (row, label, score) in enumerate(zip(rows, labels, scores)):
                mask = cache.mask("test", rows[i:i+1], kind, count)[0]
                current.append({**info, "sample_id": sample_id("test", row), "true_label": int(label),
                                "p_excitatory": float(score), "prediction": int(score >= threshold),
                                "missing_group_indices": " ".join(map(str, np.flatnonzero(mask)))})
        write_json(chunk, {"predictions": current, "metrics": metrics_rows})
        predictions.extend(current)
        summaries.extend(metrics_rows)
    effect = paired_effect(plan, predictions)
    clean = {(item["experiment"], item["seed"]): item["auroc"] for item in summaries
             if item["gap_type"] == "clean" and item["experiment"] in ("E3", "E6")}
    clean_deltas = {seed: clean["E6", seed] - clean["E3", seed]
                    for seed in plan["confirmatory_seeds"]}
    effect["clean_delta_auroc"] = float(np.mean(list(clean_deltas.values())))
    effect["clean_delta_by_seed"] = clean_deltas
    effect["positive_gap_delta_seed_count"] = sum(int(value > 0) for value in effect["per_seed"].values())
    effect["aspirational_target_met"] = (effect["delta_auroc"] >= 0.03
                                         and effect["positive_gap_delta_seed_count"] >= 2
                                         and effect["clean_delta_auroc"] >= -0.02)
    write_csv(destination / "predictions.csv", predictions)
    write_json(destination / "metrics.json", summaries)
    write_json(destination / "primary_effect.json", effect)
    write_json(destination / "cache_files.json", cache.files)
    write_json(destination / "complete.json", {"lock_sha256": digest(LOCK),
                                              "wall_seconds": perf_counter() - start,
                                              "extraction_this_session": cache.resources})
    print(f"Held-out report directory: {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "evaluate"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_plan.yaml"))
    args = parser.parse_args()
    (lock if args.action == "lock" else evaluate)(args.config)