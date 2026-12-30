"""E0 controls and observed-only logistic regression."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from .data import DATA_FILE, digest, load_split, sample_id, verify
from .environment import environment
from .masks import depth_mask, frame_indices, masked_frames


def features(cube, indices, missing_groups, tubelet, axis):
    frames, missing = masked_frames(cube, indices, missing_groups, tubelet, axis)
    observed = frames[~missing]
    horizontal = np.abs(np.diff(observed, axis=2)).mean(axis=(1, 2))
    vertical = np.abs(np.diff(observed, axis=1)).mean(axis=(1, 2))
    per_plane = np.zeros((len(frames), 4))
    per_plane[~missing] = np.column_stack([
        observed.mean(axis=(1, 2)), observed.std(axis=(1, 2)), horizontal, vertical,
    ])
    percentiles = np.percentile(observed, [10, 25, 50, 75, 90])
    return np.concatenate([per_plane.ravel(), ~missing, per_plane[~missing].mean(axis=0),
                           [observed.std()], percentiles])


def sigmoid(values):
    return 0.5 * (1 + np.tanh(values / 2))


def fit_logistic(features, labels, strength, balanced):
    """Fit weighted L2 logistic regression via damped Newton steps."""
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack([(features - mean) / scale, np.ones(len(labels))])
    weights = np.ones(len(labels))
    if balanced:
        weights = len(labels) / (2 * np.bincount(labels)[labels])
    penalty = np.full(design.shape[1], 1 / strength)
    penalty[-1] = 0  # The intercept is unpenalized.

    def objective(beta):
        logits = design @ beta
        return weights @ (np.logaddexp(0, logits) - labels * logits) + 0.5 * (
            penalty @ beta**2
        )

    beta = np.zeros(design.shape[1])
    for _ in range(50):
        probability = sigmoid(design @ beta)
        gradient = design.T @ (weights * (probability - labels)) + penalty * beta
        if np.linalg.norm(gradient, ord=np.inf) < 1e-6:
            return mean, scale, beta
        curvature = weights * probability * (1 - probability)
        hessian = (design.T * curvature) @ design + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        before = objective(beta)
        fraction = 1.0
        while objective(beta - fraction * step) > before:
            fraction *= 0.5
            if fraction < 1e-10:
                raise RuntimeError("Logistic line search failed")
        beta -= fraction * step
    raise RuntimeError("Logistic fit did not converge")


def metrics(labels, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    confusion = np.bincount(2 * labels + predicted, minlength=4).reshape(2, 2)
    support = confusion.sum(axis=1)
    precision = np.diag(confusion) / np.maximum(confusion.sum(axis=0), 1)
    recall = np.diag(confusion) / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.where(precision + recall > 0, precision + recall, 1)
    both_classes = bool(np.all(support > 0))
    auroc = average_precision = None
    if both_classes:
        order = np.argsort(-scores, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(labels) - 1]
        positives = np.cumsum(labels[order])[ends]
        negatives = ends + 1 - positives
        tpr = np.r_[0, positives / support[1]]
        fpr = np.r_[0, negatives / support[0]]
        auroc = float(np.trapezoid(tpr, fpr))
        average_precision = float(np.diff(tpr) @ (positives / (ends + 1)))
    bin_ids = np.minimum((scores * 10).astype(int), 9)
    sizes = np.bincount(bin_ids, minlength=10)
    predicted_sum = np.bincount(bin_ids, weights=scores, minlength=10)
    positive_sum = np.bincount(bin_ids, weights=labels, minlength=10)
    return {
        "n": len(labels),
        "label_counts_0_1": support.tolist(),
        "auroc": auroc,
        "average_precision": average_precision,
        "balanced_accuracy": float(recall.mean()) if both_classes else None,
        "macro_f1": float(f1.mean()),
        "accuracy": float(np.mean(labels == predicted)),
        "brier": float(np.mean((labels - scores)**2)),
        "ece_10_equal_width": float(np.abs(predicted_sum - positive_sum).sum() / sizes.sum()),
        "confusion_0_1": confusion.tolist(),
        "class_report": {
            str(i): {"precision": float(precision[i]), "recall": float(recall[i]),
                     "f1-score": float(f1[i]), "support": int(support[i])}
            for i in (0, 1)
        },
    }


def run(protocol, config_path, mode):
    start = perf_counter()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    config_hash = digest(config_path)
    folder = Path("artifacts/runs") / f"e0-{mode}-train-val-{config_hash[:8]}-{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.yaml").write_bytes(config_path.read_bytes())
    sha = verify()
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    e0 = protocol["e0"]
    axis = protocol["sampling"]["axis"]
    tubelet = protocol["sampling"]["tubelet"]
    indices = frame_indices(protocol["dataset"]["shape"][axis], protocol["sampling"]["frames"])
    if len(indices) % tubelet:
        raise ValueError("Frame count must be divisible by tubelet size")
    groups = len(indices) // tubelet
    data = {}
    with np.load(DATA_FILE, allow_pickle=False) as archive:
        for split in ("train", "val"):
            cubes, labels = load_split(archive, split, protocol)
            rows = np.arange(len(labels))
            if mode == "smoke":
                rng = np.random.default_rng(e0["seed"])
                limit = e0["smoke_limit_per_split"]
                positives = round(limit * labels.mean())
                rows = np.sort(np.concatenate([
                    rng.choice(np.flatnonzero(labels == 0), limit - positives, replace=False),
                    rng.choice(np.flatnonzero(labels == 1), positives, replace=False),
                ]))
            data[split] = cubes[rows], labels[rows], rows
    metadata = environment()
    metadata.update({
        "git_sha": git_sha, "dataset_sha256": sha, "config_sha256": config_hash,
        "backbone_checkpoint_sha256": None, "seed": e0["seed"], "mode": mode, "device": "cpu",
        "argv": ["python", "-m", "synapse_jepa", "e0", "--mode", mode, "--config", str(config_path)],
        "original_frame_indices": indices.tolist(),
    })
    (folder / "environment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    results = []
    checkpoints = {}
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "split", "model", "seed", "mask_id", "mask_type", "actual_ratio",
                         "missing_groups", "missing_original_indices", "true_label", "p_excitatory",
                         "threshold", "prediction"])
        for count in protocol["masks"]["missing_groups"]:
            missing = depth_mask(groups, count)
            gap_id = f"central-{count}-of-{groups}" if count else "clean"
            ratio = count / groups
            matrix = {split: np.stack([features(cube, indices, missing, tubelet, axis)
                                       for cube in cubes])
                      for split, (cubes, _, _) in data.items()}
            train_labels = data["train"][1]
            prior = train_labels.mean()
            mean, scale, beta = fit_logistic(matrix["train"], train_labels, e0["C"],
                                             e0["class_weight"] == "balanced")
            checkpoint = folder / f"{gap_id}-observed_logistic.npz"
            np.savez(checkpoint, mean=mean, scale=scale, coefficients=beta[:-1], intercept=beta[-1])
            checkpoints[checkpoint.name] = digest(checkpoint)
            for split, (_, labels, rows) in data.items():
                rng = np.random.default_rng([e0["seed"], int(split == "val")])
                standard = (matrix[split] - mean) / scale
                model_scores = {
                    "majority_prior": np.full(len(rows), prior),
                    "stratified_random": rng.binomial(1, prior, size=len(rows)),
                    "observed_logistic": sigmoid(standard @ beta[:-1] + beta[-1]),
                }
                for name, scores in model_scores.items():
                    threshold = e0["threshold"]
                    results.append({"split": split, "model": name, "mask_id": gap_id, "ratio": ratio,
                                    **metrics(labels, scores, threshold)})
                    for index, label, score in zip(rows, labels, scores):
                        writer.writerow([sample_id(split, index), split, name, e0["seed"], gap_id,
                                         "central" if count else "clean", ratio,
                                         " ".join(map(str, np.flatnonzero(missing))),
                                         " ".join(map(str, indices[np.repeat(missing, tubelet)])),
                                         label, score, threshold, int(score >= threshold)])
    (folder / "checkpoint_sha256.json").write_text(
        json.dumps(checkpoints, indent=2), encoding="utf-8"
    )
    save_summary(folder, results, start)
    return folder


def save_summary(folder, results, start):
    (folder / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    fields = ("split", "model", "mask_id", "ratio", "n", "auroc", "average_precision",
              "balanced_accuracy", "macro_f1", "accuracy", "brier")
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    resources = {"wall_seconds": perf_counter() - start, "device": "cpu", "gpu_memory_bytes": None}
    (folder / "resources.json").write_text(json.dumps(resources, indent=2), encoding="utf-8")
