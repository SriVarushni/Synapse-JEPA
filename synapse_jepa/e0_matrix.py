"""E0 full-train/validation conditions using the established CPU baselines."""

from time import perf_counter

import numpy as np

from .baseline import features, fit_logistic, metrics, sigmoid
from .data import digest, sample_id
from .experiment_io import read_configs, read_partitions, start_run, write_csv, write_json
from .masks import depth_mask, frame_indices


def feature_matrix(cubes, protocol, count):
    settings = protocol["sampling"]
    axis = settings["axis"]
    tubelet = settings["tubelet"]
    indices = frame_indices(protocol["dataset"]["shape"][axis], settings["frames"])
    mask = depth_mask(len(indices) // tubelet, count)
    return np.stack([features(cube, indices, mask, tubelet, axis) for cube in cubes])


def run_e0(config_path, stage, seed=None):
    start = perf_counter()
    plan, protocol = read_configs(config_path)
    seed = plan["seed"] if seed is None else seed
    selected = plan["smoke_rows_per_split"] if stage == "smoke" else None
    data = read_partitions(protocol, plan["seed"], limit=selected)
    folder = start_run("E0", stage, seed, config_path, plan, device="CPU")
    summary, predictions, checkpoints = [], [], {}
    group_count = protocol["sampling"]["frames"] // protocol["sampling"]["tubelet"]
    threshold = plan["classification_threshold"]
    train_labels = data["train"][1]
    prior = train_labels.mean()
    for count in plan["central_missing_groups"]:
        x = {split: feature_matrix(cubes, protocol, count) for split, (cubes, _, _) in data.items()}
        mean, scale, beta = fit_logistic(x["train"], train_labels, protocol["e0"]["C"],
                                         protocol["e0"]["class_weight"] == "balanced")
        checkpoint = folder / f"e0-{count}.npz"
        np.savez(checkpoint, mean=mean, scale=scale, coefficients=beta[:-1],
                 intercept=beta[-1], prior=prior)
        checkpoints[checkpoint.name] = digest(checkpoint)
        for split, (_, labels, rows) in data.items():
            random = np.random.default_rng([seed, int(split == "val")])
            score_sets = {
                "majority_prior": np.full(len(rows), prior),
                "stratified_random": random.binomial(1, prior, size=len(rows)),
                "observed_logistic": sigmoid((x[split] - mean) / scale @ beta[:-1] + beta[-1]),
            }
            for probe, scores in score_sets.items():
                info = {"experiment": "E0", "probe": probe, "seed": seed, "split": split,
                        "gap_type": "central" if count else "clean", "missing_groups": count,
                        "missing_fraction": count / group_count}
                summary.append({**info, **metrics(labels, scores, threshold)})
                predictions.extend({**info, "sample_id": sample_id(split, row), "true_label": label,
                                    "p_excitatory": score, "prediction": int(score >= threshold)}
                                   for row, label, score in zip(rows, labels, scores))
    write_csv(folder / "predictions.csv", predictions)
    write_json(folder / "metrics.json", summary)
    write_json(folder / "resources.json", {"wall_seconds": perf_counter() - start,
                                          "checkpoints": checkpoints})
    print(f"E0 result directory: {folder}", flush=True)
    return folder