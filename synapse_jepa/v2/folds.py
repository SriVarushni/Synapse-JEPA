"""Development-only data access and deterministic stratified fold manifests."""

from pathlib import Path

import numpy as np

from ..data import dataset_path, load_split, sample_id
from ..experiment_io import write_csv, write_json
from .guard import DEVELOPMENT, require_partition


def partition(protocol, split, *, final=False):
    require_partition(split, final=final)
    with np.load(dataset_path(protocol), allow_pickle=False) as source:
        images, labels = load_split(source, split, protocol)
    return images, labels, np.array([sample_id(split, index) for index in range(len(labels))])


def development(protocol):
    return tuple(np.concatenate(columns) for columns in zip(
        *(partition(protocol, split) for split in DEVELOPMENT)
    ))


def inner_split(labels, fraction, seed):
    rng = np.random.default_rng(seed)
    inner, fit = [], []
    for category in (0, 1):
        shuffled = rng.permutation(np.flatnonzero(labels == category))
        count = round(len(shuffled) * fraction)
        if count < 1 or count >= len(shuffled):
            raise ValueError("Both partitions need at least one crop of each class")
        inner.extend(shuffled[:count])
        fit.extend(shuffled[count:])
    return np.sort(fit), np.sort(inner)


def duplicate_pairs(cubes, threshold=0.99):
    signatures = cubes.reshape(-1, 7, 4, 7, 4, 7, 4).mean(axis=(2, 4, 6)).reshape(len(cubes), -1)
    signatures = signatures.astype(np.float32)
    signatures -= signatures.mean(axis=1, keepdims=True)
    signatures /= np.maximum(np.linalg.norm(signatures, axis=1, keepdims=True),
                             np.finfo(np.float32).eps)
    correlations = signatures @ signatures.T
    return np.argwhere(np.triu(correlations >= threshold, k=1))


def assign(labels, pairs, seed, n_folds):
    rng = np.random.default_rng(seed)
    parent = list(range(len(labels)))

    def root(index):
        while parent[index] != index:
            index = parent[index]
        return index

    for a, b in pairs:
        parent[root(a)] = root(b)
    components = {}
    for i in rng.permutation(len(labels)):
        components.setdefault(root(i), []).append(i)
    ordered = sorted(components.values(), key=len, reverse=True)
    desired = np.bincount(labels, minlength=2) / n_folds
    counts = np.zeros((n_folds, 2), dtype=int)
    assignment = np.empty(len(labels), dtype=int)
    for members in ordered:
        class_counts = np.bincount(labels[members], minlength=2)
        imbalance = (counts + class_counts - desired)**2 - (counts - desired)**2
        penalty = (imbalance / np.maximum(desired, 1)).sum(axis=1)
        selected = rng.choice(np.flatnonzero(penalty == penalty.min()))
        assignment[members] = selected
        counts[selected] += class_counts
    proportions = counts[:, 1] / counts.sum(axis=1)
    if np.max(np.abs(proportions - labels.mean())) > 0.02:
        raise ValueError(f"Stratification exceeded two percentage points: {proportions}")
    return assignment


def create_manifest(protocol, settings):
    cubes, labels, ids = development(protocol)
    pairs = duplicate_pairs(cubes)
    rows, audit = [], []
    for repeat, seed in enumerate(settings["fold_seeds"], 1):
        preliminary = assign(labels, (), seed, settings["folds"])
        crossing = sum(preliminary[a] != preliminary[b] for a, b in pairs)
        final = assign(labels, pairs, seed, settings["folds"]) if crossing else preliminary
        if any(final[a] != final[b] for a, b in pairs):
            raise ValueError("Near-duplicate pair crosses a final fold")
        rows.extend({"sample_id": identifier, "repeat": repeat, "fold": int(fold)}
                    for identifier, fold in zip(ids, final))
        audit.append({"repeat": repeat, "seed": seed, "crossing_before_grouping": int(crossing),
                      "crossing_final": 0, "fold_n": np.bincount(final).tolist()})
    path = Path("data/manifests/cv_v2.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, rows)
    output = Path("reports/v2/cv_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"n": len(ids), "label_counts": np.bincount(labels).tolist(),
                        "threshold": 0.99, "candidate_pairs": len(pairs), "repeats": audit})
    return output
