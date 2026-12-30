"""Data audit and train-only microscopy figures."""

import csv
import hashlib
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import DATA_FILE, load_split, sample_id
from .masks import depth_mask, frame_indices, masked_frames

LABELS = ("inhibitory", "excitatory")


def audit(protocol, sha):
    manifest_dir = Path("data/manifests")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    figures = Path("artifacts/figures")
    figures.mkdir(parents=True, exist_ok=True)
    summary = {"sha256": sha, "splits": {}, "cross_split_duplicates": {}}
    records = {}
    signatures = {}
    with np.load(DATA_FILE, allow_pickle=False) as archive:
        summary["archive_keys"] = archive.files
        for split in ("train", "val", "test"):
            images, labels = load_split(archive, split, protocol)
            hashes = {}
            with (manifest_dir / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample_id", "zenodo_record", "split", "row", "class", "cube_sha256"])
                for index, (cube, label) in enumerate(zip(images, labels)):
                    checksum = hashlib.sha256(cube.tobytes()).hexdigest()
                    hashes.setdefault(checksum, set()).add(int(label))
                    writer.writerow([sample_id(split, index), protocol["dataset"]["record"],
                                     split, index, label, checksum])
            records[split] = hashes
            pooled = images.reshape(-1, 7, 4, 7, 4, 7, 4).mean(axis=(2, 4, 6))
            centered = pooled.reshape(len(images), -1).astype(np.float32)
            centered -= centered.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(centered, axis=1, keepdims=True)
            signatures[split] = centered / np.maximum(norms, np.finfo(np.float32).eps)
            summary["splits"][split] = {
                "shape": list(images.shape),
                "dtype": str(images.dtype),
                "voxel_range": [int(images.min()), int(images.max())],
                "label_counts": dict(zip(LABELS, np.bincount(labels, minlength=2).tolist())),
                "within_split_duplicate_rows": len(images) - len(hashes),
                "within_split_conflicting_hashes": sum(len(values) > 1 for values in hashes.values()),
            }
            if split == "train":
                plot_training_examples(images, labels, protocol, figures)
    for left, right in combinations(records, 2):
        shared = records[left].keys() & records[right].keys()
        summary["cross_split_duplicates"][f"{left}/{right}"] = {
            "shared_hashes": len(shared),
            "label_disagreements": sum(len(records[left][key] | records[right][key]) > 1
                                       for key in shared),
        }
    cutoff = 0.99
    summary["near_duplicate_screen"] = {
        "metric": "Pearson correlation of aligned 7x7x7 mean-pooled cubes",
        "candidate_threshold": cutoff,
        "comparisons": {},
    }
    for query in ("val", "test"):
        nearest = (signatures[query] @ signatures["train"].T).max(axis=1)
        nearest = np.clip(nearest, -1, 1)
        summary["near_duplicate_screen"]["comparisons"][f"{query}_to_train"] = {
            "query_rows": len(nearest),
            "candidate_rows": int((nearest >= cutoff).sum()),
            "median": float(np.median(nearest)),
            "maximum": float(nearest.max()),
        }
    return summary


def plot_training_examples(images, labels, protocol, figures):
    selected = np.concatenate([np.flatnonzero(labels == value)[:6] for value in (0, 1)])
    fig, axes = plt.subplots(6, 6, figsize=(11, 10))
    for position, index in enumerate(selected):
        row, side = position % 6, position // 6
        for plane in range(3):
            ax = axes[row, 3 * side + plane]
            section = np.take(images[index], 14, axis=plane)
            ax.imshow(section, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{LABELS[labels[index]]} {index:04d}\naxis {plane}", fontsize=8)
            ax.axis("off")
    fig.suptitle("SynapseMNIST3D · 12 training crops · orthogonal center planes")
    fig.tight_layout()
    fig.savefig(figures / "train_orthogonal.png", dpi=150)
    plt.close(fig)

    settings = protocol["sampling"]
    indices = frame_indices(images.shape[1 + settings["axis"]], settings["frames"])
    tubelet = settings["tubelet"]
    groups = len(indices) // tubelet
    fig, axes = plt.subplots(12, len(indices), figsize=(15, 11))
    for row, index in enumerate(selected):
        stack, _ = masked_frames(images[index], indices, depth_mask(groups, 0), tubelet,
                                 settings["axis"])
        for column, ax in enumerate(axes[row]):
            ax.imshow(stack[column], cmap="gray", vmin=0, vmax=1)
            if row == 0:
                ax.set_title(str(indices[column]), fontsize=8)
            if column == 0:
                ax.set_ylabel(f"{LABELS[labels[index]]}\n{index:04d}", fontsize=6)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"Training crops · ordered original indices along array axis {settings['axis']}")
    fig.tight_layout()
    fig.savefig(figures / "train_ordered_depth.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, len(indices), figsize=(15, 3.1))
    for row, count in enumerate(protocol["masks"]["missing_groups"]):
        stack, missing = masked_frames(images[selected[0]], indices, depth_mask(groups, count),
                                       tubelet, settings["axis"])
        for column, ax in enumerate(axes[row]):
            if missing[column]:
                ax.set_facecolor("#fee8b0")
                ax.text(.5, .5, "×", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.imshow(stack[column], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if column == 0:
                ax.set_ylabel(f"{count / groups:.0%}", rotation=0, labelpad=23, va="center")
            if row == 0:
                ax.set_title(str(indices[column]), fontsize=8)
    fig.suptitle(f"Training crop {selected[0]:04d} · central array-depth gaps")
    fig.tight_layout()
    fig.savefig(figures / "central_gaps.png", dpi=150)
    plt.close(fig)
