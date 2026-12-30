"""Render descriptive held-out curves and score latent targets after inference is locked."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synapse_jepa.data import sample_id
from synapse_jepa.latent import DepthPredictor, recover
from synapse_jepa.masks import depth_mask
from synapse_jepa.probes import recover_linear


OUTPUT = Path("reports/sequence")
PALETTE = {"E1": "#5f5f5f", "E3": "#315e9a", "E4": "#7c4f9a",
           "E5": "#087f73", "E6": "#a14b1f", "E7": "#ad7800"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(fig, name):
    fig.tight_layout()
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(OUTPUT / f"{name}.{suffix}", dpi=185)
    plt.close(fig)


def primary_curves(folder, seeds):
    with (folder / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        records = [r for r in csv.DictReader(stream) if r["gap_type"] == "central"
                   and int(r["missing_groups"]) == 2 and r["experiment"] in PALETTE]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for method, color in PALETTE.items():
        selected = [[r for r in records if r["experiment"] == method and int(r["seed"]) == seed]
                    for seed in seeds]
        sorted_rows = [sorted(rows, key=lambda row: row["sample_id"]) for rows in selected]
        ids = [row["sample_id"] for row in sorted_rows[0]]
        y = np.array([int(row["true_label"]) for row in sorted_rows[0]])
        for rows in sorted_rows:
            if [row["sample_id"] for row in rows] != ids:
                raise ValueError("Unpaired rows in descriptive curve")
        scores = np.mean([[float(row["p_excitatory"]) for row in rows] for rows in sorted_rows], axis=0)
        order = np.argsort(-scores, kind="stable")
        edges = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
        true_positive = np.cumsum(y[order])[edges]
        false_positive = edges + 1 - true_positive
        recall = np.r_[0, true_positive / y.sum()]
        false_rate = np.r_[0, false_positive / (len(y) - y.sum())]
        precision = np.r_[1, true_positive / (edges + 1)]
        axes[0].plot(false_rate, recall, color=color, label=method)
        axes[1].step(recall, precision, where="pre", color=color, label=method)
    axes[0].plot([0, 1], [0, 1], color="#999999", linestyle=":")
    axes[1].axhline(y.mean(), color="#999999", linestyle=":")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.01))
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, ncol=2)
    fig.suptitle("Held-out central 25% gap · probabilities averaged across seeds")
    save_figure(fig, "heldout_primary_curves")


def paired_plot(effect):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    center = 100 * effect["delta_auroc"]
    left, right = [100 * value for value in effect["delta_ci_95"]]
    ax.plot([left, right], [0, 0], color="#a14b1f", linewidth=2)
    ax.scatter(center, 0, color="#a14b1f", zorder=3, label="Mean and paired interval")
    for index, (seed, delta) in enumerate(effect["per_seed"].items()):
        ax.scatter(100 * delta, .36 + index * .21, color="#315e9a", s=28)
        ax.annotate(f"Seed {seed}", (100 * delta, .36 + index * .21), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.axvline(0, color="#888888", linestyle="--")
    ax.set(yticks=[], xlabel="E6 minus E3 AUROC (percentage points)",
           title="Primary effect at central 25% missingness")
    ax.set_ylim(-.3, 1.05)
    ax.grid(axis="x", alpha=.2)
    save_figure(fig, "heldout_primary_effect")


def cache_arrays(file):
    with np.load(file, allow_pickle=False) as archive:
        return archive["rows"], F.normalize(torch.from_numpy(archive["features"].astype(np.float32)), dim=-1)


@torch.inference_mode()
def latent_diagnostics(folder, frozen, plan):
    unique = {}
    for item in read(folder / "cache_files.json"):
        spec = item["spec"]
        if (spec["split"] == "test" and spec["recovery"] == "none" and spec["order"] == "ordered"
                and spec["dataset_sha256"] == frozen["dataset_sha256"]):
            unique[(spec["mask_kind"], spec["missing_groups"])] = item
    clean_record = unique.pop(("central", 0))
    rows, clean = cache_arrays(clean_record["path"])
    groups = clean.shape[1]
    settings = plan["predictor"]
    predictors = {}
    for entry in frozen["runs"]:
        if entry["method"] != "E6":
            continue
        path = Path(entry["run"]) / "predictor-best.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["checkpoint_sha256"][path.name]:
            raise ValueError("Offline diagnostic checkpoint differs from the locked predictor")
        model = DepthPredictor(clean.shape[-1], groups, settings["width"], settings["layers"],
                               settings["heads"], settings["ff_dim"], settings["dropout"]).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        predictors[entry["seed"]] = model
    per_crop, summary = [], []
    for (kind, count), record in sorted(unique.items()):
        got_rows, context = cache_arrays(record["path"])
        if not np.array_equal(rows, got_rows):
            raise ValueError("Latent target and context rows do not align")
        spec = record["spec"]
        missing = torch.tensor(np.stack([
            depth_mask(groups, count, kind, seed=spec["mask_seed"], sample_id=sample_id("test", row))
            for row in rows
        ]))
        baseline = recover_linear(context, missing)
        recovered = {("E5", "fixed"): baseline}
        recovered.update({("E6", str(seed)): recover(model, context, missing, 32, "positioned")
                          for seed, model in predictors.items()})
        for (method, seed), embeddings in recovered.items():
            cosine = (1 - (embeddings * clean).sum(-1).clamp(-1, 1))
            mse = (embeddings - clean).square().mean(-1)
            cosine = ((cosine * missing).sum(-1) / count).numpy()
            mse = ((mse * missing).sum(-1) / count).numpy()
            base = {"method": method, "seed": seed, "gap_type": kind, "missing_groups": count}
            summary.append({**base, "n": len(rows), "mean_cosine_distance": float(np.mean(cosine)),
                            "mean_normalized_mse": float(np.mean(mse))})
            per_crop.extend({**base, "sample_id": sample_id("test", row), "cosine_distance": c,
                             "normalized_mse": m} for row, c, m in zip(rows, cosine, mse))
    for name, items in (("latent_heldout.csv", summary), ("latent_heldout_per_crop.csv", per_crop)):
        with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    return summary


def main():
    lock_path = Path("research/heldout_lock.json")
    frozen = read(lock_path)
    lock_hash = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    folder = Path("artifacts/runs") / f"heldout-{lock_hash[:12]}"
    if read(folder / "complete.json")["lock_sha256"] != lock_hash:
        raise ValueError("Expected completed held-out inference before offline diagnostics")
    plan = yaml.safe_load(Path(frozen["config"]).read_text(encoding="utf-8"))
    torch.set_num_threads(4)
    effect = read(folder / "primary_effect.json")
    primary_curves(folder, plan["confirmatory_seeds"])
    paired_plot(effect)
    latent = latent_diagnostics(folder, frozen, plan)
    for r in latent:
        if r["gap_type"] == "central" and r["missing_groups"] == 2:
            print(r)
    print(f"Saved offline diagnostics and figures in {OUTPUT}")


if __name__ == "__main__":
    main()