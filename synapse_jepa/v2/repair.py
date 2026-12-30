"""R1 exploratory matched-corruption probe repair on the v1 partitions."""

import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from ..baseline import metrics
from ..data import digest, verify_protocol_dataset
from ..experiment_io import write_csv, write_json
from ..latent import DepthPredictor, recover
from ..masks import depth_mask
from .cache import v1_cache
from .folds import inner_split, partition
from .train import fit_attentive, scores


CONDITIONS = (0, 1, 2, 4)


def history_report(old_folder, result_folder, new_history, old_history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, 2, figsize=(9, 3.4))
    for history, y_key, label, color in (
        (old_history, "val_auroc", "v1 selection validation", "#b75d16"),
        (new_history, "inner_auroc", "v2 inner selection", "#22669e"),
    ):
        epochs = [int(row["epoch"]) for row in history]
        panels[0].plot(epochs, [float(row["train_loss"]) for row in history], label=label, color=color)
        panels[1].plot(epochs, [float(row[y_key]) for row in history], label=label, color=color)
    panels[0].set(xlabel="Epoch", ylabel="Training loss")
    panels[1].set(xlabel="Epoch", ylabel="Selection AUROC")
    panels[1].axvline(60, color="#666666", linestyle="--", linewidth=1)
    panels[1].legend(frameon=False, fontsize=8)
    fig.suptitle("R1 · E6 seed 37 · exploratory probe repair")
    fig.tight_layout()
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(result_folder / f"r1_seed37_training.{suffix}", dpi=165)
    plt.close(fig)


def old_run(method, seed):
    paths = sorted(Path("artifacts/runs").glob(f"{method.lower()}-final-seed{seed}-*"))
    if len(paths) != 1:
        raise ValueError(f"Expected one completed v1 run for {method} seed={seed}: {paths}")
    return paths[0]


def restore_predictor(path, groups, dim, device):
    original = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))["predictor"]
    p = original
    model = DepthPredictor(dim, groups, p["width"], p["layers"], p["heads"], p["ff_dim"], p["dropout"])
    checkpoint = path / "predictor-best.pt"
    record = json.loads((path / "resources.json").read_text(encoding="utf-8"))["predictor"]
    if digest(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("V1 predictor checksum changed")
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return model.eval().requires_grad_(False).to(device)


def load_features(protocol):
    dataset_sha = verify_protocol_dataset(protocol)
    features, missing, labels, ids, sources = {}, {}, {}, {}, {}
    for split in ("train", "val"):
        _, y, sample_ids = partition(protocol, split)
        records = [v1_cache(split, count, dataset_sha) for count in CONDITIONS]
        pieces = [record[0] for record in records]
        if any(len(y) != len(piece) for piece in pieces):
            raise ValueError("V1 cache does not contain the whole official development split")
        features[split] = F.normalize(torch.from_numpy(np.stack(pieces)).float().cuda(), dim=-1)
        conditions = np.stack([depth_mask(features[split].shape[-2], count) for count in CONDITIONS])
        missing[split] = torch.from_numpy(conditions).cuda()[:, None].expand(-1, len(y), -1)
        labels[split] = torch.from_numpy(y).float().cuda()
        ids[split] = sample_ids
        sources[split] = [record[1] for record in records]
    return features, missing, labels, ids, sources


def r1(protocol, settings, config_path):
    import csv
    import subprocess

    start = perf_counter()
    folder = Path("artifacts/runs_v2") / ("r1-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_bytes(config_path.read_bytes())
    features, missing, labels, ids, sources = load_features(protocol)
    fit_indices, inner_indices = inner_split(labels["train"].cpu().numpy(), settings["inner_fraction"], 2027)
    fit, inner = [torch.from_numpy(idx).cuda() for idx in (fit_indices, inner_indices)]
    write_csv(folder / "inner_split.csv", [
        {"sample_id": ids["train"][i], "partition": role}
        for role, indices in (("fit", fit_indices), ("inner", inner_indices)) for i in indices
    ])
    write_json(folder / "provenance.json", {
        "v1_feature_sources": sources, "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "fold_scheme": "Official training partition with a 15% inner split; official validation for comparison",
        "test_quarantined": True, "interface": "v1 F0", "ytorch": torch.__version__, "gpu": torch.cuda.get_device_name(),
    })
    settings_att = settings["attentive"]
    rows, predictions = [], []
    y_val = labels["val"].cpu().numpy().astype(int)
    result = Path("reports/v2")
    for method, seed in (("E6", 37), ("E3", 17), ("E3", 37), ("E3", 73), ("E6", 17), ("E6", 73)):
        old = old_run(method, seed)
        values = features.copy()
        keep = {split: ~mask for split, mask in missing.items()}
        if method == "E6":
            model = restore_predictor(old, values["train"].shape[-2], values["train"].shape[-1], "cuda")
            for split in values:
                values[split] = torch.stack([recover(model, x, m, 32, "positioned")
                                              for x, m in zip(values[split], missing[split])])
                keep[split] = torch.ones_like(missing[split])
            del model
        best, best_fit, best_lr, best_history = None, None, None, None
        for rate in settings_att["learning_rates"]:
            model, history, fit_info = fit_attentive(values["train"], missing["train"], keep["train"],
                                                      labels["train"], fit, inner, seed, rate, settings_att)
            write_csv(folder / f"{method}-seed{seed}-lr{rate:.4f}-history.csv", history)
            print(f"R1 {method} seed {seed} lr {rate}: epochs {len(history)}, best inner "
                  f"{fit_info['inner_auroc']:.4f}, failed {fit_info['failed']}", flush=True)
            rank = (not fit_info["failed"], fit_info["inner_auroc"])
            if best_fit is None or rank > (not best_fit["failed"], best_fit["inner_auroc"]):
                best, best_fit, best_lr, best_history = model, fit_info, rate, history
        if best_fit["failed"] and method == "E6" and seed == 37:
            write_json(folder / "failure.json", {"method": method, "seed": seed,
                       "reason": "FAILED_TO_TRAIN", "fit": best_fit})
            raise RuntimeError("R1 gate: E6 seed 37 still FAILED_TO_TRAIN")
        checkpoint = folder / f"{method}-seed{seed}-best.pt"
        torch.save(best.state_dict(), checkpoint)
        old_metrics = {(r["missing_groups"]): r for r in
                       json.loads((old / "metrics.json").read_text(encoding="utf-8"))
                       if r["split"] == "val"}
        for i, count in enumerate(CONDITIONS):
            probability = scores(best, values["val"][i], missing["val"][i], keep["val"][i], 32)
            report = metrics(y_val, probability, .5)
            rows.append({"method": method, "seed": seed, "split": "official val", "n": len(y_val),
                         "design": "v1 archive vs fixed train-inner validation", "status": "exploratory",
                         "missing_groups": count, "old_auroc": old_metrics[count]["auroc"],
                         "new_auroc": report["auroc"], "new_balanced_accuracy": report["balanced_accuracy"],
                         "new_average_precision": report["average_precision"], "new_brier": report["brier"],
                         "new_ece": report["ece_10_equal_width"], "best_epoch": best_fit["best_epoch"],
                         "epochs_run": len(best_history), "learning_rate": best_lr,
                         "train_status": "FAILED_TO_TRAIN" if best_fit["failed"] else "trained",
                         "loss_epoch1": best_history[0]["train_loss"], "loss_final": best_history[-1]["train_loss"],
                         "checkpoint_sha256": digest(checkpoint)})
            predictions.extend({"sample_id": identifier, "method": method, "seed": seed, "split": "val",
                                "missing_groups": count, "label": int(label), "probability": float(p)}
                               for identifier, label, p in zip(ids["val"], y_val, probability))
        if method == "E6" and seed == 37:
            with (old / "history.csv").open(newline="", encoding="utf-8") as source:
                old_history = list(csv.DictReader(source))
            history_report(old, result, best_history, old_history)
        write_csv(folder / "validation_comparison.csv", rows)
        write_csv(folder / "predictions.csv", predictions)
        print(f"R1 {method} seed {seed}: val 25% AUROC {rows[-2]['new_auroc']:.4f}", flush=True)
    write_csv(result / "r1_validation_comparison.csv", rows)
    write_json(folder / "complete.json", {"wall_seconds": perf_counter()-start, "comparison_rows": len(rows),
                                          "seed37_e6_trained": True})
    print(folder, flush=True)
    return folder
