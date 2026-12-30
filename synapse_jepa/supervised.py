"""E1 compact supervised 3D CNN comparator."""

from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .baseline import metrics
from .data import digest, sample_id
from .experiment_io import read_configs, read_partitions, start_run, write_csv, write_json
from .masks import depth_mask, frame_indices


class SynapseCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(2, 16, 3, padding=1, bias=False), nn.BatchNorm3d(16), nn.GELU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, 3, padding=1, bias=False), nn.BatchNorm3d(32), nn.GELU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1, bias=False), nn.BatchNorm3d(64), nn.GELU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.classifier = nn.Linear(64, 1)

    def forward(self, images):
        return self.classifier(self.features(images).flatten(1)).squeeze(1)


def e1_input(images, frame_keep):
    observed = frame_keep[:, :, None, None]
    images = torch.where(observed, images.float() / 255 - 0.5, 0)
    return torch.stack([images, observed.expand_as(images)], dim=1)


@torch.inference_mode()
def predict(model, images, keep, batch_size):
    model.eval()
    scores = []
    for batch in images.split(batch_size):
        clip = e1_input(batch, keep.expand(len(batch), -1))
        scores.append(model(clip).sigmoid().cpu())
    return torch.cat(scores).numpy()


def run_e1(config_path, stage, seed=None):
    start = perf_counter()
    plan, protocol = read_configs(config_path)
    seed = plan["seed"] if seed is None else seed
    if not torch.cuda.is_available():
        raise RuntimeError("E1 requires a CUDA device in this experiment plan")
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    threshold = plan["classification_threshold"]
    c = plan["training"]
    if stage == "smoke":
        counts = [0, plan["primary_missing_groups"], 4]
    else:
        counts = plan["central_missing_groups"]
    data = read_partitions(protocol, seed, limit=plan["smoke_rows_per_split"] if stage == "smoke" else None)
    axis = protocol["sampling"]["axis"]
    indices = frame_indices(protocol["dataset"]["shape"][axis], protocol["sampling"]["frames"])
    tubelet = protocol["sampling"]["tubelet"]
    group_count = len(indices) // tubelet
    frame_keeps = torch.tensor(np.stack([
        ~np.repeat(depth_mask(group_count, count), tubelet) for count in counts
    ]), device="cuda")
    all_images = {
        split: torch.from_numpy(np.moveaxis(cubes, axis + 1, 1)[:, indices].copy()).cuda()
        for split, (cubes, _, _) in data.items()
    }
    labels = torch.from_numpy(data["train"][1]).float().cuda()
    train_images = all_images["train"]
    val_images = all_images["val"]
    val_labels = data["val"][1]
    weight = (len(labels) - labels.sum()) / labels.sum()
    if not torch.isfinite(weight) or weight <= 0:
        raise ValueError("E1 training requires both classes")
    model = SynapseCNN().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
    folder = start_run("E1", stage, seed, config_path, plan, torch=torch.__version__,
                       device=torch.cuda.get_device_name(), architecture="compact supervised 3D CNN",
                       pretrained=False, original_frame_indices=indices.tolist(),
                       trainable_parameters=sum(p.numel() for p in model.parameters()))
    primary_keep = frame_keeps[counts.index(plan["primary_missing_groups"])]
    order_rng = torch.Generator().manual_seed(seed)
    best = -np.inf
    history = []
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(c[f"{stage}_epochs"]):
        model.train()
        loss_sum = 0.0
        for batch_ids in torch.randperm(len(labels), generator=order_rng).split(c["batch_size"]):
            ids = batch_ids.cuda()
            clip = e1_input(train_images[ids], frame_keeps[(ids + epoch) % len(counts)])
            loss = F.binary_cross_entropy_with_logits(model(clip), labels[ids], pos_weight=weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite E1 loss at epoch {epoch + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), c["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(ids)
        scores = predict(model, val_images, primary_keep, c["batch_size"])
        area = metrics(val_labels, scores, threshold)["auroc"]
        record = {"epoch": epoch + 1, "train_loss": loss_sum / len(labels), "val_auroc_primary": area}
        history.append(record)
        print(f"E1 {stage} epoch {epoch + 1}: train loss {record['train_loss']:.4f}, "
              f"val AUROC at 25% {area:.4f}", flush=True)
        if area > best:
            best = area
            best_epoch = epoch + 1
            torch.save(model.state_dict(), folder / "best.pt")
        if epoch + 1 - best_epoch >= c["patience"]:
            break
    torch.save(model.state_dict(), folder / "last.pt")
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
    predictions, summaries = [], []
    for split, images in all_images.items():
        _, true_labels, source_rows = data[split]
        for count, keep in zip(counts, frame_keeps):
            scores = predict(model, images, keep, c["batch_size"])
            condition = {"experiment": "E1", "seed": seed, "split": split,
                         "gap_type": "central" if count else "clean", "missing_groups": count,
                         "missing_fraction": count / group_count}
            summaries.append({**condition, **metrics(true_labels, scores, threshold)})
            predictions.extend({**condition, "sample_id": sample_id(split, row),
                                "true_label": label, "p_excitatory": score,
                                "prediction": int(score >= threshold)}
                               for row, label, score in zip(source_rows, true_labels, scores))
    write_csv(folder / "history.csv", history)
    write_csv(folder / "predictions.csv", predictions)
    write_json(folder / "metrics.json", summaries)
    write_json(folder / "resources.json", {
        "wall_seconds": perf_counter() - start, "best_epoch": best_epoch,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "best_checkpoint_sha256": digest(folder / "best.pt"),
        "last_checkpoint_sha256": digest(folder / "last.pt"),
    })
    print(f"E1 result directory: {folder}", flush=True)
    return folder