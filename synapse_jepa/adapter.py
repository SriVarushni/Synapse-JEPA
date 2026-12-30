"""E10 exploratory low-rank adaptation of the final two ViT-B attention blocks."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from .baseline import metrics
from .data import digest, sample_id
from .experiment_io import read_configs, read_partitions, start_run, write_csv, write_json
from .masks import depth_mask, frame_indices
from .probes import AttentionProbe
from .vjepa_smoke import load_encoder, video_input


class LowRankLinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def adapt(encoder, rank):
    for block in encoder.blocks[-2:]:
        for name in ("qkv", "proj"):
            layer = getattr(block.attn, name)
            if not isinstance(layer, nn.Linear):
                raise TypeError(f"Unexpected attention projection {name}")
            setattr(block.attn, name, LowRankLinear(layer, rank))


def raw_scores(encoder, head, cubes, indices, mask_groups, tubelet, axis, settings):
    clips = torch.cat([video_input(cube, indices, missing, tubelet, axis, settings)
                       for cube, missing in zip(cubes, mask_groups)]).cuda()
    missing = torch.tensor(np.stack(mask_groups), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw = encoder(clips)
        pooled = raw.reshape(len(cubes), len(indices) // tubelet, -1, encoder.embed_dim).float().mean(2)
        pooled = F.normalize(pooled, dim=-1)
        return head(pooled.masked_fill(missing[..., None], 0), missing, ~missing).float()


@torch.inference_mode()
def eval_scores(encoder, head, cubes, indices, mask, tubelet, axis, settings, batch_size):
    head.eval()
    return torch.cat([
        raw_scores(encoder, head, cubes[i:i+batch_size], indices,
                   [mask] * len(cubes[i:i+batch_size]), tubelet, axis, settings).sigmoid().cpu()
        for i in range(0, len(cubes), batch_size)
    ]).numpy()


def adapter_state(encoder, head):
    return {
        "adapters": {name: value.detach().cpu() for name, value in encoder.named_parameters()
                     if value.requires_grad},
        "head": head.state_dict(),
    }


def run_adapter(config_path, stage, seed=None):
    if stage == "final":
        raise ValueError("E10 is a bounded exploratory train/validation pilot")
    start = perf_counter()
    plan, protocol = read_configs(config_path)
    seed = plan["seed"] if seed is None else seed
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    backbone_config = yaml.safe_load(Path(plan["backbone"]).read_text(encoding="utf-8"))
    upstream = backbone_config["upstream"]
    if digest(Path(upstream["checkpoint"])) != upstream["checkpoint_sha256"]:
        raise ValueError("Unexpected V-JEPA 2.1 checkpoint SHA-256")
    settings = backbone_config["experiment"]
    experiment = plan["adapter"]
    sampling = protocol["sampling"]
    axis, tubelet = sampling["axis"], sampling["tubelet"]
    frames = sampling["frames"]
    indices = frame_indices(protocol["dataset"]["shape"][axis], frames)
    groups = frames // tubelet
    threshold = plan["classification_threshold"]
    limit = plan["smoke_rows_per_split"] if stage == "smoke" else plan["frozen_pilot_rows_per_split"]
    data = read_partitions(protocol, plan["seed"], limit=limit)
    cubes, labels, _ = data["train"]
    val_cubes, val_labels, _ = data["val"]
    masks = [depth_mask(groups, count) for count in plan["central_missing_groups"]]
    primary = masks[plan["central_missing_groups"].index(plan["primary_missing_groups"])]
    folder = start_run("E10", stage, seed, config_path, plan, torch=torch.__version__,
                       backbone_checkpoint_sha256=upstream["checkpoint_sha256"],
                       upstream_revision=upstream["revision"], cohort={k: len(v[1]) for k, v in data.items()})
    encoder = load_encoder(upstream)
    head = AttentionProbe(encoder.embed_dim, groups, plan["probe_width"]).cuda()
    adapt(encoder, experiment["rank"])
    trainable = [p for p in encoder.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(trainable, lr=experiment["learning_rate"],
                            weight_decay=plan["training"]["weight_decay"])
    y = torch.from_numpy(labels).cuda().float()
    class_weight = (len(y) - y.sum()) / y.sum()
    rng = np.random.default_rng(seed)
    batch_size = experiment["batch_size"]
    torch.cuda.reset_peak_memory_stats()
    history = []
    best = -1.0
    for epoch in range(experiment[f"{stage}_epochs"]):
        head.train()
        loss_total = 0.0
        shuffled = rng.permutation(len(y))
        for start_i in range(0, len(y), batch_size):
            ids = shuffled[start_i:start_i + batch_size]
            scores = raw_scores(encoder, head, cubes[ids], indices,
                                [masks[(i + epoch) % len(masks)] for i in ids],
                                tubelet, axis, settings)
            loss = F.binary_cross_entropy_with_logits(scores, y[ids], pos_weight=class_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite E10 training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, plan["training"]["gradient_clip"], error_if_nonfinite=True)
            opt.step()
            loss_total += loss.item() * len(ids)
        scores = eval_scores(encoder, head, val_cubes, indices, primary, tubelet, axis, settings, batch_size)
        auc = metrics(val_labels, scores, threshold)["auroc"]
        history.append({"epoch": epoch + 1, "train_loss": loss_total / len(y),
                        "val_auroc_primary": auc})
        print(f"E10 {stage} epoch {epoch + 1}: val AUROC at 25% {auc:.4f}", flush=True)
        if auc > best:
            best = auc
            best_epoch = epoch + 1
            torch.save(adapter_state(encoder, head), folder / "adapter-best.pt")
    torch.save(adapter_state(encoder, head), folder / "adapter-last.pt")
    saved = torch.load(folder / "adapter-best.pt", weights_only=True)
    with torch.no_grad():
        parameters = dict(encoder.named_parameters())
        for name, tensor in saved["adapters"].items():
            parameters[name].copy_(tensor)
    head.load_state_dict(saved["head"])
    predictions, summary = [], []
    for split, (images, true, rows) in data.items():
        for count, mask in zip(plan["central_missing_groups"], masks):
            probabilities = eval_scores(encoder, head, images, indices, mask, tubelet, axis, settings,
                                        batch_size)
            fields = {"experiment": "E10", "probe": "low_rank_attention", "seed": seed,
                      "split": split, "gap_type": "central" if count else "clean",
                      "missing_groups": count, "missing_fraction": count / groups}
            summary.append({**fields, **metrics(true, probabilities, threshold)})
            predictions.extend({**fields, "sample_id": sample_id(split, row), "true_label": label,
                                "p_excitatory": score, "prediction": int(score >= threshold)}
                               for label, row, score in zip(true, rows, probabilities))
    write_csv(folder / "history.csv", history)
    write_csv(folder / "predictions.csv", predictions)
    write_json(folder / "metrics.json", summary)
    write_json(folder / "resources.json", {
        "wall_seconds": perf_counter() - start, "best_epoch": best_epoch,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "checkpoint_sha256": digest(folder / "adapter-best.pt"),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    })
    print(f"E10 result directory: {folder}", flush=True)