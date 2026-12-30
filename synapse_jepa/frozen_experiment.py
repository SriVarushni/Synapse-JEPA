"""Sequential clean, observed-only, pixel and fixed-latent probe experiments."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .baseline import metrics
from .data import digest, sample_id, verify_protocol_dataset
from .experiment_io import read_configs, read_partitions, start_run, write_csv, write_json
from .feature_cache import FrozenCache
from .latent import latent_statistics, recover, train_predictor
from .probes import AttentionProbe, LinearProbe, recover_linear


def condition_list(experiment, stage, plan):
    if experiment == "E2":
        return [("central", 0)]
    counts = [0, 2, 4] if stage == "smoke" else plan["central_missing_groups"]
    return [("central", count) for count in counts]


def extract(experiment, stage, plan, protocol, data):
    cache = FrozenCache(plan, protocol, verify_protocol_dataset(protocol))
    conditions = condition_list(experiment, stage, plan)
    features = {}
    for split, (cubes, _, rows) in data.items():
        records = []
        for kind, count in conditions:
            recovery = "pixel" if experiment == "E4" and count else "none"
            feats, missing = cache.get(split, cubes, rows, kind, count, recovery=recovery)
            records.append((F.normalize(feats, dim=-1).cuda(), missing.cuda()))
        features[split] = (torch.stack([r[0] for r in records]), torch.stack([r[1] for r in records]))
    files, resources = cache.files, cache.resources
    del cache
    torch.cuda.empty_cache()
    return conditions, features, files, resources


@torch.inference_mode()
def probe_scores(model, features, missing, visible, batch_size):
    model.eval()
    return torch.cat([
        model(x, m, v).sigmoid().cpu()
        for x, m, v in zip(features.split(batch_size), missing.split(batch_size), visible.split(batch_size))
    ]).numpy()


def train_probe(model, stage, plan, conditions, labels, features, visibilities, folder, suffix):
    settings = plan["training"]
    batch_size = settings["batch_size"]
    threshold = plan["classification_threshold"]
    weight = (len(labels["train"]) - labels["train"].sum()) / labels["train"].sum()
    x_train, m_train = features["train"]
    x_val, m_val = features["val"]
    n = len(labels["train"])
    primary = conditions.index(("central", plan["primary_missing_groups"])) if len(conditions) > 1 else 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    order_rng = torch.Generator().manual_seed(torch.initial_seed())
    history = []
    best_area = -1
    y_val = labels["val"].cpu().numpy().astype(int)
    for epoch in range(settings[f"{stage}_epochs"]):
        model.train()
        loss_sum = 0.0
        for batch in torch.randperm(n, generator=order_rng).split(batch_size):
            ids = batch.cuda()
            mask_id = (ids + epoch) % len(conditions)
            score = model(x_train[mask_id, ids], m_train[mask_id, ids],
                          visibilities["train"][mask_id, ids])
            loss = F.binary_cross_entropy_with_logits(score, labels["train"][ids], pos_weight=weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite probe loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(ids)
        val_scores = probe_scores(model, x_val[primary], m_val[primary],
                                  visibilities["val"][primary], batch_size)
        area = metrics(y_val, val_scores, threshold)["auroc"]
        record = {"model": suffix, "epoch": epoch + 1, "train_loss": loss_sum / n, "val_auroc": area}
        history.append(record)
        print(f"{suffix} epoch {epoch + 1}: train loss {loss_sum / n:.4f}, val AUROC {area:.4f}", flush=True)
        if area > best_area:
            best_area = area
            best_epoch = epoch + 1
            torch.save(model.state_dict(), folder / f"{suffix}-best.pt")
        if epoch + 1 - best_epoch >= settings["patience"]:
            break
    torch.save(model.state_dict(), folder / f"{suffix}-last.pt")
    model.load_state_dict(torch.load(folder / f"{suffix}-best.pt", weights_only=True))
    return best_epoch, history


def run_frozen(experiment, config_path, stage, seed=None, variant="positioned"):
    start = perf_counter()
    plan, protocol = read_configs(config_path)
    seed = plan["seed"] if seed is None else seed
    if experiment == "E8":
        plan["backbone_mode"] = "random"
    if experiment == "E9":
        plan["backbone"] = plan["reference_backbone"]
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    if stage == "smoke":
        limit = plan["smoke_rows_per_split"]
    elif stage == "pilot":
        limit = plan["frozen_pilot_rows_per_split"]
    else:
        limit = None
    data = read_partitions(protocol, plan["seed"], limit=limit)
    folder = start_run(experiment, stage, seed, config_path, plan, device=torch.cuda.get_device_name(),
                       torch=torch.__version__, variant=variant, cohort={k: len(v[1]) for k, v in data.items()})
    conditions, features, caches, resources = extract(experiment, stage, plan, protocol, data)
    write_json(folder / "cache_files.json", caches)
    (folder / "backbone.yaml").write_bytes(Path(plan["backbone"]).read_bytes())
    resolution = protocol["dataset"]["shape"][0]
    predictor_info = None
    if experiment == "E5":
        teachers = {split: record[0][0] for split, record in features.items()}
        features = {split: (torch.stack([recover_linear(x, m) for x, m in zip(*record)]), record[1])
                    for split, record in features.items()}
        latent_statistics(folder, features, teachers, data, conditions, resolution)
    elif experiment in ("E6", "E7"):
        latent_settings = {**plan["training"], **plan["predictor"]}
        predictor, teachers, predictor_info = train_predictor(features, latent_settings, stage,
                                                                seed, folder, variant)
        batch_size = plan["training"]["batch_size"]
        features = {split: (torch.stack([recover(predictor, x, m, batch_size, variant)
                                         for x, m in zip(*record)]), record[1])
                    for split, record in features.items()}
        latent_statistics(folder, features, teachers, data, conditions, resolution)
        del predictor
    labels = {split: torch.from_numpy(datum[1]).float().cuda() for split, datum in data.items()}
    visible = {split: torch.ones_like(missing) if experiment in ("E4", "E5", "E6", "E7") else ~missing
               for split, (_, missing) in features.items()}
    torch.manual_seed(seed)
    num_groups = next(iter(features.values()))[0].shape[2]
    dim = next(iter(features.values()))[0].shape[3]
    threshold = plan["classification_threshold"]
    models = [("attentive", AttentionProbe(dim, num_groups, plan["probe_width"]).cuda())]
    if experiment == "E2":
        models.append(("linear", LinearProbe(dim).cuda()))
    histories, summaries, predictions, checkpoint_info = [], [], [], []
    torch.cuda.reset_peak_memory_stats()
    for kind, model in models:
        epoch, steps = train_probe(model, stage, plan, conditions, labels, features, visible, folder, kind)
        histories.extend(steps)
        checkpoint_info.append({"probe": kind, "best_epoch": epoch,
                                "parameters": sum(p.numel() for p in model.parameters()),
                                "checkpoint_sha256": digest(folder / f"{kind}-best.pt")})
        for split, (x, masks) in features.items():
            _, true_labels, indices = data[split]
            for j, (mask_type, count) in enumerate(conditions):
                scores = probe_scores(model, x[j], masks[j], visible[split][j], plan["training"]["batch_size"])
                metadata = {"experiment": experiment, "probe": kind, "seed": seed, "split": split,
                            "gap_type": mask_type if count else "clean", "missing_groups": count,
                            "missing_fraction": count / num_groups}
                summaries.append({**metadata, **metrics(true_labels, scores, threshold)})
                for row, y, p, mask in zip(indices, true_labels, scores, masks[j].cpu().numpy()):
                    predictions.append({**metadata, "sample_id": sample_id(split, row, resolution), "true_label": y,
                                        "p_excitatory": p, "prediction": int(p >= threshold),
                                        "missing_group_indices": " ".join(map(str, np.flatnonzero(mask)))})
    write_csv(folder / "history.csv", histories)
    write_csv(folder / "predictions.csv", predictions)
    write_json(folder / "metrics.json", summaries)
    write_json(folder / "resources.json", {"wall_seconds": perf_counter() - start,
                                         "probes": checkpoint_info, "feature_extraction": resources,
                                         "predictor": predictor_info,
                                         "peak_probe_allocated_bytes": torch.cuda.max_memory_allocated(),
                                         "peak_probe_reserved_bytes": torch.cuda.max_memory_reserved()})
    print(f"{experiment} result directory: {folder}", flush=True)
    return folder