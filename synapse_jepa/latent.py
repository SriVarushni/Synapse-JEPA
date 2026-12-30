"""Stage A depth-conditioned latent recovery, trained without class labels."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import digest, sample_id
from .experiment_io import write_csv


class DepthPredictor(nn.Module):
    def __init__(self, dim, groups, width, layers, heads, ff_dim, dropout, *, use_position=True):
        super().__init__()
        self.project = nn.Linear(dim, width)
        self.mask_token = nn.Parameter(torch.zeros(width))
        self.position = nn.Parameter(torch.zeros(groups, width)) if use_position else None
        self.status = nn.Embedding(2, width)
        block = nn.TransformerEncoderLayer(width, heads, ff_dim, dropout,
                                           activation="gelu", norm_first=True, batch_first=True)
        self.transformer = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.output = nn.Linear(width, dim)

    def forward(self, features, missing):
        base = torch.where(missing[..., None], self.mask_token, self.project(features))
        base = base + self.status(missing.long())
        if self.position is not None:
            base = base + self.position
        predicted = F.normalize(self.output(self.transformer(base)), dim=-1)
        return torch.where(missing[..., None], predicted, features)


def reverse_context(features, missing):
    """Reverse only the observed features while preserving their mask slots."""
    output = features.clone()
    for i in range(len(features)):
        output[i, ~missing[i]] = features[i, ~missing[i]].flip(0)
    return output


def predictor_input(features, missing, variant):
    return reverse_context(features, missing) if variant == "reverse_observed" else features


@torch.inference_mode()
def recover(model, vectors, missing, batch_size, variant):
    model.eval()
    return torch.cat([model(predictor_input(x, m, variant), m)
                      for x, m in zip(vectors.split(batch_size), missing.split(batch_size))])


@torch.inference_mode()
def validation_loss(model, x, mask, teacher, batch_size, variant):
    total, count = 0.0, 0
    for vectors, missing in zip(x[1:], mask[1:]):
        prediction = recover(model, vectors, missing, batch_size, variant)
        total += (1 - (prediction[missing] * teacher[missing]).sum(-1)).sum().item()
        count += int(missing.sum())
    return total / count


def train_predictor(features, settings, stage, seed, folder, variant):
    """Use clean contextual features only as targets during latent training."""
    x_train, m_train = features["train"]
    x_val, m_val = features["val"]
    n_cond, n_rows, n_groups, dim = x_train.shape
    if n_cond < 2 or m_train[0].any() or m_val[0].any():
        raise ValueError("Latent predictor requires a clean target cache and masked context")
    teacher = {"train": x_train[0], "val": x_val[0]}
    model = DepthPredictor(dim, n_groups, settings["width"], settings["layers"], settings["heads"],
                           settings["ff_dim"], settings["dropout"],
                           use_position=variant != "no_position").cuda()
    order_rng = torch.Generator().manual_seed(seed)
    adam = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                             weight_decay=settings["weight_decay"])
    batch_size = settings["batch_size"]
    best_loss, history = float("inf"), []
    for epoch in range(settings[f"{stage}_epochs"]):
        model.train()
        loss_sum, total_masked = 0.0, 0
        for batch in torch.randperm(n_rows, generator=order_rng).split(batch_size):
            ids = batch.cuda()
            condition = 1 + (ids + epoch) % (n_cond - 1)
            x, m = x_train[condition, ids], m_train[condition, ids]
            prediction = model(predictor_input(x, m, variant), m)
            targets = teacher["train"][ids][m]
            loss = (1 - (prediction[m] * targets).sum(-1)).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite latent recovery loss")
            adam.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            adam.step()
            count = int(m.sum())
            loss_sum += loss.item() * count
            total_masked += count
        val_loss = validation_loss(model, x_val, m_val, teacher["val"], batch_size, variant)
        history.append({"epoch": epoch + 1, "train_missing_cosine_distance": loss_sum / total_masked,
                        "val_missing_cosine_distance": val_loss})
        print(f"latent {variant} epoch {epoch + 1}: train {loss_sum / total_masked:.4f}, "
              f"val {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), folder / "predictor-best.pt")
        if epoch + 1 - best_epoch >= settings["patience"]:
            break
    torch.save(model.state_dict(), folder / "predictor-last.pt")
    write_csv(folder / "predictor_history.csv", history)
    model.load_state_dict(torch.load(folder / "predictor-best.pt", weights_only=True))
    info = {"variant": variant, "best_epoch": best_epoch, "best_val_cosine_distance": best_loss,
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint_sha256": digest(folder / "predictor-best.pt")}
    return model.eval().requires_grad_(False), teacher, info


@torch.inference_mode()
def latent_statistics(folder, features, teachers, data, conditions, resolution=28):
    rows = []
    for split, (embeddings, masks) in features.items():
        for (kind, count), recovered, missing in zip(conditions, embeddings, masks):
            if not count:
                continue
            teacher = teachers[split]
            cosine = 1 - (recovered * teacher).sum(-1).clamp(-1, 1)
            mse = (recovered - teacher).square().mean(-1)
            averaged_cosine = ((cosine * missing).sum(-1) / missing.sum(-1)).cpu().tolist()
            averaged_mse = ((mse * missing).sum(-1) / missing.sum(-1)).cpu().tolist()
            for row, c, m in zip(data[split][2], averaged_cosine, averaged_mse):
                rows.append({"sample_id": sample_id(split, row, resolution), "split": split, "gap_type": kind,
                             "missing_groups": count, "missing_latent_cosine_distance": c,
                             "missing_latent_normalized_mse": m})
    write_csv(folder / "latent_diagnostics.csv", rows)