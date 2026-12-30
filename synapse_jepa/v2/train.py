"""V2 attentive probe training with inner-only selection."""

import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..baseline import metrics
from ..probes import AttentionProbe


@torch.inference_mode()
def scores(model, features, missing, visible, batch_size):
    model.eval()
    return torch.cat([model(x.float(), m, v).sigmoid().cpu()
                      for x, m, v in zip(features.split(batch_size), missing.split(batch_size),
                                         visible.split(batch_size))]).numpy()


def fit_attentive(train, missing, visible, labels, fit, inner, seed, learning_rate, settings,
                  selection_regime=2, model=None):
    generator = torch.Generator().manual_seed(seed)
    if model is None:
        # Keep initialization reproducible without changing another concurrent fit's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = AttentionProbe(train.shape[-1], train.shape[-2], 128).to(train.device)
    optim = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=settings["weight_decay"])
    fit_labels = labels[fit]
    pos_weight = (len(fit) - fit_labels.sum()) / fit_labels.sum()
    y_inner = labels[inner].cpu().numpy().astype(int)
    history = []
    best_score, best_epoch, best_state = -1., None, None
    batch_size = settings["batch_size"]
    max_epochs, warmup = settings["max_epochs"], settings["warmup_epochs"]
    for epoch in range(1, max_epochs + 1):
        epoch_start = perf_counter()
        factor = (epoch / warmup if epoch <= warmup else
                  .5 * (1 + math.cos(math.pi * (epoch - warmup) / (max_epochs - warmup))))
        for group in optim.param_groups:
            group["lr"] = learning_rate * factor
        model.train()
        loss = torch.zeros((), device=train.device)
        for indices in torch.randperm(len(fit), generator=generator).split(batch_size):
            crop = fit[indices.to(fit.device)]
            regime = (crop + epoch - 1) % len(train)
            logits = model(train[regime, crop].float(), missing[regime, crop], visible[regime, crop])
            batch_loss = F.binary_cross_entropy_with_logits(logits, labels[crop], pos_weight=pos_weight)
            optim.zero_grad(set_to_none=True)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            optim.step()
            loss += batch_loss.detach() * len(crop)
        estimated = scores(model, train[selection_regime, inner], missing[selection_regime, inner],
                           visible[selection_regime, inner], batch_size)
        auc = metrics(y_inner, estimated, .5)["auroc"]
        history.append({"epoch": epoch, "train_loss": loss.item()/len(fit), "inner_auroc": auc,
                        "learning_rate": optim.param_groups[0]["lr"],
                        "epoch_wall_seconds": perf_counter()-epoch_start})
        if epoch >= settings["min_epochs"] and auc > best_score:
            best_score, best_epoch = auc, epoch
            best_state = {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}
        if best_epoch is not None and epoch - best_epoch >= settings["patience"]:
            break
    final, initial = history[-1]["train_loss"], history[0]["train_loss"]
    failed = (initial - final) / initial <= .02
    model.load_state_dict(best_state)
    return model, history, {"inner_auroc": best_score, "best_epoch": best_epoch, "failed": failed}
