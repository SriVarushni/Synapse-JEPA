"""Withheld-slot diagnostics for conditioned teacher and repair vectors."""

import numpy as np


def distance(predicted, teacher):
    dot = np.sum(predicted * teacher, axis=-1)
    product = np.linalg.norm(predicted, axis=-1) * np.linalg.norm(teacher, axis=-1)
    cosine = np.divide(dot, product, out=np.zeros_like(dot), where=product > 0)
    return 1 - np.clip(cosine, -1, 1), np.mean((predicted - teacher)**2, axis=-1)


def skill(method_distance, reference_distance):
    method, reference = np.broadcast_arrays(method_distance, reference_distance)
    return 1 - np.divide(method, reference, where=reference > 0,
                         out=np.full(method.shape, np.nan, dtype=float))


def retrieval(predictions, teachers, rows):
    """Use deterministic average ranks for similarity ties."""
    p = predictions / np.maximum(np.linalg.norm(predictions, axis=-1, keepdims=True), 1e-12)
    t = teachers / np.maximum(np.linalg.norm(teachers, axis=-1, keepdims=True), 1e-12)
    logits = p @ t.T
    true = logits[np.arange(len(rows)), rows, None]
    ranks = 1 + (logits > true).sum(axis=1) + ((logits == true).sum(axis=1) - 1) / 2
    return {"top1": float(np.mean(ranks == 1)), "top5": float(np.mean(ranks <= 5)),
            "mrr": float(np.mean(1 / ranks))}
