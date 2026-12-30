"""Diagnostic-only clean-feature fill. Never imported into training modules."""

import torch

ORACLE_ID = "ORACLE-fill"


def oracle_fill(observed, clean_teacher, missing):
    if observed.shape != clean_teacher.shape or missing.shape != observed.shape[:-1]:
        raise ValueError("Oracle requires aligned observed, teacher and missing arrays")
    return torch.where(missing[..., None], clean_teacher, observed)
