"""Array-depth sampling and missingness before downstream processing."""

import hashlib

import numpy as np


def frame_indices(depth, frames):
    if not 0 < frames <= depth:
        raise ValueError("Expected a positive frame count no greater than the depth")
    return np.rint(np.linspace(0, depth - 1, frames)).astype(int)


def depth_mask(groups, count, kind="central", *, seed=2027, sample_id=""):
    """Boolean per-depth-group mask. True marks a group withheld from the encoder.

    ``edge_lead`` withholds the first ``count`` groups and ``edge_trail`` the last ``count``.
    These are deterministic, ignore the label and the sample identity, and leave at least one
    observed group so that no input is fully masked.
    """
    if not 0 <= count < groups:
        raise ValueError("At least one depth group must remain observed")
    if kind in {"edge_lead", "edge_trail"}:
        indices = np.arange(groups)
        return indices < count if kind == "edge_lead" else indices >= groups - count
    if kind not in {"central", "interior", "offcenter", "scattered"}:
        raise ValueError(f"Unknown mask type: {kind}")
    missing = np.zeros(groups, dtype=bool)
    if count == 0:
        return missing
    if kind == "central":
        start = (groups - count) // 2
        missing[start : start + count] = True
        return missing
    if kind == "offcenter":
        if groups - count < 3:
            raise ValueError("An off-center interior gap needs at least three observed groups")
        center = (groups - count) // 2
        start = 1 if center != 1 else groups - count - 1
        missing[start : start + count] = True
        return missing
    stable_seed = hashlib.sha256(f"{seed}|{sample_id}|{kind}|{count}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(stable_seed[:8], "little"))
    if kind == "scattered":
        missing[rng.choice(groups, count, replace=False)] = True
    else:
        if groups - count < 2:
            raise ValueError("An interior gap needs an observed group at each end")
        start = rng.integers(1, groups - count)
        missing[start : start + count] = True
    return missing


def masked_frames(cube, indices, missing_groups, tubelet, axis):
    frame_mask = np.repeat(missing_groups, tubelet)
    if len(frame_mask) != len(indices) or frame_mask.all():
        raise ValueError("Mask must align with sampled frames and leave observations")
    observed = np.zeros((len(indices), *np.moveaxis(cube, axis, 0).shape[1:]), dtype=np.float32)
    observed[~frame_mask] = np.moveaxis(cube, axis, 0)[indices[~frame_mask]] / 255.0
    return observed, frame_mask


def interpolate_frames(frames, missing, indices):
    """Linearly interpolate along sampled original indices, with nearest edge fill."""
    known = np.flatnonzero(~missing)
    if not len(known):
        raise ValueError("Interpolation needs an observed frame")
    result = frames.copy()
    for target in np.flatnonzero(missing):
        insertion = np.searchsorted(known, target)
        left = known[max(0, insertion - 1)]
        right = known[min(insertion, len(known) - 1)]
        if left == right:
            result[target] = frames[left]
        else:
            weight = (indices[target] - indices[left]) / (indices[right] - indices[left])
            result[target] = (1 - weight) * frames[left] + weight * frames[right]
    return result
