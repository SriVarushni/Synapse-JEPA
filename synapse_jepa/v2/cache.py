"""Phase 2 spatial token caches. Official-test access is checked before any I/O."""

import hashlib
import json
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch
import yaml

from ..data import digest, verify_protocol_dataset
from ..experiment_io import write_json
from ..masks import depth_mask, frame_indices
from ..vjepa_smoke import load_encoder, video_input
from .folds import partition
from .guard import DEVELOPMENT, require_partition


def mask_for(groups, count, kind, *, seed=2027, sample_id=""):
    return depth_mask(groups, count, kind, seed=seed, sample_id=sample_id)


def grid_pool(tokens, groups, side, grid):
    """Average-pool a [B, groups*side^2, D] token grid into [B, groups, grid^2, D] cells.

    A grid of 1 returns the v1 flat spatial mean. Cell means are taken in float32 so that
    the 1x1 case reproduces the v1 pooled vector to within float32 reduction ordering.
    """
    if side % grid or tokens.ndim != 3 or tokens.shape[1] != groups * side**2:
        raise ValueError("Token layout does not match the requested spatial grid")
    batch, _, dim = tokens.shape
    cell = side // grid
    return tokens.float().reshape(batch, groups, grid, cell, grid, cell, dim).mean((3, 5)).reshape(
        batch, groups, grid**2, dim
    )


def grid_equivalence(new_grid, v1_pooled, observed=None, tolerance=3.0):
    """Compare a stored grid cache against the v1 mean-pooled vector of the same input.

    Both caches are float16, so averaging four float16 cell means cannot reproduce a float16
    mean of sixteen float16 tokens bit for bit; the check is therefore relative to the float16
    grid spacing of the reference itself. Only observed slots are compared. Withheld slots are
    zero-filled by design in both caches, and their cosine is undefined, so including them would
    drag the minimum cosine to zero and hide any real disagreement among observed slots.

    A genuine pooling, ordering or normalisation error is orders of magnitude larger than one
    ulp, so this bound still rejects it decisively.
    """
    reference = v1_pooled.astype(np.float32)
    candidate = new_grid.astype(np.float32).mean(axis=2)
    keep = np.ones(reference.shape[:2], dtype=bool) if observed is None else np.asarray(observed)
    # Scale the bound by the float16 spacing at the reference's largest magnitude. Spacing must
    # be taken in float16, since both caches are stored that way; the float32 spacing of the
    # same value is four orders of magnitude finer and would make the bound meaningless. A
    # single magnitude is used because per-element spacing varies over orders of magnitude
    # within a vector and one near-zero entry would otherwise dominate the maximum.
    spacing = float(np.spacing(np.float16(np.max(np.abs(reference))))) or 1.0
    difference = np.abs(candidate - reference)[keep]
    cosine = (candidate * reference).sum(-1) / np.maximum(
        np.linalg.norm(candidate, axis=-1) * np.linalg.norm(reference, axis=-1), 1e-12)
    cosine = cosine[keep]
    return {"max_abs_difference": float(difference.max()),
            "max_ulps": float(difference.max()) / spacing,
            "mean_abs_difference": float(difference.mean()),
            "min_cosine": float(cosine.min()), "observed_slots": int(keep.sum()),
            "tolerance_ulps": tolerance}


def v1_cache(split, count, dataset_sha):
    require_partition(split)
    match = list(Path("artifacts/runs").glob("e3-final-seed17-*/cache_files.json"))
    if len(match) != 1:
        raise ValueError("Expected exactly one v1 E3 seed-17 feature inventory")
    records = json.loads(match[0].read_text(encoding="utf-8"))
    selected = [r for r in records if r["spec"]["split"] == split
                and r["spec"]["mask_kind"] == "central" and r["spec"]["missing_groups"] == count]
    if len(selected) != 1:
        raise ValueError(f"Expected one v1 cache for {split}, count {count}")
    record = selected[0]
    spec = record["spec"]
    if (spec["dataset_sha256"] != dataset_sha or spec["recovery"] != "none"
            or spec["image_size"] != 384 or spec["order"] != "ordered"):
        raise ValueError("V1 cache provenance does not match this phase")
    path = Path(record["path"])
    if digest(path) != record["sha256"]:
        raise ValueError(f"V1 cache checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        if json.loads(data["spec"].item()) != spec:
            raise ValueError("V1 feature payload disagrees with the recorded specification")
        if not np.array_equal(data["rows"], np.arange(len(data["rows"]))):
            raise ValueError("Expected ordered complete v1 rows")
        return data["features"], record


class GridCache:
    def __init__(self, protocol, settings):
        self.protocol = protocol
        self.settings = settings
        self.encoder_config = yaml.safe_load(Path(settings["encoder"]).read_text(encoding="utf-8"))
        self.dataset_sha = verify_protocol_dataset(protocol)
        self.vision = self.encoder_config["experiment"]
        self.axis = protocol["sampling"]["axis"]
        self.tubelet = protocol["sampling"]["tubelet"]
        self.indices = frame_indices(protocol["dataset"]["shape"][self.axis],
                                     protocol["sampling"]["frames"])
        self.groups = len(self.indices) // self.tubelet
        self.model = None

    def get_model(self):
        if self.model is None:
            source = self.encoder_config["upstream"]
            if digest(Path(source["checkpoint"])) != source["checkpoint_sha256"]:
                raise ValueError("Pretrained weights differ from the pinned SHA-256")
            self.model = load_encoder(source)
            if self.model.tubelet_size != self.tubelet:
                raise ValueError("Encoder tubelet differs from the Phase 2 configuration")
        return self.model

    def condition_masks(self, ids, kind, count):
        return np.stack([mask_for(self.groups, count, kind, seed=self.protocol["masks"]["seed"],
                                  sample_id=identifier) for identifier in ids])

    @torch.inference_mode()
    def encode(self, cubes, missing, grid, recovery):
        clips = torch.cat([video_input(cube, self.indices, mask, self.tubelet, self.axis, self.vision,
                                       interpolate=recovery == "pixel")
                           for cube, mask in zip(cubes, missing)]).cuda()
        model = self.get_model()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model(clips)
        side = self.vision["image_size"] // model.patch_size
        pooled = grid_pool(raw, self.groups, side, grid).half().cpu().numpy()
        if recovery == "none":
            pooled[missing] = 0
        if not np.isfinite(pooled).all():
            raise ValueError("Nonfinite values in pooled token cache")
        return pooled

    def extract(self, split, cubes, ids, kind, count, recovery, grid=2):
        require_partition(split)
        source = self.encoder_config["upstream"]
        spec = {"schema": 2, "split": split, "dataset_sha256": self.dataset_sha,
                "repo_sha": source["revision"], "weights": source["checkpoint_sha256"],
                "entry_point": source["entry_point"], "axis": self.axis, "grid_size": grid,
                "indices": self.indices.tolist(), "tubelet": self.tubelet, "precision": "bf16",
                "dtype": "float16", "image_size": self.vision["image_size"],
                "normalize": self.vision["normalization"], "mask_seed": self.protocol["masks"]["seed"],
                "mask_kind": kind, "missing_groups": count, "recovery": recovery}
        serialized = json.dumps(spec, sort_keys=True)
        key = hashlib.sha256(serialized.encode()).hexdigest()[:20]
        directory = Path("artifacts/cache_v2") / f"grid-{key}"
        directory.mkdir(parents=True, exist_ok=True)
        masks = self.condition_masks(ids, kind, count)
        start, encoded, largest_clock_gap = perf_counter(), 0, 0.
        shard_size = 64
        shards = []
        for left in range(0, len(ids), shard_size):
            right = min(len(ids), left + shard_size)
            path = directory / f"{left:05d}-{right:05d}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as archived:
                    if (archived["spec"].item() != serialized or not np.array_equal(ids[left:right], archived["ids"])
                            or archived["features"].shape != (right-left, self.groups, grid**2, 768)):
                        raise ValueError(f"Invalid spatial cache shard {path}")
                shards.append(path)
                continue
            batch = []
            for begin in range(left, right, 4):
                end = min(right, begin + 4)
                axis_start, wall_start = perf_counter(), time()
                batch.append(self.encode(cubes[begin:end], masks[begin:end], grid, recovery))
                largest_clock_gap = max(largest_clock_gap, abs((time() - wall_start) - (perf_counter() - axis_start)))
            partial = path.with_suffix(".partial")
            with partial.open("wb") as stream:
                np.savez(stream, ids=ids[left:right], features=np.concatenate(batch),
                         missing=masks[left:right], spec=serialized)
            partial.replace(path)
            shards.append(path)
            encoded += right - left
            print(f"R0 {split} {kind}/{count} {recovery} grid={grid}: {right}/{len(ids)}", flush=True)
        metadata = {"spec": spec, "rows": len(ids), "new_rows": encoded, "wall_seconds": perf_counter()-start,
                    "clock_delta_seconds_max": largest_clock_gap, "suspected_suspend": largest_clock_gap >= 5,
                    "bytes": sum(p.stat().st_size for p in shards), "shards": [
                        {"path": str(p), "sha256": digest(p)} for p in shards]}
        write_json(directory / "manifest.json", metadata)
        return metadata


def preflight(protocol, settings):
    cache = GridCache(protocol, settings)
    data, _, ids = partition(protocol, "train")
    checks = []
    for count in (0, 2, 4):
        conditions = cache.condition_masks(ids[:4], "central", count)
        new = cache.encode(data[:4], conditions, 2, "none")
        old, provenance = v1_cache("train", count, cache.dataset_sha)
        comparison = grid_equivalence(new, old[:4], observed=~conditions)
        checks.append({"central_missing_groups": count, "crops": 4,
                       "v1_reference": provenance["path"], **comparison})
    mask = cache.condition_masks(ids[:4], "central", 2)
    altered = data[:4].copy()
    for i, missing in enumerate(mask):
        np.moveaxis(altered[i], cache.axis, 0)[cache.indices[np.repeat(missing, cache.tubelet)]] ^= 255
    difference = np.abs(cache.encode(data[:4], mask, 2, "none").astype(np.float32)
                        - cache.encode(altered, mask, 2, "none").astype(np.float32))
    result = {"comparison": checks, "hidden_voxel_max_abs_difference": float(difference.max()),
              "peak_allocated_bytes": int(torch.cuda.max_memory_allocated())}
    write_json(Path("reports/v2/cache_preflight.json"), result)
    if difference.max() != 0 or any(row["max_ulps"] > row["tolerance_ulps"] for row in checks):
        raise ValueError(f"Phase 2 cache acceptance failed: {result}")
    return result
