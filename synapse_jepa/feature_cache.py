"""Resumable per-condition caches of frozen, ordered depth-group embeddings."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from .data import digest, sample_id
from .masks import depth_mask, frame_indices
from .vjepa_smoke import load_encoder, video_input


class FrozenCache:
    def __init__(self, plan, protocol, dataset_sha):
        self.config = yaml.safe_load(Path(plan["backbone"]).read_text(encoding="utf-8"))
        self.axis = protocol["sampling"]["axis"]
        self.frames = protocol["sampling"]["frames"]
        self.tubelet = protocol["sampling"]["tubelet"]
        self.depth = protocol["dataset"]["shape"][self.axis]
        self.indices = frame_indices(self.depth, self.frames)
        self.groups = self.frames // self.tubelet
        if self.frames % self.tubelet:
            raise ValueError("Every frame must belong to a complete tubelet")
        self.batch_size = plan["extraction"]["batch_size"]
        self.shard_rows = plan["extraction"]["flush_rows"]
        self.mask_seed = protocol["masks"]["seed"]
        self.precision = plan["extraction"]["precision"]
        self.dataset_sha = dataset_sha
        self.backbone_mode = plan.get("backbone_mode", "pretrained")
        self.settings = self.config["experiment"].copy()
        if "image_size" in plan["extraction"]:
            self.settings["image_size"] = plan["extraction"]["image_size"]
        self.model = None
        self.files = []
        self.resources = []

    def model_for_extraction(self):
        if self.model is None:
            upstream = self.config["upstream"]
            if self.backbone_mode == "pretrained" and digest(Path(upstream["checkpoint"])) != upstream["checkpoint_sha256"]:
                raise ValueError("Checkpoint SHA-256 does not match configured lineage")
            self.model = load_encoder(upstream, random_init=self.backbone_mode == "random")
            if self.model.tubelet_size != self.tubelet:
                raise ValueError("Cache tubelet and encoder tubelet differ")
        return self.model

    def mask(self, split, rows, kind, count):
        return np.stack([
            depth_mask(self.groups, count, kind, seed=self.mask_seed, sample_id=sample_id(split, row, self.depth))
            for row in rows
        ])

    def get(self, split, cubes, rows, kind, count, *, recovery="none", order="ordered"):
        missing = self.mask(split, rows, kind, count)
        upstream = self.config["upstream"]
        spec = {
            "schema": 1, "split": split, "dataset_sha256": self.dataset_sha,
            "repo_sha": upstream["revision"], "entry_point": upstream["entry_point"],
            "weights": upstream["checkpoint_sha256"] if self.backbone_mode == "pretrained" else "random-init-2027",
            "axis": self.axis, "indices": self.indices.tolist(), "tubelet": self.tubelet,
            "image_size": self.settings["image_size"], "normalize": self.settings["normalization"],
            "precision": self.precision, "dtype": "float16", "mask_seed": self.mask_seed,
            "mask_kind": kind, "missing_groups": count, "recovery": recovery, "order": order,
        }
        payload = json.dumps(spec, sort_keys=True)
        key = hashlib.sha256(payload.encode()).hexdigest()[:20]
        directory = Path("artifacts/cache") / f"depth-{key}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "features.npz"
        row_to_features = {}
        if path.exists():
            with np.load(path, allow_pickle=False) as cache:
                if cache["spec"].item() != payload or cache["features"].shape != (len(cache["rows"]), self.groups, upstream.get("embed_dim", 768)):
                    raise ValueError(f"Invalid feature cache at {path}")
                if not np.isfinite(cache["features"]).all():
                    raise ValueError(f"Nonfinite cached features at {path}")
                row_to_features.update(zip(cache["rows"].tolist(), cache["features"]))
        needed = [index for index, row in enumerate(rows) if int(row) not in row_to_features]
        if needed:
            start = perf_counter()
            model = self.model_for_extraction()
            torch.cuda.reset_peak_memory_stats()
            passes = []
            for position in range(0, len(needed), self.batch_size):
                batch = needed[position:position + self.batch_size]
                settings = self.settings
                clips = torch.cat([
                    video_input(cubes[i], self.indices, missing[i], self.tubelet, self.axis, settings,
                                interpolate=recovery == "pixel", reverse_observed=order == "input-reverse")
                    for i in batch
                ]).cuda()
                torch.cuda.synchronize()
                before = perf_counter()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                             enabled=self.precision == "bf16"):
                    raw = model(clips)
                torch.cuda.synchronize()
                passes.append((perf_counter() - before) / len(batch))
                with torch.inference_mode():
                    grid_side = clips.shape[-1] // model.patch_size
                    expected = (len(batch), self.groups * grid_side**2, model.embed_dim)
                    if raw.shape != expected:
                        raise ValueError(f"Expected {expected}, got {raw.shape}")
                    pooled = raw.reshape(len(batch), self.groups, grid_side**2, model.embed_dim).float().mean(2)
                    result = pooled.to(dtype=torch.float16, device="cpu").numpy()
                if not np.isfinite(result).all():
                    raise ValueError("Nonfinite pooled features")
                if recovery == "none":
                    result[missing[batch]] = 0
                row_to_features.update((int(rows[i]), embedding) for i, embedding in zip(batch, result))
                done = position + len(batch)
                if done == len(needed) or done // self.shard_rows != position // self.shard_rows:
                    stored_rows = np.array(sorted(row_to_features))
                    embeddings = np.stack([row_to_features[int(i)] for i in stored_rows])
                    temporary = directory / "features.npz.partial"
                    with temporary.open("wb") as stream:
                        np.savez(stream, rows=stored_rows, features=embeddings, spec=payload)
                    temporary.replace(path)
                    print(f"Encoded {split} {kind} {count}/{self.groups} {recovery}: {done}/{len(needed)}",
                          flush=True)
            self.resources.append({
                "path": str(path), "rows_encoded": len(needed), "wall_seconds": perf_counter() - start,
                "forward_seconds_per_cube_p50": float(np.percentile(passes, 50)),
                "forward_seconds_per_cube_p95": float(np.percentile(passes, 95)),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            })
        features = np.stack([row_to_features[int(row)] for row in rows])
        subset_digest = hashlib.sha256()
        subset_digest.update(np.asarray(rows, dtype="<i8").tobytes())
        subset_digest.update(np.ascontiguousarray(features, dtype="<f2").tobytes())
        subset_digest.update(missing.tobytes())
        self.files.append({"path": str(path), "sha256": digest(path), "bytes": path.stat().st_size,
                           "subset_sha256": subset_digest.hexdigest(), "spec": spec,
                           "requested_rows": len(rows)})
        return torch.from_numpy(features).float(), torch.from_numpy(missing)