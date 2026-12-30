"""Smoke-test a pinned, frozen V-JEPA 2.1 encoder on one training crop."""

from datetime import datetime, timezone
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from .data import DATA_FILE, digest, sample_id, verify
from .environment import environment
from .masks import depth_mask, frame_indices, interpolate_frames, masked_frames


def load_encoder(upstream, *, random_init=False):
    repo = Path(upstream["repo"]).resolve()
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       text=True).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--", "*.py"], text=True
    ).strip()
    if revision != upstream["revision"] or changes:
        raise ValueError("Expected pinned upstream with an unmodified Python source tree")
    sys.path.insert(0, str(repo))
    try:
        backbones = import_module("src.hub.backbones")
        # The pinned Hub source defaults to a localhost checkpoint URL.
        # Build without network access and load the separately fetched official weights.
        with torch.random.fork_rng(devices=[]):
            if random_init:
                torch.random.default_generator.manual_seed(2027)
            encoder, predictor = getattr(backbones, upstream["entry_point"])(pretrained=False)
        del predictor
    finally:
        sys.path.remove(str(repo))

    if random_init:
        return encoder.eval().requires_grad_(False).to("cuda")
    state = torch.load(upstream["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    weights = {key.removeprefix("module.").removeprefix("backbone."): value
               for key, value in state[upstream.get("checkpoint_key", "ema_encoder")].items()}
    # V-JEPA 2 checkpoints may carry an unused absolute positional embedding.
    if not hasattr(encoder, "pos_embed") or encoder.pos_embed is None:
        weights.pop("pos_embed", None)
    encoder.load_state_dict(weights, strict=True, assign=True)
    return encoder.eval().requires_grad_(False).to("cuda")


def video_input(cube, indices, missing, tubelet, axis, settings, *, interpolate=False,
                reverse_observed=False):
    observed, frame_mask = masked_frames(cube, indices, missing, tubelet, axis)
    if reverse_observed:
        observed[~frame_mask] = observed[~frame_mask][::-1]
    if interpolate:
        observed = interpolate_frames(observed, frame_mask, indices)
    images = torch.from_numpy(observed[:, None])
    resized = F.interpolate(images, size=(settings["image_size"],) * 2,
                            mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(settings["normalization"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(settings["normalization"]["std"]).view(1, 3, 1, 1)
    normalized = (resized - mean) / std
    if not interpolate:
        normalized[frame_mask] = 0
    return normalized.permute(1, 0, 2, 3).unsqueeze(0).contiguous()


@torch.inference_mode()
def check_patch_order(encoder):
    patch = encoder.patch_size
    tubelet = encoder.tubelet_size
    grid_input = torch.rand((1, 3, 3 * tubelet, 2 * patch, 3 * patch), device="cuda")
    projected = encoder.patch_embed.proj(grid_input)
    tokens = encoder.patch_embed(grid_input)
    if projected.shape[2:] != (3, 2, 3):
        raise ValueError(f"Unexpected patch projection shape: {projected.shape}")
    for depth in range(3):
        for row in range(2):
            for column in range(3):
                index = (depth * 2 + row) * 3 + column
                torch.testing.assert_close(tokens[:, index], projected[:, :, depth, row, column])
    attention = encoder.blocks[0].attn
    ids = torch.arange(18, device="cuda")
    depth, row, column = attention.separate_positions(ids, 2, 3)
    torch.testing.assert_close(depth, (ids // 6).float())
    torch.testing.assert_close(row, (ids % 6 // 3).float())
    torch.testing.assert_close(column, (ids % 3).float())
    return {"projection_grid": [3, 2, 3], "flattening": "depth, row, column",
            "all_18_patch_coordinates_verified": True, "rope_coordinates_verified": True}


@torch.inference_mode()
def encode(encoder, clip, mode):
    batch, channels, frames, height, width = clip.shape
    if channels != 3 or frames % encoder.tubelet_size:
        raise ValueError(f"Malformed input clip: {clip.shape}")
    groups = frames // encoder.tubelet_size
    rows, columns = height // encoder.patch_size, width // encoder.patch_size
    source = clip.to("cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode == "bf16"):
        dense = encoder(source)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    expected = (batch, groups * rows * columns, encoder.embed_dim)
    if not isinstance(dense, torch.Tensor) or dense.shape != expected:
        raise ValueError(f"Unexpected encoder output; expected {expected}")
    if not torch.isfinite(dense).all().item():
        raise ValueError("Nonfinite encoder output")
    pooled = dense.reshape(batch, groups, rows, columns, encoder.embed_dim).float().mean((2, 3))
    return dense.cpu(), pooled.cpu(), {
        "input_shape": list(clip.shape),
        "dense_shape": list(dense.shape),
        "pooled_shape": list(pooled.shape),
        "spatial_patch_grid": [rows, columns],
        "output_dtype": str(dense.dtype),
        "forward_seconds": seconds,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
    }


def run_case(encoder, cube, protocol, settings, count, mode):
    axis = protocol["sampling"]["axis"]
    tubelet = encoder.tubelet_size
    indices = frame_indices(cube.shape[axis], count)
    groups = count // tubelet
    gap_count = int(groups * settings["central_gap_fraction"])
    if gap_count / groups != settings["central_gap_fraction"]:
        raise ValueError("Requested gap fraction does not align to whole tubelets")
    missing = depth_mask(groups, gap_count)
    clean_input = video_input(cube, indices, depth_mask(groups, 0), tubelet, axis, settings)
    masked_input = video_input(cube, indices, missing, tubelet, axis, settings)
    changed = cube.copy()
    withheld = indices[np.repeat(missing, tubelet)]
    np.moveaxis(changed, axis, 0)[withheld] ^= 255
    altered = video_input(changed, indices, missing, tubelet, axis, settings)
    torch.testing.assert_close(masked_input, altered, rtol=0, atol=0)
    clean_dense, clean, clean_stats = encode(encoder, clean_input, mode)
    masked_dense, masked, masked_stats = encode(encoder, masked_input, mode)
    altered_dense, altered_pooled, altered_stats = encode(encoder, altered, mode)
    torch.testing.assert_close(masked_dense, altered_dense, rtol=0, atol=1e-5)
    torch.testing.assert_close(masked, altered_pooled, rtol=0, atol=1e-5)
    observed = torch.from_numpy(~missing)
    clean_gap_delta = (clean[:, observed] - masked[:, observed]).abs().max().item()
    if clean_gap_delta == 0 or torch.equal(clean_dense, masked_dense):
        raise ValueError("The mask did not change encoder features")
    return {
        "frames": count, "mode": mode, "group_count": groups,
        "original_frame_indices": indices.tolist(),
        "masked_groups": np.flatnonzero(missing).tolist(),
        "withheld_original_indices": withheld.tolist(),
        "pass_stats": {"clean": clean_stats, "masked": masked_stats, "perturbed_hidden": altered_stats},
        "hidden_input_max_abs_delta": (masked_input - altered).abs().max().item(),
        "hidden_dense_max_abs_delta": (masked_dense - altered_dense).abs().max().item(),
        "hidden_observed_pooled_max_abs_delta": (masked[:, observed] -
                                                altered_pooled[:, observed]).abs().max().item(),
        "clean_vs_masked_observed_pooled_max_abs_delta": clean_gap_delta,
    }, clean, masked[:, observed]


def run(config_path):
    start = perf_counter()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    protocol_path = Path(config["protocol"])
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    settings = config["experiment"]
    upstream = config["upstream"]
    checkpoint = Path(upstream["checkpoint"])
    if checkpoint.stat().st_size != upstream["checkpoint_bytes"]:
        raise ValueError("Unexpected official checkpoint size")
    checksum = digest(checkpoint)
    if checksum != upstream["checkpoint_sha256"]:
        raise ValueError("Official checkpoint SHA-256 mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the local NVIDIA smoke run")

    project_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    config_hash = digest(config_path)
    folder = Path("artifacts/runs") / f"vjepa21-vitb-smoke-train-{config_hash[:8]}-{stamp}"
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_bytes(config_path.read_bytes())
    (folder / "protocol.yaml").write_bytes(protocol_path.read_bytes())
    dataset_sha = verify()
    with np.load(DATA_FILE, allow_pickle=False) as archive:
        # Access the training image array only. No class labels are needed.
        images = archive["train_images"]
        expected = (protocol["dataset"]["expected_counts"]["train"], *protocol["dataset"]["shape"])
        if images.shape != expected or images.dtype != np.uint8:
            raise ValueError("Unexpected training image shape or dtype")
        cube = images[settings["train_row"]]
    torch.manual_seed(settings["seed"])
    torch.set_num_threads(settings["cpu_threads"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = {
        **environment(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(), "project_git_sha": project_sha,
        "upstream_git_sha": upstream["revision"], "dataset_sha256": dataset_sha,
        "checkpoint_sha256": checksum, "checkpoint_url": upstream["checkpoint_url"],
        "checkpoint_state": "ema_encoder", "config_sha256": config_hash,
        "protocol_sha256": digest(protocol_path), "seed": settings["seed"], "tf32": False,
        "sample_id": sample_id("train", settings["train_row"]),
        "feature_selector": "encoder forward output, final normalized transformer layer",
    }
    save_json(folder / "environment.json", metadata)
    print(f"Loading {upstream['entry_point']} on {metadata['device']}", flush=True)
    encoder = load_encoder(upstream)
    if encoder.tubelet_size != protocol["sampling"]["tubelet"]:
        raise ValueError("Encoder tubelet size does not match the project protocol")
    report = {"sample_id": metadata["sample_id"], "cases": [],
              "frozen_parameters": sum(p.numel() for p in encoder.parameters() if not p.requires_grad),
              "trainable_parameters": sum(p.numel() for p in encoder.parameters() if p.requires_grad),
              "patch_order_check": check_patch_order(encoder)}
    references = {}
    for mode in settings["modes"]:
        if mode == "bf16" and not torch.cuda.is_bf16_supported():
            report["bf16_status"] = "unavailable on this GPU"
            continue
        for count in settings["frame_counts"]:
            print(f"Forward checks: {count} frames, {mode}", flush=True)
            item, clean, observed = run_case(encoder, cube, protocol, settings, count, mode)
            if mode == "fp32":
                references[count] = clean, observed
            else:
                fp32_clean, fp32_observed = references[count]
                item["bf16_vs_fp32_clean_pooled_cosine_min"] = F.cosine_similarity(
                    clean, fp32_clean, dim=-1).min().item()
                item["bf16_vs_fp32_observed_pooled_cosine_min"] = F.cosine_similarity(
                    observed, fp32_observed, dim=-1).min().item()
            report["cases"].append(item)
            save_json(folder / "smoke.json", report)
    save_json(folder / "resources.json", {"wall_seconds": perf_counter() - start})
    print(f"Run artifacts: {folder}", flush=True)
    return folder


def save_json(path, result):
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
