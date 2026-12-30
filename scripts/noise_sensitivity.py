"""Apply a prespecified modest noise perturbation to observed validation planes."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synapse_jepa.baseline import metrics
from synapse_jepa.data import verify_protocol_dataset, sample_id, digest
from synapse_jepa.experiment_io import read_configs, read_partitions, write_csv, write_json
from synapse_jepa.feature_cache import FrozenCache
from synapse_jepa.frozen_experiment import probe_scores
from synapse_jepa.latent import DepthPredictor, recover
from synapse_jepa.probes import AttentionProbe, recover_linear


def calculate():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/noise_sensitivity.yaml"))
    args = parser.parse_args()
    start = perf_counter()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    plan, protocol = read_configs(Path(settings["campaign"]))
    axis = protocol["sampling"]["axis"]
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    version = verify_protocol_dataset(protocol)
    data = read_partitions(protocol, plan["seed"], limit=plan["frozen_pilot_rows_per_split"])
    crops, labels, rows = data["val"]
    sigma = float(data["train"][0].std() * settings["scale_of_training_std"])
    lock = json.loads(Path("research/heldout_lock.json").read_text(encoding="utf-8"))
    if lock["dataset_sha256"] != version or lock["config_sha256"] != digest(Path(settings["campaign"])):
        raise ValueError("Noise sensitivity requires the same dataset and plan as the locked checkpoints")
    cache = FrozenCache(plan, protocol, version)
    count = plan["primary_missing_groups"]
    missing = cache.mask("val", rows, "central", count)
    noisy = crops.copy()
    for i, row in enumerate(rows):
        rng = np.random.default_rng([settings["noise_seed"], int(row)])
        frames = cache.indices[~np.repeat(missing[i], cache.tubelet)]
        view = np.moveaxis(noisy[i], axis, 0)
        selected = view[frames]
        view[frames] = np.rint(np.clip(selected.astype(np.float32) + rng.normal(0, sigma, selected.shape),
                                       0, 255)).astype(np.uint8)
    derived = hashlib.sha256()
    derived.update(version.encode())
    derived.update(np.asarray(rows, dtype="<i8").tobytes())
    derived.update(noisy.tobytes())
    separate_cache = FrozenCache(plan, protocol, derived.hexdigest())
    original_start = perf_counter()
    raw, flags = cache.get("val", crops, rows, "central", count)
    noisy_raw, noisy_flags = separate_cache.get("val", noisy, rows, "central", count)
    if not torch.equal(flags, noisy_flags):
        raise ValueError("Noise and unperturbed conditions must share masks")
    torch.cuda.empty_cache()
    observed = F.normalize(raw.cuda(), dim=-1)
    perturbation = F.normalize(noisy_raw.cuda(), dim=-1)
    masks = flags.cuda()
    directory = Path("artifacts/runs") / f"noise-sensitivity-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    directory.mkdir(parents=True)
    (directory / "config.yaml").write_bytes(args.config.read_bytes())
    write_json(directory / "environment.json", {
        "stage": "noise", "study_arm": "observed-noise", "config_sha256": digest(args.config),
        "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "source_dataset_sha256": version, "noisy_crops_sha256": derived.hexdigest(),
        "training_derived_pixel_sigma": sigma, "noise_seed": settings["noise_seed"],
        "cohort": "fixed 96-crop validation pilot subset", "mask_groups": count,
    })
    write_json(directory / "cache_files.json", cache.files + separate_cache.files)
    threshold = plan["classification_threshold"]
    batch = plan["training"]["batch_size"]
    predictor_settings = plan["predictor"]
    summary, predictions = [], []
    for entry in lock["runs"]:
        method = entry["method"]
        if method not in ("E3", "E5", "E6"):
            continue
        run_dir = Path(entry["run"])
        for name, expected in entry["checkpoint_sha256"].items():
            if digest(run_dir / name) != expected:
                raise ValueError("Validation checkpoint changed since the benchmark lock")
        head = AttentionProbe(observed.shape[2], cache.groups, plan["probe_width"]).cuda()
        head.load_state_dict(torch.load(run_dir / "attentive-best.pt", weights_only=True))
        predictor = None
        if method == "E6":
            p = predictor_settings
            predictor = DepthPredictor(observed.shape[2], cache.groups, p["width"], p["layers"],
                                       p["heads"], p["ff_dim"], p["dropout"]).cuda()
            predictor.load_state_dict(torch.load(run_dir / "predictor-best.pt", weights_only=True))
        for condition, features in (("central", observed), ("central_observed_noise", perturbation)):
            if method == "E5":
                features = recover_linear(features, masks)
            elif predictor is not None:
                features = recover(predictor, features, masks, batch, "positioned")
            visible = ~masks if method == "E3" else torch.ones_like(masks)
            predictions_by_crop = probe_scores(head, features, masks, visible, batch)
            common = {"experiment": method, "probe": "attentive", "seed": entry["seed"],
                      "split": "val", "gap_type": condition, "missing_groups": count,
                      "missing_fraction": count / cache.groups}
            summary.append({**common, **metrics(labels, predictions_by_crop, threshold)})
            predictions.extend({**common, "sample_id": sample_id("val", row), "true_label": label,
                                "p_excitatory": score, "prediction": int(score >= threshold)}
                               for row, label, score in zip(rows, labels, predictions_by_crop))
    write_csv(directory / "predictions.csv", predictions)
    write_json(directory / "metrics.json", summary)
    write_json(directory / "resources.json", {
        "wall_seconds": perf_counter() - start,
        "inference_and_extraction_wall_seconds": perf_counter() - original_start,
        "feature_extraction": separate_cache.resources,
    })
    print(f"Noise sensitivity results: {directory}")


if __name__ == "__main__":
    calculate()