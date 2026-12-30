"""Finalize the campaign report after independent verification."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synapse_jepa.report_sequence import make_report, OUT, TITLES


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def percentages(rows, key):
    return mean(float(r[key]) for r in rows)


def finalize():
    verified = read(OUT / "verification.json")
    if verified["locked_runs"] != 24 or len(verified["optional_pilots"]) != 3 or len(verified["sensitivity_pilots"]) != 8 or verified["noise_sensitivity"]["metrics_recomputed"] != 18:
        raise ValueError("Complete prediction verification is required before finalizing")
    report = make_report()
    frozen_path = Path("research/heldout_lock.json")
    frozen = read(frozen_path)
    trial = Path("artifacts/runs") / f"heldout-{hashlib.sha256(frozen_path.read_bytes()).hexdigest()[:12]}"
    effect = read(trial / "primary_effect.json")
    timing = read(trial / "complete.json")
    rows_path = OUT / "all_validation_and_test_metrics.csv"
    rows = table(rows_path)
    variants = {(run["method"], str(run["seed"])): run["variant"] for run in frozen["runs"]}
    for row in rows:
        if row["stage"] == "heldout":
            row["variant"] = variants[row["experiment"], row["seed"]]
    with rows_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lo, hi = effect["delta_ci_95"]
    parts = [
        "## Executive summary", "",
        "The campaign ran E0–E10 sequentially. E0–E7 used three seeds on the full benchmark "
        "with one checkpoint lock before held-out evaluation. E8–E10 were exploratory "
        "validation pilots with 96 training and 96 validation crops each.", "",
        f"At the primary 25% central gap, learned latent recovery (E6) changed AUROC by "
        f"**{100*effect['delta_auroc']:+.2f} percentage points** versus the observed-only probe (E3). "
        f"The paired 95% interval was {100*lo:+.2f} to {100*hi:+.2f} points on "
        f"{effect['paired_n']} held-out crops. E6 was lower in every seed, with the largest "
        "decrease in seed 37. The prespecified improvement criterion was unmet.", "",
        "| Method | 25% gap AUROC | Balanced accuracy |",
        "|---|---:|---:|",
    ]
    intended_probes = {"E0": "observed_logistic", "E1": "cnn", **{f"E{i}": "attentive" for i in range(3, 8)}}
    for method, probe in intended_probes.items():
        selected = [r for r in rows if r["stage"] == "heldout" and r["experiment"] == method
                    and r["probe"] == probe and r["gap_type"] == "central" and float(r["missing_fraction"]) == .25]
        parts.append(f"| {method} {TITLES[method]} | {percentages(selected, 'auroc'):.3f} | "
                     f"{percentages(selected, 'balanced_accuracy'):.3f} |")
    latent = [r for r in table(OUT / "latent_heldout.csv")
              if r["gap_type"] == "central" and int(r["missing_groups"]) == 2]
    fixed = percentages([r for r in latent if r["method"] == "E5"], "mean_cosine_distance")
    learned = percentages([r for r in latent if r["method"] == "E6"], "mean_cosine_distance")
    parts += [
        "", f"Offline latent cosine distance was {learned:.4f} for E6 and {fixed:.4f} for E5 "
        "at the central 25% gap. E6 reproduced the clean encoder representation more closely, "
        "while its classification AUROC was lower.", "",
        "## Alternate held-out masks", "",
        "E3, E5 and E6 used the centrally trained checkpoints at fixed off-center, random interior "
        "and scattered gaps. Every condition used the same crop IDs and matched group counts.", "",
        "| Mask | Withheld depth | E3 AUROC | E5 AUROC | E6 AUROC |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind in ("offcenter", "interior", "scattered"):
        for fraction in (.25, .5):
            values = [percentages([r for r in rows if r["stage"] == "heldout" and r["experiment"] == method
                                   and r["gap_type"] == kind and float(r["missing_fraction"]) == fraction], "auroc")
                      for method in ("E3", "E5", "E6")]
            parts.append(f"| {kind} | {fraction:.0%} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} |")
    parts += ["", "## Exploratory validation arms", "",
              "| Arm | E3 AUROC | E6 AUROC |", "|---|---:|---:|"]
    for arm in ("core", "8-frame", "64-cube", "256px", "224px"):
        values = []
        for method in ("E3", "E6"):
            selected = [r for r in rows if r["stage"] == "pilot" and r["study_arm"] == arm
                        and r["experiment"] == method and float(r["missing_fraction"]) == .25]
            values.append(percentages(selected, "auroc"))
        parts.append(f"| {arm} | {values[0]:.3f} | {values[1]:.3f} |")
    parts += [
        "", "The 64³ source uses a different crop preparation and is a separate sensitivity arm. "
        "E7 reverses contextual tokens after encoding for the order pilot. The held-out E7 variant "
        "removes predictor positions, while retaining the encoder and probe positional information.", "",
        "| Method | 25% validation AUROC |", "|---|---:|",
    ]
    for method in ("E8", "E9", "E10"):
        selected = [r for r in rows if r["stage"] == "pilot" and r["experiment"] == method
                    and float(r["missing_fraction"]) == .25]
        parts.append(f"| {method} {TITLES[method]} | {percentages(selected, 'auroc'):.3f} |")
    parts += [
        "", "E9 uses the official V-JEPA 2.0 ViT-L at 256 px. E10 adapts the final two attention "
        "blocks with rank 4 for a three-epoch pilot. Independently annotated real-corruption and "
        "topology datasets require separate experimental protocols.", "",
        "## Observed-plane noise sensitivity", "",
        "| Method | Central 25% gap AUROC | Same gap plus noise AUROC |",
        "|---|---:|---:|",
    ]
    noise_run = Path(verified["noise_sensitivity"]["run"])
    noise = read(noise_run / "metrics.json")
    for method in ("E3", "E5", "E6"):
        values = [percentages([r for r in noise if r["experiment"] == method and r["gap_type"] == kind],
                              "auroc") for kind in ("central", "central_observed_noise")]
        parts.append(f"| {method} | {values[0]:.3f} | {values[1]:.3f} |")
    sigma = read(noise_run / "environment.json")["training_derived_pixel_sigma"]
    parts += ["", f"Gaussian noise (σ={sigma:.2f} uint8 intensity units) was added to observed sampled "
              "planes only. The 96 validation crops were evaluated with locked weights.", "",
        "## Evidence and verification", "",
        f"The independent verifier recomputed {verified['full_validation_and_train_metric_rows_checked']} "
        f"train/validation and {verified['held_out_metric_rows_checked']} held-out AUROCs and recovered "
        "the paired interval from the saved probabilities. It also checked official IDs, checkpoint "
        f"hashes and each exploratory arm. The held-out session took {timing['wall_seconds']/60:.1f} minutes.", "",
        "- [Verification record](verification.json)",
        "- [Per-condition metrics](all_validation_and_test_metrics.csv)",
        "- [Measured resources](resources.csv)",
        "- [Held-out latent diagnostics](latent_heldout.csv)",
        "- [Paired effect plot](heldout_primary_effect.png)",
        "- [Gap robustness plot](heldout_robustness.png)",
        "- [Descriptive ROC and precision–recall curves](heldout_primary_curves.png)",
        "",
    ]
    main = report.read_text(encoding="utf-8")
    start = main.index("## Experiment status")
    title = main[:start]
    detail = main[start:]
    if "## Locked official held-out matrix" in detail:
        left, right = detail.split("## Locked official held-out matrix", 1)
        detail = left + "## Locked official held-out matrix" + right.replace(
            "| E7 | attentive / positioned |", "| E7 | attentive / no position |"
        )
    report.write_text(title + "\n".join(parts) + "\n" + detail, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    finalize()