"""Build the experiment report from completed artifacts."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .experiment_io import write_csv

TITLES = {
    "E0": "Observed-intensity and texture baselines",
    "E1": "Compact supervised 3D CNN",
    "E2": "Frozen V-JEPA 2.1 clean features",
    "E3": "Frozen V-JEPA 2.1 observed-only features",
    "E4": "Raw-slice interpolation before encoding",
    "E5": "Fixed interpolation of observed latent vectors",
    "E6": "Learned depth-conditioned recovery",
    "E7": "Depth-order ablation",
    "E8": "Random-weight frozen ViT-B control",
    "E9": "Frozen V-JEPA 2.0 reference",
    "E10": "Low-rank attention adaptation",
}
OUT = Path("reports/sequence")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows_from_runs():
    bundles = {}
    for folder in sorted(Path("artifacts/runs").iterdir()):
        if not folder.is_dir() or not (folder / "metrics.json").exists():
            continue
        result = read(folder / "metrics.json")
        if not isinstance(result, list) or not result or "experiment" not in result[0]:
            continue
        metadata = read(folder / "environment.json") if (folder / "environment.json").exists() else {}
        if folder.name.startswith("heldout-"):
            if not (folder / "complete.json").exists():
                continue
            stage = "heldout"
            config = ""
        elif not (folder / "resources.json").exists():
            continue
        else:
            stage = metadata["stage"]
            config = metadata["config_sha256"]
        variant = metadata.get("variant", "positioned")
        arm = metadata.get("study_arm", "core")
        for row in result:
            if row["split"] not in ("val", "test"):
                continue
            probe = row.get("probe", "cnn")
            experiment = row["experiment"]
            key = (stage, experiment, variant, probe, row["seed"], row["gap_type"],
                   row["missing_fraction"], row["n"], config)
            bundles[key] = {
                "experiment": experiment, "variant": variant, "study_arm": arm, "probe": probe, "stage": stage,
                "split": row["split"], "seed": row["seed"], "gap_type": row["gap_type"],
                "missing_fraction": row["missing_fraction"], "cohort_n": row["n"],
                "auroc": row["auroc"], "balanced_accuracy": row["balanced_accuracy"],
                "average_precision": row["average_precision"], "macro_f1": row["macro_f1"],
                "brier": row["brier"], "ece": row.get("ece_10_equal_width"),
                "artifact_directory": str(folder), "config_hash": config,
            }
    return list(bundles.values())


def number(value, digits=3):
    return f"{value:.{digits}f}" if value is not None else "—"


def design_label(row):
    variant = row["variant"].replace("_", " ")
    if row["experiment"] == "E7":
        return f"{row['probe']} / {variant}"
    return row["probe"] if row["study_arm"] == "core" else f"{row['probe']} / {row['study_arm']}"


def resource_table(rows):
    resources, latent = [], []
    for path in sorted({row["artifact_directory"] for row in rows}):
        folder = Path(path)
        file = folder / "resources.json"
        if not file.exists():
            continue
        data = read(file)
        base = next(row for row in rows if row["artifact_directory"] == path)
        extract = data.get("feature_extraction", [])
        peak = [data.get("peak_allocated_bytes", 0), data.get("peak_probe_allocated_bytes", 0)]
        peak.extend(chunk["peak_allocated_bytes"] for chunk in extract)
        resources.append({"experiment": base["experiment"], "stage": base["stage"],
                          "study_arm": base["study_arm"], "seed": base["seed"],
                          "wall_seconds": data.get("wall_seconds"),
                          "feature_rows_encoded": sum(item["rows_encoded"] for item in extract),
                          "extraction_wall_seconds": sum(item["wall_seconds"] for item in extract),
                          "peak_allocated_mib": max(peak) / 2**20,
                          "artifact_directory": path})
        diagnostic = folder / "latent_diagnostics.csv"
        if diagnostic.exists():
            with diagnostic.open(newline="", encoding="utf-8") as stream:
                cases = defaultdict(list)
                for row in csv.DictReader(stream):
                    if row["split"] == "val":
                        cases[(row["gap_type"], row["missing_groups"])].append(row)
            for (kind, count), values in sorted(cases.items()):
                latent.append({
                    "experiment": base["experiment"], "stage": base["stage"], "variant": base["variant"],
                    "study_arm": base["study_arm"], "seed": base["seed"], "gap_type": kind,
                    "missing_groups": count, "cohort_n": len(values),
                    "cosine_distance": float(np.mean([float(r["missing_latent_cosine_distance"]) for r in values])),
                    "normalized_mse": float(np.mean([float(r["missing_latent_normalized_mse"]) for r in values])),
                    "artifact_directory": path,
                })
    if resources:
        write_csv(OUT / "resources.csv", resources)
    if latent:
        write_csv(OUT / "latent_validation.csv", latent)
    return latent


def make_report():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = rows_from_runs()
    if not rows:
        raise RuntimeError("No completed sequence experiments yet")
    write_csv(OUT / "all_validation_and_test_metrics.csv", rows)
    latent = resource_table(rows)
    lines = ["# D2 Synapse-JEPA experiment report", "",
             f"Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}.", "",
             "The task is binary inhibitory versus excitatory classification on SynapseMNIST3D. "
             "Corruption withholds ordered array-depth groups before encoding. The acquisition axis "
             "has not been confirmed, and all benchmark crops originate from one annotated neuron.", "",
             "## Experiment status", "",
             "| ID | Method | Completed stages |",
             "|---|---|---|"]
    for method, title in TITLES.items():
        statuses = sorted({row["stage"] for row in rows if row["experiment"] == method})
        if method == "E0":
            statuses = sorted(set(statuses + ["initial baseline"]))
        lines.append(f"| {method} | {title} | {', '.join(statuses) if statuses else 'Pending'} |")
    panels = (
        ("Stage-gated validation pilots", "pilot"),
        ("Full validation matrix", "final"),
        ("Locked official held-out matrix", "heldout"),
    )
    for title, stage in panels:
        selected = [row for row in rows if row["stage"] == stage]
        if not selected:
            continue
        grouped = defaultdict(list)
        for row in selected:
            if row["gap_type"] not in ("clean", "central"):
                continue
            key = (int(row["experiment"][1:]), design_label(row), row["cohort_n"],
                   row["missing_fraction"], row["config_hash"])
            grouped[key].append(row)
        lines += ["", f"## {title}", "",
                  "AUROC entries with multiple seeds are means with sample standard deviations. "
                  "Validation cohorts of different sizes should be compared separately.", "",
                  "| ID | Probe | n | Gap | Seeds | AUROC | Balanced accuracy | Average precision |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for (method, probe, n, fraction, _), samples in sorted(grouped.items()):
            seeds = len(samples)
            auroc = np.mean([r["auroc"] for r in samples])
            deviation = f" ± {np.std([r['auroc'] for r in samples], ddof=1):.3f}" if seeds > 1 else ""
            ba = float(np.mean([r["balanced_accuracy"] for r in samples]))
            ap = float(np.mean([r["average_precision"] for r in samples]))
            lines.append(f"| E{method} | {probe} | {n} | {fraction:.1%} | {seeds} | "
                         f"{auroc:.3f}{deviation} | {number(ba)} | {number(ap)} |")
    if latent:
        lines += ["", "## Validation latent diagnostics", "",
                  "The latent CSV reports missing-only cosine distance and normalized MSE against "
                  "the clean frozen encoder target. It measures embedding agreement.",
                  "", "| ID | Stage | Variant | n | 2-group cosine distance |",
                  "|---|---|---|---:|---:|"]
        for r in latent:
            if r["missing_groups"] == "2" and r["study_arm"] == "core":
                lines.append(f"| {r['experiment']} | {r['stage']} | {r['variant']} | "
                             f"{r['cohort_n']} | {r['cosine_distance']:.4f} |")
    heldout = sorted(Path("artifacts/runs").glob("heldout-*"))
    complete = [path for path in heldout if (path / "complete.json").exists()]
    if complete:
        result = complete[-1]
        effect = read(result / "primary_effect.json")
        low, high = effect["delta_ci_95"]
        lines += ["", "## Primary effect", "",
                  f"At a central 25% gap, E6 minus E3 AUROC was {effect['delta_auroc']*100:+.2f} "
                  f"percentage points (95% paired interval {low*100:+.2f} to {high*100:+.2f}, "
                  f"n={effect['paired_n']}). The interval is conditional on this benchmark and its sampling unit.",
                  f"The clean AUROC change was {effect['clean_delta_auroc']*100:+.2f} points. "
                  f"The gap delta was positive for {effect['positive_gap_delta_seed_count']} of "
                  f"{len(effect['per_seed'])} seeds. The prespecified aspirational target was "
                  f"{'met' if effect['aspirational_target_met'] else 'unmet'}.",
                  "", f"Held-out predictions and all prespecified corruption conditions are in `{result}`."]
        effect_plot(result)
    lines += ["", "## Reproduction", "",
              "The CSV links each result to its run directory. Each completed run records its config, "
              "environment, per-crop predictions and resources. The optional baselines use validation "
              "only. Resource measurements and cache reuse are summarized in resources.csv. "
              "The progress log gives artifact paths and scope for each sequential stage."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return OUT / "REPORT.md"


def effect_plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = read(folder / "metrics.json")
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, color in (("E3", "#315e9a"), ("E5", "#087f73"), ("E6", "#a14b1f"), ("E7", "#64408b")):
        rows = [r for r in result if r["experiment"] == method and r["probe"] == "attentive"
                and r["gap_type"] in ("clean", "central")]
        fractions = sorted({r["missing_fraction"] for r in rows})
        means = [np.mean([r["auroc"] for r in rows if r["missing_fraction"] == f]) for f in fractions]
        deviation = [np.std([r["auroc"] for r in rows if r["missing_fraction"] == f], ddof=1)
                     for f in fractions]
        ax.errorbar(np.array(fractions) * 100, means, yerr=deviation, label=method,
                    color=color, marker="o", capsize=3)
    ax.set(xlabel="Sampled depth withheld (%)", ylabel="Held-out AUROC", ylim=(0, 1),
           title="SynapseMNIST3D central gap robustness")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"heldout_robustness.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    print(make_report())