# Synapse-JEPA

How much does a missing section of a 3D microscope image affect synapse classification? This project compares complete images, images with gaps and several ways to estimate the missing information using frozen V-JEPA 2.1 features.

[Dataset card](reports/review1/dataset_card.md) · [Original results](reports/sequence/REPORT.md) · [Pilot data](reports/v2/pilot3) · [Windows setup](SETUP.md)

## Findings

The original test used 352 SynapseMNIST3D images with the middle quarter of the sampled slices missing. Learned feature recovery scored **0.755 AUROC** versus **0.788** with the remaining slices alone. The paired difference was −3.31 points (95% interval −5.10 to −1.47). The original hypothesis was rejected.

The exploratory pilot used three preset development splits and 843 out-of-fold predictions. With gap training, copying the nearest group gained 1.01 points. With training on complete images alone, it lost 0.66 points. Supplying the true missing features gained 1.26 and 1.61 points respectively, below the 3-point threshold. Only the central 25% gap had matching features for these comparisons. The full decision remains open.

![Recovery comparison](reports/review1/Recovery_comparison.png)

## Repository map

| Path | Contents |
| --- | --- |
| [synapse_jepa](synapse_jepa) | Data preparation, model adapters, training and scoring |
| [configs](configs) | Dataset, model and experiment settings |
| [notebooks](notebooks) | Dataset audit and feature extraction notebooks |
| [scripts](scripts) | Analysis, plots and report generation |
| [research](research) | Literature, evaluation rules and original held-out lock |
| [reports/archive](reports/archive) | Training histories, Phase 2 CSVs and audit images |
| [reports/v2](reports/v2) | Development results, predictions and progress files |
| [reports/review1](reports/review1) | Research figures and [Mermaid workflow](reports/review1/D2_Data_Preparation.mmd) |
| [logs](logs) | Research progress and timing notes |
| [tests](tests) | Existing project checks |

## Getting started

1. Open the original report above to review the results without installing anything.
2. For the code, follow [SETUP.md](SETUP.md) from the repository root. The package lock targets Python 3.13 on Windows with CUDA 13.0. The original environment, raw dataset, third-party code, weights and large caches are local dependencies.
3. To regenerate the two research charts from the included CSVs, run the following after installing dependencies.

~~~powershell
.\.venv\Scripts\python.exe scripts/plot_pilot.py
~~~

## Phase 2 development

Read the [protocol](research/protocol_v2.md) and [pilot scope](reports/v2/pilot3/PLAN.md). R1 requires archived Phase 1 runs, predictor checkpoints and feature caches. The saved R1 comparison is included. Recreating the original run folders requires the earlier training steps. Keep evaluation data locked.

Use a separate working copy for new experiments. The runners resume from progress files. Before a fresh pilot, move the included reports/v2/pilot3 folder to a backup location outside the run directory. Run each stage only after the previous stage succeeds.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m synapse_jepa.v2.sequence dry-run
& $python -m synapse_jepa.v2.sequence folds
& $python -m synapse_jepa.v2.sequence r0 --batch 1
& $python -m synapse_jepa.v2.sequence r0 --batch 2
& $python -m synapse_jepa.v2.sequence r0 --batch 3
& $python -m synapse_jepa.v2.sequence r2 --pilot3
& $python -m synapse_jepa.v2.sequence r4 --pilot3
& $python -m synapse_jepa.v2.sequence r5 --pilot3
& $python -m synapse_jepa.v2.sequence r6 --pilot3
& $python -m synapse_jepa.v2.sequence r7 --pilot3
~~~

R3 comparisons, broader 4×4 feature coverage and two repeats of five-fold evaluation are pending. Use [the corrected depth plot](reports/review1/Depth_position.png) for the pilot. The original R5 plot shifted group labels by one position.

## Sources

[MedMNIST v2](https://medmnist.com/v2) · [Dataset release](https://zenodo.org/records/10519652) · [Meta V-JEPA](https://github.com/facebookresearch/vjepa2)

SynapseMNIST3D is distributed under CC BY 4.0 by Yang et al. The crops come from one annotated neuron. The simulated gaps describe ordered image planes and the physical acquisition axis remains unverified.
