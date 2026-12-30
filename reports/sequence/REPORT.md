# D2 Synapse-JEPA experiment report

Updated 2026-12-19 05:08 UTC.

The task is binary inhibitory versus excitatory classification on SynapseMNIST3D. Corruption withholds ordered array-depth groups before encoding. The acquisition axis has not been confirmed, and all benchmark crops originate from one annotated neuron.

## Executive summary

The campaign ran E0–E10 sequentially. E0–E7 used three seeds on the full benchmark with one checkpoint lock before held-out evaluation. E8–E10 were exploratory validation pilots with 96 training and 96 validation crops each.

At the primary 25% central gap, learned latent recovery (E6) changed AUROC by **-3.31 percentage points** versus the observed-only probe (E3). The paired 95% interval was -5.10 to -1.47 points on 352 held-out crops. E6 was lower in every seed, with the largest decrease in seed 37. The prespecified improvement criterion was unmet.

| Method | 25% gap AUROC | Balanced accuracy |
|---|---:|---:|
| E0 Observed-intensity and texture baselines | 0.600 | 0.581 |
| E1 Compact supervised 3D CNN | 0.718 | 0.588 |
| E3 Frozen V-JEPA 2.1 observed-only features | 0.788 | 0.721 |
| E4 Raw-slice interpolation before encoding | 0.799 | 0.724 |
| E5 Fixed interpolation of observed latent vectors | 0.786 | 0.704 |
| E6 Learned depth-conditioned recovery | 0.755 | 0.643 |
| E7 Depth-order ablation | 0.756 | 0.645 |

Offline latent cosine distance was 0.0057 for E6 and 0.0176 for E5 at the central 25% gap. E6 reproduced the clean encoder representation more closely, while its classification AUROC was lower.

## Alternate held-out masks

E3, E5 and E6 used the centrally trained checkpoints at fixed off-center, random interior and scattered gaps. Every condition used the same crop IDs and matched group counts.

| Mask | Withheld depth | E3 AUROC | E5 AUROC | E6 AUROC |
|---|---:|---:|---:|---:|
| offcenter | 25% | 0.804 | 0.799 | 0.769 |
| offcenter | 50% | 0.761 | 0.761 | 0.726 |
| interior | 25% | 0.791 | 0.785 | 0.758 |
| interior | 50% | 0.780 | 0.780 | 0.752 |
| scattered | 25% | 0.801 | 0.798 | 0.765 |
| scattered | 50% | 0.768 | 0.770 | 0.748 |

## Exploratory validation arms

| Arm | E3 AUROC | E6 AUROC |
|---|---:|---:|
| core | 0.693 | 0.695 |
| 8-frame | 0.730 | 0.731 |
| 64-cube | 0.684 | 0.683 |
| 256px | 0.686 | 0.690 |
| 224px | 0.702 | 0.702 |

The 64³ source uses a different crop preparation and is a separate sensitivity arm. E7 reverses contextual tokens after encoding for the order pilot. The held-out E7 variant removes predictor positions, while retaining the encoder and probe positional information.

| Method | 25% validation AUROC |
|---|---:|
| E8 Random-weight frozen ViT-B control | 0.479 |
| E9 Frozen V-JEPA 2.0 reference | 0.639 |
| E10 Low-rank attention adaptation | 0.675 |

E9 uses the official V-JEPA 2.0 ViT-L at 256 px. E10 adapts the final two attention blocks with rank 4 for a three-epoch pilot. Independently annotated real-corruption and topology datasets require separate experimental protocols.

## Observed-plane noise sensitivity

| Method | Central 25% gap AUROC | Same gap plus noise AUROC |
|---|---:|---:|
| E3 | 0.761 | 0.758 |
| E5 | 0.754 | 0.753 |
| E6 | 0.730 | 0.731 |

Gaussian noise (σ=6.06 uint8 intensity units) was added to observed sampled planes only. The 96 validation crops were evaluated with locked weights.

## Evidence and verification

The independent verifier recomputed 228 train/validation and 168 held-out AUROCs and recovered the paired interval from the saved probabilities. It also checked official IDs, checkpoint hashes and each exploratory arm. The held-out session took 16.4 minutes.

- [Verification record](verification.json)
- [Per-condition metrics](all_validation_and_test_metrics.csv)
- [Measured resources](resources.csv)
- [Held-out latent diagnostics](latent_heldout.csv)
- [Paired effect plot](heldout_primary_effect.png)
- [Gap robustness plot](heldout_robustness.png)
- [Descriptive ROC and precision–recall curves](heldout_primary_curves.png)

## Experiment status

| ID | Method | Completed stages |
|---|---|---|
| E0 | Observed-intensity and texture baselines | final, heldout, initial baseline |
| E1 | Compact supervised 3D CNN | final, heldout, pilot, smoke |
| E2 | Frozen V-JEPA 2.1 clean features | final, heldout, pilot, smoke |
| E3 | Frozen V-JEPA 2.1 observed-only features | final, heldout, noise, pilot |
| E4 | Raw-slice interpolation before encoding | final, heldout, pilot |
| E5 | Fixed interpolation of observed latent vectors | final, heldout, noise, pilot |
| E6 | Learned depth-conditioned recovery | final, heldout, noise, pilot, smoke |
| E7 | Depth-order ablation | final, heldout, pilot |
| E8 | Random-weight frozen ViT-B control | pilot |
| E9 | Frozen V-JEPA 2.0 reference | pilot, smoke |
| E10 | Low-rank attention adaptation | pilot, smoke |

## Stage-gated validation pilots

AUROC entries with multiple seeds are means with sample standard deviations. Validation cohorts of different sizes should be compared separately.

| ID | Probe | n | Gap | Seeds | AUROC | Balanced accuracy | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|
| E1 | cnn | 177 | 0.0% | 1 | 0.701 | 0.508 | 0.846 |
| E1 | cnn | 177 | 12.5% | 1 | 0.699 | 0.508 | 0.846 |
| E1 | cnn | 177 | 25.0% | 1 | 0.699 | 0.493 | 0.841 |
| E1 | cnn | 177 | 50.0% | 1 | 0.708 | 0.527 | 0.859 |
| E2 | attentive | 96 | 0.0% | 1 | 0.684 | 0.500 | 0.825 |
| E2 | linear | 96 | 0.0% | 1 | 0.572 | 0.569 | 0.762 |
| E3 | attentive | 96 | 0.0% | 1 | 0.689 | 0.500 | 0.832 |
| E3 | attentive | 96 | 12.5% | 1 | 0.672 | 0.500 | 0.823 |
| E3 | attentive | 96 | 25.0% | 1 | 0.693 | 0.500 | 0.850 |
| E3 | attentive | 96 | 50.0% | 1 | 0.669 | 0.500 | 0.853 |
| E3 | attentive / 224px | 96 | 0.0% | 1 | 0.752 | 0.500 | 0.862 |
| E3 | attentive / 224px | 96 | 12.5% | 1 | 0.722 | 0.500 | 0.852 |
| E3 | attentive / 224px | 96 | 25.0% | 1 | 0.702 | 0.500 | 0.848 |
| E3 | attentive / 224px | 96 | 50.0% | 1 | 0.670 | 0.500 | 0.849 |
| E3 | attentive / 256px | 96 | 0.0% | 1 | 0.705 | 0.500 | 0.837 |
| E3 | attentive / 256px | 96 | 12.5% | 1 | 0.706 | 0.500 | 0.829 |
| E3 | attentive / 256px | 96 | 25.0% | 1 | 0.686 | 0.500 | 0.835 |
| E3 | attentive / 256px | 96 | 50.0% | 1 | 0.634 | 0.500 | 0.810 |
| E3 | attentive / 64-cube | 96 | 0.0% | 1 | 0.708 | 0.500 | 0.848 |
| E3 | attentive / 64-cube | 96 | 12.5% | 1 | 0.687 | 0.500 | 0.827 |
| E3 | attentive / 64-cube | 96 | 25.0% | 1 | 0.684 | 0.500 | 0.829 |
| E3 | attentive / 64-cube | 96 | 50.0% | 1 | 0.664 | 0.500 | 0.832 |
| E3 | attentive / 8-frame | 96 | 0.0% | 1 | 0.725 | 0.500 | 0.873 |
| E3 | attentive / 8-frame | 96 | 25.0% | 1 | 0.730 | 0.500 | 0.863 |
| E3 | attentive / 8-frame | 96 | 50.0% | 1 | 0.646 | 0.500 | 0.822 |
| E4 | attentive | 96 | 0.0% | 1 | 0.685 | 0.500 | 0.828 |
| E4 | attentive | 96 | 12.5% | 1 | 0.658 | 0.500 | 0.815 |
| E4 | attentive | 96 | 25.0% | 1 | 0.670 | 0.500 | 0.821 |
| E4 | attentive | 96 | 50.0% | 1 | 0.639 | 0.500 | 0.803 |
| E5 | attentive | 96 | 0.0% | 1 | 0.685 | 0.500 | 0.825 |
| E5 | attentive | 96 | 12.5% | 1 | 0.671 | 0.500 | 0.822 |
| E5 | attentive | 96 | 25.0% | 1 | 0.693 | 0.500 | 0.851 |
| E5 | attentive | 96 | 50.0% | 1 | 0.664 | 0.500 | 0.849 |
| E6 | attentive | 96 | 0.0% | 1 | 0.688 | 0.500 | 0.828 |
| E6 | attentive | 96 | 12.5% | 1 | 0.670 | 0.500 | 0.819 |
| E6 | attentive | 96 | 25.0% | 1 | 0.695 | 0.500 | 0.851 |
| E6 | attentive | 96 | 50.0% | 1 | 0.667 | 0.500 | 0.851 |
| E6 | attentive / 224px | 96 | 0.0% | 1 | 0.752 | 0.538 | 0.866 |
| E6 | attentive / 224px | 96 | 12.5% | 1 | 0.723 | 0.500 | 0.859 |
| E6 | attentive / 224px | 96 | 25.0% | 1 | 0.702 | 0.500 | 0.848 |
| E6 | attentive / 224px | 96 | 50.0% | 1 | 0.678 | 0.500 | 0.854 |
| E6 | attentive / 256px | 96 | 0.0% | 1 | 0.708 | 0.500 | 0.837 |
| E6 | attentive / 256px | 96 | 12.5% | 1 | 0.705 | 0.500 | 0.829 |
| E6 | attentive / 256px | 96 | 25.0% | 1 | 0.690 | 0.500 | 0.834 |
| E6 | attentive / 256px | 96 | 50.0% | 1 | 0.646 | 0.500 | 0.814 |
| E6 | attentive / 64-cube | 96 | 0.0% | 1 | 0.709 | 0.500 | 0.850 |
| E6 | attentive / 64-cube | 96 | 12.5% | 1 | 0.688 | 0.500 | 0.835 |
| E6 | attentive / 64-cube | 96 | 25.0% | 1 | 0.683 | 0.500 | 0.836 |
| E6 | attentive / 64-cube | 96 | 50.0% | 1 | 0.664 | 0.500 | 0.842 |
| E6 | attentive / 8-frame | 96 | 0.0% | 1 | 0.727 | 0.500 | 0.875 |
| E6 | attentive / 8-frame | 96 | 25.0% | 1 | 0.731 | 0.500 | 0.864 |
| E6 | attentive / 8-frame | 96 | 50.0% | 1 | 0.647 | 0.500 | 0.822 |
| E7 | attentive / no position | 96 | 0.0% | 1 | 0.688 | 0.500 | 0.828 |
| E7 | attentive / no position | 96 | 12.5% | 1 | 0.670 | 0.500 | 0.819 |
| E7 | attentive / no position | 96 | 25.0% | 1 | 0.695 | 0.500 | 0.851 |
| E7 | attentive / no position | 96 | 50.0% | 1 | 0.667 | 0.500 | 0.851 |
| E7 | attentive / reverse observed | 96 | 0.0% | 1 | 0.688 | 0.500 | 0.828 |
| E7 | attentive / reverse observed | 96 | 12.5% | 1 | 0.670 | 0.500 | 0.819 |
| E7 | attentive / reverse observed | 96 | 25.0% | 1 | 0.695 | 0.500 | 0.851 |
| E7 | attentive / reverse observed | 96 | 50.0% | 1 | 0.667 | 0.500 | 0.851 |
| E8 | attentive | 96 | 0.0% | 1 | 0.479 | 0.487 | 0.713 |
| E8 | attentive | 96 | 12.5% | 1 | 0.476 | 0.504 | 0.717 |
| E8 | attentive | 96 | 25.0% | 1 | 0.479 | 0.525 | 0.718 |
| E8 | attentive | 96 | 50.0% | 1 | 0.491 | 0.477 | 0.724 |
| E9 | attentive | 96 | 0.0% | 1 | 0.641 | 0.500 | 0.814 |
| E9 | attentive | 96 | 12.5% | 1 | 0.625 | 0.500 | 0.790 |
| E9 | attentive | 96 | 25.0% | 1 | 0.639 | 0.500 | 0.799 |
| E9 | attentive | 96 | 50.0% | 1 | 0.684 | 0.500 | 0.856 |
| E10 | low_rank_attention | 96 | 0.0% | 1 | 0.684 | 0.500 | 0.817 |
| E10 | low_rank_attention | 96 | 12.5% | 1 | 0.650 | 0.500 | 0.806 |
| E10 | low_rank_attention | 96 | 25.0% | 1 | 0.675 | 0.500 | 0.817 |
| E10 | low_rank_attention | 96 | 50.0% | 1 | 0.625 | 0.500 | 0.791 |

## Full validation matrix

AUROC entries with multiple seeds are means with sample standard deviations. Validation cohorts of different sizes should be compared separately.

| ID | Probe | n | Gap | Seeds | AUROC | Balanced accuracy | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|
| E0 | majority_prior | 177 | 0.0% | 3 | 0.500 ± 0.000 | 0.500 | 0.729 |
| E0 | majority_prior | 177 | 12.5% | 3 | 0.500 ± 0.000 | 0.500 | 0.729 |
| E0 | majority_prior | 177 | 25.0% | 3 | 0.500 ± 0.000 | 0.500 | 0.729 |
| E0 | majority_prior | 177 | 50.0% | 3 | 0.500 ± 0.000 | 0.500 | 0.729 |
| E0 | observed_logistic | 177 | 0.0% | 3 | 0.666 ± 0.000 | 0.616 | 0.842 |
| E0 | observed_logistic | 177 | 12.5% | 3 | 0.667 ± 0.000 | 0.638 | 0.840 |
| E0 | observed_logistic | 177 | 25.0% | 3 | 0.671 ± 0.000 | 0.613 | 0.844 |
| E0 | observed_logistic | 177 | 50.0% | 3 | 0.645 ± 0.000 | 0.594 | 0.804 |
| E0 | stratified_random | 177 | 0.0% | 3 | 0.504 ± 0.020 | 0.504 | 0.730 |
| E0 | stratified_random | 177 | 12.5% | 3 | 0.504 ± 0.020 | 0.504 | 0.730 |
| E0 | stratified_random | 177 | 25.0% | 3 | 0.504 ± 0.020 | 0.504 | 0.730 |
| E0 | stratified_random | 177 | 50.0% | 3 | 0.504 ± 0.020 | 0.504 | 0.730 |
| E1 | cnn | 177 | 0.0% | 3 | 0.755 ± 0.048 | 0.602 | 0.879 |
| E1 | cnn | 177 | 12.5% | 3 | 0.757 ± 0.038 | 0.613 | 0.876 |
| E1 | cnn | 177 | 25.0% | 3 | 0.753 ± 0.028 | 0.624 | 0.872 |
| E1 | cnn | 177 | 50.0% | 3 | 0.738 ± 0.036 | 0.645 | 0.863 |
| E2 | attentive | 177 | 0.0% | 3 | 0.802 ± 0.001 | 0.721 | 0.906 |
| E2 | linear | 177 | 0.0% | 3 | 0.714 ± 0.001 | 0.612 | 0.878 |
| E3 | attentive | 177 | 0.0% | 3 | 0.800 ± 0.004 | 0.716 | 0.914 |
| E3 | attentive | 177 | 12.5% | 3 | 0.794 ± 0.005 | 0.722 | 0.910 |
| E3 | attentive | 177 | 25.0% | 3 | 0.775 ± 0.005 | 0.712 | 0.899 |
| E3 | attentive | 177 | 50.0% | 3 | 0.740 ± 0.004 | 0.676 | 0.883 |
| E4 | attentive | 177 | 0.0% | 3 | 0.796 ± 0.005 | 0.713 | 0.911 |
| E4 | attentive | 177 | 12.5% | 3 | 0.793 ± 0.004 | 0.723 | 0.908 |
| E4 | attentive | 177 | 25.0% | 3 | 0.777 ± 0.003 | 0.695 | 0.901 |
| E4 | attentive | 177 | 50.0% | 3 | 0.757 ± 0.001 | 0.701 | 0.891 |
| E5 | attentive | 177 | 0.0% | 3 | 0.791 ± 0.008 | 0.680 | 0.912 |
| E5 | attentive | 177 | 12.5% | 3 | 0.787 ± 0.005 | 0.690 | 0.908 |
| E5 | attentive | 177 | 25.0% | 3 | 0.769 ± 0.004 | 0.676 | 0.898 |
| E5 | attentive | 177 | 50.0% | 3 | 0.734 ± 0.003 | 0.675 | 0.880 |
| E6 | attentive | 177 | 0.0% | 3 | 0.770 ± 0.039 | 0.622 | 0.902 |
| E6 | attentive | 177 | 12.5% | 3 | 0.771 ± 0.030 | 0.627 | 0.902 |
| E6 | attentive | 177 | 25.0% | 3 | 0.757 ± 0.017 | 0.633 | 0.897 |
| E6 | attentive | 177 | 50.0% | 3 | 0.730 ± 0.011 | 0.603 | 0.884 |
| E7 | attentive / no position | 177 | 0.0% | 3 | 0.771 ± 0.040 | 0.629 | 0.903 |
| E7 | attentive / no position | 177 | 12.5% | 3 | 0.771 ± 0.030 | 0.630 | 0.902 |
| E7 | attentive / no position | 177 | 25.0% | 3 | 0.758 ± 0.018 | 0.633 | 0.897 |
| E7 | attentive / no position | 177 | 50.0% | 3 | 0.730 ± 0.011 | 0.604 | 0.884 |

## Locked official held-out matrix

AUROC entries with multiple seeds are means with sample standard deviations. Validation cohorts of different sizes should be compared separately.

| ID | Probe | n | Gap | Seeds | AUROC | Balanced accuracy | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|
| E0 | majority_prior | 352 | 0.0% | 3 | 0.500 ± 0.000 | 0.500 | 0.730 |
| E0 | majority_prior | 352 | 12.5% | 3 | 0.500 ± 0.000 | 0.500 | 0.730 |
| E0 | majority_prior | 352 | 25.0% | 3 | 0.500 ± 0.000 | 0.500 | 0.730 |
| E0 | majority_prior | 352 | 50.0% | 3 | 0.500 ± 0.000 | 0.500 | 0.730 |
| E0 | observed_logistic | 352 | 0.0% | 3 | 0.638 ± 0.000 | 0.609 | 0.809 |
| E0 | observed_logistic | 352 | 12.5% | 3 | 0.616 ± 0.000 | 0.596 | 0.786 |
| E0 | observed_logistic | 352 | 25.0% | 3 | 0.600 ± 0.000 | 0.581 | 0.773 |
| E0 | observed_logistic | 352 | 50.0% | 3 | 0.621 ± 0.000 | 0.608 | 0.791 |
| E0 | stratified_random | 352 | 0.0% | 3 | 0.499 ± 0.021 | 0.499 | 0.730 |
| E0 | stratified_random | 352 | 12.5% | 3 | 0.499 ± 0.021 | 0.499 | 0.730 |
| E0 | stratified_random | 352 | 25.0% | 3 | 0.499 ± 0.021 | 0.499 | 0.730 |
| E0 | stratified_random | 352 | 50.0% | 3 | 0.499 ± 0.021 | 0.499 | 0.730 |
| E1 | cnn | 352 | 0.0% | 3 | 0.741 ± 0.017 | 0.580 | 0.873 |
| E1 | cnn | 352 | 12.5% | 3 | 0.739 ± 0.017 | 0.593 | 0.875 |
| E1 | cnn | 352 | 25.0% | 3 | 0.718 ± 0.010 | 0.588 | 0.858 |
| E1 | cnn | 352 | 50.0% | 3 | 0.697 ± 0.015 | 0.606 | 0.848 |
| E2 | attentive | 352 | 0.0% | 3 | 0.833 ± 0.001 | 0.756 | 0.907 |
| E2 | linear | 352 | 0.0% | 3 | 0.716 ± 0.002 | 0.646 | 0.865 |
| E3 | attentive | 352 | 0.0% | 3 | 0.817 ± 0.003 | 0.747 | 0.904 |
| E3 | attentive | 352 | 12.5% | 3 | 0.804 ± 0.003 | 0.736 | 0.892 |
| E3 | attentive | 352 | 25.0% | 3 | 0.788 ± 0.002 | 0.721 | 0.889 |
| E3 | attentive | 352 | 50.0% | 3 | 0.750 ± 0.002 | 0.674 | 0.868 |
| E4 | attentive | 352 | 0.0% | 3 | 0.818 ± 0.007 | 0.748 | 0.904 |
| E4 | attentive | 352 | 12.5% | 3 | 0.814 ± 0.005 | 0.731 | 0.899 |
| E4 | attentive | 352 | 25.0% | 3 | 0.799 ± 0.004 | 0.724 | 0.893 |
| E4 | attentive | 352 | 50.0% | 3 | 0.762 ± 0.001 | 0.687 | 0.878 |
| E5 | attentive | 352 | 0.0% | 3 | 0.809 ± 0.008 | 0.712 | 0.903 |
| E5 | attentive | 352 | 12.5% | 3 | 0.798 ± 0.005 | 0.719 | 0.892 |
| E5 | attentive | 352 | 25.0% | 3 | 0.786 ± 0.004 | 0.704 | 0.888 |
| E5 | attentive | 352 | 50.0% | 3 | 0.748 ± 0.002 | 0.679 | 0.866 |
| E6 | attentive | 352 | 0.0% | 3 | 0.780 ± 0.053 | 0.651 | 0.892 |
| E6 | attentive | 352 | 12.5% | 3 | 0.769 ± 0.049 | 0.654 | 0.879 |
| E6 | attentive | 352 | 25.0% | 3 | 0.755 ± 0.048 | 0.643 | 0.875 |
| E6 | attentive | 352 | 50.0% | 3 | 0.728 ± 0.031 | 0.614 | 0.857 |
| E7 | attentive / no position | 352 | 0.0% | 3 | 0.781 ± 0.054 | 0.652 | 0.892 |
| E7 | attentive / no position | 352 | 12.5% | 3 | 0.770 ± 0.050 | 0.654 | 0.880 |
| E7 | attentive / no position | 352 | 25.0% | 3 | 0.756 ± 0.049 | 0.645 | 0.875 |
| E7 | attentive / no position | 352 | 50.0% | 3 | 0.728 ± 0.032 | 0.621 | 0.857 |

## Validation latent diagnostics

The latent CSV reports missing-only cosine distance and normalized MSE against the clean frozen encoder target. It measures embedding agreement.

| ID | Stage | Variant | n | 2-group cosine distance |
|---|---|---|---:|---:|
| E5 | final | positioned | 177 | 0.0176 |
| E5 | final | positioned | 177 | 0.0176 |
| E5 | final | positioned | 177 | 0.0176 |
| E5 | pilot | positioned | 96 | 0.0176 |
| E6 | final | positioned | 177 | 0.0055 |
| E6 | final | positioned | 177 | 0.0063 |
| E6 | final | positioned | 177 | 0.0055 |
| E6 | pilot | positioned | 96 | 0.0335 |
| E6 | smoke | positioned | 32 | 0.7489 |
| E7 | final | no_position | 177 | 0.0056 |
| E7 | final | no_position | 177 | 0.0063 |
| E7 | final | no_position | 177 | 0.0063 |
| E7 | pilot | no_position | 96 | 0.0335 |
| E7 | pilot | reverse_observed | 96 | 0.0335 |

## Primary effect

At a central 25% gap, E6 minus E3 AUROC was -3.31 percentage points (95% paired interval -5.10 to -1.47, n=352). The interval is conditional on this benchmark and its sampling unit.
The clean AUROC change was -3.73 points. The gap delta was positive for 0 of 3 seeds. The prespecified aspirational target was unmet.

Held-out predictions and all prespecified corruption conditions are in `artifacts\runs\heldout-b3c51f430dfa`.

## Reproduction

The CSV links each result to its run directory. Each completed run records its config, environment, per-crop predictions and resources. The optional baselines use validation only. Resource measurements and cache reuse are summarized in resources.csv. The progress log gives artifact paths and scope for each sequential stage.
