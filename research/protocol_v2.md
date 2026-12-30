# D2 Phase 2 protocol record

Frozen choices carry the date and git SHA at which they were frozen. Nothing below is a method
claim; each entry records what was decided, on which split, and what it licenses.

## Development and quarantine

Initial settings are versioned in `configs/v2/phase2.yaml`. The experiment code reads only the official training and validation partitions. The development platform, fold manifest, extraction settings and run provenance are held in their corresponding Phase 2 artifacts. The official test split requires a committed v2 lock and separate written owner sign-off.

## Engineering acceptance, 2026-12-19, commit 30e043c

C3 spatial equality is accepted against a three-ulp float16 bound, not the 1e-3 absolute bound
originally written. Both caches are float16 and v1 features sit at magnitude about 28, where one
ulp is 0.0156, so 1e-3 was unreachable by any correct implementation. Measured differences are
0.5 to 0.75 ulps at central k=0, 2 and 4; hidden-voxel invariance is exactly zero. This is a
correction to an unattainable test threshold, not a relaxation of the check.

## R1 probe repair, 2026-12-19, commit 96e6090 (code), run r1-20261219T084236Z

Status: **exploratory**. Official validation split (n=177), interface v1 F0, features and
predictor are the archived v1 ones, only probe training changed. One feature interface, no
cross-validation, and the seeds are the three v1 seeds rather than the five of §4.2.

The R1 gate passed: E6 seed 37 no longer stops inside the plateau. All six arms trained and none
reported `FAILED_TO_TRAIN`. The repaired E6 − E3 mean contrast on official validation at the 25%
central gap is **+0.51 points** (per seed +0.69, +1.05, −0.23) against −1.74 for the v1 archive.

This is **not** a method result and must not be written as one. The contrast is a null on this
split: one of three seeds is negative and the per-seed SD of the paired shift (1.90 points)
exceeds the mean contrast (0.51 points). No interval is computed here because R1 is not a CV
protocol and its seeds are not independent of the v1 archive it is compared against.

What R1 does license: the v1 §1.1 attribution of the negative result to "one seed carrying the
effect" is superseded. Repairing probe training lifts every seed and every condition and reverses
the sign of the mean contrast, so under-training — not seed sensitivity — is the better supported
explanation. R1 does not license any change to the pre-registered v1 test result, which was scored
once under protocol v1 and was not touched by this run.

## Feature interface

Pending R2. Select on inner clean AUROC. Break ties by using fewer tokens.

## Gate G1 and primary regime

Pending R6 and R7. Use the LR oracle headroom and paired interval in the declared candidate cells. Do not use the held-out split for selection.

## Gate G2 and confirmatory CV

Pending G1. The method, regime, AUROC endpoint and thresholds will be recorded before method confirmation.

## Gate G3 and interpretation

Pending the matched R3 transfer comparison. Keep the v1 negative primary finding unchanged.
