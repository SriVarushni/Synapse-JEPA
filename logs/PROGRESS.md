# Research progress

## 2026-12-18 · Local setup and first train/validation experiments

The attached portfolio proposed Idea D2. The research brief narrowed it to synapse-type classification under missing array-depth, which matches the available labels. The repository was created beside `Reels counter`. The initial experiment uses axis 0, 16 evenly spaced depth planes, two-frame groups, and clean, central 25% and central 50% masks.

### Setup and audit

- Created a Windows venv with Python 3.13.14. NVIDIA inventory found an RTX 5050 Laptop GPU with 8,151 MiB and driver 610.91.
- Downloaded the 28³ SynapseMNIST3D NPZ from Zenodo and verified its official MD5 and local SHA-256. Audited all 1,759 crops and retained the official splits. Zero byte-identical overlaps were found between partitions. The exploratory 0.99 correlation screen flagged zero validation or test candidates against train. See `reports/review1/dataset_card.md`.
- Wrote the executable audit notebook, split manifests, train-only orthogonal and ordered slice views, and central gap preview under `artifacts/figures/`.
- Windows Application Control blocked the scikit-learn `murmurhash` extension on import. Implemented the E0 logistic fit and scores in NumPy. No machine policy or driver was changed.

### Commands and checks

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m synapse_jepa download
& $python -m synapse_jepa audit
& $python -m unittest discover -s tests -v
& $python -m synapse_jepa e0 --mode smoke
& $python -m synapse_jepa e0 --mode pilot
```

All five tests passed, including hidden-voxel perturbation and interpolation. Verified AUROC independently from saved predictions for both runs and replayed sample predictions from saved NumPy checkpoints. Both runs load only the official train and validation arrays. The dataset audit reads all partitions separately.

### E0 results

Matched-corruption CPU logistic regression, seed 17, fixed threshold 0.5. The smoke run used 32 samples per split. The pilot used 1,230 train and 177 validation samples.

| Sampled central gap | Smoke validation AUROC | Pilot train AUROC | Pilot validation AUROC | Pilot validation balanced accuracy | Pilot validation AP |
|---|---:|---:|---:|---:|---:|
| 0% | 0.546 | 0.736 | 0.666 | 0.616 | 0.842 |
| 25% | 0.502 | 0.724 | 0.671 | 0.613 | 0.844 |
| 50% | 0.382 | 0.693 | 0.645 | 0.594 | 0.804 |

The pilot validation AUROC for the class-prior control was 0.500 and the seeded random control was 0.484 for all gaps. The slight ranking change from clean to 25% is a single-seed validation observation. The benchmark has one source neuron and the physical acquisition axis is unverified.

- Smoke outputs: `artifacts/runs/e0-smoke-train-val-77a7f8f3-20261218T181706906967Z/`
- Pilot outputs: `artifacts/runs/e0-pilot-train-val-77a7f8f3-20261218T181711661959Z/`
- The E0 code revision is `e19692f`. The later near-duplicate screen changed only the data audit.

### Research status

The starter source tracker records the dataset publication, V-JEPA 2.1 abstract and upstream code, and the candidate formal base paper. The Springer source check covered the abstract and publisher metadata. Full-text review and the related-work search remain pending.

### CUDA verification

The official PyTorch 2.11.0+cu130 and Torchvision 0.26.0+cu130 wheels installed successfully. The CUDA smoke test ran a 256 × 256 matrix product on the RTX 5050 and checked the values. Compute capability 12.0 matched the wheel's sm_120 support. BF16 is reported available. The test recorded 9,502,720 peak allocated bytes and 23,068,672 peak reserved bytes. The dependency check passed after removing the unused blocked scikit-learn package.

`python -m synapse_jepa env --cuda` records the machine and CUDA result in `logs/environment.json`. The wheel and dependency versions are pinned in `requirements-lock.txt`.

The next milestone is the official pinned V-JEPA 2.1 ViT-B smoke run on one training crop with 8 and 16 frames, followed by verification of tensor ordering and hidden-voxel invariance before feature caching. The current results cover E0 on train and validation. Held-out evaluation remains pending.


## 2026-12-19 · Frozen V-JEPA 2.1 ViT-B smoke

Ran the official 384 px ViT-B on the RTX 5050 with one 28³ training crop, `syn28/train/000000`, at 8 and 16 sampled frames. The frozen encoder has 86,833,152 parameters and zero trainable parameters. The run verified the flattened depth-row-column order and rotary-position coordinates against the patch projection. The adapter pooled the spatial patch grid per two-frame group and retained the sequence axis.

- Pinned Meta source `204698b45b3712590f06245fbfba32d3be539812`. This revision's default Hub URL is localhost. The experiment uses the unmodified local architecture and explicitly loads Meta's published EMA encoder checkpoint with strict state-dict matching and weights-only deserialization. The 1,664,223,428-byte file matched two independent CDN range requests and was pinned by its measured SHA-256 in `configs/vjepa_smoke.yaml`.
- Used Meta's RGB normalization constants on repeated grayscale channels, resizing each plane independently and filling withheld frames with zeros after normalization. The 8-frame 25% mask uses the lower center group on a tie, withholding original indices 8 and 12. The 16-frame mask withholds original indices 11, 13, 14 and 16.
- Clean, masked, and hidden-voxel-perturbed passes ran in FP32 and BF16 autocast for both frame counts. The hidden perturbation changed the raw pixels but produced a maximum absolute difference of exactly zero in the masked input tensor, dense output and pooled observed features in all four cases. The clean-to-masked observed-feature difference was nonzero. The minimum per-group cosine between FP32 and BF16-autocast observed features was 0.999994 at 8 frames and 0.999991 at 16 frames. The recorded final encoder tensor dtype was FP32 under both settings.
- The dependencies passed `pip check`, existing tests passed 5/5, and the feature notebook read and validated the generated outputs. Upstream emitted deprecation warnings for the timm layers import and the PyTorch SDPA context manager.

| Frames | Precision | Dense shape | Pooled shape | Masked forward | Peak allocated | Peak reserved |
|---|---|---|---|---:|---:|---:|
| 8 | FP32 | 1 × 2,304 × 768 | 1 × 4 × 768 | 179.1 ms | 457.6 MiB | 584 MiB |
| 16 | FP32 | 1 × 4,608 × 768 | 1 × 8 × 768 | 492.5 ms | 573.4 MiB | 734 MiB |
| 8 | BF16 autocast | 1 × 2,304 × 768 | 1 × 4 × 768 | 113.4 ms | 423.9 MiB | 734 MiB |
| 16 | BF16 autocast | 1 × 4,608 × 768 | 1 × 8 × 768 | 178.3 ms | 498.6 MiB | 734 MiB |

These are single synchronized forward measurements on one crop. Peak reserved includes the CUDA caching allocator's earlier reservations in the same process. The experiment measures feasibility and information flow. Classification accuracy remains a separate endpoint.

Command: `.\.venv\Scripts\python.exe -m synapse_jepa vjepa-smoke`. Code revision `87574fe`. Outputs: `artifacts/runs/vjepa21-vitb-smoke-train-c9748f37-20261218T182925077527Z/`, with config, environment, timings, shapes, invariance measurements and stdout. Notebook: `notebooks/04_vjepa21_feature_extraction.ipynb`.

The next experiment is the E2/E3 small train/validation pilot using compact clean and masked features, an observed-only probe, and the locked central gap definitions.

## 2026-12-19 · Sequential experiment campaign

Started the user-requested end-to-end run sequence. The original E0 and pretrained encoder smoke results served as the starting evidence. The next experiment ran only after the previous process finished. Dataset and checkpoint transfers may occur during an experiment because they perform no model fitting or evaluation.

E1 is a local compact 3D CNN comparator with a two-channel image and observed-mask input. It is a supervised 3D baseline. Its full-validation pilot reached 0.699 AUROC at the central 25% gap (1,230 training and 177 validation crops).

E2–E6 used a common stratified 96-example training cohort and 96-example validation cohort in their pilot stage. At seed 17, the clean E2 attentive probe reached 0.684 AUROC. At 25% central missingness, E3 observed-only, E4 raw interpolation, E5 fixed latent interpolation and E6 learned latent recovery reached 0.693, 0.670, 0.693 and 0.695 validation AUROC respectively. This single-cohort pilot tests feasibility. Numeric comparisons of E1 with E2–E6 will use the shared full validation and locked test partitions.

The feature cache keys include split, dataset hash, pinned weights and source, model entry point, precision, input resolution, frame indices, actual corruption and recovery path. Each masked pass uses a distinct masked encoder input. E3 disregards missing slots after encoding, E4 fills raw observed-side gaps before encoding, and E5 interpolates observed latent slots. E6 fits its predictor on missing groups with the clean training features as targets, then fits its classification probe on frozen recovered features.

`configs/experiment_plan.yaml` records seed 17 for pilots, seeds 17/37/73 for full validation, central gaps of 0%, 12.5%, 25% and 50%, and the paired held-out E6–E3 contrast at 25%. The secondary held-out mask conditions use matched gap sizes in random interior, scattered and fixed off-center cases. The official held-out lock records all validation checkpoint hashes before any model scores the test partition.

`python -m synapse_jepa.sequence pilot-tail` runs E6/E7 pilots and `python -m synapse_jepa.sequence core` launches the full train/validation sequence. `python -m synapse_jepa.report_sequence` regenerates `reports/sequence/REPORT.md` and the measured metrics/resource tables. The nine tests include hidden-voxel leakage checks through the pixel reconstruction adapter, masked attention, predictor and feature interpolation.

The E7 pilot completed both predictor ablations. Its 25% validation AUROC matched the E6 pilot to three decimals. The 25% missing-group cosine distances were 0.01765 for fixed interpolation and 0.03348 for the learned predictor in the eight-epoch pilot. The clean full-validation E2 attentive probe averaged 0.802 AUROC across its three seeds.

Both optional inputs are local and verified. The 64³ SynapseMNIST3D archive matched the upstream MD5, with measured SHA-256 `200d57b357dc9b4afec5aee2f07ff63b44968c39636b4760b8c0393be11986fc`. Its training and validation arrays have the expected shapes and class counts. The 5,127,726,842-byte V-JEPA 2.0 ViT-L reference checkpoint is pinned in `configs/vjepa2_reference.yaml` with a locally computed SHA-256. Its archive and weights-only compatibility preflight passed. Neither input has supplied experimental metrics yet.

### Full validation and held-out lock

All 24 full train/validation jobs completed across E0–E7 and seeds 17, 37 and 73. An independent rank-based computation checked 228 stored train/validation AUROCs against the corresponding per-crop predictions. It also verified official partition IDs, class labels and all selected checkpoint hashes.

Mean full-validation AUROC at the central 25% gap was 0.6709 for the E0 logistic model, 0.7526 for E1, 0.7749 for E3, 0.7768 for E4, 0.7690 for E5, 0.7574 for E6 and 0.7582 for E7 without predictor positions. E2 is the clean-only reference and averaged 0.8024 AUROC on clean validation.

The elapsed-time limit in the follow-on monitor expired while the core queue was still progressing. The core queue itself continued and finished all 24 jobs. Resumed from those verified outputs with `python -m synapse_jepa.heldout lock`, created `research/heldout_lock.json` and committed it as `f611312` before launching held-out inference. The resulting benchmark folder is `artifacts/runs/heldout-b3c51f430dfa/`.

### Campaign completed and independently verified

The held-out sequence finished all 24 method/seed evaluations. At the central 25% gap, held-out AUROC averaged 0.7881 for E3, 0.7992 for E4, 0.7859 for E5 and 0.7550 for E6. The prespecified E6–E3 effect was -3.31 percentage points, with a paired 95% interval of -5.10 to -1.47 points. All three seeds were negative. Offline missing-slot cosine distance averaged 0.0057 for E6 and 0.0176 for E5, so close latent agreement coincided with weaker classification for this learned method.

The branch completed both E7 depth-order pilots, the three exploratory E8–E10 pilots, the 8-frame and 64³-crop pilots, 256 px and 224 px resize pilots, and the observed-plane noise sensitivity. At the 25% gap, E8, E9 and E10 validation AUROCs were 0.479, 0.639 and 0.675. Each was a 96-train/96-validation pilot. Genuine missing-section validation and independently annotated topology studies are separate research extensions.

The independent audit verified 228 train/validation and 168 held-out AUROCs, all locked checkpoint hashes, the paired interval, all three optional pilots, all eight sensitivity runs, and 18 noise conditions. The environment dependency check and nine unit tests passed. The final report, metrics CSV, resource CSV, recorded verification, and three sets of figures are in `reports/sequence/`. Raw held-out predictions are in `artifacts/runs/heldout-b3c51f430dfa/`.

## 2026-12-19 · Phase 2 first session: C3/C4 repair and the R1 probe-repair gate

Completed the C1–C8 blockers that stood between the Phase 2 scaffolding and bulk extraction, then ran the R1 training gate. Sixteen unit tests pass. No v1 file was modified.

**C3 acceptance bound.** The spatial-equality check against the v1 caches rejected a correct implementation at 0.0117 against a specified 1e-3 tolerance. The cause is precision, not pooling. Both caches are float16 and v1 features sit at magnitude about 28, where one float16 ulp is already 0.0156. Averaging four float16 cell means cannot reproduce a float16 mean of sixteen float16 tokens bit for bit, so no correct implementation could meet 1e-3. The measured differences are 0.5 and 0.75 ulps at central k=0, 2 and 4, which confirms the 2×2 grid mean equals the v1 flat spatial mean. The bound is now three ulps, still rejecting a genuine pooling, ordering or normalisation error by orders of magnitude, and the preflight records measured ulps beside the absolute difference. Hidden-voxel invariance through the new path is exactly zero. The preflight peak allocation is 1,010,163,712 bytes for four crops.

**C4 edge masks.** `edge_lead` and `edge_trail` moved from `cache.py` into `masks.py` with tests for count, contiguity, determinism, sample independence and label independence. The two edges are disjoint only while at least half the groups stay observed, so the test asserts that condition rather than assuming it.

**R1 gate passed.** The seed-37 collapse was an optimisation artifact, not a property of learned recovery. E6 seed 37 stopped at v1 epoch 12 with train loss 0.368 from 0.376; under the repaired training it runs 195 epochs, the loss falls to 0.159 and the best epoch is 155. No arm of the six reported `FAILED_TO_TRAIN`. This is exploratory: the official validation split, one feature interface (v1 F0), and probe training changed while features and the predictor are the archived v1 ones.

Repaired E6 minus E3 on official validation at the 25% central gap, per seed:

| Seed | v1 E3 | v1 E6 | v1 gap | repaired E3 | repaired E6 | repaired gap |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 0.7791 | 0.7665 | −1.26 | 0.8232 | 0.8301 | +0.69 |
| 37 | 0.7697 | 0.7374 | −3.23 | 0.8125 | 0.8230 | +1.05 |
| 73 | 0.7758 | 0.7684 | −0.74 | 0.8232 | 0.8209 | −0.23 |

The mean contrast moves from −1.74 to +0.51 points, a paired shift of +2.25 points with a per-seed SD of 1.90. Every repaired probe exceeds its v1 counterpart, by +3.1 to +9.5 points at clean input and by +3.9 to +8.6 points at the 25% gap. The repair helps both arms, not only E6, and the largest gains land where v1 was worst.

Two consequences for the write-up. The v1 §1.1 diagnosis attributed the negative result to one seed carrying the effect; that diagnosis is now the weaker part of the story, since repairing training moves all three seeds and reverses the sign of the mean contrast. The pre-registered v1 test result is unchanged and remains final: the official test split was scored once under protocol v1 and R1 did not touch it. What R1 does not license is any claim that learned recovery beats observed-only. The repaired contrast is +0.51 points with one negative seed and a per-seed SD larger than the mean, which is a null on this split, not a win.

Ran `python -m synapse_jepa.v2.sequence r1` in 726 s. Outputs: `artifacts/runs_v2/r1-20261219T084236Z/`, `reports/v2/r1_validation_comparison.csv`, and the before-and-after training figure `reports/v2/r1_seed37_training.{png,svg,pdf}`.

The next block is R0 batch 1 (clean, central k=1,2,4,6), now unblocked by the passing R1 gate, followed by measuring real extraction cost before queueing batches 2 and 3.

## 2026-12-19 · R0 batch 1 extracted, and the measured cost of Phase 2

R0 batch 1 completed all five conditions over the full development partition: clean and central k=1, 2, 4, 6, both the 1,230 training and 177 validation crops. Ten caches, 0.35 GB, 1,235 s wall. The clock-integrity check recorded a 0.00 s gap between wall and monotonic time and no suspected suspend, so unlike the v1 runs this batch is known not to have been interrupted.

Per condition the measured cost is 4.1 minutes over 1,407 rows, or 0.156 s per crop. The §7 planning figure was 0.21 s per crop, so extraction is about 26 percent cheaper than budgeted. The corrected estimates are 4.1 minutes per condition, 37 minutes for batch 2, 41 minutes for batch 3, and about 82 minutes for R0 in total, roughly 1.7 GB at 2×2 grid with the two 4×4 conditions in batch 3 doubling their share.

Every cache was audited after extraction rather than assumed correct. All ten have exactly zero at every withheld slot, finite values throughout, observed-slot norms between 26.8 and 30.5, and a contiguous central gap identical across rows. Central k=2 withholds slots 3 and 4, matching the v1 mask.

**C8 answered.** The 22,659 s logged by v1 `e4-final-seed17` for 3,645 rows was not slow extraction. Decomposing it, one of its six conditions took 22,164 s of wall time for 341 s of implied GPU work, at a per-crop forward time of 0.301 s that matches its siblings. Implied GPU work for the whole run was 746 s against 22,660 s of wall, so 96.7 percent of the runtime was stall. The same run's other five conditions lost only 1.9 to 47 s each. This is a host suspend during one condition, not a throughput problem, and it is isolated to that run: the comparable `e2-final-seed17` lost 47 s in total. The v2 extractor guards against a repeat by comparing wall clock against a monotonic counter per four-crop batch and flagging any gap of 5 s or more, which is how the clean 0.00 s reading above was obtained.

The next block is R0 batches 2 and 3, then R2 for the `F*` interface choice.

## 2026-12-19 · R0 batches 2 and 3

Batch 2 completed all nine remaining conditions across both development splits: `edge_lead` k=2, 4, 6; `edge_trail` k=2, 4; `scattered` k=2, 4; `interior` k=2, 4. Eighteen caches, 0.62 GB, 2,309 s, a 0.00 s clock gap and no suspected suspend.

The mask geometry was checked per condition rather than assumed. The edge arms are contiguous from the correct end (`edge_lead` k=2 withholds slots 0 and 1; `edge_trail` k=2 withholds 6 and 7). The `interior` arm is contiguous in every crop, spans start positions 1 to 5, and never touches an edge slot. The `scattered` arm is contiguous in 27 percent of crops and uses all positions. Every cache has exactly zero at withheld slots, finite values throughout, and a per-crop count equal to its requested k.

Batch 3 covers the E4 pixel-interpolation path at central k=1, 2, 4, 6 and `edge_lead` k=2, 4, plus the optional 4×4 grid at central k=0 and 2. The pixel path was checked to confirm it is not silently zero-filling: withheld slots carry interpolated content with norms of 27.5 to 29.5 rather than zeros, while the zero-filled arm is exactly zero at the same slots. Observed slots are close but not identical between the two arms, with a minimum cosine of 0.978 and mean 0.994, which is the expected signature of attention seeing interpolated frames rather than an error.

Batch 3 completed all sixteen remaining caches: the E4 pixel-interpolation path at central k=1, 2, 4, 6 and `edge_lead` k=2, 4, plus the optional 4×4 grid at central k=0 and 2. Sixteen caches, 0.97 GB, 2,399 s, no suspected suspend, and every shard re-verified against its recorded checksum.

The pixel path was re-audited with the recovery-aware rule: pixel caches must carry interpolated content at withheld slots (measured max magnitude 22–24, i.e. clearly not zero), while zero-filled caches must be exactly zero there (measured 0.0). The 4×4 grids pass the same shape and finiteness checks. All 44 cache specs across the three batches are unique, so R0 is fully extracted: 22 conditions over train and val, 1.9 GB total.

With R0 complete, the remaining Phase 2 work is probe-side: R2 (interface ablation, freezes F*), R3 (degradation comparison), R4/R5, R6 (oracle ceiling, Gate G1) and R7. No further encoder extraction is needed unless R2 selects the 4×4 grid at k>2, which the cache inventory already covers.
