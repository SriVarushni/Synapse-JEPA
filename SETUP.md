# Windows setup and original campaign

## Run locally on Windows

From this directory, use the existing project environment. For a fresh setup, create it with Python 3.13 using `python -m venv .venv`, then install the locked packages with `.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`. The lock uses Windows-compatible CUDA 13.0 wheels and the NVIDIA driver must support that runtime.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip check
& $python -m synapse_jepa env --cuda
& $python -m synapse_jepa download
& $python -m synapse_jepa audit
& $python -m unittest discover -s tests -v
& $python -m synapse_jepa e0 --mode smoke
& $python -m synapse_jepa e0 --mode pilot
```

The smoke mode uses 32 stratified examples per split. The pilot uses all 1,230 train and 177 validation samples. E0 fits a separate model per fixed gap condition using matching corruption in train and validation. It compares a train-class prior, a seeded stratified random control and logistic regression using observed-frame intensity, gradient and per-depth summaries. Each model uses threshold 0.5. The primary experimental comparison in the overall project will be between the learned latent predictor and its observed-only frozen encoder control at the central 25% gap.

- `logs/PROGRESS.md` records the session and run locations.
- `configs/protocol_v1.yaml` records the initial train/validation protocol.
- `reports/review1/dataset_card.md` records provenance and audit findings.
- `notebooks/01_dataset_audit.ipynb` runs the same audit and displays the outputs. Select the project venv as its Python kernel.
- `artifacts/runs/` holds metrics, predictions, resources, environment manifests, config and fitted logistic models.
- `research/literature.csv` tracks the first source checks.

Source dataset by Yang et al., CC BY 4.0. [MedMNIST paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852451/) · [Zenodo record](https://zenodo.org/records/10519652)

## Run the frozen V-JEPA 2.1 ViT-B smoke experiment

The experiment checks one training crop at 8 and 16 sampled planes. It measures dense and pooled tensor shapes, synchronized GPU forward time and peak memory, and the response to changing hidden raw voxels. [Meta source at the pinned revision](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812)

On the configured machine, use `.\.venv\Scripts\python.exe -m synapse_jepa vjepa-smoke`. To prepare a fresh clone, install `requirements-lock.txt` as above, then fetch the pinned source and official weights into the project.

```powershell
git clone --no-checkout https://github.com/facebookresearch/vjepa2.git third_party/vjepa2
git -C third_party/vjepa2 checkout --detach 204698b45b3712590f06245fbfba32d3be539812
New-Item -ItemType Directory -Force artifacts/checkpoints
$checkpoint = 'artifacts/checkpoints/vjepa2_1_vitb_dist_vitG_384.pt'
curl.exe -fLsS 'https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt' -o "$checkpoint.part"
if ($LASTEXITCODE -ne 0) { throw 'Checkpoint download failed' }
Move-Item -LiteralPath "$checkpoint.part" -Destination $checkpoint
& .\.venv\Scripts\python.exe -m synapse_jepa vjepa-smoke
```

The CLI verifies the byte count and SHA-256 in `configs/vjepa_smoke.yaml` before loading the encoder. `notebooks/04_vjepa21_feature_extraction.ipynb` opens the resulting measurements.

## Original campaign commands (historical)

The held-out evaluation is complete. Preserve the original lock and results. For Phase 2 use the development commands in README.md.

Run each phase after its predecessor completes.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m synapse_jepa.sequence pilot-tail
& $python -m synapse_jepa.sequence core
& $python -m synapse_jepa.heldout lock
& $python -m synapse_jepa.heldout evaluate
& $python -m synapse_jepa.sequence sensitivity
& $python -m synapse_jepa.sequence optional
& $python -m synapse_jepa.experiments E3 --stage pilot --config configs/sensitivity_224px.yaml
& $python -m synapse_jepa.experiments E6 --stage pilot --config configs/sensitivity_224px.yaml
& $python scripts/noise_sensitivity.py
& $python scripts/heldout_diagnostics.py
& $python scripts/verify_campaign.py
& $python scripts/finalize_campaign_report.py
```

The command for an individual validation experiment is `python -m synapse_jepa.experiments E3 --stage pilot`. The `core` phase fits and evaluates on train/validation for all configured seeds. After those jobs finish, the held-out lock records the model hashes and protocol before the test evaluator opens the official test split. The sequence driver skips completed jobs with the same config and seed. Feature caches can resume at their most recent saved batch.

The sensitivity and optional phases use the official 64³ dataset and V-JEPA 2.0 reference checkpoint in addition to the main archive. Downloads and hashes are recorded in the sensitivity protocol and checkpoint config. The 64³ variant changes the dataset preparation from resizing to center cropping. Its scores are a separate sensitivity analysis. [MedMNIST+ preparation](https://github.com/MedMNIST/MedMNIST/blob/main/on_medmnist_plus.md#synapsemnist3d)

The [experiment report](reports/sequence/REPORT.md) summarizes measured results. Run folders in `artifacts/runs/` hold per-crop predictions, checkpoints and logs.
