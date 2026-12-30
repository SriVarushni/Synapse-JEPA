# SynapseMNIST3D dataset card

## Source and unit of analysis

SynapseMNIST3D is distributed with MedMNIST under CC BY 4.0. The published dataset uses synapses from a single expert-annotated pyramidal neuron in an adult rat electron microscopy volume. Each example is a 28 × 28 × 28 grayscale crop around a labeled location. The NPZ contains only split-specific crop and label arrays. Class 0 is inhibitory and class 1 is excitatory. [Dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852451/) · [Pinned metadata](https://github.com/MedMNIST/MedMNIST/blob/805b74237fb5bd2db376fd94e50646b6a8905d9d/medmnist/info.py)

The local 28³ archive came from [Zenodo record 10519652](https://zenodo.org/records/10519652). The upstream MD5 matched `1235b78a3cd6280881dd7850a78eadb6`. The measured SHA-256 is `6610fc4febde7423b3e93cf115e5c74f5b3907a2d002d4de22642ec6db296e58`.

## Verified partitions

| Official split | Crops | Inhibitory (0) | Excitatory (1) |
|---|---:|---:|---:|
| Train | 1,230 | 331 | 899 |
| Validation | 177 | 48 | 129 |
| Test (audit only) | 352 | 95 | 257 |

All images are uint8, with voxel values spanning 0–255 in each partition. Per-crop hashing found zero duplicate rows within each split and zero shared hashes across splits. An exploratory screen compared each validation and test crop with training crops by Pearson correlation after aligned 7³ mean pooling. At the chosen threshold of 0.99 there were zero candidates in either split. Maximum observed similarity was 0.686 for validation-to-train and 0.662 for test-to-train. This screen can miss shifted, rotated, partially overlapping, or otherwise transformed crops. The archive supplies no source coordinates to determine physical overlap.

## Masking and interpretation

The protocol samples 16 ordered planes along array axis 0. Acquisition-axis correspondence is unverified. Four and eight withheld center planes give 25% and 50% gaps in the sampled stack, respectively. The percentages describe sampled array planes. The benchmark can evaluate synapse-type robustness under synthetic gaps. The source neuron and absent continuity annotations limit biological generalization.

Run `python -m synapse_jepa audit` for per-row split manifests, hashes, counts and train-only figures. E0 fitting and scoring load only the train and validation arrays.
