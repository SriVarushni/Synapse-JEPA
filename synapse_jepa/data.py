"""Official data acquisition and split-preserving loaders."""

import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://zenodo.org/records/10519652/files/synapsemnist3d.npz?download=1"
OFFICIAL_MD5 = "1235b78a3cd6280881dd7850a78eadb6"
DATA_FILE = Path("data/raw/synapsemnist3d.npz")


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def download():
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    if DATA_FILE.exists():
        verify()
        return DATA_FILE
    partial = DATA_FILE.with_suffix(".npz.part")
    try:
        urlretrieve(URL, partial)
        if digest(partial, "md5") != OFFICIAL_MD5:
            raise ValueError("Downloaded NPZ failed the upstream MD5 check")
        partial.replace(DATA_FILE)
    finally:
        partial.unlink(missing_ok=True)
    return DATA_FILE


def verify():
    return verify_dataset(DATA_FILE, OFFICIAL_MD5)


def dataset_path(protocol):
    return Path(protocol["dataset"].get("file", DATA_FILE))


def verify_protocol_dataset(protocol):
    return verify_dataset(dataset_path(protocol), protocol["dataset"].get("md5", OFFICIAL_MD5))


def verify_dataset(path, md5):
    if digest(path, "md5") != md5:
        raise ValueError("Local NPZ failed the upstream MD5 check")
    return digest(path)


def load_split(archive, split, protocol):
    images = archive[f"{split}_images"]
    raw_labels = archive[f"{split}_labels"]
    count = protocol["dataset"]["expected_counts"][split]
    shape = tuple(protocol["dataset"]["shape"])
    if images.shape != (count, *shape) or images.dtype != np.uint8:
        raise ValueError(f"Unexpected {split} image shape or dtype")
    if raw_labels.shape not in ((count,), (count, 1)):
        raise ValueError(f"Unexpected {split} label shape")
    if not np.isin(raw_labels, [0, 1]).all():
        raise ValueError(f"Unexpected {split} labels")
    return images, raw_labels.reshape(-1).astype(np.int64)


def sample_id(split, index, resolution=28):
    return f"syn{resolution}/{split}/{index:06d}"
