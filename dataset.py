"""Fetch the release with the four class counts in Table 2 and index unique images."""

import hashlib
import shutil
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np

LABELS = ("glioma", "meningioma", "notumor", "pituitary")
ROOT = Path("data/v1")
URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "masoudnickparvar/brain-tumor-mri-dataset?datasetVersionNumber=1")
SHA256 = "048b7413ce05bb52627046cfa5cde097b12e865aa80f6110959f547fd6fe4ef1"


def download():
    archive = ROOT.with_suffix(".zip")
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        with urlopen(URL, timeout=120) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected Kaggle archive. Check or remove {archive} before retrying.")
    with ZipFile(archive) as images:
        images.extractall(ROOT)


def read_image(path):
    pixels = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if pixels is None or pixels.size == 0:
        raise ValueError(f"Cannot decode image: {path}")
    return pixels


def unique_images(root):
    """Pool both directories before the paper's split. Drop identical decoded scans."""
    seen = {}
    counts = Counter()
    for path in sorted(root.glob("*/*/*.jpg")):
        label = path.parent.name
        if label not in LABELS or path.parent.parent.name not in {"Training", "Testing"}:
            raise ValueError(f"Unexpected dataset path: {path}")
        image = read_image(path)
        key = (image.shape, hashlib.sha256(image).digest())
        if key in seen and seen[key].parent.name != label:
            raise ValueError(f"Conflicting labels for {path} and {seen[key]}")
        seen.setdefault(key, path)
        counts[label] += 1
    if set(counts) != set(LABELS):
        raise ValueError(f"Expected all four classes in {root}. Run python dataset.py first.")
    print(f"{sum(counts.values())} images: {dict(counts)}")
    print(f"{len(seen)} unique: {dict(Counter(p.parent.name for p in seen.values()))}")
    return list(seen.values())


if __name__ == "__main__":
    download()
    unique_images(ROOT)
