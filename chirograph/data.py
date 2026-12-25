"""Datasets, writer-disjoint splits and a compact preprocessed cache."""

from __future__ import annotations

import argparse
import os
import re
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # BHSig260's TIFF tags are noisy

import cv2
import numpy as np

from .preprocess import HEIGHT, WIDTH, normalize

DATA_DIR = Path(os.environ.get("CHIROGRAPH_DATA", ".data"))
DATASETS = ("bengali", "hindi", "cedar")

# Writers per split. BHSig260 test sizes (50 and 60) match SigNet and later papers;
# validation writers come out of the published *training* share, never the test share.
# CEDAR papers test on 5 writers, which is too few to be stable, so 15 are held out here.
SPLIT_SIZES = {"bengali": (42, 8, 50), "hindi": (88, 12, 60), "cedar": (34, 6, 15)}

_PATTERNS = {
    "bhsig": re.compile(r"(Bengali|Hindi)/(\d+)/[BH]-S-\d+-([GF])-(\d+)\.tif$"),
    "cedar": re.compile(r"(original|forgeries)_(\d+)_(\d+)\.png$"),
}


@dataclass(frozen=True)
class Signatures:
    """Parallel arrays, one row per image. ``writer`` is unique across datasets."""

    images: np.ndarray  # (N, HEIGHT, WIDTH) uint8, ink = 255
    dataset: np.ndarray  # index into DATASETS
    writer: np.ndarray  # dataset * 1000 + writer number
    genuine: np.ndarray  # bool
    number: np.ndarray  # sample number within writer and kind

    def __len__(self) -> int:
        return len(self.writer)

    def subset(self, index: np.ndarray) -> "Signatures":
        return Signatures(*(getattr(self, f)[index] for f in self.__dataclass_fields__))

    def join(self, other: "Signatures") -> "Signatures":
        return Signatures(*(np.concatenate([getattr(self, f), getattr(other, f)]) for f in self.__dataclass_fields__))

    def for_writers(self, writers) -> "Signatures":
        return self.subset(np.flatnonzero(np.isin(self.writer, list(writers))))


def parse_name(path: str) -> tuple[int, int, bool, int] | None:
    """(dataset, writer, genuine, number) from an archive member name, or None.

    BHSig260 writers come from the folder, not the filename: Hindi writer 123's genuine
    signatures are misnamed ``H-S-124-G-*``.
    """
    if match := _PATTERNS["bhsig"].search(path):
        script, writer, kind, number = match.groups()
        dataset = DATASETS.index(script.lower())
        return dataset, dataset * 1000 + int(writer), kind == "G", int(number)
    if match := _PATTERNS["cedar"].search(path):
        kind, writer, number = match.groups()
        return 2, 2000 + int(writer), kind == "original", int(number)
    return None


def split_writers(dataset: str, seed: int = 0) -> dict[str, list[int]]:
    """Writer ids for train / val / test. Fails loudly rather than shrinking a split."""
    sizes = SPLIT_SIZES[dataset]
    base = DATASETS.index(dataset) * 1000
    order = np.random.default_rng(seed).permutation(np.arange(1, sum(sizes) + 1)) + base
    train, val, test = np.split(order, np.cumsum(sizes)[:-1])
    return {"train": sorted(train.tolist()), "val": sorted(val.tolist()), "test": sorted(test.tolist())}


@lru_cache(maxsize=4)
def _archive(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


def read_raw(archive: str, member: str) -> np.ndarray:
    data = np.frombuffer(_archive(archive).read(member), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def _process(job: tuple[str, str]) -> np.ndarray:
    return normalize(read_raw(*job))


def list_members(data_dir: Path = DATA_DIR) -> list[tuple[str, str, tuple[int, int, bool, int]]]:
    found = []
    for name in ("BHSig260.zip", "cedar.zip"):
        path = data_dir / "raw" / name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run scripts/download_data.sh first")
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if info := parse_name(member):
                    found.append((str(path), member, info))
    counts = Counter((info[0], info[1], info[2]) for _, _, info in found)
    expected = {(d, True): 24 for d in range(3)} | {(0, False): 30, (1, False): 30, (2, False): 24}
    wrong = {key: n for key, n in counts.items() if n != expected[key[0], key[2]]}
    if wrong or len(counts) != 2 * sum(sum(s) for s in SPLIT_SIZES.values()):
        raise ValueError(f"unexpected signatures per writer: {wrong or len(counts)}")
    return sorted(found, key=lambda item: item[2])


def build_cache(data_dir: Path = DATA_DIR) -> Path:
    members = list_members(data_dir)
    with ProcessPoolExecutor(max_workers=4, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        images = np.stack(list(pool.map(_process, [m[:2] for m in members], chunksize=64)))
    info = np.array([m[2] for m in members], dtype=np.int64)
    out = data_dir / "signatures.npz"
    np.savez_compressed(
        out, images=images, dataset=info[:, 0], writer=info[:, 1], genuine=info[:, 2].astype(bool), number=info[:, 3]
    )
    return out


def load(data_dir: Path = DATA_DIR) -> Signatures:
    path = data_dir / "signatures.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `python -m chirograph.data` first")
    with np.load(path) as arrays:
        signatures = Signatures(**{k: arrays[k] for k in Signatures.__dataclass_fields__})
    assert signatures.images.shape[1:] == (HEIGHT, WIDTH), "stale cache: rebuild with `python -m chirograph.data`"
    return signatures


def verification_pairs(writer: np.ndarray, genuine: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every genuine-genuine (1) and genuine-forged (0) pair within each writer.

    This is the published BHSig260 protocol: 276 positives and 720 negatives per writer.
    """
    left, right, label = [], [], []
    for w in np.unique(writer):
        g, f = np.flatnonzero((writer == w) & genuine), np.flatnonzero((writer == w) & ~genuine)
        i, j = np.triu_indices(len(g), 1)
        a, b = np.meshgrid(g, f, indexing="ij")
        left += [g[i], a.ravel()]
        right += [g[j], b.ravel()]
        label += [np.ones(len(i), int), np.zeros(a.size, int)]
    return np.concatenate(left), np.concatenate(right), np.concatenate(label)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Preprocess the downloaded archives into one cache file").parse_args()
    print(build_cache())
