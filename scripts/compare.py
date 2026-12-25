"""Paired comparison of two evaluated runs: ``python scripts/compare.py runs/a runs/b``.

Resamples test writers, using the same resample for both models each time, so differences between
writers cancel out. An interval that excludes zero means the gap is unlikely to be luck.
"""

import sys
from pathlib import Path

import numpy as np

from chirograph.data import DATASETS
from chirograph.metrics import eer


def main(first: Path, second: Path, rounds: int = 1000) -> None:
    a, b = (np.load(run / "test_scores.npz") for run in (first, second))
    print(f"EER of {second.name} minus EER of {first.name} (positive: {first.name} is better)")
    for name in DATASETS:
        label, writer = a[f"{name}_labels"], a[f"{name}_writers"]
        assert np.array_equal(label, b[f"{name}_labels"]) and np.array_equal(writer, b[f"{name}_writers"])
        x, y = a[f"{name}_scores"], b[f"{name}_scores"]
        rows = [np.flatnonzero(writer == w) for w in np.unique(writer)]
        rng, gaps = np.random.default_rng(0), []
        for _ in range(rounds):
            pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
            gaps.append(eer(y[pick], label[pick])[0] - eer(x[pick], label[pick])[0])
        low, high = np.percentile(gaps, [2.5, 97.5])
        print(f"{name:<9}{eer(y, label)[0] - eer(x, label)[0]:+7.2%}   95% CI {low:+.2%} to {high:+.2%}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
