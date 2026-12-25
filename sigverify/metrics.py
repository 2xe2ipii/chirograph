"""Verification metrics. ``scores`` are higher for more similar pairs; ``labels`` 1 = genuine."""

from __future__ import annotations

import numpy as np


def error_rates(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float]:
    """(FAR, FRR) when accepting ``scores >= threshold``."""
    accept = scores >= threshold
    return float(accept[labels == 0].mean()), float((~accept)[labels == 1].mean())


def _curves(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thresholds (descending) with FAR and FRR at each, ties grouped."""
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    far = np.cumsum(y == 0)[last] / max((y == 0).sum(), 1)
    frr = 1 - np.cumsum(y == 1)[last] / max((y == 1).sum(), 1)
    return s[last], far, frr


def eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """(equal error rate, threshold at which it occurs)."""
    thresholds, far, frr = _curves(np.asarray(scores, float), np.asarray(labels))
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thresholds[i])


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    _, far, frr = _curves(np.asarray(scores, float), np.asarray(labels))
    return float(np.trapezoid(np.r_[0, 1 - frr], np.r_[0, far]))


def writer_bootstrap(scores, labels, writers, statistic, rounds: int = 300, seed: int = 0) -> tuple[float, float]:
    """95% interval from resampling *writers*: pairs from one writer are not independent."""
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(writers == w) for w in np.unique(writers)]
    values = []
    for _ in range(rounds):
        index = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        values.append(statistic(scores[index], labels[index]))
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))
