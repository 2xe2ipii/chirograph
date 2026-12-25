"""Can genuine and forged CEDAR images be told apart *without a reference signature*?

They shouldn't be: "forged" only means something relative to a known writer. A classifier on a few
global image statistics is fitted on training writers and scored on test writers, first on the raw
scans and then on this project's preprocessed ink maps. 50% is chance.
"""

import numpy as np

from chirograph.data import list_members, load, read_raw, split_writers


def statistics(image: np.ndarray, dark_ink: bool) -> list[float]:
    v = image.astype(np.float32) / 255
    if not dark_ink:
        v = 1 - v
    return [v.mean(), v.std(), (v > 0.98).mean(), ((v > 0.04) & (v < 0.98)).mean(), np.median(v), (v < 0.5).mean()]


def held_out_accuracy(x: np.ndarray, y: np.ndarray, train: np.ndarray) -> float:
    """Logistic regression by Newton's method, balanced classes, scored on held-out writers."""
    x = (x - x[train].mean(0)) / (x[train].std(0) + 1e-9)
    x = np.c_[x, x**2, np.ones(len(x))]
    w = np.zeros(x.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(x[train] @ w, -30, 30)))
        gradient = x[train].T @ (p - y[train]) + 0.1 * w
        w -= np.linalg.solve((x[train].T * (p * (1 - p))) @ x[train] + 0.1 * np.eye(len(w)), gradient)
    return float(((x[~train] @ w > 0) == y[~train]).mean())


if __name__ == "__main__":
    test = set(split_writers("cedar")["test"])
    members = [m for m in list_members() if m[2][0] == 2]
    writer, y = np.array([m[2][1] for m in members]), np.array([m[2][2] for m in members], float)
    train = ~np.isin(writer, list(test))
    raw = np.array([statistics(read_raw(archive, name), True) for archive, name, _ in members])
    print(f"raw scans:           {held_out_accuracy(raw, y, train):.1%}")
    data = load()
    data = data.subset(np.flatnonzero(data.dataset == 2))
    clean = np.array([statistics(image, False) for image in data.images])
    print(f"preprocessed (ours): {held_out_accuracy(clean, data.genuine.astype(float), ~np.isin(data.writer, list(test))):.1%}")
