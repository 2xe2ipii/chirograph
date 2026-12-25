"""Procedurally drawn "writers": extra identities that make the model robust to unusual marks.

The real datasets have 164 training writers, all signing names with a pen. A model trained
only on them can call two unrelated squiggles a match. Each synthetic writer is a random pen
path; their samples are natural variations of it. They provide true matches and different-person
negatives only. Skilled forgeries always come from real data, because fake ones would teach
the model to spot our generator.
"""

from __future__ import annotations

import cv2
import numpy as np

from .data import Signatures
from .preprocess import NoInkError, normalize

FIRST_WRITER = 9000  # clear of the real writer ids


def _smooth(points: np.ndarray, samples: int = 16) -> np.ndarray:
    """Catmull-Rom curve through the points."""
    p = np.concatenate([points[:1], points, points[-1:]])
    t = np.linspace(0, 1, samples, endpoint=False)[:, None, None]
    a, b, c, d = p[:-3], p[1:-2], p[2:-1], p[3:]
    curve = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
    return curve.transpose(1, 0, 2).reshape(-1, 2)


def writer_strokes(rng: np.random.Generator) -> list[np.ndarray]:
    """Control points (x right, y down, letter height about 1) for one writer's signature."""
    strokes, x = [], 0.0
    angular, slant, loopiness = rng.random() < 0.15, rng.uniform(-0.3, 0.6), rng.uniform(0, 0.5)
    for _ in range(rng.integers(1, 5)):
        if rng.random() < 0.35:  # loops: a circle dragged sideways, from tight coils to one big ring
            turns, drag, size = rng.uniform(1, 6), rng.uniform(0, 0.6), rng.uniform(0.3, 1.2)
            angle = rng.uniform(0, 6.3) + rng.choice([-1, 1]) * np.linspace(0, 2 * np.pi * turns, int(8 * turns) + 2)
            grow = np.linspace(1, rng.uniform(0.4, 1.4), len(angle))
            loop = np.stack([size * grow * np.cos(angle) + drag * np.linspace(0, turns, len(angle)), size * grow * np.sin(angle)], 1)
            loop[:, 0] += x - loop[:, 0].min() - slant * loop[:, 1]
            strokes.append(loop)
            x = loop[:, 0].max() + rng.uniform(-0.3, 0.6)
            continue
        count, points = rng.integers(4, 22), []
        step = rng.uniform(0.12, 0.45)
        for i in range(count):
            tall = rng.random() < 0.2
            y = (-1) ** i * rng.uniform(0.2, 0.5) * (rng.uniform(1.6, 3) if tall else 1)
            back = -rng.uniform(0.5, 2) * step if rng.random() < loopiness else 0
            points.append((x + back + slant * -y, y))
            x += step * rng.uniform(0.5, 1.5)
        points = np.array(points)
        strokes.append(np.repeat(points, 2, axis=0) if angular else points)  # doubled points make sharp corners
        x += rng.uniform(0, 0.8)
    if rng.random() < 0.3:  # underline or crossing flourish
        y = rng.uniform(-0.3, 1.1)
        strokes.append(np.array([(rng.uniform(0, 0.3) * x, y), (0.5 * x, y + rng.normal(0, 0.15)), (rng.uniform(0.7, 1.1) * x, y)]))
    return strokes


def sample(strokes: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One natural repetition: slightly moved control points, letter spacing, size and slant."""
    warp = np.cumsum(rng.normal(0, 0.035, 64))
    shear, stretch = rng.normal(0, 0.05), rng.normal(1, 0.05)
    drawn = []
    for stroke in strokes:
        p = stroke + rng.normal(0, 0.045, stroke.shape)
        p[:, 0] = stretch * p[:, 0] + shear * p[:, 1] + np.interp(p[:, 0], np.linspace(0, 12, 64), warp)
        drawn.append(_smooth(p + rng.normal(0, 0.04, 2)))
    everything = np.concatenate(drawn)
    low, span = everything.min(0), np.ptp(everything, 0)
    scale = min(1100 / span[0], 380 / span[1])
    image = np.full((420, 1140), 255, np.uint8)
    width = int(rng.integers(4, 12))
    for path in drawn:
        cv2.polylines(image, [((path - low) * scale + 20).round().astype(np.int32)], False, 0, width, cv2.LINE_AA)
    return normalize(image)


def make(writers: int = 400, samples: int = 8, seed: int = 0) -> Signatures:
    rng, images, ids = np.random.default_rng(seed), [], []
    while len(images) < writers * samples:
        strokes = writer_strokes(rng)
        try:
            images += [sample(strokes, rng) for _ in range(samples)]
        except NoInkError:
            images = images[: len(images) // samples * samples]
            continue
        ids += [FIRST_WRITER + len(ids) // samples] * samples
    count = len(images)
    return Signatures(
        images=np.stack(images), dataset=np.full(count, 9), writer=np.array(ids),
        genuine=np.ones(count, bool), number=np.arange(count) % samples,
    )  # fmt: skip
