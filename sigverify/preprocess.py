"""Turn any signature image into a fixed-size, background-free ink map.

CEDAR's genuine scans have a grey textured background and its forgeries a
near-white one, so a model shown raw pixels can score 100% without looking at
the handwriting. Everything here exists to remove cues like that: the output is
derived only from a binary ink mask, never from the original grey levels.
"""

from __future__ import annotations

import cv2
import numpy as np

HEIGHT, WIDTH = 96, 384
PADDING = 4
_WORK_WIDTH = 1200


class NoInkError(ValueError):
    """The image contains nothing that looks like a signature."""


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Boolean mask of ink pixels in a dark-on-light greyscale image."""
    if gray.ndim != 2:
        raise ValueError("expected a single-channel image")
    # Flatten uneven lighting (phone photos) by dividing out a blurred paper estimate.
    # Paper varies slowly, so a thumbnail is enough and is ~50x faster than full size.
    scale = min(1.0, 256 / max(gray.shape))
    small = cv2.resize(cv2.dilate(gray, np.ones((7, 7), np.uint8)), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    paper = cv2.medianBlur(small, max(5, (min(small.shape) // 3) | 1))
    paper = cv2.resize(paper, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    flat = cv2.divide(gray, np.maximum(paper, 1), scale=255)
    if int(flat.max()) - int(flat.min()) < 40:
        raise NoInkError("no signature found: the image is almost uniform")
    threshold, _ = cv2.threshold(cv2.GaussianBlur(flat, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (flat <= min(threshold, 225)).astype(np.uint8)

    # Drop specks: scanner noise differs between genuine and forged scans too.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        raise NoInkError("no signature found")
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = areas >= max(8, 0.002 * areas.sum())
    main = areas >= 0.03 * areas.sum()
    # A small blob far from the main strokes is dirt, not an i-dot, and would wreck the crop.
    x0, y0 = stats[1:, cv2.CC_STAT_LEFT], stats[1:, cv2.CC_STAT_TOP]
    x1, y1 = x0 + stats[1:, cv2.CC_STAT_WIDTH], y0 + stats[1:, cv2.CC_STAT_HEIGHT]
    left, right, top, bottom = x0[main].min(), x1[main].max(), y0[main].min(), y1[main].max()
    reach = 0.15 * max(right - left, bottom - top)
    near = (x1 > left - reach) & (x0 < right + reach) & (y1 > top - reach) & (y0 < bottom + reach)
    keep = np.flatnonzero(main | (keep & near)) + 1
    return np.isin(labels, keep)


def normalize(gray: np.ndarray, height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """Crop to the ink and centre it, aspect preserved, on a ``height x width`` canvas.

    Returns uint8 with ink = 255 and background = 0.
    """
    if gray.shape[1] > _WORK_WIDTH:
        scale = _WORK_WIDTH / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = ink_mask(gray)
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    ink = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].astype(np.uint8) * 255

    padding = PADDING * height / HEIGHT
    scale = min((height - 2 * padding) / ink.shape[0], (width - 2 * padding) / ink.shape[1])
    new_h, new_w = max(1, round(ink.shape[0] * scale)), max(1, round(ink.shape[1] * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    ink = cv2.resize(ink, (new_w, new_h), interpolation=interpolation)

    canvas = np.zeros((height, width), np.uint8)
    top, left = (height - new_h) // 2, (width - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = ink
    return canvas


def decode(data: bytes) -> np.ndarray:
    """Decode uploaded bytes to dark-on-light greyscale, compositing alpha onto white."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("could not read this file as an image")
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:].astype(np.float32) / 255
        image = (image[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Light ink on a dark background: flip so ink is always dark.
    return 255 - image if np.median(image) < 100 else image
