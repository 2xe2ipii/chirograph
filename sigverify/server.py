"""Local web app: ``python -m sigverify.server`` then open http://127.0.0.1:8000."""

from __future__ import annotations

import argparse
import base64
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import DATA_DIR, DATASETS, list_members, read_raw, split_writers
from .evaluate import MAX_REFERENCES, load_model
from .models import take
from .preprocess import HEIGHT, WIDTH, decode, ink_mask, normalize

STATIC = Path(__file__).parent / "static"
DISPLAY_SCALE = 4  # overlays are drawn from a sharper version of exactly what the model sees
UNCLEAR = 0.02  # "too close to call" when both kinds of error would exceed this on validation writers
MAX_DATA_URL = 14_000_000  # about 10 MB of image

DataUrl = str


class CompareRequest(BaseModel):
    references: list[DataUrl] = Field(min_length=1, max_length=MAX_REFERENCES)
    questioned: DataUrl


def read_data_url(url: str, name: str) -> np.ndarray:
    if len(url) > MAX_DATA_URL:
        raise HTTPException(413, f"{name} is larger than 10 MB. Use a smaller image.")
    try:
        return decode(base64.b64decode(url.partition(",")[2], validate=True))
    except ValueError:
        raise HTTPException(422, f"{name} could not be read as an image. Use a PNG or JPEG.") from None


def ink_maps(gray: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        return normalize(gray), normalize(gray, HEIGHT * DISPLAY_SCALE, WIDTH * DISPLAY_SCALE)
    except ValueError:
        raise HTTPException(422, f"No signature found in {name}. Use dark ink on a plain background.") from None


def png(image: np.ndarray) -> DataUrl:
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()


def crop_margins(gray: np.ndarray) -> np.ndarray:
    """Trim a raw scan to its ink plus a small border, leaving the pixels as scanned."""
    mask = ink_mask(gray)
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    border = max(gray.shape) // 40
    return gray[max(0, rows[0] - border) : rows[-1] + border, max(0, cols[0] - border) : cols[-1] + border]


class Verifier:
    def __init__(self, run: Path) -> None:
        self.device = torch.device("cpu")  # a handful of images: fast enough, and leaves the GPU alone
        self.model, _ = load_model(run, self.device)
        calibration = json.loads((run / "calibration.json").read_text())
        self.levels = calibration["references"]
        self.typical, self.rare = calibration["patch_agreement"]

    @torch.no_grad()
    def compare(self, references: list[np.ndarray], questioned: np.ndarray) -> dict:
        images = torch.from_numpy(np.stack([*references, questioned])).float()[:, None] / 255
        count = len(references)
        embedding = self.model.embed(images)
        known = take(embedding, torch.arange(count))
        query = take(embedding, torch.full((count,), count))
        scores = self.model.score(query, known)
        agreement, _ = self.model.match(query, known)
        # 0 = as alike as true matches usually are, 1 = rarer than 1 in 100 true matches.
        disagreement = ((self.typical - agreement) / (self.typical - self.rare)).clamp(0, 1) * query["ink"]

        level, score = self.levels[str(count)], float(scores.mean())
        genuine, forged = np.array(level["genuine_percentiles"]), np.array(level["forged_percentiles"])
        ranks = np.linspace(0, 1, len(genuine))
        genuine_below = float(np.interp(score, genuine, ranks))
        forged_above = 1 - float(np.interp(score, forged, ranks))
        if min(genuine_below, forged_above) > UNCLEAR:
            verdict = "unclear"
        else:
            verdict = "genuine" if score >= level["threshold"] else "forged"

        low, high = min(forged[1], score) - 0.5, max(genuine[-2], score) + 0.5
        edges = np.linspace(low, high, 49)
        density = lambda p: np.diff(np.interp(edges, p, ranks)).round(5).tolist()
        return {
            "verdict": verdict,
            "score": score,
            "threshold": level["threshold"],
            "genuine_below": genuine_below,
            "forged_above": forged_above,
            "range": [float(low), float(high)],
            "genuine_density": density(genuine),
            "forged_density": density(forged),
            "reference_scores": scores.tolist(),
            "disagreement": disagreement.reshape(count, HEIGHT // 16, WIDTH // 16).round(decimals=3).tolist(),
        }


class Examples:
    """Signatures from *test* writers, so the app never demonstrates on people it trained on."""

    def __init__(self) -> None:
        try:
            members = list_members(DATA_DIR)
        except FileNotFoundError:
            members = []
        test = {d: set(split_writers(d)["test"]) for d in DATASETS}
        self.files: dict[int, dict[bool, list[tuple[str, str]]]] = {}
        for archive, member, (dataset, writer, genuine, _) in members:
            if writer in test[DATASETS[dataset]]:
                self.files.setdefault(writer, {True: [], False: []})[genuine].append((archive, member))

    def draw(self, kind: str, script: str, references: int = 3) -> dict:
        rng = np.random.default_rng()
        writers = [w for w in self.files if DATASETS[w // 1000] == script]
        if not writers:
            raise HTTPException(404, "Example signatures aren't downloaded. Run scripts/download_data.sh.")
        writer, other = rng.choice(writers, 2, replace=False)
        genuine = rng.permutation(np.array(self.files[writer][True], dtype=object))
        pool = {"genuine": genuine[references:], "forged": self.files[writer][False], "other": self.files[other][True]}[kind]
        load = lambda item: png(crop_margins(read_raw(*item)))
        return {"references": [load(g) for g in genuine[:references]], "questioned": load(pool[rng.integers(len(pool))])}


def create_app(run: Path) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["verifier"], state["examples"] = Verifier(run), Examples()
        yield

    app = FastAPI(title="Signature check", lifespan=lifespan)

    @app.post("/api/compare")
    def compare(request: CompareRequest) -> dict:
        names = [f"known signature {i + 1}" for i in range(len(request.references))] + ["the signature to check"]
        maps = [ink_maps(read_data_url(u, n), n) for u, n in zip([*request.references, request.questioned], names)]
        result = state["verifier"].compare([m[0] for m in maps[:-1]], maps[-1][0])
        return result | {"reference_ink": [png(m[1]) for m in maps[:-1]], "questioned_ink": png(maps[-1][1])}

    @app.get("/api/example")
    def example(kind: Literal["genuine", "forged", "other"], script: Literal["bengali", "hindi", "cedar"] = "cedar") -> dict:
        return state["examples"].draw(kind, script)

    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(os.environ.get("SIGVERIFY_RUN", "runs/strokematch")))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not (args.run / "calibration.json").exists():
        parser.error(f"{args.run} has no calibrated model; train one, then run `python -m sigverify.evaluate {args.run}`")
    uvicorn.run(create_app(args.run), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
