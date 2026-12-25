import base64
import json

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from chirograph.models import StrokeMatch
from chirograph.server import create_app
from tests.test_core import drawing


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    run = tmp_path_factory.mktemp("run")
    torch.manual_seed(0)
    model = StrokeMatch(pretrained=False)
    torch.save({"model": "strokematch", "state": model.state_dict(), "threshold": 0.0, "val": {}}, run / "best.pt")
    level = {
        "threshold": 0.0,
        "genuine_percentiles": np.linspace(-1, 9, 201).tolist(),
        "forged_percentiles": np.linspace(-9, 1, 201).tolist(),
    }
    (run / "calibration.json").write_text(json.dumps({"references": {str(k): level for k in range(1, 6)}, "patch_agreement": [0.9, 0.5]}))
    with TestClient(create_app(run)) as client:
        yield client


def url(image):
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()


def test_compare_returns_verdict_and_overlay(client):
    response = client.post("/api/compare", json={"references": [url(drawing()), url(drawing(seed=1))], "questioned": url(drawing())})
    body = response.json()
    assert response.status_code == 200
    assert body["verdict"] in {"genuine", "forged", "unclear"}
    assert len(body["reference_scores"]) == len(body["reference_ink"]) == 2
    grid = np.array(body["disagreement"])
    assert grid.shape == (2, 6, 24) and grid.min() >= 0 and grid.max() <= 1
    assert abs(sum(body["genuine_density"]) - 1) < 0.2


@pytest.mark.parametrize(
    "references, questioned, message",
    [
        ([np.full((200, 400), 255, np.uint8)], drawing(), "No signature found in known signature 1"),
        ([drawing()], None, "could not be read"),
    ],
)
def test_bad_images_get_a_useful_message(client, references, questioned, message):
    body = {"references": [url(r) for r in references], "questioned": url(questioned) if questioned is not None else "data:,junk"}
    response = client.post("/api/compare", json=body)
    assert response.status_code == 422 and message in response.json()["detail"]


def test_page_is_served(client):
    assert "<h1>Chirograph</h1>" in client.get("/").text
    assert client.get("/app.js").status_code == 200
