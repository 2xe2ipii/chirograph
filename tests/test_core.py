import cv2
import numpy as np
import pytest
import torch
from torch import nn

from chirograph import data, evaluate, metrics, models, preprocess, synthetic, train


def drawing(background=255, ink=0, noise=0, seed=0, width=3):
    rng = np.random.default_rng(seed)
    image = np.full((300, 700), background, np.float32) + rng.normal(0, noise, (300, 700))
    points = np.stack([np.linspace(120, 580, 30), 150 + 60 * np.sin(np.linspace(0, 14, 30))], 1).astype(np.int32)
    image = np.clip(image, 0, 255).astype(np.uint8)
    cv2.polylines(image, [points], False, int(ink), width, cv2.LINE_AA)
    return image


def test_background_cannot_leak_through_preprocessing():
    clean, grey = drawing(255, 0), drawing(215, 40, noise=5)
    a, b = preprocess.normalize(clean).astype(float), preprocess.normalize(grey).astype(float)
    assert a.shape == (preprocess.HEIGHT, preprocess.WIDTH)
    assert abs(a - b).mean() < 6  # out of 255
    assert a[0].max() == b[0].max() == 0


def test_far_speck_does_not_change_the_crop():
    image = drawing()
    dirty = image.copy()
    dirty[5:9, 690:694] = 0
    assert np.array_equal(preprocess.normalize(image), preprocess.normalize(dirty))


def test_uneven_lighting_is_flattened():
    shaded = (drawing().astype(float) * np.linspace(1.0, 0.55, 700)[None]).astype(np.uint8)
    difference = abs(preprocess.normalize(shaded).astype(float) - preprocess.normalize(drawing())).mean()
    assert difference < 8


def test_blank_image_is_rejected():
    with pytest.raises(preprocess.NoInkError):
        preprocess.normalize(np.full((100, 200), 240, np.uint8))


def test_decode_handles_transparency_and_dark_mode():
    rgba = np.zeros((300, 700, 4), np.uint8)
    rgba[..., 3] = 255 - drawing()
    assert np.median(preprocess.decode(cv2.imencode(".png", rgba)[1].tobytes())) == 255
    assert np.median(preprocess.decode(cv2.imencode(".png", 255 - drawing())[1].tobytes())) == 255
    with pytest.raises(ValueError):
        preprocess.decode(b"not an image")


@pytest.mark.parametrize("name", data.DATASETS)
def test_splits_are_disjoint_and_complete(name):
    parts = data.split_writers(name)
    assert [len(parts[k]) for k in ("train", "val", "test")] == list(data.SPLIT_SIZES[name])
    assert len(set(parts["train"]) | set(parts["val"]) | set(parts["test"])) == sum(data.SPLIT_SIZES[name])


def test_filenames_parse():
    assert data.parse_name("BHSig260/Hindi/012/H-S-12-F-07.tif") == (1, 1012, False, 7)
    assert data.parse_name("BHSig260/Hindi/123/H-S-124-G-01.tif") == (1, 1123, True, 1)  # misnamed upstream
    assert data.parse_name("signatures/full_org/original_5_24.png") == (2, 2005, True, 24)
    assert data.parse_name("signatures/full_forg/Thumbs.db") is None


def test_pair_counts_match_published_protocol():
    genuine = np.r_[np.ones(24, bool), np.zeros(30, bool)]
    left, right, label = data.verification_pairs(np.zeros(54, int), genuine)
    assert (label == 1).sum() == 276 and (label == 0).sum() == 720
    assert genuine[left].all() and (genuine[right] == (label == 1)).all()


def test_eer_and_auc_on_known_cases():
    y = np.r_[np.ones(100), np.zeros(100)]
    assert metrics.eer(np.r_[np.ones(100), np.zeros(100)], y)[0] == 0
    scores = np.r_[np.ones(80), np.zeros(20), np.ones(20), np.zeros(80)] + np.arange(200) * 1e-6
    assert metrics.eer(scores, y)[0] == pytest.approx(0.2, abs=0.011)
    rng = np.random.default_rng(0)
    assert metrics.auc(rng.normal(size=20000), rng.integers(0, 2, 20000)) == pytest.approx(0.5, abs=0.02)


def test_fast_lrn_matches_pytorch():
    x = torch.randn(2, 96, 9, 9)
    assert torch.allclose(models.LocalResponseNorm()(x), nn.LocalResponseNorm(5, 1e-4, 0.75, 2)(x), atol=1e-5)


@pytest.mark.parametrize("name", models.MODELS)
def test_scores_are_symmetric_and_highest_for_identical_images(name):
    model = (models.SigNet() if name == "signet" else models.StrokeMatch(pretrained=False, use_local=name == "strokematch")).eval()
    x = torch.from_numpy(np.stack([preprocess.normalize(drawing(seed=i, width=2 + i)) for i in range(2)]))[:, None] / 255
    with torch.no_grad():
        e = model.embed(x)
        a, b = models.take(e, torch.tensor([0])), models.take(e, torch.tensor([1]))
        assert torch.allclose(model.score(a, b), model.score(b, a), atol=1e-4)
        assert model.score(a, a) >= model.score(a, b)


def test_batch_pairs_and_losses():
    writer = torch.arange(3).repeat_interleave(8)
    genuine = torch.tensor([True] * 4 + [False] * 4).repeat(3)
    positive, skilled, random_forgery = train.batch_pairs(writer, genuine)
    assert positive.sum() == 3 * 12 and skilled.sum() == 3 * 16 and random_forgery.sum() == 12 * 8
    x = train.augment((torch.rand(24, 1, 96, 384) > 0.9).float())
    assert x.shape == (24, 1, 96, 384) and x.isfinite().all()
    model = models.StrokeMatch(pretrained=False)
    loss = train.matching_loss(model, model.embed(x), writer, genuine, hard_random=16)
    loss.backward()
    assert loss.isfinite() and all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())


def test_synthetic_writers_join_batches_without_forgeries():
    extra = synthetic.make(writers=5, samples=6, seed=1)
    assert extra.images.shape == (30, 96, 384) and extra.genuine.all() and (extra.images > 127).any((1, 2)).all()
    assert len(np.unique(extra.writer)) == 5
    real = data.Signatures(
        images=np.zeros((48, 96, 384), np.uint8), dataset=np.zeros(48, int), writer=np.repeat([1, 2, 3], 16),
        genuine=np.tile(np.r_[np.ones(8, bool), np.zeros(8, bool)], 3), number=np.arange(48),
    )  # fmt: skip
    both = real.join(extra)
    batch = next(train.writer_batches(both, 3, 2, np.random.default_rng(0)))
    assert len(batch) == len(set(batch)) == 3 * 8 + 2 * 4
    assert (both.writer[batch] >= synthetic.FIRST_WRITER).sum() == 8


def test_score_table_matches_direct_scoring():
    writer, genuine = np.repeat([1, 2], 7), np.tile(np.r_[np.ones(4, bool), np.zeros(3, bool)], 2)
    images = np.stack([preprocess.normalize(drawing(seed=i, width=2 + i % 5)) for i in range(14)])
    signatures = data.Signatures(images, np.zeros(14, int), writer, genuine, np.arange(14))
    model = models.StrokeMatch(pretrained=False).eval()
    emb = train.embed_all(model, images, torch.device("cpu"))
    table = evaluate.score_table(model, emb, signatures)
    left, right, _ = data.verification_pairs(writer, genuine)
    assert np.allclose(table[left, right], train.score_pairs(model, emb, left, right), atol=1e-4)
    scores, labels, writers = evaluate.enrolled_scores(table, signatures, references=2, draws=3)
    assert not np.isnan(scores).any() and len(scores) == 2 * 3 * (2 + 3) and labels.sum() == 2 * 3 * 2
