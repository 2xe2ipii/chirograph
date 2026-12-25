"""Score a checkpoint on writers it has never seen: ``python -m chirograph.evaluate runs/strokematch``.

The threshold always comes from *validation* writers. The EER is also reported, because that is
what papers publish, but it is an oracle number: it picks its threshold on the test pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import DATASETS, Signatures, load, split_writers, verification_pairs
from .metrics import auc, eer, error_rates, writer_bootstrap
from .models import MODELS, pick_device, take
from .train import embed_all, score_pairs

MAX_REFERENCES = 5


def load_model(run: Path, device: torch.device):
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=True)
    options = {} if checkpoint["model"] == "signet" else {"pretrained": False}
    model = MODELS[checkpoint["model"]](**options).to(device).eval()
    model.load_state_dict(checkpoint["state"])
    return model, checkpoint


def random_forgery_pairs(data: Signatures, per_writer: int = 720, seed: int = 0):
    """Genuine reference vs. another person's genuine signature, within one dataset."""
    rng, left, right = np.random.default_rng(seed), [], []
    for w in np.unique(data.writer):
        mine = np.flatnonzero((data.writer == w) & data.genuine)
        same_dataset = data.dataset == w // 1000
        others = np.flatnonzero((data.writer != w) & data.genuine & same_dataset)
        left.append(rng.choice(mine, per_writer))
        right.append(rng.choice(others, per_writer))
    return np.concatenate(left), np.concatenate(right)


def score_table(model, emb, data: Signatures) -> np.ndarray:
    """Scores of every image (column) against every genuine image of the same writer (row).

    Each pair is scored once; all protocols below are lookups into this table. Other cells are NaN.
    """
    left, right = [], []
    for w in np.unique(data.writer):
        mine = np.flatnonzero(data.writer == w)
        a, b = np.meshgrid(mine[data.genuine[mine]], mine, indexing="ij")
        keep = ~data.genuine[b] | (a < b)  # scores are symmetric, so genuine pairs need only one direction
        left.append(a[keep])
        right.append(b[keep])
    left, right = np.concatenate(left), np.concatenate(right)
    table = np.full((len(data), len(data)), np.nan, np.float32)
    table[left, right] = score_pairs(model, emb, left, right)
    both = data.genuine[right]
    table[right[both], left[both]] = table[left[both], right[both]]
    return table


def enrolled_scores(table: np.ndarray, data: Signatures, references: int, draws: int = 4, seed: int = 0):
    """Mean score against ``references`` enrolled signatures. Returns (scores, labels, writers)."""
    rng, scores, labels, writers = np.random.default_rng(seed), [], [], []
    for w in np.unique(data.writer):
        genuine = np.flatnonzero((data.writer == w) & data.genuine)
        forged = np.flatnonzero((data.writer == w) & ~data.genuine)
        for _ in range(draws):
            enrolled = rng.choice(genuine, references, replace=False)
            queries = np.r_[np.setdiff1d(genuine, enrolled), forged]
            scores.append(table[np.ix_(enrolled, queries)].mean(0))
            labels.append(data.genuine[queries].astype(int))
            writers.append(np.full(len(queries), w))
    return np.concatenate(scores), np.concatenate(labels), np.concatenate(writers)


def summarize(scores, labels, writers, threshold: float) -> dict:
    far, frr = error_rates(scores, labels, threshold)
    return {
        "eer": eer(scores, labels)[0],
        "eer_ci95": writer_bootstrap(scores, labels, writers, lambda s, y: eer(s, y)[0]),
        "auc": auc(scores, labels),
        "at_validation_threshold": {"far": far, "frr": frr, "balanced_accuracy": 1 - (far + frr) / 2},
    }


def calibration(table: np.ndarray, data: Signatures, resample: int = 4000) -> dict:
    """Score distributions on held-out writers, for thresholds and for the app's evidence ruler.

    Datasets count equally. Pooled raw, the larger and easier BHSig260 sets would hide how
    much harder Latin-script signatures are.
    """
    result, grid = {}, np.linspace(0, 100, 201)
    for k in range(1, MAX_REFERENCES + 1):
        rng = np.random.default_rng(k)
        scores, labels, writers = enrolled_scores(table, data, k)
        genuine, forged = (
            np.concatenate([rng.choice(scores[(labels == kind) & (writers // 1000 == d)], resample) for d in np.unique(data.dataset)])
            for kind in (1, 0)
        )
        result[str(k)] = {
            "threshold": eer(np.r_[genuine, forged], np.r_[np.ones(len(genuine)), np.zeros(len(forged))])[1],
            "genuine_percentiles": np.percentile(genuine, grid).round(4).tolist(),
            "forged_percentiles": np.percentile(forged, grid).round(4).tolist(),
        }
    return result


@torch.no_grad()
def patch_agreement_range(model, emb, data: Signatures) -> list[float]:
    """Patch agreement typical of true matches (median) and rare among them (1st percentile)."""
    left, right, label = verification_pairs(data.writer, data.genuine)
    keep = np.random.default_rng(0).choice(np.flatnonzero(label == 1), 600, replace=False)
    device = emb["global"].device
    a, b = (take(emb, torch.from_numpy(side[keep]).to(device)) for side in (left, right))
    forward, _ = model.match(a, b)
    return torch.quantile(forward[a["ink"] > 0].float().cpu(), torch.tensor([0.5, 0.01])).tolist()


def evaluate(run: Path, split: str = "test") -> dict:
    device = pick_device()
    model, checkpoint = load_model(run, device)
    trained_on = json.loads((run / "config.json").read_text())["datasets"]
    everything = load()
    val = everything.for_writers(w for d in trained_on for w in split_writers(d)["val"])
    val_emb = embed_all(model, val.images, device)
    levels = calibration(score_table(model, val_emb, val), val)

    saved: dict[str, np.ndarray] = {}
    report = {"model": checkpoint["model"], "trained_on": trained_on, "split": split, "best_step": checkpoint["val"]["step"], "datasets": {}}
    for name in DATASETS:
        data = everything.for_writers(split_writers(name)[split])
        emb = embed_all(model, data.images, device)
        left, right, label = verification_pairs(data.writer, data.genuine)
        table = score_table(model, emb, data)
        scores = table[left, right]
        saved |= {f"{name}_scores": scores, f"{name}_labels": label, f"{name}_writers": data.writer[left]}
        result = {"writers": len(np.unique(data.writer)), "pairs": len(label), "seen_in_training": name in trained_on}
        result["skilled_1_reference"] = summarize(scores, label, data.writer[left], levels["1"]["threshold"])
        enrolled = enrolled_scores(table, data, MAX_REFERENCES)
        result[f"skilled_{MAX_REFERENCES}_references"] = summarize(*enrolled, levels[str(MAX_REFERENCES)]["threshold"])

        other_left, other_right = random_forgery_pairs(data)
        genuine = label == 1
        random_scores = np.r_[scores[genuine], score_pairs(model, emb, other_left, other_right)]
        random_labels = np.r_[np.ones(genuine.sum(), int), np.zeros(len(other_left), int)]
        result["random_1_reference"] = summarize(
            random_scores, random_labels, np.r_[data.writer[left[genuine]], data.writer[other_left]], levels["1"]["threshold"]
        )
        report["datasets"][name] = result
    (run / f"{split}.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(run / f"{split}_scores.npz", **saved)

    if hasattr(model, "match") and model.use_local:
        # The app's evidence uses everyone held out of training: far steadier than validation alone.
        # This happens after the report is written and never feeds back into it.
        held_out = everything.for_writers(w for d in trained_on for part in ("val", "test") for w in split_writers(d)[part])
        emb = embed_all(model, held_out.images, device)
        payload = {"references": calibration(score_table(model, emb, held_out), held_out), "patch_agreement": patch_agreement_range(model, emb, held_out)}
        (run / "calibration.json").write_text(json.dumps(payload))
    return report


def show(report: dict) -> None:
    print(f"{report['model']} trained on {', '.join(report['trained_on'])} | {report['split']} writers")
    print(f"{'dataset':<9}{'protocol':<23}{'EER':>7}  {'95% CI':<15}{'AUC':>7}{'FAR*':>8}{'FRR*':>8}   (*threshold fixed on validation)")
    for name, result in report["datasets"].items():
        for protocol, r in result.items():
            if isinstance(r, dict):
                low, high = r["eer_ci95"]
                fixed = r["at_validation_threshold"]
                interval = f"{low:.2%}-{high:.2%}"
                print(f"{name:<9}{protocol:<23}{r['eer']:>7.2%}  {interval:<15}{r['auc']:>7.4f}{fixed['far']:>8.2%}{fixed['frr']:>8.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    show(evaluate(args.run, args.split))
