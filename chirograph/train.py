"""Train a verifier: ``python -m chirograph.train --model strokematch --out runs/strokematch``."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .data import DATASETS, Signatures, load, split_writers, verification_pairs
from .metrics import auc, eer
from .models import MODELS, Embedding, SigNet, pick_device, take
from .synthetic import FIRST_WRITER, make

GENUINE_PER_WRITER = FORGED_PER_WRITER = 4


def writer_batches(data: Signatures, writers_per_batch: int, synthetic_per_batch: int, rng: np.random.Generator):
    """Endless batches of image indices: a few genuine and forged samples from each of several writers."""
    pools = {
        w: [np.flatnonzero((data.writer == w) & (data.genuine == kind)) for kind in (True, False)]
        for w in np.unique(data.writer).tolist()
    }
    real = [w for w in pools if w < FIRST_WRITER]
    synthetic = [w for w in pools if w >= FIRST_WRITER]
    while True:
        order = rng.permutation(real)
        for start in range(0, len(order) - writers_per_batch + 1, writers_per_batch):
            batch = []
            for w in order[start : start + writers_per_batch]:
                genuine, forged = pools[w]
                batch += [rng.choice(genuine, GENUINE_PER_WRITER, False), rng.choice(forged, FORGED_PER_WRITER, False)]
            if synthetic_per_batch:
                for w in rng.choice(synthetic, synthetic_per_batch, False):
                    batch.append(rng.choice(pools[w][0], GENUINE_PER_WRITER, False))
            yield np.concatenate(batch)


def augment(x: Tensor) -> Tensor:
    """Small pose changes, stroke-width jitter and occlusion, independently per image."""
    n, device = len(x), x.device
    uniform = lambda low, high: torch.rand(n, device=device) * (high - low) + low

    # Pen thickness is a property of the pen, and differs between CEDAR's two scan sessions.
    thick, thin = F.max_pool2d(x, 3, 1, 1), -F.max_pool2d(-x, 3, 1, 1)
    amount = uniform(-0.6, 0.8)[:, None, None, None]
    x = torch.where(amount > 0, x + amount * (thick - x), x - amount * (thin - x))

    angle, shear = uniform(-0.09, 0.09), uniform(-0.12, 0.12)
    sx, sy = uniform(0.92, 1.12), uniform(0.92, 1.12)
    ratio = x.shape[3] / x.shape[2]
    cos, sin = angle.cos(), angle.sin()
    theta = torch.stack(
        [
            torch.stack([sx * cos, sx * (shear - sin) / ratio, uniform(-0.04, 0.04)], 1),
            torch.stack([sy * sin * ratio, sy * cos, uniform(-0.06, 0.06)], 1),
        ],
        1,
    )
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)

    # Hide a vertical band of a quarter of the images, so no single stroke decides.
    column = torch.arange(x.shape[3], device=device)[None] / x.shape[3]
    start, width = uniform(0, 0.9)[:, None], uniform(0.05, 0.15)[:, None]
    hide = (column >= start) & (column < start + width) & (torch.rand(n, 1, device=device) < 0.25)
    return x * ~hide[:, None, None]


def batch_pairs(writer: Tensor, genuine: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Boolean (n, n) masks over genuine anchors: positives, skilled forgeries, random forgeries."""
    same, anchor = writer[:, None] == writer[None], genuine[:, None]
    not_self = ~torch.eye(len(writer), dtype=torch.bool, device=writer.device)
    return same & anchor & genuine[None] & not_self, same & anchor & ~genuine[None], ~same & anchor & genuine[None]


def contrastive_loss(model, emb: Embedding, writer: Tensor, genuine: Tensor, margin: float = 1.0) -> Tensor:
    """SigNet's objective over every positive and skilled-forgery pair in the batch, balanced 1:1."""
    positive, skilled, _ = batch_pairs(writer, genuine)
    distance = lambda mask: -model.score(take(emb, mask.nonzero()[:, 0]), take(emb, mask.nonzero()[:, 1]))
    return distance(positive.triu()).pow(2).mean() + F.relu(margin - distance(skilled)).pow(2).mean()


def matching_loss(model, emb: Embedding, writer: Tensor, genuine: Tensor, hard_random: int = 64) -> Tensor:
    """Calibrated yes/no loss plus a per-anchor ranking loss, on hard in-batch pairs."""
    positive, skilled, random_forgery = batch_pairs(writer, genuine)
    # Most random forgeries are trivial; keep the ones that currently look most alike.
    alike = (emb["global"] @ emb["global"].T).detach().masked_fill(~random_forgery.triu(), -9)
    hardest = alike.flatten().topk(hard_random).indices
    hard = torch.zeros_like(random_forgery).flatten().index_fill(0, hardest, True).view_as(random_forgery)

    rows, cols = (positive.triu() | skilled | hard).nonzero(as_tuple=True)
    logits = model.score(take(emb, rows), take(emb, cols))
    is_pos, is_skilled, is_hard = positive[rows, cols], skilled[rows, cols], hard[rows, cols]
    decide = (
        F.softplus(-logits[is_pos]).mean() + 0.7 * F.softplus(logits[is_skilled]).mean()
        + 0.3 * F.softplus(logits[is_hard]).mean()
    )  # fmt: skip

    # Ranking: for each genuine anchor, each true match must beat all of its forgeries.
    table = logits.new_full((len(writer), len(writer)), -1e4)
    table = table.index_put((rows, cols), logits)
    symmetric = is_pos | is_hard
    table = table.index_put((cols[symmetric], rows[symmetric]), logits[symmetric])
    negatives = table.masked_fill(~(skilled | hard | hard.T), -1e4).logsumexp(1)
    a, p = positive.nonzero(as_tuple=True)
    rank = F.softplus(negatives[a] - table[a, p]).mean()
    return decide + 0.5 * rank


@torch.no_grad()
def embed_all(model, images: np.ndarray, device: torch.device, batch: int = 64) -> Embedding:
    model.eval()
    chunks = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(images[start : start + batch]).to(device).float().div_(255)[:, None]
        chunks.append(model.embed(x))
    return {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}


@torch.no_grad()
def score_pairs(model, emb: Embedding, left: np.ndarray, right: np.ndarray, batch: int = 1024) -> np.ndarray:
    device = emb["global"].device
    left, right = torch.from_numpy(left).to(device), torch.from_numpy(right).to(device)
    parts = [
        model.score(take(emb, left[i : i + batch]), take(emb, right[i : i + batch])).float().cpu()
        for i in range(0, len(left), batch)
    ]
    return torch.cat(parts).numpy()


def validate(model, data: Signatures, device: torch.device) -> dict[str, float]:
    result, emb = {}, embed_all(model, data.images, device)
    left, right, label = verification_pairs(data.writer, data.genuine)
    scores = score_pairs(model, emb, left, right)
    for d in np.unique(data.dataset):
        rows = data.dataset[left] == d
        result[f"eer_{DATASETS[d]}"] = eer(scores[rows], label[rows])[0]
        result[f"auc_{DATASETS[d]}"] = auc(scores[rows], label[rows])
    result["eer_mean"] = float(np.mean([v for k, v in result.items() if k.startswith("eer_")]))
    result["threshold"] = eer(scores, label)[1]
    return result


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    rng, device = np.random.default_rng(args.seed), pick_device()
    everything, splits = load(), {d: split_writers(d) for d in args.datasets}
    train_set = everything.for_writers(w for s in splits.values() for w in s["train"])
    val_set = everything.for_writers(w for s in splits.values() for w in s["val"])
    del everything
    if args.synthetic_per_batch:
        train_set = train_set.join(make(seed=args.seed))

    model = MODELS[args.model]().to(device)
    if isinstance(model, SigNet):
        # The paper's 0.9 "momentum rate" is RMSprop's decay (Keras `rho`). As PyTorch `momentum` it
        # multiplies the step size by up to 10 and the network collapses to a constant.
        optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-4, alpha=0.9, eps=1e-8, weight_decay=5e-4)
        loss_fn, warmup = contrastive_loss, 0
        rate = lambda step: 1.0 if step < 0.6 * args.steps else 0.1
    else:
        backbone = set(model.backbone.parameters())
        groups = [
            {"params": list(backbone), "lr": args.lr, "weight_decay": 0.05},
            {"params": [p for p in model.parameters() if p not in backbone and p.ndim > 1], "lr": 3 * args.lr, "weight_decay": 0.05},
            {"params": [p for p in model.parameters() if p not in backbone and p.ndim <= 1], "lr": 10 * args.lr, "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(groups)
        loss_fn, warmup = matching_loss, 100
        rate = lambda step: min(1, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    average = copy.deepcopy(model).eval().requires_grad_(False)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args) | {"splits": splits}, indent=2))
    log = (out / "log.jsonl").open("w")
    best, stale, started, running = math.inf, 0, time.time(), 0.0
    batches = writer_batches(train_set, args.writers_per_batch, args.synthetic_per_batch, rng)
    for step in range(1, args.steps + 1):
        model.train()
        index = next(batches)
        x = torch.from_numpy(train_set.images[index]).to(device).float().div_(255)[:, None]
        writer = torch.from_numpy(train_set.writer[index]).to(device)
        genuine = torch.from_numpy(train_set.genuine[index]).to(device)
        loss = loss_fn(model, model.embed(augment(x)), writer, genuine)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            decay = min(0.995, step / (step + 10))
            for ours, theirs in zip(average.state_dict().values(), model.state_dict().values()):
                if ours.dtype.is_floating_point:
                    ours.lerp_(theirs, 1 - decay)
                else:
                    ours.copy_(theirs)
        if step % 20 == 0:  # .item() forces a GPU sync, so don't do it every step
            running = loss.item()
        if step % args.eval_every == 0 or step == args.steps:
            row = {"step": step, "loss": running, "minutes": (time.time() - started) / 60, **validate(average, val_set, device)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print("  ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
            stale += 1
            if row["eer_mean"] < best:
                best, stale = row["eer_mean"], 0
                torch.save({"model": args.model, "state": average.state_dict(), "threshold": row["threshold"], "val": row}, out / "best.pt")
            if stale >= args.patience:
                print(f"no improvement in {stale} validations: stopping")
                break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="strokematch")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--writers-per-batch", type=int, default=7)
    parser.add_argument("--synthetic-per-batch", type=int, default=2, help="procedurally drawn writers per batch; 0 disables")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--patience", type=int, default=2, help="stop after this many validations without improvement")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
