"""Train the delineator (P, QRS, T boundaries) on LUDB.

    python experiments/qrs_delineation.py --download --sets ludb   # once: data/ludb
    python -m munji_ai.train.train_delineator --ludb data/ludb
    python -m munji_ai.train.train_delineator --ludb data/ludb --max-records 10 --epochs 2   # smoke

Data: every lead of every LUDB record in the train split (data/delineation.py;
by record, one subject each, its own split key, so the MUNJI test set is not
involved). LUDB's own test records are not read here: they are for the gate
(experiments/delineator_gate.py), once.

Selection is on the validation split, on what the gate asks of QRS
duration: |mean error| + SD (ms), lower is better, among epochs whose QRS
detection F1 is at least MIN_QRS_F1. The checkpoint is written on every
improvement, so an interruption loses nothing (the lesson of train_beat.py).

Training inputs are random crops of CROP_SEC with augmentation: Gaussian
noise, baseline wander and polarity flips. A flip changes no boundary, and
the patch's lead and electrode placement differ from LUDB's leads, so the
model should not depend on a wave's sign.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import TARGET_FS
from ..data.delineation import IGNORE, WAVES, build_ludb, wave_scores
from ..models.delineator import build
from .train_beat import pick_device

CROP_SEC = 8.0
MIN_QRS_F1 = 0.95          # engineering: an epoch that loses QRS complexes is not a candidate
WEIGHT_CAP = 8.0           # as for the beat segmenter (class_weights_from_masks)


def class_weights(Y: np.ndarray, cap: float = WEIGHT_CAP) -> torch.Tensor:
    """Inverse-frequency weights over labelled samples, capped."""
    y = Y[Y != IGNORE].ravel()
    total = max(y.size, 1)
    w = [min(total / (len(WAVES) * max(int((y == i).sum()), 1)), cap) for i in range(len(WAVES))]
    return torch.tensor(w, dtype=torch.float32)


def loss_fn(logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor,
            dice_weight: float = 0.5) -> torch.Tensor:
    """Weighted cross-entropy plus soft Dice per wave class, IGNORE left out of both."""
    ce = F.cross_entropy(logits, target.long(), weight=weights, ignore_index=IGNORE)
    valid = (target != IGNORE).unsqueeze(1).float()
    probs = F.softmax(logits, dim=1) * valid
    oh = F.one_hot(target.clamp_min(0).long(), len(WAVES)).permute(0, 2, 1).float() * valid
    inter = (probs * oh).sum(dim=(0, 2))
    denom = probs.sum(dim=(0, 2)) + oh.sum(dim=(0, 2))
    dice = 1.0 - (2 * inter + 1e-6) / (denom + 1e-6)
    present = oh.sum(dim=(0, 2)) > 0
    present[0] = False                      # background: cross-entropy covers it
    d = dice[present].mean() if present.any() else logits.new_zeros(())
    return ce + dice_weight * d


def augment(x: np.ndarray, rng: np.random.Generator, fs: int = TARGET_FS) -> np.ndarray:
    """Noise, baseline wander, polarity flip, on a normalised window."""
    n = x.size
    t = np.arange(n) / fs
    y = x + rng.normal(0, rng.uniform(0.0, 0.15), n)
    y = y + rng.uniform(0, 0.5) * np.sin(2 * np.pi * rng.uniform(0.05, 0.4) * t + rng.uniform(0, 2 * np.pi))
    if rng.random() < 0.5:
        y = -y
    return y.astype(np.float32)


def crop_batch(X: np.ndarray, Y: np.ndarray, idx: np.ndarray, crop: int,
               rng: np.random.Generator, train: bool) -> tuple:
    xs, ys = [], []
    for i in idx:
        x, y = X[i], Y[i]
        if crop < x.size:
            s = int(rng.integers(0, x.size - crop + 1))
            x, y = x[s:s + crop], y[s:s + crop]
        xs.append(augment(x, rng) if train else x)
        ys.append(y)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys).astype(np.int64))


@torch.no_grad()
def evaluate(model, X: np.ndarray, Y: np.ndarray, device, batch: int = 64) -> dict:
    model.eval()
    preds = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).to(device)
        preds.append(model(x).argmax(dim=1).cpu().numpy().astype(np.int8))
    return wave_scores(Y, np.concatenate(preds) if preds else np.zeros_like(Y))


def selection_score(s: dict) -> float:
    q = s["QRS"]
    if not np.isfinite(q["f1"]) or q["f1"] < MIN_QRS_F1:
        return float("inf")
    m, sd = q["duration"]
    return abs(m) + sd


def save_atomic(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(train_d: dict, val_d: dict, out: Path, epochs: int = 60, batch: int = 32,
          lr: float = 2e-3, crop_sec: float = CROP_SEC, device: str = "auto",
          seed: int = 0, log=print) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = pick_device(device)
    model = build().to(dev)
    weights = class_weights(train_d["Y"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = max(1, int(np.ceil(len(train_d["X"]) / batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    crop = int(crop_sec * TARGET_FS)
    best = {"score": float("inf"), "epoch": None}
    log(f"device {dev} | train {len(train_d['X'])} leads, val {len(val_d['X'])} | "
        f"weights {[round(float(w), 2) for w in weights]}")
    for ep in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        order = rng.permutation(len(train_d["X"]))
        for k in range(steps):
            idx = order[k * batch:(k + 1) * batch]
            if not len(idx):
                continue
            x, y = crop_batch(train_d["X"], train_d["Y"], idx, crop, rng, train=True)
            loss = loss_fn(model(x.to(dev)), y.to(dev), weights)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        s = evaluate(model, val_d["X"], val_d["Y"], dev)
        score = selection_score(s)
        q = s["QRS"]
        log(f"epoch {ep:3d}  loss {total / max(len(order), 1):.4f}  "
            f"F1 P {s['P']['f1']:.3f} QRS {q['f1']:.3f} T {s['T']['f1']:.3f}  "
            f"QRS duration {q['duration'][0]:+.1f} +/- {q['duration'][1]:.1f} ms  "
            f"({time.time() - t0:.0f} s){'  *' if score < best['score'] else ''}")
        if score < best["score"]:
            best = {"score": score, "epoch": ep, "val": s}
            save_atomic({"state_dict": model.state_dict(), "epoch": ep, "classes": list(WAVES),
                         "fs": TARGET_FS, "val": s, "score": score,
                         "trained_on": "LUDB train split, every lead"}, out)
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ludb", type=Path, default=Path("data/ludb"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/delineator.pt"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-records", type=int, default=0, help="per split, for a smoke run")
    a = ap.parse_args(argv)
    tr = build_ludb(a.ludb, "train", a.max_records)
    va = build_ludb(a.ludb, "val", a.max_records)
    if not len(tr["X"]) or not len(va["X"]):
        print(f"no LUDB records under {a.ludb}: python experiments/qrs_delineation.py --download --sets ludb")
        return 1
    print(f"LUDB train {len(set(tr['record']))} records, val {len(set(va['record']))} records "
          "(test records are not read)")
    best = train(tr, va, a.out, a.epochs, a.batch, a.lr, device=a.device, seed=a.seed)
    if best["epoch"] is None:
        print(f"no epoch reached QRS F1 {MIN_QRS_F1}; nothing saved")
        return 1
    q = best["val"]["QRS"]
    print(f"\nbest epoch {best['epoch']}: QRS duration {q['duration'][0]:+.1f} +/- {q['duration'][1]:.1f} ms "
          f"(validation), saved {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
