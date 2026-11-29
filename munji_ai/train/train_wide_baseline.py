"""Train the wide-baseline model and judge it on bars W and X (docs/wide_baseline.md).

    python -m munji_ai.train.train_wide_baseline              # train, then the bars
    python -m munji_ai.train.train_wide_baseline --eval-only  # the bars for the saved model

Data: data/cache/wide_templates_ptbxl.npz and wide_templates_chapman.npz
(python -m munji_ai.data.wide_templates).

Truth: wide when the global QRS (GE 12SL, PTB-XL+) is 120 ms or more, narrow
under 110 ms (AHA/ACCF/HRS 2009: complete BBB from 120 ms, incomplete 110 to
119). Templates at 110 to 119 ms, or with no measure, are not trained on and
not in the wide/narrow lines; they are reported.

Patients: PTB-XL folds 1 to 8 split by patient 80/20 into fit and tune (crc32,
stratified by having a wide template); fold 9 for bar W only; fold 10 never
read. Chapman val for bar X only.

Threshold (set on tune, before fold 9 is seen): the highest score that keeps
95% of tune's wide templates called wide. A missed wide baseline lets an SVT
in that patient be named SVT, not "WCT, possible VT"; a narrow one called wide
only escalates that patient's SVT alerts, the side the standard takes.

Epoch kept: the highest tune AUROC; ties broken by the lower tune loss.

Exit code 0 when bars W and X pass, 2 when not.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..config import CACHE_DIR
from ..models import wide_baseline as M
from .train_template_comparator import auroc, boot_ci, pick_device

WIDE_MS, NARROW_MS = 120.0, 110.0
SENS_TUNE = 0.95
BAR_W = {"wide": 0.90, "narrow": 0.95, "CLBBB": 0.95, "CRBBB": 0.95}
BAR_X = {"normal": 0.90}
REPORT_W = ("IRBBB", "ILBBB", "IVCD", "PACE", "WPW", "LAFB", "LPFB")
REPORT_X = ("RBBB_code", "LBBB_code", "IVB", "WPW", "VPE")
TUNE_FRAC = 0.2
OUT = Path("checkpoints/wide_baseline")


# ------------------------------------------------------------------ data
def load(path: Path) -> dict:
    return dict(np.load(path, allow_pickle=False))


def truth(qrs: np.ndarray) -> np.ndarray:
    """1 wide, 0 narrow, -1 neither (110 to 119 ms, or no measure)."""
    q = np.asarray(qrs, float)
    y = np.full(len(q), -1, int)
    y[q >= WIDE_MS] = 1
    y[q < NARROW_MS] = 0
    return y


def split_fit_tune(patients: np.ndarray, wide: np.ndarray, frac: float = TUNE_FRAC) -> np.ndarray:
    """True for tune: patients by crc32, stratified by having a wide template."""
    pats = np.unique(patients)
    has = {p: bool(wide[patients == p].any()) for p in pats}
    tune = set()
    for flag in (True, False):
        group = sorted((p for p in pats if has[p] == flag), key=lambda p: zlib.crc32(p.encode()))
        tune |= set(group[:int(round(frac * len(group)))])
    return np.array([p in tune for p in patients])


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + batch]).to(device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def threshold_for(p_wide: np.ndarray, sens: float = SENS_TUNE) -> float:
    """The highest threshold that calls at least sens of these wide templates wide."""
    if len(p_wide) == 0:
        return 0.5
    return float(np.quantile(p_wide, 1.0 - sens, method="lower"))


# ------------------------------------------------------------------ training
def train(fit_x, fit_y, tune_x, tune_y, device, epochs=40, batch=256, lr=1e-3, patience=8, width=24, seed=0,
          log=print):
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    model = M.WideBaseline(width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos = max(float(fit_y.mean()), 1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=device))
    best, best_key, best_state, since = None, None, None, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        order = gen.permutation(len(fit_x))
        total = 0.0
        for i in range(0, len(order), batch):
            j = order[i:i + batch]
            xb = torch.from_numpy(M.augment(fit_x[j], gen)).to(device)
            yb = torch.from_numpy(fit_y[j].astype(np.float32)).to(device)
            loss = lossf(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(j)
        sched.step()
        p = predict(model, tune_x, device)
        pc = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
        tl = float(-np.mean(tune_y * np.log(pc) + (1 - tune_y) * np.log(1 - pc)))
        au = auroc(tune_y, p)
        thr = threshold_for(p[tune_y == 1])
        spec = float((p[tune_y == 0] <= thr).mean()) if (tune_y == 0).any() else float("nan")
        log(f"  epoch {ep:2d}: loss {total / len(order):.4f}; tune: loss {tl:.4f}, AUROC {au:.4f}, "
            f"threshold {thr:.3f}, narrow called narrow {100 * spec:.1f}%, {time.time() - t0:.0f} s")
        key = (round(au, 4), -tl)
        if best_key is None or key > best_key:
            best_key, since = key, 0
            best = {"epoch": ep, "threshold": thr, "tune_auroc": au, "tune_loss": tl, "tune_spec": spec}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    return model, best


# ------------------------------------------------------------------ bars
def _line(name: str, called: np.ndarray, mask: np.ndarray, pid: np.ndarray, want: float | None, invert=False):
    n = int(mask.sum())
    if n == 0:
        return f"  {name:<52} none in the data", (want is None)
    hit = ~called if invert else called
    r = float(hit[mask].mean())
    lo, hi = boot_ci(hit, mask, pid)
    if want is None:
        return f"  {name:<52} {100 * r:6.2f}% ({100 * lo:.1f}-{100 * hi:.1f}), n {n}  (reported)", True
    ok = r >= want
    return (f"  {name:<52} {100 * r:6.2f}% ({100 * lo:.1f}-{100 * hi:.1f}), n {n}  (at least {100 * want:.0f}%)  ->  "
            f"{'PASS' if ok else 'FAIL'}"), ok


def bar_w(p: np.ndarray, d: dict, thr: float) -> tuple:
    called = p > thr
    y = truth(d["qrs"])
    pid = d["patient"]
    lines, ok = [], True
    for name, mask, want, inv in (
            ("wide (global QRS 120 ms or more) called wide", y == 1, BAR_W["wide"], False),
            ("narrow (global QRS under 110 ms) called narrow", y == 0, BAR_W["narrow"], True),
            ("complete LBBB (cardiologists) called wide", d["CLBBB"].astype(bool), BAR_W["CLBBB"], False),
            ("complete RBBB (cardiologists) called wide", d["CRBBB"].astype(bool), BAR_W["CRBBB"], False)):
        ln, good = _line(name, called, mask, pid, want, inv)
        lines.append(ln)
        ok &= good
    q = np.asarray(d["qrs"], float)
    lines.append(_line("global QRS 110 to 119 ms called wide", called, (q >= NARROW_MS) & (q < WIDE_MS), pid, None)[0])
    for k in REPORT_W:
        lines.append(_line(f"{k} called wide", called, d[k].astype(bool), pid, None)[0])
    lines.append(_line("pacemaker signal pattern (PTB-XL metadata) called wide", called, d["pacemaker"].astype(bool),
                       pid, None)[0])
    lines.append(f"  AUROC (wide against narrow): {auroc((y[y >= 0] == 1).astype(int), p[y >= 0]):.4f}")
    return lines, ok


def bar_x(p: np.ndarray, d: dict, thr: float) -> tuple:
    called = p > thr
    pid = d["patient"]
    ln, ok = _line("normal ECGs (sinus rhythms, no other code) called narrow", called, d["normal"].astype(bool),
                   pid, BAR_X["normal"], True)
    lines = [ln]
    for k in REPORT_X:
        lines.append(_line(f"{k} called wide (code mixes, see docs)", called, d[k].astype(bool), pid, None)[0])
    return lines, ok


# ------------------------------------------------------------------ main
def save(path: Path, model, best: dict, width: int, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "width": width, "version": M.VERSION, **best, "info": info}, path)


def load_model(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = M.WideBaseline(ck["width"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args(argv)
    ptb_path = a.cache / "wide_templates_ptbxl.npz"
    if not ptb_path.exists():
        print(f"missing {ptb_path} (python -m munji_ai.data.wide_templates)")
        return 1
    device = pick_device(a.device)
    d = load(ptb_path)
    X = M.prep(d["X"])
    y = truth(d["qrs"])
    tr, va = d["split"] == "train", d["split"] == "val"
    ck_path = a.out / "wide_baseline.pt"
    if a.eval_only:
        model, ck = load_model(ck_path, device)
        thr = float(ck["threshold"])
    else:
        use = tr & (y >= 0)
        tune = split_fit_tune(d["patient"][use], y[use] == 1)
        fit_i, tune_i = np.flatnonzero(use)[~tune], np.flatnonzero(use)[tune]
        print(f"fit {len(fit_i)} templates ({int(y[fit_i].sum())} wide), tune {len(tune_i)} "
              f"({int(y[tune_i].sum())} wide); {M.n_params(M.WideBaseline(a.width))} parameters; device {device}")
        model, best = train(X[fit_i], y[fit_i], X[tune_i], y[tune_i], device, a.epochs, a.batch, a.lr, a.patience,
                            a.width, a.seed)
        thr = best["threshold"]
        save(ck_path, model, best, a.width, {"fit": int(len(fit_i)), "tune": int(len(tune_i))})
        print(f"kept epoch {best['epoch']}: tune AUROC {best['tune_auroc']:.4f}, threshold {thr:.3f} (95% of "
              f"tune's wide called wide), tune narrow called narrow {100 * best['tune_spec']:.1f}%  ->  {ck_path}")
    p = predict(model, X[va], device)
    dv = {k: v[va] for k, v in d.items()}
    lw, okw = bar_w(p, dv, thr)
    print(f"\nBAR W, PTB-XL fold 9: {len(np.unique(dv['patient']))} patients never trained or tuned on "
          f"(threshold {thr:.3f} from tune)")
    print("\n".join(lw))
    print(f"  BAR W  ->  {'PASS' if okw else 'FAIL'}")
    ch_path = a.cache / "wide_templates_chapman.npz"
    okx, lx = False, ["  no Chapman templates: bar X cannot be judged"]
    if ch_path.exists():
        c = load(ch_path)
        pc = predict(model, M.prep(c["X"]), device)
        lx, okx = bar_x(pc, c, thr)
        print(f"\nBAR X, Chapman val (external): {len(c['X'])} ECGs")
    else:
        print("\nBAR X")
    print("\n".join(lx))
    print(f"  BAR X  ->  {'PASS' if okx else 'FAIL'}")
    (a.out / "bars.json").write_text(json.dumps({"threshold": thr, "W": {"passed": bool(okw), "lines": lw},
                                                 "X": {"passed": bool(okx), "lines": lx}}, indent=1))
    return 0 if okw and okx else 2


if __name__ == "__main__":
    raise SystemExit(main())
