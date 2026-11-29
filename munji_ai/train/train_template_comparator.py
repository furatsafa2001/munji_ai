"""Train the template comparator (Model 5), then judge it on bar A.

    python -m munji_ai.train.train_template_comparator                # train, tune, then bar A on val
    python -m munji_ai.train.train_template_comparator --epochs 2     # smoke test
    python -m munji_ai.train.train_template_comparator --eval-only    # bar A again, from the saved model

Data: data/cache/template_pairs_{train,val}.npz (python -m munji_ai.data.template_pairs). With
--vtac, also data/cache/vtac_pairs_train.npz (python -m munji_ai.data.vtac_pairs); off since 29
November, as VTaC labels alarms, not beats (docs/template_comparator.md).
The model, its input and why: munji_ai/models/template_comparator.py. The bars:
docs/template_comparator.md.

Who is used for what (inter-patient throughout, as EC57 and de Chazal 2004 ask)
-------------------------------------------------------------------------------
- train patients (Icentia11k's, and VTaC's training patients with --vtac),
  split by patient into fit (80%) and tune (20%), the patients with
  ventricular beats spread over both: the model learns on fit; tune picks the
  epoch and the threshold.
- val patients: bar A only, at the end. Nothing is chosen on them.
- test patients: never read (the template pairs hold none).

The threshold
-------------
The lowest at which, on tune, no more than bar A's limits are called
ventricular: 1% of normal beats, 2% of normal beats at 100 bpm or more, 5% of
supraventricular beats. The limits follow the AHA goals for rhythm analysis
(Kerber et al. 1997, as AAMI DF80 applies them): specificity over 99% on
normal sinus rhythm and over 95% on other rhythms. Runs 1 and 2 set it at
half of them, a margin of ours with no source; it cost about 30 points of
ventricular beats caught, so run 3 sets it at the limits themselves (29
November). The operating point is still set before val is seen. A beat is called ventricular when
its score is above the threshold, and the threshold is never under 0.5:
with the weighted loss, 0.5 is where ventricular and not are equally likely,
and going lower would call beats ventricular on less than even evidence
(ours). The epoch kept is the one that catches the
most ventricular beats on tune at its threshold; the lower loss on tune
breaks ties (when every ventricular beat is caught, the margin still counts).

Bar A, on val (fixed 28 November, before any training)
------------------------------------------------------
normal beats called ventricular 1% or less; normal at 100 bpm or more 2% or
less; supraventricular 5% or less; ventricular beats caught: more than the
current rule (rules/beat_match.unlike) at the same rate on normal beats.
Reported with each: a 95% interval from resampling patients (1,000 times),
and the worst patients, since the alert works patient by patient.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..config import CACHE_DIR, TARGET_FS, VT_MIN_BPM
from ..models import template_comparator as M
from ..rules import beat_match as bm

LIMITS = {"N": 0.01, "N_fast": 0.02, "S": 0.05}   # bar A
TARGET = dict(LIMITS)                              # where the threshold is set, on tune: bar A's limits
FLOOR = 0.5                                        # never below the balanced point of the weighted loss (ours)
TUNE_FRAC = 0.20
OUT = Path("checkpoints/template_comparator")


def pick_device(requested: str = "auto") -> torch.device:
    """A local copy, as in the other training scripts."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ------------------------------------------------------------------ data
def load(path: Path, fs: int = TARGET_FS) -> dict:
    """One split of template pairs, ready for the model."""
    d = dict(np.load(path, allow_pickle=False))
    pidx = d["pidx"].astype(int)
    tpl = d["tpl_wide"].astype(np.float64)
    beats = d["beat"].astype(np.float64)
    X = np.zeros((len(beats), 2, M.sizes(fs)[1]), np.float32)
    for k in np.unique(pidx):
        rows = np.flatnonzero(pidx == k)
        X[rows] = M.pair_inputs(beats[rows], tpl[k], fs)
    cls = d["cls"].astype(str)
    return {"X": X, "y": (cls == "V").astype(np.float32), "cls": cls, "bpm": d["bpm"].astype(float),
            "pid": d["patient"].astype(str)[pidx], "shape": d["shape"].astype(float),
            "size": d["size"].astype(float)}


def take(d: dict, rows: np.ndarray) -> dict:
    return {k: v[rows] for k, v in d.items()}


def join(a: dict, b: dict) -> dict:
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def split_patients(pid: np.ndarray, y: np.ndarray, frac: float = TUNE_FRAC) -> np.ndarray:
    """Rows of the tune patients: frac of the patients with ventricular beats
    and frac of the others, chosen by a hash of the patient (no randomness)."""
    pats = np.unique(pid)
    has_v = {p for p in np.unique(pid[y > 0])}
    tune = set()
    for group in ([p for p in pats if p in has_v], [p for p in pats if p not in has_v]):
        ranked = sorted(group, key=lambda p: zlib.crc32(("tune:" + p).encode()))
        tune |= set(ranked[:int(round(frac * len(ranked)))])
    return np.isin(pid, list(tune))


# ------------------------------------------------------------------ scoring
def groups(cls: np.ndarray, bpm: np.ndarray) -> dict:
    return {"N": cls == "N", "N_fast": (cls == "N") & (bpm >= VT_MIN_BPM), "S": cls == "S", "V": cls == "V"}


def rates(called: np.ndarray, cls: np.ndarray, bpm: np.ndarray) -> dict:
    """Share of each group called ventricular (for V: the beats caught), and its size."""
    out = {}
    for g, m in groups(cls, bpm).items():
        out[g] = (float(called[m].mean()) if m.any() else float("nan"), int(m.sum()))
    return out


def limit_threshold(scores: np.ndarray, rate: float) -> float:
    """The lowest threshold with at most floor(rate * n) of these scores above it."""
    if len(scores) == 0:
        return -np.inf
    s = np.sort(scores)[::-1]
    k = int(np.floor(rate * len(s)))
    return float(s[k]) if k < len(s) else -np.inf


def bar_threshold(p: np.ndarray, cls: np.ndarray, bpm: np.ndarray, limits: dict = TARGET) -> float:
    g = groups(cls, bpm)
    return max(limit_threshold(p[g[k]], r) for k, r in limits.items())


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve from ranks (ties averaged)."""
    y = np.asarray(y) > 0
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    r = np.empty(len(p))
    sp = np.asarray(p)[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def boot_ci(called: np.ndarray, mask: np.ndarray, pid: np.ndarray, n: int = 1000, seed: int = 0) -> tuple:
    """95% interval of the pooled share of mask called, resampling patients."""
    rng = np.random.default_rng(seed)
    pats = np.unique(pid[mask])
    if len(pats) == 0:
        return (float("nan"), float("nan"))
    hit = {p: (int(called[mask & (pid == p)].sum()), int((mask & (pid == p)).sum())) for p in pats}
    h = np.array([hit[p][0] for p in pats])
    t = np.array([hit[p][1] for p in pats])
    idx = rng.integers(0, len(pats), (n, len(pats)))
    vals = h[idx].sum(1) / np.maximum(t[idx].sum(1), 1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + batch]).to(device))).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ------------------------------------------------------------------ training
def train(fit: dict, tune: dict, device, epochs: int = 40, batch: int = 256, lr: float = 1e-3,
          patience: int = 8, width: int = 32, seed: int = 0, log=None) -> tuple:
    log = log or (lambda s: print(s, flush=True))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = M.TemplateComparator(width).to(device)
    n_pos = float(fit["y"].sum())
    pos_weight = torch.tensor([(len(fit["y"]) - n_pos) / max(n_pos, 1.0)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    Xf, yf = torch.from_numpy(fit["X"]), torch.from_numpy(fit["y"])
    best, best_key, since = None, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        order = torch.randperm(len(Xf), generator=gen)
        for i in range(0, len(order), batch):
            j = order[i:i + batch]
            xb = M.augment(Xf[j], gen).to(device)
            yb = yf[j].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(j)
        sched.step()
        p = predict(model, tune["X"], device)
        thr = max(bar_threshold(p, tune["cls"], tune["bpm"]), FLOOR)
        r = rates(p > thr, tune["cls"], tune["bpm"])
        auc = auroc(tune["y"], p)
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        tune_loss = float(-np.mean(tune["y"] * np.log(pc) + (1 - tune["y"]) * np.log(1 - pc)))
        key = (round(r["V"][0], 4), -tune_loss)
        log(f"  epoch {ep:>2}: loss {total / len(order):.4f}; tune: loss {tune_loss:.4f}, AUROC {auc:.4f}, "
            f"threshold {thr:.3f}, "
            f"ventricular caught {100 * r['V'][0]:.1f}% (N {100 * r['N'][0]:.2f}%, N>=100 {100 * r['N_fast'][0]:.2f}%, "
            f"S {100 * r['S'][0]:.2f}%), {time.time() - t0:.0f} s")
        if best_key is None or key > best_key:
            best_key, since = key, 0
            best = {"state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "epoch": ep, "threshold": thr, "tune_auroc": auc,
                    "tune": {g: v[0] for g, v in r.items()}}
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best["state"])
    return model, best


# ------------------------------------------------------------------ tune diagnostic
def tune_report(p: np.ndarray, d: dict, out: Path | None = None, top: int = 24) -> list:
    """Why the threshold sits where it does, from tune patients only (val is
    not used). For each group, the threshold its own target would give and the
    ventricular beats caught there; then the supraventricular beats scored
    above the normal beats' threshold, by patient. With out, the top of them
    are saved (tune_s_high.npz, and a picture when matplotlib is there) so the
    beats can be looked at: aberrant, or labelled wrong."""
    g = groups(d["cls"], d["bpm"])
    lines = ["", "TUNE DIAGNOSTIC (tune patients only; val not used)"]
    thr_by = {k: limit_threshold(p[g[k]], r) for k, r in TARGET.items()}
    binding = max(thr_by, key=thr_by.get)
    for k, t in thr_by.items():
        t = max(t, FLOOR)
        caught = float((p[g["V"]] > t).mean()) if g["V"].any() else float("nan")
        lines.append(f"  threshold from {k} alone (at most {100 * TARGET[k]:.2f}%): {t:.3f}, "
                     f"ventricular caught there {100 * caught:.1f}%" + ("   <- sets the threshold" if k == binding else ""))
    t_n = max(thr_by["N"], thr_by["N_fast"], FLOOR)
    hi = g["S"] & (p > t_n)
    lines.append(f"  supraventricular beats above the normal beats' threshold {t_n:.3f}: {int(hi.sum())} of {int(g['S'].sum())}")
    if hi.any():
        pats, cnt = np.unique(d["pid"][hi], return_counts=True)
        order = np.argsort(-cnt, kind="stable")[:8]
        lines.append("  by patient: " + ", ".join(
            f"{pats[i]} {cnt[i]} of {int((g['S'] & (d['pid'] == pats[i])).sum())}" for i in order))
        if out is not None:
            rows = np.flatnonzero(hi)
            rows = rows[np.argsort(-p[rows], kind="stable")][:top]
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / "tune_s_high.npz", X=d["X"][rows], pid=d["pid"][rows], score=p[rows], bpm=d["bpm"][rows])
            lines.append(f"  the top {len(rows)} saved: {out / 'tune_s_high.npz'}")
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                n = len(rows)
                cols = min(6, n)
                fig, axs = plt.subplots((n + cols - 1) // cols, cols, figsize=(2.4 * cols, 1.9 * ((n + cols - 1) // cols)),
                                        squeeze=False)
                t_ms = (np.arange(d["X"].shape[-1]) - M.sizes(TARGET_FS)[0]) * 1000 / TARGET_FS
                for ax, r in zip(axs.flat, rows):
                    ax.plot(t_ms, d["X"][r, 1], color="0.6", lw=1, label="template")
                    ax.plot(t_ms, d["X"][r, 0], color="C3", lw=1, label="beat (S)")
                    ax.set_title(f"{d['pid'][r].split(':')[-1]}  {p[r]:.3f}", fontsize=7)
                    ax.tick_params(labelsize=6)
                for ax in list(axs.flat)[n:]:
                    ax.axis("off")
                axs.flat[0].legend(fontsize=6)
                fig.tight_layout()
                fig.savefig(out / "tune_s_high.png", dpi=110)
                plt.close(fig)
                lines.append(f"  picture: {out / 'tune_s_high.png'}")
            except ImportError:
                pass
    return lines


# ------------------------------------------------------------------ bar A
def bar_a(p: np.ndarray, thr: float, val: dict) -> tuple:
    """(lines, passed) of bar A on val."""
    called = p > thr
    cls, bpm, pid = val["cls"], val["bpm"], val["pid"]
    g = groups(cls, bpm)
    r = rates(called, cls, bpm)
    rule = bm.unlike(val["shape"], val["size"])
    rr = rates(rule, cls, bpm)
    lines, ok = [], True
    names = {"N": "normal beats called ventricular", "N_fast": "normal beats at 100 bpm or more",
             "S": "supraventricular beats called ventricular", "V": "ventricular beats caught"}
    lines.append(f"  {'':<44}{'model':>9}{'95% (patients)':>18}{'n':>8}{'current rule':>14}")
    for k in ("N", "N_fast", "S", "V"):
        lo, hi = boot_ci(called, g[k], pid)
        lines.append(f"  {names[k]:<44}{100 * r[k][0]:>8.2f}%{f'{100 * lo:.2f}-{100 * hi:.2f}%':>18}{r[k][1]:>8}"
                     f"{100 * rr[k][0]:>13.2f}%")
    for k, lim in LIMITS.items():
        good = not np.isnan(r[k][0]) and r[k][0] <= lim
        ok &= good
        lines.append(f"  {names[k]}: {100 * r[k][0]:.2f}% (at most {100 * lim:.0f}%)  ->  {'PASS' if good else 'FAIL'}")
    # the model against the rule at the rule's own rate on normal beats
    thr_m = limit_threshold(p[g["N"]], rr["N"][0])
    caught_m = float((p[g["V"]] > thr_m).mean()) if g["V"].any() else float("nan")
    better = caught_m > rr["V"][0]
    ok &= better
    lines.append(f"  at the current rule's {100 * rr['N'][0]:.2f}% on normal beats: model catches "
                 f"{100 * caught_m:.1f}% of ventricular beats, the rule {100 * rr['V'][0]:.1f}%  ->  "
                 f"{'PASS' if better else 'FAIL'}")
    lines.append(f"  AUROC (ventricular against all others): {auroc(val['y'], p):.4f}")
    # patient by patient: the alert lives or dies there
    per = []
    for q in np.unique(pid):
        m = pid == q
        nf, v = g["N_fast"] & m, g["V"] & m
        per.append((q, called[nf].mean() if nf.sum() >= 20 else np.nan, int(nf.sum()),
                    called[v].mean() if v.sum() >= 10 else np.nan, int(v.sum())))
    worst_n = sorted([x for x in per if not np.isnan(x[1])], key=lambda x: -x[1])[:5]
    worst_v = sorted([x for x in per if not np.isnan(x[3])], key=lambda x: x[3])[:5]
    lines.append("  most normal beats at 100+ called ventricular, by patient (20+ such beats): "
                 + (", ".join(f"{q} {100 * a:.1f}% of {n}" for q, a, n, _, _ in worst_n) or "-"))
    lines.append("  fewest ventricular beats caught, by patient (10+ such beats): "
                 + (", ".join(f"{q} {100 * b:.1f}% of {n}" for q, _, _, b, n in worst_v) or "-"))
    return lines, ok


def train_size_limits(path: Path) -> list:
    """The size limits (models.template_comparator.size_limits) from the
    training pairs' labelled beats, each against its own patient's template,
    before the input's scaling and clipping."""
    z = np.load(path, allow_pickle=False)
    keep = np.isin(z["cls"], ("N", "S", "V"))
    beats = z["beat"][keep].astype(float)
    tpl = z["tpl_wide"][z["pidx"][keep]].astype(float)
    _, W, lag, _ = M.sizes(TARGET_FS)
    ratio = np.ptp(beats[:, lag:lag + W], axis=1) / np.maximum(np.ptp(tpl, axis=1), 1e-9)
    return list(M.size_limits(ratio))


def save(path: Path, model: nn.Module, best: dict, width: int, fs: int, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": M.VERSION, "state": model.state_dict(), "threshold": best["threshold"],
                "width": width, "fs": fs, "epoch": best["epoch"], "tune": best["tune"],
                "tune_auroc": best["tune_auroc"], "info": info}, path)


def load_model(path: Path, device="cpu") -> tuple:
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("version") != M.VERSION:
        raise ValueError(f"comparator checkpoint version {ck.get('version')}, expected {M.VERSION}")
    model = M.TemplateComparator(ck["width"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-only", action="store_true", help="bar A from the saved model, no training")
    ap.add_argument("--vtac", action="store_true",
                    help="add VTaC training patients (off since 29 November: VTaC labels alarms, not beats, and its "
                         "fast runs took in normal beats after a short VT)")
    a = ap.parse_args(argv)
    device = pick_device(a.device)
    paths = {s: a.cache / f"template_pairs_{s}.npz" for s in ("train", "val")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        print("missing " + ", ".join(missing) + ": build them with  python -m munji_ai.data.template_pairs --workers 4")
        return 1
    ck_path = a.out / "template_comparator.pt"
    t0 = time.time()
    if a.eval_only:
        model, ck = load_model(ck_path, device)
        best = {"threshold": ck["threshold"]}
        print(f"model: {ck_path} (epoch {ck['epoch']}, threshold {ck['threshold']:.3f})")
    else:
        data = load(paths["train"])
        vtac_path = a.cache / "vtac_pairs_train.npz"
        vtac_pids: list = []
        if a.vtac and vtac_path.exists():
            vt = load(vtac_path)
            vtac_pids = sorted(set(vt["pid"].tolist()))
            print(f"VTaC training patients added: {len(vtac_pids)}, {int(vt['y'].sum())} VT beats, "
                  f"{int((vt['cls'] == 'N').sum())} normal beats")
            data = join(data, vt)
        else:
            print("no VTaC" + (f" (no {vtac_path})" if a.vtac else ""))
        tune_rows = split_patients(data["pid"], data["y"])
        fit, tune = take(data, ~tune_rows), take(data, tune_rows)
        for name, d in (("fit", fit), ("tune", tune)):
            c = {k: int((d["cls"] == k).sum()) for k in ("N", "S", "V")}
            print(f"{name:<5} {len(np.unique(d['pid']))} patients ({len(np.unique(d['pid'][d['y'] > 0]))} with "
                  f"ventricular beats): N {c['N']}, of them {int(groups(d['cls'], d['bpm'])['N_fast'].sum())} at "
                  f"100+, S {c['S']}, V {c['V']}")
        print(f"device {device}; {M.n_params(M.TemplateComparator(a.width))} parameters")
        model, best = train(fit, tune, device, a.epochs, a.batch, a.lr, a.patience, a.width, a.seed)
        info = {"fit_patients": int(len(np.unique(fit["pid"]))), "tune_patients": int(len(np.unique(tune["pid"]))),
                "fit_beats": int(len(fit["y"])), "tune_beats": int(len(tune["y"])), "seed": a.seed,
                "limits": LIMITS, "target": TARGET, "floor": FLOOR,
                "vtac_patients": [q.split(":", 1)[1] for q in vtac_pids],
                "size_limits": train_size_limits(paths["train"])}
        print(f"size limits from training patients' labelled beats: {info['size_limits'][0]:.3f} to "
              f"{info['size_limits'][1]:.2f} times the template")
        save(ck_path, model, best, a.width, TARGET_FS, info)
        print(f"kept epoch {best['epoch']}: tune AUROC {best['tune_auroc']:.4f}, threshold {best['threshold']:.3f}, "
              f"ventricular caught {100 * best['tune']['V']:.1f}%  ->  {ck_path}")
        print("\n".join(tune_report(predict(model, tune["X"], device), tune, a.out)))
    val = load(paths["val"])
    p = predict(model, val["X"], device)
    lines, ok = bar_a(p, best["threshold"], val)
    print(f"\nBAR A, Icentia11k val: {len(np.unique(val['pid']))} patients never trained or tuned on "
          f"(threshold {best['threshold']:.3f} from tune)")
    print("\n".join(lines))
    print(f"  BAR A  ->  {'PASS' if ok else 'FAIL'}")
    (a.out / "bar_a.json").write_text(json.dumps({"passed": bool(ok), "threshold": best["threshold"],
                                                  "lines": lines}, indent=1))
    print(f"\n{time.time() - t0:.0f} s")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
