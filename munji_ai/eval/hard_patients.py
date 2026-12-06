"""Why does the beat model fail on these patients? Reads only.

    python -m munji_ai.eval.hard_patients
    python -m munji_ai.eval.hard_patients --patient ltafdb:47 --patient icentia11k:p00081

beat_fit found that the typical validation patient gets 97% of PVCs and 87% of
PACs, and a few patients far less. A patient scoring far below the rest can
have causes that call for different fixes:

    label     the expert's ectopic beats look like that patient's normal beats
              in timing and shape: a disagreement no training will learn away
    rhythm    PACs inside atrial fibrillation, where "premature atrial beat" has
              no fixed meaning, or wide beats that may be aberrant conduction
    context   PVCs next to other PVCs (couplets, runs): the known weakness
    model     clearly early or clearly different beats the model still calls
              normal: the fix belongs in training

For each patient, from its validation windows (patients the model never
trained on), every expert beat once (read from the window whose centre is
nearest, never at a window edge):

    counts    ectopic beats caught and missed, and what the missed were called
    timing    prematurity: the RR before the beat over the median normal-to-
              normal RR of the same window (1.0 on time, under 0.9 clearly
              early), and the pause after it on the same scale
    shape     correlation of the beat's QRS (-60 to +80 ms) with the median
              normal QRS of the same window (near 1 looks normal)
    rhythm    the expert's rhythm label at the beat, from the raw record
    context   alone, in a couplet, or in a run of 3 or more PVCs
    pictures  the median normal, caught and missed beat (-200 to +400 ms), and
              the windows with the most missed beats, as PNG

The same timing and shape figures are given for every ectopic beat of all
validation patients, as the reference a hard patient is compared with.

Reads only: trains nothing, writes only the pictures, never reads train or test.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .. import config as C
from ..data.windows import load_cache
from . import compare_beat as CB

FS = C.TARGET_FS
ID = C.BEAT_CLASS_ID
N, PAC, PVC, IGN = ID["N"], ID["PAC"], ID["PVC"], C.BEAT_IGNORE_ID
LETTER = {0: "-", N: "N", PAC: "A", PVC: "V"}
QRS = (int(round(-0.06 * FS)), int(round(0.08 * FS)))
SHAPE = (int(round(-0.20 * FS)), int(round(0.40 * FS)))
DEFAULT_PATIENTS = ("ltafdb:56", "incartdb:27", "ltafdb:118", "icentia11k:p00135",
                    "icentia11k:p00081", "ltafdb:47", "svdb:860")
NAN = float("nan")


def all_regions(mask) -> list:
    """Every beat region [(start, end, class)], ignore-marked ones included."""
    m = np.asarray(mask).astype(int)
    out, i, n = [], 0, len(m)
    while i < n:
        c = m[i]
        if c == 0:
            i += 1
            continue
        j = i
        while j < n and m[j] == c:
            j += 1
        out.append((i, j, c))
        i = j
    return out


def segment(x, centre: int, lo: int, hi: int):
    a, b = centre + lo, centre + hi
    return None if a < 0 or b > len(x) else np.asarray(x[a:b], dtype=float)


def corr(a, b) -> float:
    if a is None or b is None:
        return NAN
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else NAN


def window_beats(x, y, p=None, shapes: bool = True) -> list:
    """One row per expert beat of one window, edge beats left out."""
    regs = all_regions(y)
    cen = [(s + e) // 2 for s, e, _ in regs]
    cls = [int(c) for _, _, c in regs]
    nn = [cen[i] - cen[i - 1] for i in range(1, len(regs)) if cls[i] == N and cls[i - 1] == N]
    rr0 = float(np.median(nn)) if len(nn) >= 3 else NAN
    segs = [segment(x, cen[i], *QRS) for i in range(len(regs)) if cls[i] == N]
    segs = [s for s in segs if s is not None]
    tmpl = np.median(segs, axis=0) if len(segs) >= 3 else None
    k_of = CB.stretch(cls)
    rows = []
    for i, (s, e, c) in enumerate(regs):
        if c == IGN or s == 0 or e >= len(y):
            continue
        pre = (cen[i] - cen[i - 1]) / rr0 if i > 0 and not np.isnan(rr0) else NAN
        post = (cen[i + 1] - cen[i]) / rr0 if i + 1 < len(regs) and not np.isnan(rr0) else NAN
        k = k_of[i]
        rows.append({"cls": int(c), "s": s, "e": e, "centre": cen[i], "pre": pre, "post": post,
                     "qrs_corr": corr(segment(x, cen[i], *QRS), tmpl),
                     "ctx": "run" if k >= 3 else ("couplet" if k == 2 else "alone"),
                     "pred": CB.label_at(p, s, e) if p is not None else None,
                     "shape": segment(x, cen[i], *SHAPE) if shapes else None})
    return rows


class Rhythm:
    """Expert rhythm label at a sample, read from the raw record (cached per record)."""

    def __init__(self, raw: Path | None):
        self.raw, self.cache = raw, {}

    def at(self, ds: str, rec: str, pos: int) -> str:
        if self.raw is None:
            return "not read"
        key = (ds, rec)
        if key not in self.cache:
            try:
                from ..data.loader import load_record
                from ..data.windows import rhythm_intervals
                self.cache[key] = rhythm_intervals(load_record(ds, rec, self.raw))
            except Exception:                       # noqa: BLE001 - reported as unknown
                self.cache[key] = None
        iv = self.cache[key]
        if iv is None:
            return "unknown"
        if not iv:
            return "none"
        for s, e, lab in iv:
            if s <= pos < e:
                return lab
        return "none"


def collect(X, Y, P, ds, pat, rec, off, rhythm: Rhythm | None = None, shapes: bool = True) -> dict:
    """Patient -> its expert beats, each once (nearest window centre)."""
    best: dict = {}
    for w in range(len(Y)):
        for r in window_beats(X[w], Y[w], None if P is None else P[w], shapes):
            key = (str(ds[w]), str(rec[w]), int(off[w]) + r["centre"])
            dist = abs(r["centre"] - len(Y[w]) / 2.0)
            if key not in best or dist < best[key]["dist"]:
                r.update(dist=dist, w=w, pat=str(pat[w]), ds=str(ds[w]), rec=str(rec[w]),
                         pos=int(off[w]) + r["centre"])
                best[key] = r
    by = defaultdict(list)
    for r in best.values():
        if rhythm is not None and r["cls"] in (PAC, PVC):
            r["rhythm"] = rhythm.at(r["ds"], r["rec"], r["pos"])
        by[r["pat"]].append(r)
    return by


def _med(rows, key) -> float:
    v = np.array([r[key] for r in rows], dtype=float)
    v = v[~np.isnan(v)]
    return float(np.median(v)) if len(v) else NAN


def _share(rows, f) -> float:
    return float(np.mean([f(r) for r in rows])) if rows else NAN


def _f(v, pct=False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{v:.0%}" if pct else f"{v:.2f}"


def reference(by: dict) -> dict:
    """Timing and shape of every ectopic beat of all validation patients."""
    out = {}
    for c in (PAC, PVC):
        rows = [r for rs in by.values() for r in rs if r["cls"] == c]
        out[c] = {"n": len(rows), "pre": _med(rows, "pre"), "post": _med(rows, "post"),
                  "qrs_corr": _med(rows, "qrs_corr")}
    rows = [r for rs in by.values() for r in rs if r["cls"] == N]
    out[N] = {"n": len(rows), "pre": _med(rows, "pre"), "post": _med(rows, "post"),
              "qrs_corr": _med(rows, "qrs_corr")}
    return out


def report_patient(p: str, rows: list, ref: dict) -> list:
    """Print one patient; return summary lines for the end table."""
    cnt = Counter(LETTER.get(r["cls"], "?") for r in rows)
    print(f"\n{'=' * 78}\n{p}   expert beats: N {cnt['N']:,}  PAC {cnt['A']:,}  PVC {cnt['V']:,}")
    summary = []
    for c, name in ((PAC, "PAC"), (PVC, "PVC")):
        ect = [r for r in rows if r["cls"] == c]
        if len(ect) < 20:
            continue
        hit = [r for r in ect if r["pred"] == c]
        miss = [r for r in ect if r["pred"] != c]
        called = Counter(LETTER[r["pred"]] for r in miss)
        print(f"\n  {name}: caught {len(hit):,} of {len(ect):,} ({len(hit) / len(ect):.0%}); "
              f"missed ones called " + (", ".join(f"{k} {v:,}" for k, v in called.most_common())
                                        or "(none missed)"))
        print(f"  {'':<28}{'caught':>9}{'missed':>9}{'normal':>9}{'all val ' + name:>14}")
        for key, label in (("pre", "prematurity (RR before)"), ("post", "pause after"),
                           ("qrs_corr", "QRS like normal (corr)")):
            print(f"  {label:<28}{_f(_med(hit, key)):>9}{_f(_med(miss, key)):>9}"
                  f"{_f(_med([r for r in rows if r['cls'] == N], key)):>9}{_f(ref[c][key]):>14}")
        checks = [("clearly early (under 0.9)", lambda r: r["pre"] < 0.9),
                  ("in AF or flutter", lambda r: r.get("rhythm") in ("AF", "AFL"))]
        if c == PVC:
            checks.insert(1, ("next to another PVC", lambda r: r["ctx"] != "alone"))
        for lab, f in checks:
            print(f"  {lab:<28}{_f(_share(hit, f), True):>9}{_f(_share(miss, f), True):>9}")
        rh = Counter(r.get("rhythm", "not read") for r in miss)
        print(f"  {'rhythm at missed beats':<28}"
              + (", ".join(f"{k} {v:,}" for k, v in rh.most_common(4)) or "(none missed)"))
        summary.append((p, name, len(ect), len(hit) / len(ect), _med(miss, "pre"),
                        _med(miss, "qrs_corr"), _share(miss, lambda r: r.get("rhythm") in ("AF", "AFL")),
                        _share(miss, lambda r: r["ctx"] != "alone")))
    return summary


def plot_patient(p: str, rows: list, X, Y, P, off, rec, out: Path, n_windows: int) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    stem = p.replace(":", "_")
    files = []
    classes = [(c, n) for c, n in ((PAC, "PAC"), (PVC, "PVC")) if sum(r["cls"] == c for r in rows) >= 20]
    if classes:
        fig, axes = plt.subplots(1, len(classes), figsize=(6.5 * len(classes), 4), squeeze=False)
        t = np.arange(*SHAPE) / FS * 1000
        for ax, (c, name) in zip(axes[0], classes):
            for sel, col, lab in ((lambda r: r["cls"] == N, "0.5", "normal"),
                                  (lambda r: r["cls"] == c and r["pred"] == c, "tab:green", f"{name} caught"),
                                  (lambda r: r["cls"] == c and r["pred"] != c, "tab:red", f"{name} missed")):
                segs = [r["shape"] for r in rows if sel(r) and r["shape"] is not None]
                if segs:
                    ax.plot(t, np.median(segs, axis=0), color=col, lw=2, label=f"{lab} ({len(segs):,})")
            ax.axvline(0, color="k", lw=0.5, ls=":")
            ax.set_title(f"{p}: median beat, {name}")
            ax.set_xlabel("ms from the beat")
            ax.legend(fontsize=8)
        fig.tight_layout()
        f = out / f"{stem}_shapes.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(f)

    misses = Counter(r["w"] for r in rows if r["cls"] in (PAC, PVC) and r["pred"] != r["cls"])
    for k, (w, nmiss) in enumerate(misses.most_common(n_windows), start=1):
        x = np.asarray(X[w], dtype=float)
        fig, ax = plt.subplots(figsize=(18, 3.6))
        ax.plot(np.arange(len(x)) / FS, x, color="0.25", lw=0.7)
        top = float(np.max(x)) if len(x) else 1.0
        for s, e, c in all_regions(Y[w]):
            if c == IGN:
                continue
            ctr = (s + e) // 2
            mod = LETTER[CB.label_at(P[w], s, e)]
            exp = LETTER.get(int(c), "?")
            wrong = mod != exp
            ax.text(ctr / FS, top * 1.15, exp, ha="center", fontsize=8,
                    color={"A": "tab:blue", "V": "tab:red"}.get(exp, "0.4"))
            ax.text(ctr / FS, top * 1.35, mod, ha="center", fontsize=8,
                    color="tab:red" if wrong else "0.4", fontweight="bold" if wrong else "normal")
        ax.set_ylim(top=top * 1.55)
        ax.set_xlim(0, len(x) / FS)
        ax.set_xlabel("seconds        letters above each beat: top row the model, lower row the expert "
                      "(A = PAC, V = PVC); red bold where they disagree")
        ax.set_title(f"{p}  record {rec[w]}  offset {int(off[w]) / FS:.0f} s  "
                     f"({nmiss} ectopic beats missed in this window)")
        fig.tight_layout()
        f = out / f"{stem}_window{k}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(f)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/beat_segmenter.pt"))
    ap.add_argument("--cache", type=Path, default=C.CACHE_DIR)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--patient", action="append", default=None,
                    help="validation patient id as in beat_fit, repeatable (default: the hardest 7)")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/hard_patients"))
    ap.add_argument("--windows", type=int, default=2, help="window pictures per patient")
    ap.add_argument("--no-rhythm", action="store_true", help="skip reading the raw records")
    a = ap.parse_args(argv)

    if not a.ckpt.exists():
        print(f"{a.ckpt} not found")
        return 1
    model = CB.Model("model", a.ckpt)
    print(f"model  {a.ckpt}  epoch {model.epoch}")

    d = load_cache("beat", "val", a.cache)
    X, Y = d["X"], np.asarray(d["y"])
    ds, pat = np.asarray(d["dataset"]).astype(str), np.asarray(d["patient"]).astype(str)
    rec, off = np.asarray(d["record"]).astype(str), np.asarray(d["offset"])

    print("reference: timing and shape of every validation beat ...", flush=True)
    ref = reference(collect(X, Y, None, ds, pat, rec, off, shapes=False))
    print(f"  all val PAC: {ref[PAC]['n']:,} beats, prematurity {_f(ref[PAC]['pre'])}, "
          f"QRS corr {_f(ref[PAC]['qrs_corr'])}")
    print(f"  all val PVC: {ref[PVC]['n']:,} beats, prematurity {_f(ref[PVC]['pre'])}, "
          f"QRS corr {_f(ref[PVC]['qrs_corr'])}")

    want = a.patient or list(DEFAULT_PATIENTS)
    missing = [p for p in want if p not in set(pat.tolist())]
    for p in missing:
        print(f"{p}: not a validation patient, skipped")
    want = [p for p in want if p not in missing]
    rhythm = None if a.no_rhythm else Rhythm(a.raw)

    summary = []
    for p in want:
        sel = np.flatnonzero(pat == p)
        print(f"\n{p}: {len(sel):,} windows, predicting ...", flush=True)
        Xp, Yp = X[sel], Y[sel]
        Pp = model.masks(Xp)
        rows = collect(Xp, Yp, Pp, ds[sel], pat[sel], rec[sel], off[sel], rhythm)[p]
        summary += report_patient(p, rows, ref)
        files = plot_patient(p, rows, Xp, Yp, Pp, off[sel], rec[sel], a.out, a.windows)
        if files:
            print("  pictures: " + ", ".join(str(f) for f in files))

    if summary:
        print(f"\n{'=' * 78}\nSUMMARY (missed beats)")
        print(f"{'patient':<22}{'class':<6}{'beats':>7}{'caught':>8}{'early':>8}{'QRS corr':>10}"
              f"{'in AF':>7}{'by PVC':>8}")
        for p, name, n, sens, pre, qc, af, ctx in summary:
            print(f"{p:<22}{name:<6}{n:>7,}{sens:>8.0%}{_f(pre):>8}{_f(qc):>10}"
                  f"{_f(af, True):>7}{_f(ctx, True):>8}")
        print("early: median prematurity of the missed beats (1.0 on time). by PVC: share of the\n"
              "missed beats next to another PVC. Compare with the reference lines at the top.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
