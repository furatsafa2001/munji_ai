"""Why the gate and the beat model answered otherwise on the app's filter in step 4 of the single reference
(gate_beat_filter_eval.py, 15 December 2026): every window it named, looked at again with a third filter that tells
the two differences between the filters apart. Read only: nothing in the app changes.

    caffeinate -i python experiments/gate_beat_filter_why.py      # every window step 4 named, with pictures
    python experiments/gate_beat_filter_why.py --limit 10         # a quick look: the first 10 windows

Why. gate_beat_filter_eval.py's run of 15 December 2026 failed G1 and B1 as written: 7 beat windows of edb/e0406
passed the gate one way only, and 124 of the 87,352 windows passed both ways gave other beats (148 more near a tie),
where the two filters were up to 88.71 uV apart against 4.3 uV on a synthetic ECG. The app's filter
(pipeline.app_model_path) differs from the training filter (preprocess.model_path) in two ways only: its notch is at
60 Hz (config.DEVICE_MAINS_HZ) where the training filter's is at 50 Hz, and its backward pass sees 4 s ahead
(config.APP_FILTER_LOOKAHEAD_SEC) where sosfiltfilt sees the whole recording. A third signal tells them apart: the
app's cascade run both ways over the whole recording (scipy.signal.sosfiltfilt(pipeline.app_sos(), x, padlen=0),
which windowed_model_path equals when the whole recording is ahead; "whole" below). It differs from the training
filter by the notch alone and from the app's by the look-ahead alone (the padding at a recording's ends aside, and
the windows here are 30 s or more from them), so the filters' distance is the sum of two parts, and each window's
answer on the third signal names the cause:
    notch        it answers as the app's filter: the 50 or 60 Hz notch made the difference;
    look-ahead   it answers as the training filter: the 4 s look-ahead made it;
    both         it answers as neither (unclear: as both, which the EC57 pairing allows).

What is measured (fixed before running), in each window step 4 named (G1, B1 and B1's near ties), with the models,
the frames and the windows of step 4 (the beat model run on the same 64-window chunks, so that its float32 answers
are the same):
    the answer on the three signals: the gate's mean P(usable) and whether it passed, or the beats; and whether the
        training and the app's answers are step 4's again (reproduced);
    the cause, as above;
    the two parts of the filters' distance, largest (uV), over the window and within 0.5 s of each beat that differs;
    mains hum in the raw signal over the window: the largest amplitude within 0.5 Hz of 50 Hz and of 60 Hz (uV;
        Hann-windowed DFT);
    each beat that differs: which filter kept it; with that filter, its region (samples; config.BEAT_MIN_REGION_MS
        keeps 15 or more) and its peak of 1 - P(background), against the other beats of its window (whether it is
        the weakest: the lowest peak or the shortest region; for a pair of two classes, the smallest gap between its
        two likeliest classes); with the other two signals, the peak over the same samples and the longest run of a
        beat class there before the 15-sample floor.
The 0.5 s and the 0.5 Hz are where we look (ours), not thresholds: nothing is decided by them.
Pictures of the first --pictures windows (G1 first, then the rest by the filters' largest distance): the raw signal,
the two parts of the distance, and P(usable) or 1 - P(background) on the three signals.

Expected answer (written 15 December 2026, before any run; ours):
  E1. most of EDB's windows (recorded on 50 Hz mains) differ by the notch; most of Icentia11k's and Fantasia's
      (60 Hz mains) by the look-ahead.
  E2. most beats that differ (more than half) are the weakest beat of their window with the filter that kept them;
      by chance a beat of a window is that about 2 times in 20 (printed beside it).

Result of the run (15 December 2026, 466 s, on step 4's run with every record): 280 windows in 85 records, every
one reproduced. Causes: notch 133, look-ahead 133, both 14 (Icentia11k 9, 40 and 1; EDB 72, 75 and 9; Fantasia 52,
18 and 4).
    The gate's 7 windows (edb/e0406, 2110 to 2190 s): all the notch. 50 Hz hum of 90 to 258 uV in the raw signal; the
    notch part 38 to 88 uV against 2.8 to 4.6 uV for the look-ahead part; P(usable) 0.91 to 0.93 with the training
    filter, 0.52 to 0.90 with the app's (the whole-recording cascade within 0.001 of the app's).
    The beats that differ: 284 (261 with no partner, 23 of another class). Of the 261, 260 have, with the other
    filter, a run of a beat class shorter than the 15-sample floor, where the model's 1 - P(background) peaks at
    1.00 (median); the kept beat's region is 15 or 16 samples (median). The two parts of the distance over these
    windows are small (medians 0.2 to 4.3 uV). Mains hum in the raw signal is small (medians 0.3 to 2.1 uV) but for
    Fantasia's 60 Hz (39.7 uV), which the training filter leaves in part and the app's takes out.
  E1. NOT as expected: EDB look-ahead 75 against notch 72, Icentia11k look-ahead, Fantasia notch (its 60 Hz hum).
  E2. as expected: 245 of the 284 beats are the weakest of their window (22.4 by chance).
Our reading (ours): neither filter is wrong in these windows. The gate's differences are 50 Hz hum, which the device's
60 Hz notch (config.DEVICE_MAINS_HZ) is not meant to take out; the beat model's are beats at the narrowest region it
keeps, which any change of a few uV moves across the floor, whatever its cause.

Reads step 4's results (--results) and the records it read; writes --out/gate_beat_filter_why.json and the
pictures in --out/pictures. A few minutes on two workers (466 s in the run above).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate_beat_filter_eval as G  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.export import raw_golden as RG  # noqa: E402

FS = G.FS
QLEN, BLEN, CHUNK = G.QLEN, G.BLEN, G.CHUNK
SIGNALS = ("train", "whole", "app")
NEAR_S = 0.5                                  # around a beat that differs (ours: where we look)
HUM_HZ = (50, 60)
HUM_SPAN_HZ = 0.5                             # mains drifts a little (ours: where we look)
PIC_S = 2.0                                   # a beat's picture: this much either side
KINDS = ("G1 beat", "G1 rate", "B1", "exempt")
CAUSES = ("notch", "look-ahead", "both", "unclear")
MIN_REGION = int(round(C.BEAT_MIN_REGION_MS * FS / 1000.0))   # the beat model's floor: 15 samples
RESULTS = G.OUT / G.OUT_FILE
OUT = Path("checkpoints/gate_beat_filter_why")
OUT_FILE = "gate_beat_filter_why.json"


# ------------------------------------------------------------------ the three signals
def signals(raw: np.ndarray) -> dict:
    """The training filter, the app's cascade both ways over the whole recording, and the app's filter."""
    import scipy.signal as sig

    from munji_ai.inference.pipeline import app_sos

    raw = np.asarray(raw, np.float64)
    out = G.filtered(raw)
    out["whole"] = sig.sosfiltfilt(app_sos(), raw, padlen=0)
    return out


def parts(s: dict, lo: int, hi: int) -> dict:
    """The filters' distance over [lo, hi), largest, uV: the notch part (training - whole), the look-ahead part
    (whole - app) and the whole of it (training - app)."""
    lo, hi = max(0, int(lo)), min(len(s["train"]), int(hi))
    if hi <= lo:
        return {"notch_uv": 0.0, "lookahead_uv": 0.0, "total_uv": 0.0}
    t, w, a = (np.asarray(s[k][lo:hi]) for k in SIGNALS)
    return {"notch_uv": float(np.max(np.abs(t - w))) * 1000.0, "lookahead_uv": float(np.max(np.abs(w - a))) * 1000.0,
            "total_uv": float(np.max(np.abs(t - a))) * 1000.0}


def hum(raw: np.ndarray, lo: int, hi: int) -> dict:
    """Mains hum in [lo, hi) of the raw signal: the largest amplitude within HUM_SPAN_HZ of 50 and of 60 Hz, uV,
    from a Hann-windowed DFT (a sine of amplitude A reads about A)."""
    x = np.asarray(raw[max(0, int(lo)):int(hi)], np.float64)
    if len(x) < FS:
        return {str(h): 0.0 for h in HUM_HZ}
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft((x - x.mean()) * w)) * 2.0 / w.sum()
    f = np.fft.rfftfreq(len(x), 1.0 / FS)
    return {str(h): float(spec[np.abs(f - h) <= HUM_SPAN_HZ].max()) * 1000.0 for h in HUM_HZ}


def distance_curves(s: dict, lo: int, hi: int) -> dict:
    """The two parts of the filters' distance over [lo, hi), uV, for a picture."""
    t, w, a = (np.asarray(s[k][lo:hi]) for k in SIGNALS)
    return {"notch": (t - w) * 1000.0, "lookahead": (w - a) * 1000.0}


def med(xs) -> float:
    return float(np.median(xs)) if len(xs) else 0.0


def cause(to_app: bool, to_train: bool) -> str:
    """The cause from the whole-recording cascade's answer: as the app's filter, as the training filter, or neither."""
    if to_app and not to_train:
        return "notch"
    if to_train and not to_app:
        return "look-ahead"
    return "both" if not (to_app or to_train) else "unclear"


# ------------------------------------------------------------------ the models, as step 4 ran them
def gate_mean(p, start: int, length: int) -> float:
    """A window's mean P(usable) over its frames, as gate_beat_filter_eval.path takes it."""
    seg = np.asarray(p)[start // QLEN:(start + length) // QLEN]
    return float(seg.mean()) if seg.size else 0.0


def beat_runs(x: np.ndarray, beat, needed) -> dict:
    """{start: the beat model's probabilities (BLEN, classes)} for the needed windows, each run inside its step-4
    chunk of CHUNK windows (gate_beat_filter_eval.path), so the float32 answers are step 4's."""
    from munji_ai.data import preprocess as pp

    x = np.asarray(x, np.float64)
    starts = RG.window_starts(len(x))
    where = {s: i for i, s in enumerate(starts)}
    want = {int(s) for s in needed if int(s) in where}
    out = {}
    for c in sorted({where[s] // CHUNK for s in want}):
        part = starts[c * CHUNK:(c + 1) * CHUNK]
        probs = beat(np.stack([pp.normalize(x[s:s + BLEN]) for s in part]).astype(np.float32))
        out.update({int(s): np.asarray(pr) for s, pr in zip(part, probs) if s in want})
    return out


def regions(mask) -> list:
    """[(first, end, class id)]: the runs of one beat class, as train_beat.mask_to_events reads them."""
    out, i, n = [], 0, len(mask)
    while i < n:
        c = int(mask[i])
        if c == 0 or c == C.BEAT_IGNORE_ID:
            i += 1
            continue
        j = i
        while j < n and int(mask[j]) == c:
            j += 1
        out.append((i, j, c))
        i = j
    return out


def class_gap(pr, i: int, j: int) -> float:
    """The gap between a region's two likeliest beat classes, their probabilities averaged over the region."""
    m = np.sort(np.asarray(pr)[i:j, 1:].mean(axis=0))
    return float(m[-1] - m[-2]) if len(m) > 1 else float(m[-1])


def detail(b, keeper: str, start: int, probs: dict, changed: bool = False) -> dict:
    """One beat that differs, as its keeper's beat model holds it and as the other two signals do there. probs: the
    window's probabilities (BLEN, classes) on each signal."""
    from munji_ai.models.beat_segmenter import clean_mask

    q = int(b[0]) - start
    pr = probs[keeper]
    runs = regions(clean_mask(pr.argmax(axis=-1)))
    mine = next((r for r in runs if (r[0] + r[1]) // 2 == q), None)
    out = {"sample": int(b[0]), "sec": int(b[0]) / FS, "class": str(b[1]), "kept_by": keeper, "found": mine is not None}
    if mine is None:
        return out
    i, j, _ = mine
    others = [r for r in runs if r is not mine]
    qv = 1.0 - pr[:, 0]
    out.update(region=j - i, peak=float(qv[i:j].max()), beats_in_window=len(runs))
    if changed:
        gaps = [class_gap(pr, a, e) for a, e, _ in others]
        out["class_gap"] = class_gap(pr, i, j)
        out["weakest"] = not gaps or out["class_gap"] <= min(gaps)
        weakest_n = sum(g <= min(gaps + [out["class_gap"]]) for g in gaps + [out["class_gap"]])
    else:
        lens = [e - a for a, e, _ in others]
        peaks = [float(qv[a:e].max()) for a, e, _ in others]
        out["weakest"] = not lens or out["region"] <= min(lens) or out["peak"] <= min(peaks)
        all_l, all_p = lens + [out["region"]], peaks + [out["peak"]]
        weakest_n = sum(lv <= min(all_l) or pv <= min(all_p) for lv, pv in zip(all_l, all_p))
        out["median_region"] = float(np.median(lens)) if lens else float("nan")
        out["median_peak"] = float(np.median(peaks)) if peaks else float("nan")
    out["chance"] = weakest_n / len(runs)                 # a beat of this window drawn at random is the weakest
    out["elsewhere"] = {}
    for k in SIGNALS:
        if k == keeper:
            continue
        raw_runs = regions(np.asarray(probs[k]).argmax(axis=-1)[i:j])
        out["elsewhere"][k] = {"peak": float((1.0 - probs[k][i:j, 0]).max()),
                               "longest_run": max((e - a for a, e, _ in raw_runs), default=0)}
    return out


def look(key: str, w: dict, raw: np.ndarray, sig: dict, p: dict, probs: dict) -> tuple:
    """(one window's row, what its picture needs)."""
    s, kind = int(w["start"]), w["kind"]
    length = G.RATE_WIN if kind == "G1 rate" else BLEN
    row = {"record": key, "kind": kind, "start_sec": s / FS, "hum_uv": hum(raw, s, s + length),
           "window": parts(sig, s, s + length)}
    pic = {"from": s, "raw": np.asarray(raw[s:s + length]), "marks": [], **distance_curves(sig, s, s + length)}
    if kind.startswith("G1"):
        line = G.LINE["rate" if kind == "G1 rate" else "beat"]
        means = {k: gate_mean(p[k], s, length) for k in SIGNALS}
        passed = {k: bool(means[k] >= line) for k in SIGNALS}
        row.update(means=means, passed=passed,
                   reproduced=passed["train"] != passed["app"]
                   and abs(means["train"] - float(w["row"]["train"])) < 1e-9
                   and abs(means["app"] - float(w["row"]["app"])) < 1e-9,
                   cause=cause(passed["whole"] == passed["app"], passed["whole"] == passed["train"]))
        f0 = s // QLEN
        pic.update(line=line, frames={k: np.asarray(p[k])[f0:(s + length) // QLEN] for k in SIGNALS})
        return row, pic
    wp = {k: np.asarray(probs[k][s]) for k in SIGNALS}                # this window's probabilities, each signal
    ans = {k: G.beats_of(s, wp[k]) for k in SIGNALS}
    got = G.beat_pairs(ans["train"]["beats"], ans["app"]["beats"])
    r = w["row"]
    row["reproduced"] = (got["only_train"] == r["only_train"] and got["only_app"] == r["only_app"]
                         and got["changed"] == r["changed"])
    row["cause"] = cause(not G.differs(G.beat_pairs(ans["whole"]["beats"], ans["app"]["beats"])),
                         not G.differs(G.beat_pairs(ans["whole"]["beats"], ans["train"]["beats"])))
    row["margin"] = {k: ans[k]["margin"] for k in SIGNALS}
    row["beats"] = ([detail(b, "train", s, wp) for b in got["only_train"]]
                    + [detail(b, "app", s, wp) for b in got["only_app"]]
                    + [detail(pa[0], "train", s, wp, changed=True) for pa in got["changed"]])
    marks = [d["sample"] for d in row["beats"]]
    near = [parts(sig, m - NEAR_S * FS, m + NEAR_S * FS) for m in marks]
    row["near_beats"] = {k: max((n[k] for n in near), default=0.0) for k in ("notch_uv", "lookahead_uv", "total_uv")}
    m0 = marks[0] if marks else s + BLEN // 2
    lo, hi = max(s, int(m0 - PIC_S * FS)), min(s + BLEN, int(m0 + PIC_S * FS))
    pic = {"from": lo, "raw": np.asarray(raw[lo:hi]), "marks": marks, **distance_curves(sig, lo, hi),
           "q": {k: 1.0 - wp[k][lo - s:hi - s, 0] for k in SIGNALS},
           "beats": {k: [b[0] for b in ans[k]["beats"] if lo <= b[0] < hi] for k in SIGNALS}}
    return row, pic


def record_job(args: tuple) -> tuple:
    """One record's windows: (key, [(row, picture)] or None, note)."""
    ds_key, name, raw_root, gate_ckpt, beat_ckpt, wins = args
    key = f"{ds_key}/{name}"
    try:
        raw = G.read_raw(ds_key, name, Path(raw_root))[0]
        gate, beat = G.models(gate_ckpt, beat_ckpt)
        sig = signals(raw)
        p = {k: RG.frame_scores(sig[k], gate) for k in SIGNALS}
        need = [w["start"] for w in wins if w["kind"] in ("B1", "exempt")]
        probs = {k: beat_runs(sig[k], beat, need) for k in SIGNALS} if need else {}
        return key, [look(key, w, raw, sig, p, probs) for w in wins], ""
    except Exception as e:                                       # report, do not stop the run
        return key, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ what step 4 named
def named(per: dict) -> list:
    """Every window step 4 named, G1 first, then B1, then B1's near ties: [{key, kind, start, row}]."""
    out = []
    for kind in KINDS:
        for key, r in per.items():
            if kind == "G1 beat":
                rows = r.get("g1", {}).get("beat", [])
            elif kind == "G1 rate":
                rows = r.get("g1", {}).get("rate", [])
            else:
                rows = r.get("b1" if kind == "B1" else "b1_exempt_rows", [])
            out += [{"key": key, "kind": kind, "start": int(round(float(w["start_sec"]) * FS)), "row": w} for w in rows]
    return out


# ------------------------------------------------------------------ the summary
def source_of(key: str) -> str:
    return {"icentia11k": "Icentia11k", "edb": "EDB", "fantasia": "Fantasia"}.get(key.split("/")[0], key)


def summary(rows: list, notes: list) -> tuple:
    """(lines, {source: most common cause}, beats that differ: (weakest, all, chance))."""
    lines = []
    if notes:
        lines.append(f"not read ({len(notes)}): " + "; ".join(f"{k}: {n}" for k, n in notes[:10]))
    top, beats_all = {}, []
    for src in ("Icentia11k", "EDB", "Fantasia"):
        mine = [r for r in rows if source_of(r["record"]) == src]
        if not mine:
            continue
        count = {k: sum(r["kind"] == k for r in mine) for k in KINDS}
        kinds = ", ".join(f"{k} {n}" for k, n in count.items() if n)
        causes = {c: sum(r["cause"] == c for r in mine) for c in CAUSES}
        top[src] = max(CAUSES, key=lambda c: causes[c])
        lines.append(f"{src}: {len(mine)} windows ({kinds}); reproduced {sum(r['reproduced'] for r in mine)}")
        lines.append("  cause: " + ", ".join(f"{c} {n}" for c, n in causes.items() if n))
        h50, h60 = med([r["hum_uv"]["50"] for r in mine]), med([r["hum_uv"]["60"] for r in mine])
        lines.append(f"  mains hum in the raw (median of the windows): 50 Hz {h50:.1f} uV, 60 Hz {h60:.1f} uV")
        lines.append(f"  the filters' distance over the window (median of the largest): notch part "
                     f"{med([r['window']['notch_uv'] for r in mine]):.2f} uV, look-ahead part "
                     f"{med([r['window']['lookahead_uv'] for r in mine]):.2f} uV")
        b = [d for r in mine for d in r.get("beats", []) if d.get("found")]
        beats_all += b
        if b:
            one = [d for d in b if "class_gap" not in d]                  # a beat one filter has and the other not
            opp = [d["elsewhere"]["app" if d["kept_by"] == "train" else "train"] for d in one]
            lines.append(f"  beats that differ {len(b)} ({len(one)} with no partner, {len(b) - len(one)} of another "
                         f"class): the weakest of their window {sum(d['weakest'] for d in b)} (by chance "
                         f"{sum(d['chance'] for d in b):.1f}); with the other filter, a run under the {MIN_REGION}-"
                         f"sample floor {sum(0 < e['longest_run'] < MIN_REGION for e in opp)}, none "
                         f"{sum(e['longest_run'] == 0 for e in opp)}, peak of 1 - P(background) there "
                         f"{med([e['peak'] for e in opp]):.2f} (median); the kept beat's own peak "
                         f"{med([d['peak'] for d in one]):.2f} and region "
                         f"{med([d['region'] for d in one]):.0f} samples")
    for r in rows:
        if r["kind"].startswith("G1"):
            m = r["means"]
            lines.append(f"  {r['record']} at {r['start_sec']:.0f} s ({r['kind']}): P(usable) training "
                         f"{m['train']:.3f}, whole {m['whole']:.3f}, app {m['app']:.3f}; {r['cause']}; hum 50 Hz "
                         f"{r['hum_uv']['50']:.0f}"
                         f" uV, 60 Hz {r['hum_uv']['60']:.0f} uV; parts {r['window']['notch_uv']:.1f} and "
                         f"{r['window']['lookahead_uv']:.1f} uV")
    weak = (sum(d["weakest"] for d in beats_all), len(beats_all),
            float(np.mean([d["chance"] for d in beats_all])) if beats_all else 0.0)
    return lines, top, weak


def expected(top: dict, weak: tuple) -> list:
    """E1 and E2, as written before the run."""
    want = {"EDB": "notch", "Icentia11k": "look-ahead", "Fantasia": "look-ahead"}
    e1 = all(top.get(s) in (None, c) for s, c in want.items())
    got = ", ".join(f"{s} {top[s]}" for s in want if s in top)
    n_weak, n_all, chance = weak
    e2 = n_all > 0 and n_weak > n_all / 2
    e2_line = (f"E2. beats that differ, the weakest of their window: {n_weak} of {n_all} (by chance about "
               f"{chance * n_all:.1f}) -> " + ("as expected" if e2 else "NOT as expected")) if n_all else \
        "E2. no beat differs in the windows looked at: not looked at"
    return [f"E1. most common cause: {got} (expected EDB notch, Icentia11k and Fantasia look-ahead) -> "
            + ("as expected" if e1 else "NOT as expected"), e2_line]


# ------------------------------------------------------------------ pictures
COLOURS = {"train": ("tab:green", "-"), "whole": ("tab:purple", "--"), "app": ("tab:red", ":")}


def picture(row: dict, pic: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = (pic["from"] + np.arange(len(pic["raw"]))) / FS
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    ax[0].plot(t, pic["raw"], color="0.3", lw=0.8)
    ax[0].set_ylabel("raw signal (mV)")
    ax[1].plot(t, pic["notch"], color="tab:orange", lw=0.9, label="notch part: training - whole")
    ax[1].plot(t, pic["lookahead"], color="tab:blue", lw=0.9, label="look-ahead part: whole - app")
    ax[1].set_ylabel("filters' distance (uV)")
    ax[1].legend(loc="upper right", fontsize=8, framealpha=0.9)
    if "frames" in pic:
        for k, (c, ls) in COLOURS.items():
            v = pic["frames"][k]
            ft = (pic["from"] // QLEN + np.arange(len(v) + 1)) * QLEN / FS
            ax[2].stairs(v, ft, color=c, ls=ls, lw=1.4, label=k, baseline=None)
        ax[2].axhline(pic["line"], color="0.5", lw=0.8)
        ax[2].set_ylabel("P(usable)")
    else:
        for k, (c, ls) in COLOURS.items():
            ax[2].plot(t, pic["q"][k], color=c, ls=ls, lw=1.2, label=k)
            for b in pic["beats"][k]:
                ax[2].plot(b / FS, 1.04 + 0.06 * SIGNALS.index(k), "v", color=c, ms=5)
        ax[2].axhline(0.5, color="0.5", lw=0.8)
        ax[2].set_ylabel("1 - P(background)")
        ax[2].set_ylim(-0.02, 1.2)
    ax[2].legend(loc="lower right", fontsize=8, framealpha=0.9)
    for m in pic["marks"]:
        for a in ax:
            a.axvline(m / FS, color="0.6", lw=0.8, ls="--")
    ax[2].set_xlabel("time in the record (s)")
    fig.suptitle(f"{row['record']}, window at {row['start_sec']:.0f} s ({row['kind']}): cause {row['cause']}",
                 fontsize=11)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ the run
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--results", type=Path, default=RESULTS, help="gate_beat_filter_eval.py's results")
    ap.add_argument("--limit", type=int, default=-1, help="windows to look at (-1: every one)")
    ap.add_argument("--pictures", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    if not a.results.exists():
        print(f"no {a.results}: run gate_beat_filter_eval.py first")
        return 1
    ckpt, why = G.checked(a.checkpoints, a.exports)
    if ckpt is None:
        print(why)
        return 1
    wins = named(json.loads(a.results.read_text()).get("records", {}))
    wins = wins[:a.limit] if a.limit >= 0 else wins
    if not wins:
        print("step 4 named no window")
        return 0
    order = list(dict.fromkeys(w["key"] for w in wins))
    jobs = [(k.split("/")[0], k.split("/", 1)[1], str(a.raw), str(ckpt["gate"]), str(ckpt["beat"]),
             [w for w in wins if w["key"] == k]) for k in order]
    t0 = time.time()
    print(f"  {len(wins)} windows step 4 named, in {len(jobs)} records; {a.workers} workers", flush=True)
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        import gate_beat_filter_why as W                     # by module name, so spawned workers find it

        ex = ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(W.record_job, j) for j in jobs]))
    else:
        results = (record_job(j) for j in jobs)
    got, notes = {}, []
    for i, (key, rows, note) in enumerate(results):
        if rows is None:
            notes.append((key, note))
        else:
            got[key] = rows
        print(f"  {i + 1}/{len(jobs)}  {key}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""), flush=True)
    if a.workers > 1:
        ex.shutdown()
    pairs = [rp for k in order if k in got for rp in got[k]]
    rows = [r for r, _ in pairs]
    lines, top, weak = summary(rows, notes)
    lines += expected(top, weak)
    print("\nWHY THE GATE AND THE BEAT MODEL ANSWERED OTHERWISE ON THE APP'S FILTER\n" + "\n".join(lines))

    folder = a.out / "pictures"
    folder.mkdir(parents=True, exist_ok=True)
    g1 = [rp for rp in pairs if rp[0]["kind"].startswith("G1")]
    rest = sorted((rp for rp in pairs if not rp[0]["kind"].startswith("G1")),
                  key=lambda rp: -rp[0]["window"]["total_uv"])
    drawn = []
    for row, pic in (g1 + rest)[:max(0, a.pictures)]:
        name = f"{row['record'].replace('/', '__')}__{row['start_sec']:.0f}s.png"
        picture(row, pic, folder / name)
        drawn.append(name)
    a.out.mkdir(parents=True, exist_ok=True)
    out_file = a.out / OUT_FILE
    out_file.write_text(json.dumps({"lines": lines, "rows": rows, "notes": [list(n) for n in notes],
                                    "pictures": drawn}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; {len(drawn)} pictures in {folder}; results in {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
