"""Slow VT in the Sudden Cardiac Death Holter Database (SDDB): how much is there.

    python experiments/sddb_slow_vt_survey.py --download     # first run: fetch SDDB (about 1.2 GB)
    python experiments/sddb_slow_vt_survey.py                # the survey
    python experiments/sddb_slow_vt_survey.py --plot         # and one page per slow VT episode
    python experiments/sddb_slow_vt_survey.py --records 30 34

Why
---
Slow VT (above 100 and under 150 bpm) is to become an alert, and there is
almost nothing to test one on: of the 11 VFDB VT episodes, only 611 and part
of 607 are real slow VT. SDDB holds the whole Holter tapes VFDB was cut from.
This counts the slow VT in them, from the beat annotations, before any rule
is designed. If there is too little, that is known here, before the work.

Facts used (PhysioNet, SDDB v1.0.0 page)
----------------------------------------
- 23 records (30 to 52), one patient each, recorded in the 1980s. All had a
  sustained ventricular tachyarrhythmia, most a cardiac arrest on the tape.
- Beat annotations: .ari for every record, unaudited; .atr, audited, for 12
  (AUDITED below). The audited file is used where there is one.
- Half-hour excerpts of these recordings are the MIT-BIH Malignant
  Ventricular Ectopy Database (VFDB). No record-to-record map is published.
- VF onset time for each record (VF_ONSET below).

Definitions
-----------
VT: 3 or more consecutive ventricular beats faster than 100 bpm, sustained
at 30 s or more (2017 AHA/ACC/HRS ventricular arrhythmia guideline;
config.VT_MIN_BEATS, VT_MIN_BPM, VT_SUSTAINED_SEC). Ventricular beats are V
and E, as everywhere in the code (the AAMI EC57 V class), and r: WFDB's
label for an R-on-T PVC, which SDDB's .ari files use (2005 of them on tape 33).
Rate bands: 150 is config.VT_FAST_BPM (fast, shockable VT; also the MCOT
wide-complex line, 150 for 6 s). 120 is ARIC's wide-QRS alert line (over
120 bpm for 30 s), so the band can be read both ways. The target, sustained
slow VT, is above 100 and under 150 bpm for 30 s or more.

Ours (engineering, not clinical):
- Runs of 3 or more ventricular beats are joined across one other beat,
  while ventricular beats stay at VT_SUSTAINED_PVC_FRACTION (80%) or more of
  the joined episode. Unaudited labels miss or mislabel beats, and a fusion
  or capture beat belongs to VT, it does not end it. Two other beats in a
  row end an episode, and the 80% keeps bigeminy and salvos apart. The
  joined beats are counted and printed.
- A gap over 2 s between two beats ends a run: no VT leaves 2 s.
- The rate is from the median RR, so a joined beat does not move it.

The test split
--------------
4 VFDB patients are in the test split, and their whole tapes may be in SDDB.
Which tape is which is not published, so it is found by matching signals.
VFDB was digitised on its own, and its speed differs from the SDDB tapes by
0.1% to 1% (measured on the first records matched: 0.09% to 0.74%), so a
long stretch drifts out of step and its r falls even in the right tape.
Hence (all numbers ours):
- 15 stretches of 5 s from each VFDB record outside the test split, spread
  over the record, are looked for in every tape (normalised
  cross-correlation at 50 Hz, both channels): the 5 best places of each,
  2 s or more apart, at |r| >= 0.4.
- A record is found in a tape when 8 or more of the 15 stretches sit on one
  line: one start and one speed, the speed within 2% of the record's, every
  stretch within 1.5 s of the line. A random place lands that close with
  odds of about 1 in 30 000 on a 24 h tape. Places are not random, though
  (a stretch of VT fits other VT best), so the bar is over half, not less.
- And no other tape may hold 4 or more on a line; otherwise it is unclear
  and not used. The "next tape" column shows what a wrong tape reaches.
Only tapes found this way are read; every other tape may be a test
patient's and is skipped. The test VFDB records are never opened. The
output also gives, for each record found, the tape's VF onset counted from
the record's start: VFDB was cut around VF, so it should mostly fall
inside the record's 35 minutes.
Left open: a test VFDB record cut from the same tape as a training record
would not be seen, because that needs the test record opened.

The map goes to data/cache/sddb_vfdb_map.json and is reused (--remap redoes
it); it keeps every stretch's best places in every tape. The sustained slow VT episodes go to data/cache/sddb_slow_vt.json for
the next step. Reads only; data/ is ignored by git.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import gcd, inf
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import registry  # noqa: E402
from munji_ai.data.loader import _patient_id  # noqa: E402
from munji_ai.data.splits import assign  # noqa: E402

SLUG = "sddb"
AUDITED = {"30", "31", "32", "34", "35", "36", "41", "45", "46", "49", "51", "52"}
# VF onset, elapsed time on the tape, from the SDDB page. None: no VF listed
# (40 and 49 are paced, 42 has none).
VF_ONSET = {
    "30": "07:54:33", "31": "13:42:24", "32": "16:45:18", "33": "04:46:19",
    "34": "06:35:44", "35": "24:34:56", "36": "18:59:01", "37": "01:31:13",
    "38": "08:01:54", "39": "04:37:51", "40": None, "41": "02:59:24",
    "42": None, "43": "15:37:11", "44": "19:38:45", "45": "18:09:17",
    "46": "03:41:47", "47": "06:13:01", "48": "02:29:40", "49": None,
    "50": "11:45:43", "51": "22:58:23", "52": "02:32:40",
}

BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?!")   # WFDB beat labels; the rest are not beats
VENTRICULAR = {"V", "E", "r"}               # r: R-on-T PVC
MIN_BEATS = C.VT_MIN_BEATS                   # 3
MIN_BPM = C.VT_MIN_BPM                       # 100, strictly above
SUSTAIN = C.VT_SUSTAINED_SEC                 # 30 s
FAST = C.VT_FAST_BPM                         # 150
FRACTION = C.VT_SUSTAINED_PVC_FRACTION       # 0.80
ARIC_BPM = 120.0
BRIDGE = 1                                   # other beats a run is joined across (ours)
MAX_GAP_SEC = 2.0                            # a longer gap ends a run (ours)

RATE_BANDS = ("100 or less", "100-120", "120-150", "150 or more")
DUR_BANDS = ("under 10 s", "10-30 s", "30 s or more")

MAP_FS = 50
SNIP_SEC = 5.0
SNIP_AT = tuple(round(0.05 + 0.9 * i / 14, 4) for i in range(15))
TOP_K = 5                                    # best places kept per stretch and tape
PEAK_MIN_R = 0.4
PEAK_GAP_SEC = 2.0
LINE_MIN = 8                                 # stretches on one line (over half): found
LINE_TOL_SEC = 1.5
MAX_DRIFT = 0.02
AMBIG_MAX = 3                                # the next tape may hold at most this many
MAP_VERSION = 3                              # 3: lines of stretches, drift allowed
FLAT = 1e-3                                  # windows this far under the median spread: flat, no match

MAP_FILE = C.CACHE_DIR / "sddb_vfdb_map.json"
EPISODES_FILE = C.CACHE_DIR / "sddb_slow_vt.json"
PLOT_FILE = Path("data/plots/sddb_slow_vt.pdf")


# ---------------------------------------------------------------- small parts
def hms(sec: float) -> str:
    s = int(round(sec))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def sec_of(text: str | None) -> float | None:
    if not text:
        return None
    h, m, s = (int(p) for p in text.split(":"))
    return h * 3600.0 + m * 60.0 + s


def stem_of(raw: Path, ds: str, name: str) -> Path | None:
    d = Path(raw) / ds
    hits = sorted(d.rglob(f"{name}.hea")) if d.exists() else []
    return hits[0].with_suffix("") if hits else None


def names_in(raw: Path, ds: str) -> list[str]:
    d = Path(raw) / ds
    return sorted({p.stem for p in d.rglob("*.hea")}) if d.exists() else []


def vfdb_split(name: str) -> str:
    return assign(_patient_id(registry.get("vfdb"), name))


def rate_band(bpm: float) -> str:
    if bpm <= MIN_BPM:
        return RATE_BANDS[0]
    if bpm <= ARIC_BPM:
        return RATE_BANDS[1]
    return RATE_BANDS[2] if bpm < FAST else RATE_BANDS[3]


def dur_band(sec: float) -> str:
    if sec < 10.0:
        return DUR_BANDS[0]
    return DUR_BANDS[1] if sec < SUSTAIN else DUR_BANDS[2]


def is_target(ep: dict) -> bool:
    return MIN_BPM < ep["bpm"] < FAST and ep["dur"] >= SUSTAIN


def download(raw: Path) -> Path:
    import wfdb

    dest = Path(raw) / SLUG
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[get ] sddb -> {dest} (about 1.2 GB; files already there are skipped)")
    wfdb.dl_database(SLUG, dl_dir=str(dest))
    print(f"[done] sddb: {len(names_in(raw, SLUG))} records")
    return dest


# ------------------------------------------------------------------- episodes
def strict_runs(t: np.ndarray, sym: np.ndarray, max_gap: float = MAX_GAP_SEC) -> list:
    """(first, last) beat indexes of each run of consecutive ventricular beats."""
    v = np.isin(sym, list(VENTRICULAR))
    out, i, n = [], 0, len(sym)
    while i < n:
        if not v[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and v[j + 1] and t[j + 1] - t[j] <= max_gap:
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def describe(t: np.ndarray, i0: int, i1: int, vent: int) -> dict:
    rr = np.diff(t[i0:i1 + 1])
    med = float(np.median(rr))
    return {
        "i0": int(i0), "i1": int(i1),
        "start": float(t[i0]), "end": float(t[i1]), "dur": float(t[i1] - t[i0]),
        "beats": int(i1 - i0 + 1), "vent": int(vent), "bridged": int(i1 - i0 + 1 - vent),
        "bpm": 60.0 / med if med > 0 else 0.0,
        "bpm_lo": 60.0 / float(np.percentile(rr, 90)),
        "bpm_hi": 60.0 / float(np.percentile(rr, 10)),
    }


def episodes(t: np.ndarray, sym: np.ndarray, bridge: int = BRIDGE,
             max_gap: float = MAX_GAP_SEC) -> list:
    """Ventricular episodes: runs of MIN_BEATS or more, joined across up to
    `bridge` other beats while FRACTION of the beats stay ventricular."""
    t = np.asarray(t, dtype=np.float64)
    sym = np.asarray(sym)
    joined: list = []                          # [first, last, ventricular beats]
    for a, b in strict_runs(t, sym, max_gap):
        n = b - a + 1
        if n < MIN_BEATS:
            continue
        if joined and bridge:
            pa, pb, pv = joined[-1]
            between = a - pb - 1
            if (1 <= between <= bridge and np.max(np.diff(t[pb:a + 1])) <= max_gap
                    and (pv + n) / (b - pa + 1) >= FRACTION):
                joined[-1] = [pa, b, pv + n]
                continue
        joined.append([a, b, n])
    return [describe(t, a, b, v) for a, b, v in joined]


def read_beats(stem: Path, name: str) -> dict | None:
    """Beat annotations of one SDDB record: the audited file where there is one."""
    import wfdb

    exts = ("atr", "ari") if name in AUDITED else ("ari",)
    hdr = wfdb.rdheader(str(stem))
    for ext in exts:
        if not Path(f"{stem}.{ext}").exists():
            continue
        ann = wfdb.rdann(str(stem), ext)
        sym = np.asarray(ann.symbol)
        smp = np.asarray(ann.sample, dtype=np.int64)
        keep = np.isin(sym, list(BEAT_SYMBOLS))
        if keep.sum() < 100:                   # not a beat file
            continue
        fs = float(ann.fs or hdr.fs)
        aux = [str(a).strip("\x00").strip() for a in (ann.aux_note or [])]
        return {
            "ext": ext, "fs": fs, "sig_len": int(hdr.sig_len),
            "t": smp[keep] / fs, "sym": sym[keep],
            "symbols": Counter(sym.tolist()),
            "rhythm": Counter(a for a in aux if a.startswith("(")),
            "vf_marks": smp[sym == "["] / fs,
        }
    return None


# -------------------------------------------------------------------- the map
def prep(x: np.ndarray, fs: float) -> np.ndarray:
    """Signal for matching: MAP_FS, baseline removed."""
    from scipy.signal import butter, resample_poly, sosfiltfilt

    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    fs = int(round(fs))
    if fs != MAP_FS:
        g = gcd(MAP_FS, fs)
        x = resample_poly(x, MAP_FS // g, fs // g)
    sos = butter(2, 0.5, btype="highpass", fs=MAP_FS, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def window_norms(y: np.ndarray, m: int) -> np.ndarray:
    """Spread of every window of m samples; flat windows get inf (no match)."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < m:
        return np.array([])
    c1 = np.concatenate(([0.0], np.cumsum(y)))
    c2 = np.concatenate(([0.0], np.cumsum(y * y)))
    s, ss = c1[m:] - c1[:-m], c2[m:] - c2[:-m]
    norm = np.sqrt(np.maximum(ss - s * s / m, 0.0))
    norm[norm <= FLAT * np.median(norm)] = inf
    return norm


def peaks(y: np.ndarray, norm: np.ndarray, s: np.ndarray, k: int = TOP_K) -> list:
    """The k best places of stretch s in y, by |r|: [(index, r)], PEAK_GAP_SEC apart."""
    from scipy.signal import oaconvolve

    m = len(s)
    s0 = np.asarray(s, dtype=np.float64) - float(np.mean(s))
    sn = float(np.sqrt(np.sum(s0 * s0)))
    if sn == 0 or len(y) < m:
        return []
    r = oaconvolve(np.asarray(y, dtype=np.float64), s0[::-1], mode="valid") / (norm * sn)
    a = np.abs(r)
    gap = int(PEAK_GAP_SEC * MAP_FS)
    n = min(len(a), 40 * k)
    top = np.argpartition(a, -n)[-n:]
    out: list = []
    for i in top[np.argsort(-a[top])]:
        if a[i] < PEAK_MIN_R or len(out) == k:
            break
        if all(abs(int(i) - j) >= gap for j, _ in out):
            out.append((int(i), float(r[i])))
    return out


def snippets(y: np.ndarray) -> list:
    m = int(SNIP_SEC * MAP_FS)
    if len(y) < m:
        return []
    out = []
    for f in SNIP_AT:
        a = int(f * (len(y) - m))
        out.append((a / MAP_FS, y[a:a + m]))
    return out


def hits_in(chans: list, snips: list) -> list:
    """For every stretch, its TOP_K best places in a tape, over both channels:
    [{"pos": s, "hits": [[at, r, ch], ...]}]."""
    gap = PEAK_GAP_SEC
    out = []
    for pos, s in snips:
        cand = [(k / MAP_FS, r, c) for c, (y, norm) in enumerate(chans) for k, r in peaks(y, norm, s)]
        keep: list = []
        for at, r, c in sorted(cand, key=lambda h: -abs(h[1])):
            if len(keep) < TOP_K and all(abs(at - h[0]) >= gap for h in keep):
                keep.append([at, r, c])
        out.append({"pos": pos, "hits": keep})
    return out


def line_fit(stretches: list) -> dict:
    """The line (start, speed) that the most stretches sit on, one place each."""
    P, A, R, K = [], [], [], []
    for k, st in enumerate(stretches):
        for h in st["hits"]:
            P.append(st["pos"])
            A.append(h[0])
            R.append(abs(h[1]))
            K.append(k)
    if len(set(K)) < 2:
        return {"n": len(set(K))}
    P, A, R, K = (np.asarray(x, dtype=float) for x in (P, A, R, K))
    K = K.astype(int)
    i, j = np.triu_indices(len(P), 1)
    keep = K[i] != K[j]
    i, j = i[keep], j[keep]
    slope = (A[j] - A[i]) / (P[j] - P[i])
    ok = np.abs(slope - 1.0) <= MAX_DRIFT
    i, slope = i[ok], slope[ok]
    if not len(i):
        return {"n": 1}
    pred = A[i][:, None] + slope[:, None] * (P[None, :] - P[i][:, None])      # lines x places
    near = np.abs(A[None, :] - pred) <= LINE_TOL_SEC
    S = int(K.max()) + 1
    per = np.zeros((len(i), S))                                              # best r per stretch on the line
    for k in range(S):
        cols = K == k
        if cols.any():
            per[:, k] = (near[:, cols] * R[cols]).max(axis=1)
    count = (per > 0).sum(axis=1)
    score = count * 10.0 + per.sum(axis=1) / S                               # most stretches, then r
    b = int(np.argmax(score))
    on_k, on_at, on_r = [], [], []
    for k in range(S):
        cols = np.flatnonzero((K == k) & near[b])
        if len(cols):
            c = cols[np.argmin(np.abs(A[cols] - pred[b, cols]))]
            on_k.append(P[c])
            on_at.append(A[c])
            on_r.append(R[c])
    n = len(on_k)
    if n < 2:
        return {"n": n}
    sl, start = np.polyfit(on_k, on_at, 1)
    resid = np.asarray(on_at) - (start + sl * np.asarray(on_k))
    return {"n": n, "r": float(np.median(on_r)), "start": float(start), "drift_pct": (float(sl) - 1.0) * 100.0,
            "resid": float(np.max(np.abs(resid))), "pos": list(map(float, on_k)), "at": list(map(float, on_at))}


def drift_pct(pos: list, at: list) -> float:
    """How much faster the tape runs than the VFDB record, in percent."""
    if len(pos) < 2 or max(pos) - min(pos) <= 0:
        return 0.0
    return (float(np.polyfit(np.asarray(pos, float), np.asarray(at, float), 1)[0]) - 1.0) * 100.0


def tape_channels(stem: Path) -> list:
    import wfdb

    rec = wfdb.rdrecord(str(stem), return_res=32)
    m = int(SNIP_SEC * MAP_FS)
    out = []
    for c in range(rec.n_sig):
        y = prep(rec.p_signal[:, c], rec.fs).astype(np.float64)
        out.append((y, window_norms(y, m)))
    return out


def summarise_map(pairs: dict, train: list, test: list, tapes: list) -> dict:
    out = {"version": MAP_VERSION,
           "params": {"fs": MAP_FS, "stretch_sec": SNIP_SEC, "at": list(SNIP_AT), "top_k": TOP_K,
                      "peak_min_r": PEAK_MIN_R, "line_min": LINE_MIN, "line_tol_sec": LINE_TOL_SEC,
                      "max_drift": MAX_DRIFT, "ambig_max": AMBIG_MAX},
           "tapes": list(tapes), "train": list(train), "test_not_opened": sorted(test),
           "vfdb": {}, "sddb": {s: {"vfdb": []} for s in tapes}, "hits": {}}
    for v in train:
        hv = {s: pairs[(v, s)] for s in tapes}
        out["hits"][v] = {"pos": [st["pos"] for st in hv[tapes[0]]],
                          **{s: [[[round(h[0], 2), round(h[1], 3), h[2]] for h in st["hits"]] for st in sts]
                             for s, sts in hv.items()}}
        fits = {s: line_fit(sts) for s, sts in hv.items()}
        order = sorted(tapes, key=lambda k: (fits[k]["n"], fits[k].get("r", 0.0)), reverse=True)
        top, nxt = order[0], (order[1] if len(order) > 1 else None)
        f, n2 = fits[top], (fits[nxt]["n"] if nxt else 0)
        row: dict = {"split": vfdb_split(v), "sddb": None, "closest": top, "n": f["n"],
                     "next": nxt, "next_n": n2, "of": len(SNIP_AT)}
        if f["n"] >= 2:
            row.update(start=f["start"], r=f["r"], drift_pct=f["drift_pct"], resid=f["resid"])
        if f["n"] >= LINE_MIN and n2 <= AMBIG_MAX:
            row["sddb"] = top
            out["sddb"][top]["vfdb"].append(v)
            vf = sec_of(VF_ONSET.get(top))
            row["vf_min"] = None if vf is None else (vf - f["start"]) / 60.0
        elif f["n"] >= LINE_MIN:
            row["unclear"] = True
        out["vfdb"][v] = row
    return out


def _tape_hits(job) -> tuple:
    raw, s, snips = job
    t0 = time.time()
    chans = tape_channels(stem_of(raw, SLUG, s))
    hits = {v: hits_in(chans, sn) for v, sn in snips.items()}
    return s, hits, len(chans[0][0]) / MAP_FS / 3600.0, time.time() - t0


def build_map(raw: Path, tapes: list, train: list, test: list, workers: int = 1) -> dict:
    import wfdb

    snips = {}
    for v in train:
        rec = wfdb.rdrecord(str(stem_of(raw, "vfdb", v)), channels=[0], return_res=32)
        snips[v] = snippets(prep(rec.p_signal[:, 0], rec.fs))
    print(f"matching {len(snips)} VFDB training records against {len(tapes)} SDDB tapes, "
          f"{workers} at a time")
    pairs = {}

    def done(res):
        s, hits, hours, sec = res
        pairs.update({(v, s): h for v, h in hits.items()})
        print(f"  sddb {s}: {hours:.1f} h, {sec:.0f} s", flush=True)

    jobs = [(raw, s, snips) for s in tapes]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for f in as_completed([pool.submit(_tape_hits, j) for j in jobs]):
                done(f.result())
    else:
        for j in jobs:
            done(_tape_hits(j))
    return summarise_map(pairs, train, test, tapes)


def print_map(mp: dict) -> list:
    print(f"\nVFDB record -> SDDB tape ({len(SNIP_AT)} stretches of {SNIP_SEC:.0f} s; found = {LINE_MIN}+ "
          f"on one line in one tape, and no other tape with more than {AMBIG_MAX})")
    print(f"  {'vfdb':<6}{'split':<7}{'sddb':<6}{'from':<10}{'on line':<9}{'r':<6}{'drift':>8}{'off':>7}"
          f"{'VF onset':>11}  next tape")
    for v, row in sorted(mp["vfdb"].items()):
        n = f"{row['n']}/{row['of']}"
        nxt = f"{row['next']} ({row['next_n']})" if row["next"] else "-"
        if row["sddb"] is None:
            why = "unclear: two tapes" if row.get("unclear") else f"closest: tape {row['closest']}"
            dr = f"{row['drift_pct']:>7.2f}%" if "drift_pct" in row else f"{'':>8}"
            print(f"  {v:<6}{row['split']:<7}{'-':<6}{'':<10}{n:<9}{'':<6}{dr}{'':>7}{'':>11}  {nxt}  ({why})")
            continue
        vf = "-" if row["vf_min"] is None else f"{row['vf_min']:+.0f} min"
        print(f"  {v:<6}{row['split']:<7}{row['sddb']:<6}{hms(max(row['start'], 0)):<10}{n:<9}{row['r']:<6.2f}"
              f"{row['drift_pct']:>7.2f}%{row['resid']:>6.1f}s{vf:>11}  {nxt}")
    print("  drift: the tape's speed against the record; off: the farthest stretch from the line;")
    print("  VF onset: the tape's VF onset, counted from the record's start (inside 0 to +35 min: cut around it)")
    print(f"  test split, not opened: {' '.join(mp['test_not_opened']) or '-'}")
    read = [s for s, d in mp["sddb"].items() if d["vfdb"]]
    skipped = [s for s, d in mp["sddb"].items() if not d["vfdb"]]
    for s in read:
        if len(mp["sddb"][s]["vfdb"]) > 1:
            print(f"  note: VFDB {' and '.join(mp['sddb'][s]['vfdb'])} all come from SDDB {s} (one patient)")
    print(f"SDDB tapes read ({len(read)}): {' '.join(read) or '-'}")
    print(f"SDDB tapes skipped, no training record found in them, so possibly a test patient "
          f"({len(skipped)}): {' '.join(skipped) or '-'}")
    return read


# ------------------------------------------------------------------- survey
def survey_record(raw: Path, name: str, vfdb: list) -> dict:
    stem = stem_of(raw, SLUG, name)
    b = read_beats(stem, name)
    if b is None:
        return {"name": name, "error": "no beat annotations"}
    eps = episodes(b["t"], b["sym"])
    vf = sec_of(VF_ONSET.get(name))
    for e in eps:
        e["rate"], e["length"] = rate_band(e["bpm"]), dur_band(e["dur"])
        e["to_vf_min"] = None if vf is None else (vf - e["start"]) / 60.0
        marks = b["vf_marks"]
        e["then_vf"] = bool(np.any((marks >= e["end"]) & (marks <= e["end"] + 10.0))
                            or (vf is not None and -5.0 <= vf - e["end"] <= 30.0))
    return {"name": name, "vfdb": vfdb, "stem": str(stem), "ext": b["ext"],
            "hours": b["sig_len"] / b["fs"] / 3600.0, "beats": int(len(b["t"])),
            "vent": int(np.isin(b["sym"], list(VENTRICULAR)).sum()),
            "symbols": b["symbols"], "rhythm": b["rhythm"], "episodes": eps, "_beats": b}


def report(results: list) -> list:
    ok = [r for r in results if "error" not in r]
    print(f"\nRecords ({len(ok)}): annotations, hours, beats, ventricular beats (V, E, r), labels")
    for r in ok:
        lab = " ".join(f"{k}:{v}" for k, v in r["symbols"].most_common(7))
        tag = "atr audited" if r["ext"] == "atr" else "ari unaudited"
        print(f"  {r['name']:<4}(vfdb {','.join(r['vfdb'])})  {tag:<14}{r['hours']:5.1f} h  "
              f"{r['beats']:>7} beats  {r['vent']:>6} ventricular  {lab}")
        if r["rhythm"]:
            print("        rhythm marks: " + " ".join(f"{k}:{v}" for k, v in r["rhythm"].most_common(8)))
    for r in results:
        if "error" in r:
            print(f"  {r['name']}: {r['error']}")

    print("\nVentricular episodes (3+ V, E or r beats), by rate and length: episodes (tapes)")
    print(f"  {'':<14}" + "".join(f"{d:>16}" for d in DUR_BANDS))
    for rb in RATE_BANDS:
        cells = []
        for db in DUR_BANDS:
            hit = [(r["name"], e) for r in ok for e in r["episodes"] if e["rate"] == rb and e["length"] == db]
            cells.append(f"{len(hit)} ({len({n for n, _ in hit})})")
        print(f"  {rb:<14}" + "".join(f"{c:>16}" for c in cells))
    print("  100 or less is not VT by rate (idioventricular rhythm sits there).")

    target = [(r, e) for r in ok for e in r["episodes"] if is_target(e)]
    print(f"\nSustained slow VT: above {MIN_BPM:.0f} and under {FAST:.0f} bpm, {SUSTAIN:.0f} s or more: "
          f"{len(target)} episodes on {len({r['name'] for r, _ in target})} tapes")
    if target:
        print(f"  {'sddb':<6}{'start':<10}{'sec':>6}{'beats':>7}{'joined':>7}{'bpm':>6}  {'10-90%':<10}"
              f"{'ann':<5}{'VF in':>9}  then VF")
        for r, e in target:
            vf = "-" if e["to_vf_min"] is None else f"{e['to_vf_min']:.0f} min"
            print(f"  {r['name']:<6}{hms(e['start']):<10}{e['dur']:>6.0f}{e['beats']:>7}{e['bridged']:>7}"
                  f"{e['bpm']:>6.0f}  {e['bpm_lo']:.0f}-{e['bpm_hi']:.0f}{'':<4}{r['ext']:<5}{vf:>9}  "
                  f"{'yes' if e['then_vf'] else 'no'}")
        aud = sum(1 for r, _ in target if r["ext"] == "atr")
        print(f"  on audited annotations: {aud}; unaudited: {len(target) - aud}. "
              f"Unaudited ones need the pictures (--plot) before they count.")
    return target


def save_episodes(target: list, path: Path) -> None:
    rows = [{"record": r["name"], "vfdb": r["vfdb"], "ann": r["ext"],
             **{k: e[k] for k in ("start", "end", "dur", "beats", "vent", "bridged",
                                  "bpm", "bpm_lo", "bpm_hi", "to_vf_min", "then_vf")}}
            for r, e in target]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "episodes": rows}, indent=1))
    print(f"\nepisodes: {path}")


def plot(pdf, r: dict, e: dict) -> None:
    import matplotlib.pyplot as plt
    import wfdb

    b = r["_beats"]
    t, sym, fs = b["t"], b["sym"], b["fs"]
    a0, a1 = e["start"], e["end"]
    fig, axes = plt.subplots(3, 1, figsize=(11.7, 8.3), gridspec_kw={"height_ratios": [1, 1.3, 1.3]})

    ax = axes[0]
    bt, bs, rr = t[1:], sym[1:], np.diff(t)
    w = (bt >= a0 - 120) & (bt <= a1 + 120) & (rr > 0)
    vm = np.isin(bs, list(VENTRICULAR))
    ax.scatter(bt[w & ~vm] - a0, 60 / rr[w & ~vm], s=3, c="0.6", label="other beats")
    ax.scatter(bt[w & vm] - a0, 60 / rr[w & vm], s=3, c="tab:red", label="V, E, r")
    ax.axvspan(0, a1 - a0, color="tab:red", alpha=0.08)
    for y in (MIN_BPM, FAST):
        ax.axhline(y, ls="--", lw=0.6, c="k")
    ax.set_xlim(-120, a1 - a0 + 120)
    ax.set_ylim(30, 260)
    ax.set_ylabel("bpm (from RR)")
    ax.legend(loc="upper right", fontsize=7)

    for ax, centre, lo, what in ((axes[1], a0, a0 - 8, "start"), (axes[2], a1, a1 - 12, "end")):
        s0, s1 = max(0, int(lo * fs)), min(b["sig_len"], int((lo + 20) * fs))
        x = wfdb.rdrecord(r["stem"], sampfrom=s0, sampto=s1).p_signal
        tt = (s0 + np.arange(len(x))) / fs - a0
        for ch in range(x.shape[1]):
            y = np.nan_to_num(x[:, ch])
            p1, p99 = np.percentile(y, [1, 99])
            ax.plot(tt, (y - np.median(y)) / ((p99 - p1) or 1.0) - 1.3 * ch, lw=0.6, c="k")
        sel = (t >= s0 / fs) & (t <= s1 / fs)
        for tb, sb in zip(t[sel], sym[sel]):
            ax.text(tb - a0, 0.75, sb, ha="center", fontsize=6,
                    color="tab:red" if sb in VENTRICULAR else "0.4")
        ax.axvline(centre - a0, c="tab:red", lw=0.8)
        ax.set_xlim(s0 / fs - a0, s1 / fs - a0)
        ax.set_yticks([])
        ax.set_xlabel(f"s from the episode start (red line: episode {what}); both channels")

    vf = "" if e["to_vf_min"] is None else f", VF onset {e['to_vf_min']:.0f} min after its start"
    tag = "audited" if r["ext"] == "atr" else "unaudited"
    fig.suptitle(f"SDDB {r['name']} (VFDB {','.join(r['vfdb'])})  {hms(a0)}  {e['dur']:.0f} s  "
                 f"{e['beats']} beats ({e['bridged']} joined)  {e['bpm']:.0f} bpm "
                 f"[{e['bpm_lo']:.0f}-{e['bpm_hi']:.0f}]  {r['ext']} {tag}{vf}", fontsize=9)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------- main
def load_map(path: Path, tapes: list, train: list) -> dict | None:
    if not path.exists():
        return None
    mp = json.loads(path.read_text())
    if mp.get("version") != MAP_VERSION or mp.get("tapes") != tapes or mp.get("train") != train:
        return None
    return mp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--download", action="store_true", help="fetch SDDB from PhysioNet first")
    ap.add_argument("--remap", action="store_true", help="redo the VFDB to SDDB map")
    ap.add_argument("--workers", type=int, default=3,
                    help="tapes matched in parallel (each holds about 1 GB while it runs)")
    ap.add_argument("--records", nargs="*", default=None, help="SDDB records (default: every tape read)")
    ap.add_argument("--plot", action="store_true", help="one page per sustained slow VT episode")
    ap.add_argument("--out", type=Path, default=PLOT_FILE)
    ap.add_argument("--map-file", type=Path, default=MAP_FILE)
    ap.add_argument("--episodes-file", type=Path, default=EPISODES_FILE)
    a = ap.parse_args(argv)

    if a.download:
        download(a.raw)
    tapes = names_in(a.raw, SLUG)
    if not tapes:
        print(f"no SDDB under {Path(a.raw) / SLUG}: run with --download")
        return 1
    vfdb = names_in(a.raw, "vfdb")
    train = [v for v in vfdb if vfdb_split(v) != "test"]
    test = [v for v in vfdb if vfdb_split(v) == "test"]

    mp = None if a.remap else load_map(a.map_file, tapes, train)
    if mp is None:
        if not train:
            print(f"no VFDB under {Path(a.raw) / 'vfdb'}: the map needs it "
                  f"(python -m munji_ai.data.download vfdb)")
            return 1
        mp = build_map(a.raw, tapes, train, test, a.workers)
        a.map_file.parent.mkdir(parents=True, exist_ok=True)
        a.map_file.write_text(json.dumps(mp, indent=1))
        print(f"map: {a.map_file}")
    read = print_map(mp)

    if a.records:
        for n in a.records:
            if n not in read:
                print(f"  sddb {n}: skipped, not found as a training patient's tape")
        read = [n for n in read if n in a.records]
    if not read:
        print("no SDDB tape to read")
        return 1

    results = [survey_record(a.raw, n, mp["sddb"][n]["vfdb"]) for n in read]
    target = report(results)
    save_episodes(target, a.episodes_file)

    if a.plot and target:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_pdf import PdfPages

        a.out.parent.mkdir(parents=True, exist_ok=True)
        with PdfPages(a.out) as pdf:
            for r, e in target:
                plot(pdf, r, e)
        print(f"plots: {a.out} ({len(target)} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
