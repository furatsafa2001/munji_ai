"""Keeping the patient's template up to date, safely.

    python experiments/template_update.py                          # Icentia11k train patients
    python experiments/template_update.py --split val
    python experiments/template_update.py --vt                     # VFDB and CUDB: does it ever learn VT?
    python experiments/template_update.py --patients 30 --workers 4

Why
---
The template is learnt once at patch-on and kept for the whole wear
(rules/beat_match). On Icentia11k, a day or so later, the current rule calls
11.9% of normal beats unlike it (template_pairs, 28 November): a median of 4%
by patient, but 93 to 98% for a few, whose beat no longer looks like their
template at all. Every rule built on the template (the SVT alert, the coming
VT alert) inherits that.

What devices do
---------------
- Medtronic ICDs make and update the template automatically from slow,
  non-paced rhythm and keep checking it; morphology changes with lead
  maturation, drugs and disease (Cao et al.; 193 patients, 97.2% of automatic
  templates with a median match of 70% or more). Their patent (US 6,745,068,
  US 7,640,054) makes a new template once more than 30 of the last 100 checked
  beats no longer match.
- Holter analysers average each beat that matches into its template, the old
  template weighted more (US 5,817,027), and use timing to tell a template of
  ventricular beats from a normal one.
- Some keep a template for each posture (US 9,486,637).

What is tried here (decided before running)
-------------------------------------------
The updater itself now lives in munji_ai/rules/beat_match.py
(TemplateUpdater), the code the app runs; this file measures it.
fixed        the patch-on template only (today's behaviour)
relearn      plus a current template. Each beat is judged by its own
             interval, as Medtronic does (US 7,561,911: an RR over about
             600 ms that differs from the last by under about 100 ms): such
             beats (also under 40 bpm left out) are checked against the
             current template. When more than 30 of the last 100 checked
             beats do not match (alike), the current template is made again
             from the 10 s stretch's checked beats (beat_match.
             dominant_template), unless:
               - 3 or more consecutive beats faster than 100 bpm (the VT
                 definition) came less than 5 minutes ago, whatever they
                 looked like (a 6 s VT inside a slower 10 s stretch let one
                 through in an earlier run, VFDB 610), or
               - the new shape matches (0.90 or more) one of the patient's
                 PVCs: a beat unlike every template, premature (RR under 85%
                 of the stretch's median) and followed by a pause (next RR
                 over 115%), the classic PVC timing, as Holter analysers use
                 timing (an AIVR from the PVC's focus must not become the
                 template).
relearn/10   the same, checking 1 regular beat in 10, so a new template needs
             a change that lasts (100 checks, about 15 minutes at 70 bpm), as
             Medtronic checks 1 beat in 1,000.
A first run (28 November) also tried averaging matching beats into the
template (Holter style): fewer normal beats unlike (1.6%) but PVCs called
unlike fell from 70.9% to 62.5%, so it was dropped. That run also stored any
premature unlike beat as a PVC; normal beats unlike only because the template
had drifted got in, and 7,288 good templates were refused, hence the pause.
The patch-on template is never dropped. A beat is "unlike" only when it is
unlike both templates (what a VT rule counts), and "alike" when it is alike
either (what the SVT rule counts).

The numbers: 100 and 30, 600 ms and 100 ms are Medtronic's; 3 beats over
100 bpm is the VT definition; 40 bpm and 10 s are beat_match's; 85%, 115%,
5 minutes, 0.90 against the PVC shape and 1 in 10 are ours. The second run
(28 November) judged 10 s stretches by their average rate and regular beats
within 15% of their median: replaced by the per-beat rules above.

Measured
--------
Icentia11k (train patients by default; --split val to confirm): the patch-on
template as template_pairs makes it, then the beats of up to 3 later records,
as found by the app's detector, judged against the labels:
- normal beats called unlike (all; by patient: median, 90th, worst); normal
  beats at 100 bpm or more called unlike, and called alike;
- PVCs called unlike (must not drop: that is what a VT rule needs);
- supraventricular beats called unlike;
- new templates per day, how many were made from a stretch holding a PVC,
  and from one that was mostly PVCs (must be 0);
- candidates refused for the PVC shape.
--vt: VFDB and CUDB (train and val records): any new template made from a
stretch touching VT or VF, or within 5 minutes after (must be 0), and the
share of beats inside VT called unlike (must not drop).
Patients in the test split are never opened.
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import registry  # noqa: E402
from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.data.loader import _patient_id, list_records, load_record  # noqa: E402
from munji_ai.data.splits import assign  # noqa: E402
from munji_ai.data.windows import rhythm_intervals  # noqa: E402
from munji_ai.rules import beat_match as bm  # noqa: E402

VARIANTS = ("fixed", "relearn", "relearn/10")
CHECK_EVERY = {"relearn": 1, "relearn/10": bm.UPD_CHECK_EVERY}
BLOCK_SEC = bm.CAL_SEC                 # 10 s
GUARD_SEC = bm.UPD_GUARD_SEC
FAST_BPM = C.VT_MIN_BPM
FAST_RR = bm.UPD_FAST_RR
FAST_RUN = bm.UPD_FAST_RUN
DANGER = {"VT", "VF"}


def match_wave(ext: np.ndarray, wave: np.ndarray, fs: int) -> tuple:
    return bm.match(ext, bm.Template(np.asarray(wave, float), fs, 0.0, 0.0), fs)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return bm._corr0(a, b)


class Fixed:
    """The patch-on template only (today's behaviour)."""

    def __init__(self, static: np.ndarray, fs: int):
        self.static, self.fs = np.asarray(static, float), fs
        self.log: list = []
        self.refused = 0

    def new_stream(self) -> None:
        pass

    def block(self, t, ext, t0, t1) -> tuple:
        sh, sz = match_wave(ext, self.static, self.fs)
        return bm.unlike(sh, sz), bm.alike(sh, sz)


def updater(static: np.ndarray, fs: int, variant: str):
    """The variant's updater: beat_match.TemplateUpdater (the app's code) for
    relearn and relearn/10."""
    if variant == "fixed":
        return Fixed(static, fs)
    return bm.TemplateUpdater(bm.Template(np.asarray(static, float), fs, 0.0, 0.0), CHECK_EVERY[variant])


def run(streams: list, static: np.ndarray, fs: int, variant: str) -> tuple:
    """streams: [(t seconds on one clock, ext)] in time order. Verdicts per
    stream, and the updater."""
    up = updater(static, fs, variant)
    out = []
    for t, ext in streams:
        up.new_stream()
        un = np.zeros(len(t), bool)
        al = np.zeros(len(t), bool)
        if len(t):
            edges = np.arange(t[0] - t[0] % BLOCK_SEC, t[-1] + BLOCK_SEC, BLOCK_SEC)
            idx = np.searchsorted(t, edges)
            for k in range(len(edges) - 1):
                i, j = int(idx[k]), int(idx[k + 1])
                if j > i:
                    un[i:j], al[i:j] = up.block(t[i:j], ext[i:j], float(edges[k]), float(edges[k + 1]))
        out.append((un, al))
    return out, up


# ------------------------------------------------------------------ Icentia
def beats_of(rec, fs: int, start_sec: float = 0.0) -> tuple:
    x = np.asarray(rec.signal, float)
    peaks = TP.detect_all(x, fs)
    p, ext = bm.beat_windows(x, peaks, fs)
    keep = p >= start_sec * fs
    return p[keep], ext[keep]


def labelled(rec, p: np.ndarray, fs: int) -> tuple:
    """For each detected beat: class ("N", "S", "V" or "") and label rate,
    from the labels it matches, with labelled beats within 2 s on both sides."""
    s = np.asarray(rec.beat_samples, np.int64)
    y = np.asarray(rec.beat_symbols)
    o = np.argsort(s, kind="stable")
    s, y = s[o], y[o]
    cls = np.full(len(p), "", dtype="<U1")
    bpm = np.full(len(p), np.nan)
    if len(s) < 3 or len(p) == 0:
        return cls, bpm
    near = TP.match_labels(s, p, fs)
    rr = np.diff(s) / fs
    where = {int(pk): i for i, pk in enumerate(p)}
    for i in range(1, len(s) - 1):
        c = TP.cls_of(y[i])
        if c is None or near[i] < 0 or rr[i - 1] > TP.CONTEXT_SEC or rr[i] > TP.CONTEXT_SEC:
            continue
        j = where.get(int(near[i]))
        if j is None:
            continue
        cls[j] = c
        lo, hi = max(0, i - 4), min(len(rr), i + 4)
        bpm[j] = 60.0 / float(np.median(rr[lo:hi]))
    return cls, bpm


def patient(first, later: list, fs: int) -> dict:
    tpl, _ = TP.make_template(first, fs)
    if tpl is None:
        return {"no_template": True}
    recs = [(first, tpl.end)] + [(r, 0.0) for r in later]
    streams, info = [], []
    offset = 0.0
    for rec, start in recs:
        p, ext = beats_of(rec, fs, start)
        cls, bpm = labelled(rec, p, fs)
        streams.append((p / fs + offset, ext))
        info.append((cls, bpm, p / fs + offset))
        offset += len(rec.signal) / fs + 3600.0          # records are hours apart
    hours = sum(len(r.signal) / fs for r, _ in recs) / 3600.0
    out = {"hours": hours}
    for v in VARIANTS:
        verdicts, up = run(streams, tpl.waveform, fs, v)
        cnt: Counter = Counter()
        n_unlike = []
        for (un, al), (cls, bpm, t) in zip(verdicts, info):
            fast = bpm >= FAST_BPM
            for c in ("N", "S", "V"):
                m = cls == c
                cnt[c] += int(m.sum())
                cnt[c + "_unlike"] += int((un & m).sum())
            m = (cls == "N") & fast
            cnt["Nf"] += int(m.sum())
            cnt["Nf_unlike"] += int((un & m).sum())
            cnt["Nf_alike"] += int((al & m).sum())
            n_unlike.append((int((un & (cls == "N")).sum()), int((cls == "N").sum())))
        near_v = mostly_v = 0
        for t1, t0, *_ in up.log:
            for cls, _, t in info:
                m = (t >= t0) & (t < t1) & (cls != "")
                if m.any() and (cls[m] == "V").any():
                    near_v += 1
                    if (cls[m] == "V").mean() >= 0.5:
                        mostly_v += 1
        nu = sum(a for a, _ in n_unlike)
        nn = sum(b for _, b in n_unlike)
        out[v] = {"counts": cnt, "updates": len(up.log), "near_v": near_v, "mostly_v": mostly_v,
                  "refused": up.refused, "n_unlike_share": nu / nn if nn else np.nan, "n_count": nn,
                  "corr_static": [c for _, _, c, _ in up.log]}
    return out


def _job(args) -> dict:
    key, pid, names, root = args
    first = load_record(key, names[0], root)
    later = [load_record(key, n, root) for n in TP.later_records(names)]
    res = patient(first, later, first.fs)
    res["patient"] = pid
    return res


def report(results: list) -> None:
    ok = [r for r in results if not r.get("no_template")]
    hours = sum(r["hours"] for r in ok)
    print(f"\n{len(results)} patients, {len(ok)} with a template, {hours:.0f} h judged")
    print(f"  {'variant':<13}{'N unlike':>9}{'by patient: median/90th/worst':>32}{'N 100+ unlike':>15}"
          f"{'N 100+ alike':>14}{'V unlike':>10}{'S unlike':>10}")
    for v in VARIANTS:
        c: Counter = Counter()
        for r in ok:
            c.update(r[v]["counts"])
        per = np.array([r[v]["n_unlike_share"] for r in ok if r[v]["n_count"] >= 10])
        bp = (f"{100 * np.median(per):.0f}% / {100 * np.percentile(per, 90):.0f}% / {100 * per.max():.0f}%"
              if len(per) else "-")

        def pct(a, b):
            return f"{100 * c[a] / c[b]:.1f}%" if c[b] else "-"
        print(f"  {v:<13}{pct('N_unlike', 'N'):>9}{bp:>32}{pct('Nf_unlike', 'Nf'):>15}{pct('Nf_alike', 'Nf'):>14}"
              f"{pct('V_unlike', 'V'):>10}{pct('S_unlike', 'S'):>10}")
    print(f"  beats: N {c['N']}, N 100+ {c['Nf']}, V {c['V']}, S {c['S']}")
    print(f"\n  {'variant':<13}{'new templates':>14}{'per day':>9}{'with a PVC near':>17}{'mostly PVCs':>13}"
          f"{'refused (PVC shape)':>21}{'corr with patch-on: median':>28}")
    for v in VARIANTS[1:]:
        u = sum(r[v]["updates"] for r in ok)
        cs = [x for r in ok for x in r[v]["corr_static"]]
        print(f"  {v:<13}{u:>14}{u / max(hours / 24, 1e-9):>9.1f}{sum(r[v]['near_v'] for r in ok):>17}"
              f"{sum(r[v]['mostly_v'] for r in ok):>13}{sum(r[v]['refused'] for r in ok):>21}"
              f"{(f'{np.median(cs):.2f}' if cs else '-'):>28}")
    worst = sorted(((r["fixed"]["n_unlike_share"], r["patient"]) for r in ok if r["fixed"]["n_count"] >= 10),
                   reverse=True)[:5]
    print("\n  the patients worst under 'fixed', and under each variant (normal beats called unlike):")
    for share, pid in worst:
        r = next(x for x in ok if x["patient"] == pid)
        print(f"    {pid.split(':')[-1]:<8}" + "  ".join(f"{v} {100 * r[v]['n_unlike_share']:.0f}%" for v in VARIANTS)
              + f"  (new templates: {r['relearn']['updates']})")


# ------------------------------------------------------------------ VT safety
VT_TOKENS = ("(VT", "(VF", "(VFL", "(VFIB", "(VER", "(IVR", "(PM", "(P", "(ASYS", "(NOISE", "(UNKNOWN")


def fast_spans(t: np.ndarray, fs: int) -> list:
    """(start, end) of runs of FAST_RUN or more consecutive beats faster than
    100 bpm, as the updater counts them."""
    out, run_start, k = [], None, 0
    for i in range(1, len(t)):
        if t[i] - t[i - 1] < FAST_RR:
            k += 1
            if k == 1:
                run_start = float(t[i - 1])
            if k >= FAST_RUN:
                if out and out[-1][0] == run_start:
                    out[-1] = (run_start, float(t[i]))
                else:
                    out.append((run_start, float(t[i])))
        else:
            k = 0
    return out


def vt_record(rec, fs: int) -> dict:
    x = np.asarray(rec.signal, float)
    peaks = TP.detect_all(x, fs)
    p, ext = bm.beat_windows(x, peaks, fs)
    t = p / fs
    ivs = rhythm_intervals(rec)
    danger = [(s / fs, e / fs) for s, e, lab in ivs if lab in DANGER]
    vt = [(s / fs, e / fs) for s, e, lab in ivs if lab == "VT"]
    blocked = list(danger)
    starts = np.asarray(rec.rhythm_starts, np.int64)
    if len(starts):
        o = np.argsort(starts, kind="stable")
        ends = np.append(starts[o][1:], len(x))
        for a, b, i in zip(starts[o], ends, o):
            if str(rec.rhythm_labels[i]).split("\x00")[0].strip().startswith(VT_TOKENS):
                blocked.append((a / fs, b / fs))
    tpl = bm.first_template(t, ext, fs, blocked=blocked)
    if tpl is None:
        return {"name": rec.name, "no_template": True}
    keep = t >= tpl.end
    t, ext = t[keep], ext[keep]
    in_vt = np.zeros(len(t), bool)
    for a, b in vt:
        in_vt |= (t >= a) & (t < b)
    out = {"name": rec.name, "vt_beats": int(in_vt.sum())}
    for v in VARIANTS:
        (verd,), up = run([(t, ext)], tpl.waveform, fs, v)
        un, _ = verd
        unsafe = [u for u in up.log if any(u[1] < b + GUARD_SEC and a < u[0] for a, b in danger)]
        why = []
        for t1, t0, _, bpm in unsafe:
            hit = [(lab, s / fs, e / fs) for s, e, lab in ivs
                   if lab in DANGER and t0 < e / fs + GUARD_SEC and s / fs < t1]
            fast = [(round(a), round(b)) for a, b in fast_spans(t, fs)]
            why.append({"block": (round(t0), round(t1)), "bpm": round(bpm),
                        "intervals": [(lab, round(a), round(b)) for lab, a, b in hit],
                        "fast_before": [f for f in fast if f[1] <= t0][-3:]})
        out[v] = {"updates": len(up.log), "unsafe": len(unsafe), "why": why, "refused": up.refused,
                  "vt_unlike": float(un[in_vt].mean()) if in_vt.any() else np.nan}
    return out


def _vt_job(args) -> dict:
    key, name, root = args
    rec = load_record(key, name, root)
    res = vt_record(rec, rec.fs)
    res["dataset"] = key
    return res


def vt_report(results: list) -> None:
    ok = [r for r in results if not r.get("no_template")]
    print(f"\nVT records: {len(results)}, {len(ok)} with a template, "
          f"{sum(r['vt_beats'] for r in ok)} detected beats inside VT")
    print(f"  {'variant':<13}{'new templates':>14}{'touching VT/VF or 5 min after':>32}{'refused':>9}"
          f"{'VT beats unlike':>17}")
    for v in VARIANTS:
        vt_n = sum(r["vt_beats"] for r in ok if not np.isnan(r[v]["vt_unlike"]))
        vt_u = sum(r[v]["vt_unlike"] * r["vt_beats"] for r in ok if not np.isnan(r[v]["vt_unlike"]))
        print(f"  {v:<13}{sum(r[v]['updates'] for r in ok):>14}{sum(r[v]['unsafe'] for r in ok):>32}"
              f"{sum(r[v]['refused'] for r in ok):>9}{(f'{100 * vt_u / vt_n:.1f}%' if vt_n else '-'):>17}")
    for r in ok:
        for v in VARIANTS[1:]:
            for w in r[v]["why"]:
                print(f"    unsafe: {r['dataset']} {r['name']} {v}: learnt from {w['block'][0]}-{w['block'][1]} s "
                      f"at {w['bpm']} bpm; VT/VF: {w['intervals']}; last runs of 3+ beats over 100: "
                      f"{w['fast_before'] or 'none'}")


# ------------------------------------------------------------------ main
def run_jobs(jobs: list, fn, workers: int) -> list:
    out = []
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, f in enumerate(as_completed([pool.submit(fn, j) for j in jobs]), 1):
                out.append(f.result())
                if i % 25 == 0:
                    print(f"  {i}/{len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    else:
        for i, j in enumerate(jobs, 1):
            out.append(fn(j))
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--split", choices=("train", "val"), default="train")
    ap.add_argument("--patients", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--vt", action="store_true", help="VFDB and CUDB: does an update ever learn VT?")
    a = ap.parse_args(argv)

    if a.vt:
        jobs = []
        for key in ("vfdb", "cudb"):
            ds = registry.get(key)
            try:
                names = list_records(key, a.raw)
            except FileNotFoundError:
                continue
            jobs += [(key, n, a.raw) for n in names if assign(_patient_id(ds, n)) != "test"]
        if not jobs:
            print("no VFDB or CUDB records")
            return 1
        print(f"{len(jobs)} VT records (test split left out)")
        vt_report(run_jobs(jobs, _vt_job, a.workers))
        return 0

    groups = TP.plan(("icentia11k",), a.raw).get(a.split, [])
    if a.patients:
        groups = groups[:a.patients]
    if not groups:
        print("no Icentia11k patients")
        return 1
    print(f"{a.split}: {len(groups)} patients")
    report(run_jobs([(k, pid, names, a.raw) for k, pid, names in groups], _job, a.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
