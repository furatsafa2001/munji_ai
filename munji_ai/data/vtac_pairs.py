"""Real VT beats for the template comparator, from VTaC's training patients.

    python -m munji_ai.data.vtac_pairs        # after: python -m munji_ai.data.vtac --limit 700 --false 700
                                              #        python -m munji_ai.data.vtac --limit 700 --false 700 --baseline

Why
---
The comparator learns "ventricular or not, against the patient's own beat"
from Icentia11k, where the ventricular beats are PVCs. A PVC and the same
patient's VT usually share their shape (Kobayashi 2018), but VT beats come in
runs, on time, sometimes at 100 to 150 bpm, and scar VT may not look like any
PVC. VTaC has real VT: 1,441 confirmed alarms from ICU monitors, each judged
by two or more experts, VT meaning five or more ventricular beats over 100
bpm. Its training patients add real VT beats to the comparator's training;
its val patients stay for bar B, never trained on; its test patients are
never read (docs/template_comparator.md).

What is taken, per confirmed alarm of a VTaC training patient
-------------------------------------------------------------
- template: from the patient's own baseline slice on the alarm's lead (four
  minutes before the alarm, munji_ai.data.vtac --baseline), made as the app
  makes it (template_pairs.templates_from_signal); the alarm's own recording
  first, else the patient's on the same lead, as experiments/template_vtac.py.
- ventricular beats: the longest run of 5 or more beats found by the app's
  detector with every interval under 0.6 s (VTaC's VT definition: 5 beats over
  100 bpm), between 15 s before and 5 s after the alarm, where VTaC puts the
  VT; its first and last beat are left out, as they may be the beats either
  side of the VT (ours). These are weak labels: the experts judged the alarm,
  not each beat. Up to 40 per alarm (ours).
- normal beats: the baseline slice's beats outside the template's own 10 s,
  not in a fast run (interval 0.6 s or more both sides), up to 30 per patient
  (ours). The baseline may hold the patient's own PVCs; that noise is
  accepted, as in munji_ai.data.vtac.

False alarms are not used: a false VT alarm may still hold 3 or 4 real
ventricular beats, so its beats cannot be called "not ventricular".

Output: data/cache/vtac_pairs_train.npz, in data/template_pairs' format, so
the trainer reads both the same way (dataset "vtac", patient "vtac:<record>").
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import CACHE_DIR, TARGET_FS
from ..rules import beat_match as bm
from . import template_pairs as TP

ALARM_SEC, SEARCH = 20.0, (-15.0, 5.0)
RUN_MIN = 5                                  # VTaC's VT: five or more beats
FAST_RR = 0.6                                # over 100 bpm
V_PER_ALARM, N_PER_PATIENT = 40, 30
SPLIT = "train"


def fast_runs(t: np.ndarray) -> list:
    """(i0, i1) of every run of consecutive beats with every RR under FAST_RR."""
    out, i, n = [], 0, len(t)
    while i < n - 1:
        j = i
        while j + 1 < n and t[j + 1] - t[j] < FAST_RR:
            j += 1
        if j > i:
            out.append((i, j))
        i = j + 1
    return out


def windows(x: np.ndarray, peaks: np.ndarray, fs: int) -> tuple:
    """(peaks kept, wide windows (n, W + 2 lag), narrow windows for beat_match)."""
    wpre, W, lag = TP.wide_sizes(fs)
    pre, L, blag = bm.sizes(fs)
    ok = (peaks - wpre - lag >= 0) & (peaks - wpre + W + lag <= len(x)) & \
         (peaks - pre - blag >= 0) & (peaks - pre + L + blag <= len(x))
    p = peaks[ok]
    wide = x[(p - wpre - lag)[:, None] + np.arange(W + 2 * lag)[None, :]]
    ext = x[(p - pre - blag)[:, None] + np.arange(L + 2 * blag)[None, :]]
    return p, wide, ext


def alarm_beats(x: np.ndarray, fs: int) -> tuple:
    """The inner beats of the longest fast run near the alarm: (peaks, wide, ext)."""
    p, wide, ext = windows(x, TP.detect_all(x, fs), fs)
    t = p / fs
    sel = np.flatnonzero((t >= ALARM_SEC + SEARCH[0]) & (t <= ALARM_SEC + SEARCH[1]))
    runs = [(a, b) for a, b in fast_runs(t[sel]) if b - a + 1 >= RUN_MIN]
    if not runs:
        return p[:0], wide[:0], ext[:0]
    a, b = max(runs, key=lambda r: r[1] - r[0])
    idx = sel[a + 1:b][:V_PER_ALARM]
    return p[idx], wide[idx], ext[idx]


def baseline_beats(x: np.ndarray, fs: int, tpl) -> tuple:
    """Ordinary beats of the baseline slice outside the template's 10 s."""
    p, wide, ext = windows(x, TP.detect_all(x, fs), fs)
    t = p / fs
    rr = np.diff(t)
    slow = np.r_[False, rr >= FAST_RR] & np.r_[rr >= FAST_RR, False]
    keep = np.flatnonzero(slow & ((t < tpl.start) | (t >= tpl.end)))[:N_PER_PATIENT]
    return p[keep], wide[keep], ext[keep], t


def build(cache: Path, fs: int = TARGET_FS) -> dict:
    win = dict(np.load(cache / "vtac_windows.npz", allow_pickle=False))
    base = dict(np.load(cache / "vtac_baseline.npz", allow_pickle=False))
    keys = [(str(r), str(e), str(ld)) for r, e, ld in zip(base["record"], base["event"], base["lead"])]
    same = {k: i for i, k in enumerate(keys)}
    patient = {(r, ld): i for i, (r, _, ld) in enumerate(keys)}
    count = Counter()
    pats: dict = {}                       # baseline row -> patient entry
    rows = {k: [] for k in ("beat", "cls", "pidx", "bpm", "shape", "size", "record", "peak")}
    for i in range(len(win["record"])):
        if str(win["split"][i]) != SPLIT:
            count["not a training patient"] += 1
            continue
        if not bool(win["decision"][i]):
            count["false alarm (not used)"] += 1
            continue
        key = (str(win["record"][i]), str(win["event"][i]), str(win["lead"][i]))
        b = same.get(key, patient.get((key[0], key[2])))
        if b is None:
            count["no baseline on the alarm's lead"] += 1
            continue
        if b not in pats:
            xb = np.asarray(base["X"][b], float)
            tpl, wide = TP.templates_from_signal(xb, fs)
            entry = {"tpl": tpl, "wide": wide, "k": None}
            if tpl is not None:
                entry["k"] = len([e for e in pats.values() if e["k"] is not None])
                pk, wn, en, tb = baseline_beats(xb, fs, tpl)
                rr = np.diff(tb)
                sh, sz = bm.match(en, tpl, fs) if len(pk) else (np.zeros(0), np.zeros(0))
                for j in range(len(pk)):
                    m = int(np.searchsorted(tb, pk[j] / fs))
                    loc = rr[max(0, m - 4):m + 4]
                    rows["beat"].append(wn[j])
                    rows["cls"].append("N")
                    rows["pidx"].append(entry["k"])
                    rows["bpm"].append(60.0 / float(np.median(loc)) if len(loc) else np.nan)
                    rows["shape"].append(sh[j])
                    rows["size"].append(sz[j])
                    rows["record"].append(f"{key[0]}/baseline")
                    rows["peak"].append(int(pk[j]))
                count["normal beats"] += len(pk)
            pats[b] = entry
        e = pats[b]
        if e["tpl"] is None:
            count["no template in the baseline"] += 1
            continue
        x = np.asarray(win["X"][i], float)
        pk, wn, en = alarm_beats(x, fs)
        if len(pk) == 0:
            count["no run of 5 fast beats near the alarm"] += 1
            continue
        sh, sz = bm.match(en, e["tpl"], fs)
        bpm = 60.0 / float(np.median(np.diff(pk / fs))) if len(pk) > 1 else np.nan
        for j in range(len(pk)):
            rows["beat"].append(wn[j])
            rows["cls"].append("V")
            rows["pidx"].append(e["k"])
            rows["bpm"].append(bpm)
            rows["shape"].append(sh[j])
            rows["size"].append(sz[j])
            rows["record"].append(f"{key[0]}/{key[1]}")
            rows["peak"].append(int(pk[j]))
        count["alarms used"] += 1
        count["ventricular beats"] += len(pk)
    order = sorted((e["k"], b) for b, e in pats.items() if e["k"] is not None)
    n = len(rows["cls"])
    arr = {
        "beat": np.array(rows["beat"], np.float16).reshape(n, -1),
        "cls": np.array(rows["cls"], dtype="<U1"), "label": (np.array(rows["cls"]) == "V").astype(np.int8),
        "pidx": np.array(rows["pidx"], np.int32), "record": np.array(rows["record"]),
        "peak": np.array(rows["peak"], np.int64), "label_offset": np.zeros(n, np.int64),
        "bpm": np.array(rows["bpm"], float), "rr_prev": np.full(n, np.nan), "rr_next": np.full(n, np.nan),
        "hours": np.full(n, np.nan), "shape": np.array(rows["shape"], float), "size": np.array(rows["size"], float),
        "patient": np.array([f"vtac:{keys[b][0]}" for _, b in order]),
        "dataset": np.array(["vtac"] * len(order)),
        "tpl": np.array([pats[b]["tpl"].waveform for _, b in order], np.float32).reshape(len(order), -1),
        "tpl_wide": np.array([pats[b]["wide"] for _, b in order], np.float32).reshape(len(order), -1),
        "tpl_start": np.array([pats[b]["tpl"].start for _, b in order]),
        "tpl_end": np.array([pats[b]["tpl"].end for _, b in order]),
    }
    return {"arrays": arr, "count": dict(count), "patients": len(order),
            "patients_with_v": int(len(np.unique(arr["pidx"][arr["cls"] == "V"])))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    a = ap.parse_args(argv)
    paths = [a.cache / "vtac_windows.npz", a.cache / "vtac_baseline.npz"]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print("missing " + ", ".join(missing) + ". Read them once with:\n"
              "    python -m munji_ai.data.vtac --limit 700 --false 700\n"
              "    python -m munji_ai.data.vtac --limit 700 --false 700 --baseline")
        return 1
    res = build(a.cache)
    out = a.cache / "vtac_pairs_train.npz"
    np.savez(out, **res["arrays"])
    info = {"split": SPLIT, "patients": res["patients"], "patients_with_v": res["patients_with_v"],
            "count": res["count"], "settings": {"run_min": RUN_MIN, "fast_rr": FAST_RR, "search": SEARCH,
                                                "v_per_alarm": V_PER_ALARM, "n_per_patient": N_PER_PATIENT}}
    (a.cache / "vtac_pairs.json").write_text(json.dumps(info, indent=1))
    print(f"VTaC {SPLIT} patients: {res['patients']} with a template, {res['patients_with_v']} with VT beats")
    for k, v in sorted(res["count"].items()):
        print(f"  {k}: {v}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
