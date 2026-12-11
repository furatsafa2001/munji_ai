"""Part C's added safety case (Safa, 11 Dec 2026): a true pause with the same noise before it, inside it and after it,
so the beats next to the gap are noisy too. Each version of prob_search_eval.py; no version is chosen before it passes.

    python experiments/prob_search_noise_eval.py              # the streams, then the final choice if Part C ran
    python experiments/prob_search_noise_eval.py --limit 4    # a quick look: the first 4 streams of each set

Why
---
prob_search_eval.py's strict search learns the patient's beat from ALL the detector's beats next to the gap (team
decision, 11 Dec 2026: point 3), not only from those alike the patch-on beat as gap_search.py does. That drops the
guard that kept the search from learning motion noise as the patient's beat. Its bar K puts noise inside the pause
only; the beats around it are clean, so K cannot see this. Safa asked for the case where they are not.

The streams (fixed before running; synthetic and NSTDB only, no patient data, no test split)
-----------------------------------------------------------------------------------------
Each as gap_search_eval.noise_streams builds K's: SINUS_SEC (60 s) of sinus rhythm at 70 bpm, clean (patch-on: the
template and the P wave learnt from it), a true pause of 4.5 or 8 s (no beat, no P wave), then 60 s at 70 bpm; QRS 1.0,
0.4, 0.3 and 0.2 mV. One noise from AROUND_SEC (20 s, past gap_search.LOCAL_SEC, 10 s: every beat the search can learn
from is in it) before the beat before the pause to AROUND_SEC after the beat after it, at ONE scale: the one that makes
the pause, between the engine's trims, read just under NOISE_PTP_MV (0.49 mV peak to peak, under the quiet line
0.5 mV), as in K. So the noise around the beats is the noise inside the gap.
    around  gap_search_eval.NOISES (Gaussian, muscle 20 to 40 Hz, baseline wander 0.4 Hz, motion 1 to 8 Hz), 3 seeds:
            96 streams, K's own.
    em      real electrode motion, NSTDB's em record (channel 0, on the model path), EM_STARTS (6) stretches spread
            evenly over it: 48 streams. Optional (Safa): run when NSTDB is on the disk (data/raw/nstdb), said so when
            not. The beat model never trained on NSTDB (train/train_beat.py uses no noise; the quality gate, the
            rhythm and shockable models did, and none of them is on these streams).
Streamed as gap_search_eval.streamed_each streams J's and K's (carry_fix_eval.streamed: the decision layer, leads on,
the signal usable, no beat model check), each version, q of the beat model on every window of the stream
(prob_search_eval.streamed), so the probability search runs on them.

The bar (fixed before running), each candidate of prob_search_eval.py against now_p, per set
--------------------------------------------------------------------------------------------
Every kind of alert now_p sends in a stream, the candidate sends too, no later (gap_search_eval.synthetic_bar, as K);
now_p alerting in one stream of the set at least; no error (a stream that did not run, a search that ended in one).
A set not run (em with no NSTDB) is not part of the bar, and is said so.

The final choice (team decision, 11 Dec 2026)
----------------------------------------------
prob_search_eval.py's choice, with this bar added: a strict version is chosen only if it passes Part C's bars A to K
AND this one; among those, prob_search_eval.choose as there (the most false alerts taken away; 0.3 only when its
further cut's 95% interval is above zero, else 0.5; none: nothing is built). Read from Part C's result (--part-c);
without it, or with Part C not judged, nothing is chosen and the lines say so. Chosen means the next step only: an
evaluation in the app on new patients with bars of its own, once the team agrees.

Reported, not judged: each set by noise kind, QRS size and pause length; what each version's search did in the streams
(windows searched, verdicts, why not judged, candidates, beats kept, candidates turned down and why).

Expected answer (written 11 Dec 2026, before any run)
-----------------------------------------------------
  - now_p alerts in most streams; with the noise over QRS of 0.3 mV and under it sends other kinds as well (the
    detector reads noise as beats), and in some none.
  - gap_p keeps every alert (it learns only from beats alike the patch-on one).
  - strict_05 keeps every alert: the model gives the noise inside the gap little probability, and noisy beats next to
    the gap seldom give one main shape (NO_LOCAL, sent). strict_03 may lose a few where the QRS is 0.3 mV or under.
  - plain loses alerts in both sets at 0.3, maybe at 0.5.
  - em like around's motion noise.

Writes checkpoints/prob_search/prob_search_noise_eval.json (--out). Reads Part C's result; changes nothing in the app.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import prob_search_eval as M  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
AROUND_SEC = 20.0                      # the noise this far before and after the pause: past the search's LOCAL_SEC
EM_STARTS = 6                          # NSTDB em stretches, spread evenly over the record
SETS = ("around", "em")
OUT = M.OUT
OUT_FILE = "prob_search_noise_eval.json"
PART_C = M.OUT / M.OUT_FILE


# ------------------------------------------------------------------ the streams
def factor(base: np.ndarray, z: np.ndarray, ptp: float = GSE.NOISE_PTP_MV) -> float:
    """The scale s that makes base + s * z read just under ptp mV peak to peak (gap_search_eval.scaled_to's)."""
    lo, hi = 0.0, 4.0 / max(float(np.ptp(z)), 1e-9)
    for _ in range(60):
        s = (lo + hi) / 2
        lo, hi = (s, hi) if np.ptp(base + s * z) < ptp else (lo, s)
    return lo


def pause_stream(qrs: float, gap: float, seed: int) -> tuple:
    """(x on the model path, a, b, n0, n1): K's stream; [a, b) the pause between the engine's trims; [n0, n1) where the
    noise goes, AROUND_SEC either side of the pause's two beats."""
    before = GSE.sinus_times(0.5, GSE.SINUS_SEC)
    nxt = before[-1] + gap
    after = GSE.sinus_times(nxt, nxt + GSE.AFTER_PAUSE_SEC)
    sec = after[-1] + 1.0
    x = PE.on_path(GSE.beats_mv(sec, np.r_[before, after], qrs, seed=seed))
    a = int(round((before[-1] + C.GAP_TRIM_AFTER_SEC) * FS))
    b = int(round((nxt - C.GAP_TRIM_BEFORE_SEC) * FS))
    n0 = max(0, int(round((before[-1] - AROUND_SEC) * FS)))
    n1 = min(len(x), int(round((nxt + AROUND_SEC) * FS)))
    return x, a, b, n0, n1


def noisy(x: np.ndarray, z: np.ndarray, a: int, b: int, n0: int, n1: int) -> np.ndarray:
    """x with z over [n0, n1), at the one scale that reads the pause [a, b) just under NOISE_PTP_MV."""
    s = factor(x[a:b], z[a - n0:b - n0])
    y = np.array(x, float)
    y[n0:n1] += s * z[:n1 - n0]
    return y


def around_streams() -> list:
    """[(name, noise kind, stream, QRS mV, pause s)]: K's noises, AROUND_SEC either side of the pause too."""
    out = []
    for kind in GSE.NOISES:
        for qrs in GSE.NOISE_QRS_MV:
            for gap in GSE.NOISE_GAP_SEC:
                for seed in GSE.NOISE_SEEDS:
                    x, a, b, n0, n1 = pause_stream(qrs, gap, seed)
                    y = noisy(x, GSE.noise_of(kind, n1 - n0, seed), a, b, n0, n1)
                    out.append((f"{kind} around and inside, QRS {qrs} mV, a true pause of {gap:g} s, seed {seed}", kind,
                                y, qrs, gap))
    return out


def em_streams(em: np.ndarray) -> list:
    """[(name, "em", stream, QRS mV, pause s)]: EM_STARTS stretches of NSTDB's em (on the model path) spread evenly over
    it, each QRS and pause length."""
    longest = max(pause_stream(1.0, g, 0)[4] - pause_stream(1.0, g, 0)[3] for g in GSE.NOISE_GAP_SEC)
    if len(em) < longest:
        raise ValueError(f"the em record is {len(em) / FS:.0f} s, under the {longest / FS:.0f} s needed")
    starts = np.linspace(0, len(em) - longest, EM_STARTS).astype(int)
    out = []
    for k, off in enumerate(starts):
        for qrs in GSE.NOISE_QRS_MV:
            for gap in GSE.NOISE_GAP_SEC:
                x, a, b, n0, n1 = pause_stream(qrs, gap, k)
                y = noisy(x, em[off:off + (n1 - n0)], a, b, n0, n1)
                out.append((f"em at {off / FS:.0f} s, QRS {qrs} mV, a true pause of {gap:g} s", "em", y, qrs, gap))
    return out


def load_em(raw: Path) -> np.ndarray | None:
    """NSTDB's em, channel 0, resampled and on the model path; None when it is not on the disk."""
    from munji_ai.data.augment import load_noise

    try:
        got = load_noise(raw, ("em",))
    except FileNotFoundError:
        return None
    return PE.on_path(got["em"]) if "em" in got else None


# ------------------------------------------------------------------ running and the bar
def run(cases: list, model) -> tuple:
    """(rows, errors, tally): gap_search_eval.streamed_each over prob_search_eval's six versions, q of the beat model
    on every window of each stream; tally, what each version's search did."""
    M._MODEL[0] = model
    M._STREAM_Q.clear()
    M._PROBS.clear()
    M._TALLY.clear()
    try:
        with M.versions(M.DRAW_STEPS):
            rows, errors = GSE.streamed_each(cases, False)
        tally = {v: M.plain(t) for v, t in M._TALLY.get("synthetic", {}).items()}
    finally:
        M._MODEL[0] = None
        M._STREAM_Q.clear()
        M._PROBS.clear()
        M._TALLY.clear()
    return rows, errors, tally


def parts(names) -> list:
    kinds = sorted({n.split(" ")[0] if n.startswith("em ") else n.split(" around")[0] for n in names})
    out = [(k, (lambda n, k=k: n.startswith(k + " "))) for k in kinds]
    out += [(f"QRS {q} mV", (lambda n, q=q: f", QRS {q} mV," in n)) for q in GSE.NOISE_QRS_MV]
    out += [(f"a pause of {g:g} s", (lambda n, g=g: f"a true pause of {g:g} s" in n)) for g in GSE.NOISE_GAP_SEC]
    return out


def bar(rows: dict, errors: list, tally: dict, label: str, what: str) -> tuple:
    """(lines, {candidate: passed}) for one set: gap_search_eval.synthetic_bar for each candidate against now_p."""
    lines, passed = [], {}
    keep = GSE.GAP, GSE.RUN
    try:
        GSE.RUN = M.RUN
        for c in M.CANDS:
            GSE.GAP = c
            ls, ok = GSE.synthetic_bar(rows, label, what, parts(rows))
            if c != M.GAP:
                ls = [ln.replace(M.GAP, c) for ln in ls]
            n_err = len(errors) + tally.get(c, {}).get("errors", 0)
            passed[c] = bool(ok and n_err == 0)
            lines += [f"{c}:"] + ["  " + ln for ln in ls]
            if n_err:
                lines.append(f"  errors: {n_err}" + (f" ({'; '.join(errors[:3])})" if errors else ""))
            lines.append("  -> " + ("PASS" if passed[c] else "FAIL"))
    finally:
        GSE.GAP, GSE.RUN = keep
    return lines, passed


def tally_lines(tally: dict) -> list:
    lines = ["  the search in each version: windows searched; verdicts; why not judged (window; intervals); "
             "candidates, beats kept; turned down (why; not alike: why)"]
    for v in M.CANDS:
        t = M.merged([tally.get(v, M.new_tally())])
        lines.append(f"    {v:<10s} {t['searched']} of {t['windows']}; {dict(sorted(t['outcome'].items()))}; "
                     f"{dict(t['why']) or '-'}; {dict(t['unsure']) or '-'}; {t['candidates']}, {t['added']}; "
                     f"{dict(t['down']) or '-'} ({dict(t['unlike']) or '-'})")
    return lines


def final(part_c: Path, here: dict) -> tuple:
    """(chosen or None, why): the final choice (module docstring); here: {candidate: passed this file's bar}."""
    if not part_c.exists():
        return None, f"Part C's result is not here ({part_c}): the final choice waits for it"
    res = json.loads(part_c.read_text())
    passed = res.get("passed", {})
    if not res.get("judged") or any(passed.get(v) is None for v in M.STRICT):
        return None, "Part C was not judged: nothing is chosen"
    both = {v: bool(passed.get(v)) and bool(here.get(v)) for v in M.CANDS}
    chosen, why = M.choose(both, res.get("records", {}))
    first = res.get("chosen")
    return chosen, (f"Part C alone chose {first or 'nothing'}; with this bar: {why}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR, help="where NSTDB is (nstdb/em.hea), for the em streams")
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--part-c", type=Path, default=PART_C, help="prob_search_eval.py's result")
    ap.add_argument("--limit", type=int, default=None, help="the first N streams of each set: a quick look, not judged")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if not a.beat_ckpt.exists():
        print(f"no beat model at {a.beat_ckpt}")
        return 1
    t0 = time.time()
    model = BC.segmenter(a.beat_ckpt)
    em = load_em(a.raw)
    built = {"around": around_streams(), "em": em_streams(em) if em is not None else None}
    judged = a.limit is None
    lines, result, passed = [], {"sets": {}}, {}
    for name in SETS:
        cases = built[name]
        if cases is None:
            lines.append(f"{name}: NSTDB's em is not under {a.raw / 'nstdb'}: not run, not part of the bar "
                         "(once: python -m munji_ai.data.download nstdb)")
            continue
        if a.limit is not None:
            cases = cases[:a.limit]
        rows, errors, tally = run(cases, model)
        what = (f"a true pause, the same noise {AROUND_SEC:g} s before it, inside it and {AROUND_SEC:g} s after it, "
                f"read at {GSE.NOISE_PTP_MV} mV inside")
        bl, ok = bar(rows, errors, tally, name, what)
        lines += [f"{name.upper()}: {len(cases)} streams, {time.time() - t0:.0f} s"] + ["  " + ln for ln in bl]
        lines += tally_lines(tally)
        result["sets"][name] = {"rows": rows, "errors": errors, "tally": tally, "passed": ok}
        for c in M.CANDS:
            passed[c] = passed.get(c, True) and ok[c]
        print(f"  {name}: {len(cases)} streams, {time.time() - t0:.0f} s", flush=True)
    if judged:
        chosen, why = final(a.part_c, passed)
    else:
        chosen, why = None, "a quick look: not judged, nothing is chosen"
    lines.append("THIS BAR, EVERY SET RUN: " + ", ".join(f"{c} {'PASS' if passed.get(c) else 'FAIL'}"
                                                         for c in M.CANDS))
    lines.append(f"-> {why}" + (f": {chosen} goes to the next step, an evaluation in the app on new patients with "
                                "bars of its own, once the team agrees" if chosen else ""))
    print("\nPART C'S ADDED CASE: THE SAME NOISE BEFORE, INSIDE AND AFTER A TRUE PAUSE\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    result.update({"lines": lines, "passed": passed, "chosen": chosen, "why": why, "judged": judged,
                   "em_run": em is not None, "beat_ckpt": str(a.beat_ckpt), "part_c": str(a.part_c)})
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}. No patient data; the test split was not opened.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
