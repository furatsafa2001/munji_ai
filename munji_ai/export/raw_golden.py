"""Golden vectors for the app's beat path, from the raw signal to the beats.

    python -m munji_ai.export.raw_golden
    python -m munji_ai.export.raw_golden --tflite     # also check the TFLite files give the same

Writes exports/beat_path_raw_golden.json. Reads Icentia11k validation records
that no model trained, was selected or was tuned on (the records after the ones
the beat cache read, as eval_beats_model --part icentia). Icentia11k is 250 Hz
like the patch, so its signal goes in untouched. The test split is never read.

Why
---
The gate and beat goldens start from normalised windows. The steps before them
(filtering a stream, the 5 s grid, 20 s windows every 10 s) and after them (the
morphology line, overlapping windows, dedup) are where a port most easily goes
wrong, and only a test that starts from the raw signal covers them. The export
contracts ask for it before release (exports/*.json, preprocessing note).

The app's path, as this file computes it. Each case is a stream from patch-on.
1. raw: mV at 250 Hz.
2. model_path: the app's filter, inference.pipeline.app_model_path. The
   band-pass 0.5 to 40 Hz (Butterworth, order 4) and the 60 Hz notch (Q 30) as
   one cascade of second-order sections (filters.sos). Forward over the
   samples as they come, from the steady state of the first (filters.zi times
   sample 0). Then for each block of filters.block_samples (0.5 s), once
   filters.lookahead_samples (4 s) more have arrived: back to front from the
   newest sample to the block's start, from the steady state of that newest
   forward sample (filters.zi times it), and the block is final. At a case's
   end the last blocks are filtered back from its last sample. StreamFilter
   below is that, as a port runs it on a stream, and it gives app_model_path's
   numbers (tests/test_raw_golden.py). Since 14 Dec 2026; before, the path was
   forward only (pipeline.causal_model_path), which changed RhythmNet's and
   ShockableNet's alerts (experiments/filter_path_eval.py).
3. gate: 5 s frames on a grid from sample 0, each normalised by itself
   ((x - median) / ((q75 - q25) / 1.349 + 1e-8)), P(usable) from the gate.
4. windows: 20 s every 10 s from sample 0, each needing all its samples.
   passed: the mean of its four frames is 0.90 or more. beats: the beat model
   on the window normalised by itself, argmax per sample, runs under 15
   samples dropped, one beat per run at (first + end) // 2, as absolute
   samples. Given for every window; the app runs the model on passed ones.
5. beats: the passed windows' beats in window order, each kept only if more
   than 0.15 s after the last one kept (config.BEAT_DEDUP_SEC). This is what
   decision_layer.on_beats and rules.beat_check keep.

Cases: the cleanest regular stretch, the most PVCs, the most PACs, atrial
fibrillation when a record has it, the stretch the gate likes least, and a
flat line (all zeros: the normalisation's 1e-8 is all that stops a division by
zero). 70 s each, so six 20 s windows.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.signal as sig
import torch

from .. import config as C
from ..data import preprocess as pp

FS = C.TARGET_FS
CASE_SEC = 70
QLEN = C.window_samples("quality")
BLEN = C.window_samples("beat")
STRIDE = int(round(C.WINDOW_STRIDE_SEC["beat"] * FS))
NEAR_LINE = 1e-3            # a window this close to 0.90 may fall either side in float32
OUT = Path("exports/beat_path_raw_golden.json")

PATH = [
    "raw: mV at 250 Hz, from patch-on",
    "model_path: filters.sos (the band-pass, then the 60 Hz notch, as one cascade) forward over "
    "the samples from filters.zi times the first; for each block of filters.block_samples, once "
    "filters.lookahead_samples more have arrived, back to front from the newest sample to the "
    "block's start from filters.zi times that newest forward sample, and the block is final; at "
    "the end, the last blocks back from the last sample (raw_golden.StreamFilter)",
    "gate: 5 s frames on a grid from sample 0, each normalised by itself: "
    "(x - median) / ((q75 - q25) / 1.349 + 1e-8), float32 into the gate, P(usable) out",
    "windows: 20 s every 10 s from sample 0, only whole ones; passed when the mean of its "
    "four frames is >= gate_line",
    "window beats: the window normalised by itself into the beat model, argmax per sample, "
    "runs under min_region_samples become background, one beat per run at (first + end) // 2 "
    "(end exclusive), as absolute samples; given for every window, the app runs passed ones",
    "beats: passed windows in order, beats in time order within each, a beat kept only if "
    "more than dedup_seconds after the last one kept (decision_layer.on_beats)",
]


# ------------------------------------------------------------------ filters
def filter_coefficients() -> dict:
    """Exactly what inference.pipeline.app_model_path runs, at 250 Hz."""
    from ..inference.pipeline import app_sos
    sos = app_sos()
    return {"sos": sos, "zi": sig.sosfilt_zi(sos),
            "block_samples": int(round(C.APP_FILTER_BLOCK_SEC * FS)),
            "lookahead_samples": int(round(C.APP_FILTER_LOOKAHEAD_SEC * FS))}


class StreamFilter:
    """The app's filter on a stream, as a port runs it: push samples in, take final samples out.

    push(x) filters x forward (the state carried from one push to the next) and returns every block
    that now has its whole look-ahead; flush() returns the rest, each block filtered back from the last
    sample, as at the end of a case. The output, joined, is pipeline.app_model_path's.
    """

    def __init__(self):
        f = filter_coefficients()
        self.sos, self.zi = f["sos"], f["zi"]
        self.block, self.span = f["block_samples"], f["block_samples"] + f["lookahead_samples"]
        self.state = None                   # the forward pass's state, from the first sample on
        self.fwd = np.zeros(0)              # forward output from the first block not yet final

    def _back(self, seg: np.ndarray) -> np.ndarray:
        """seg front to back; filtered back to front from the steady state of its newest sample."""
        y, _ = sig.sosfilt(self.sos, seg[::-1], zi=self.zi * seg[-1])
        return y[::-1]

    def push(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if len(x) == 0:
            return np.zeros(0)
        if self.state is None:
            self.state = self.zi * x[0]
        y, self.state = sig.sosfilt(self.sos, x, zi=self.state)
        self.fwd = np.concatenate([self.fwd, y])
        out = []
        while len(self.fwd) >= self.span:
            out.append(self._back(self.fwd[:self.span])[:self.block])
            self.fwd = self.fwd[self.block:]
        return np.concatenate(out) if out else np.zeros(0)

    def flush(self) -> np.ndarray:
        out = []
        while len(self.fwd):
            k = min(self.block, len(self.fwd))
            out.append(self._back(self.fwd)[:k])
            self.fwd = self.fwd[k:]
        return np.concatenate(out) if out else np.zeros(0)


def model_path(raw: np.ndarray) -> np.ndarray:
    """The app's filter on a whole case at 250 Hz: StreamFilter, pushed at once and flushed."""
    s = StreamFilter()
    return np.concatenate([s.push(raw), s.flush()])


# --------------------------------------------------------------- the path
def window_starts(n: int) -> list[int]:
    return list(range(0, n - BLEN + 1, STRIDE))


N_WIN = len(window_starts(CASE_SEC * FS))       # 6 windows in a 70 s case


def frame_scores(x: np.ndarray, gate) -> np.ndarray:
    """P(usable) of every whole 5 s frame on the grid from sample 0."""
    n = len(x) // QLEN
    if n == 0:
        return np.zeros(0)
    frames = np.stack([pp.normalize(x[i * QLEN:(i + 1) * QLEN]) for i in range(n)]).astype(np.float32)
    return gate(frames)


def dedup(windows: list[dict]) -> list[list]:
    """Passed windows' beats, window order, each > BEAT_DEDUP_SEC after the last kept."""
    out, last = [], -np.inf
    gap = C.BEAT_DEDUP_SEC * FS
    for w in windows:
        if not w["passed"]:
            continue
        for s, c in sorted(w["beats"]):
            if s > last + gap:
                out.append([s, c])
                last = s
    return out


def run_case(raw: np.ndarray, gate, beat) -> dict:
    """Every stage of the app's path on one stream. gate: (n, 1250) -> P(usable);
    beat: (n, 5000) -> probabilities (n, 5000, classes)."""
    from ..models.beat_segmenter import clean_mask
    from ..train.train_beat import mask_to_events

    x = model_path(raw)
    p = frame_scores(x, gate)
    starts = window_starts(len(x))
    W = np.stack([pp.normalize(x[s:s + BLEN]) for s in starts]).astype(np.float32) if starts else None
    probs = beat(W) if starts else []
    windows = []
    per = BLEN // QLEN
    for s, pr in zip(starts, probs):
        k = s // QLEN
        top2 = np.sort(pr, axis=-1)[:, -2:]
        m = pr.argmax(axis=-1)
        pieces = p[k:k + per]
        mean = float(np.mean(pieces))
        line = C.GATE_MIN_P["morphology"]
        windows.append({
            "start": int(s),
            "frames": [int(k + j) for j in range(per)],
            "mean_p_usable": mean,
            "passed": bool(mean >= line),
            "near_line": bool(abs(mean - line) < NEAR_LINE),
            "min_argmax_margin": float(np.min(top2[:, 1] - top2[:, 0])),
            "beats": [[int(s + pos), str(c)] for pos, c in mask_to_events(clean_mask(np.asarray(m)))],
        })
    return {"model_path": x, "p_usable": p, "windows": windows, "beats": dedup(windows)}


# ------------------------------------------------------------ the models
def torch_models(gate_ckpt: Path, beat_ckpt: Path):
    from ..export.export_tflite import load_model
    g, _ = load_model("gate", gate_ckpt)
    b, _ = load_model("beat", beat_ckpt)

    @torch.no_grad()
    def gate(F):
        return np.concatenate([g(torch.from_numpy(F[i:i + 256])).numpy().reshape(-1)
                               for i in range(0, len(F), 256)]).astype(np.float64)

    @torch.no_grad()
    def beat(W):
        return np.concatenate([b(torch.from_numpy(W[i:i + 8])).numpy()
                               for i in range(0, len(W), 8)])
    return gate, beat


def tflite_models(gate_path: Path, beat_path: Path):
    from ..export.export_tflite import interpreter, run_one
    gi, bi = interpreter(gate_path), interpreter(beat_path)

    def gate(F):
        return np.array([float(np.asarray(run_one(gi, f)).reshape(-1)[0]) for f in F])

    def beat(W):
        return np.stack([np.asarray(run_one(bi, w)) for w in W])
    return gate, beat


# --------------------------------------------------------------- cases
def read_raw(name: str, raw_root: Path):
    """Icentia11k record: (raw mV at 250 Hz, beat samples, beat symbols, rhythm starts, labels)."""
    import wfdb

    from ..data.loader import _pick_channel, dataset_dir, load_record
    from ..data.registry import get
    ds = get("icentia11k")
    stem = str(next(dataset_dir(ds, raw_root).rglob(f"{name}.hea")).with_suffix(""))
    rec = wfdb.rdrecord(stem)
    if int(round(rec.fs)) != FS:
        raise ValueError(f"{name}: {rec.fs} Hz, expected {FS}")
    x = np.nan_to_num(np.asarray(rec.p_signal[:, _pick_channel(ds, rec)], dtype=np.float64))
    lab = load_record("icentia11k", name, raw_root)          # same sample grid: 250 Hz in and out
    return x, lab.beat_samples, lab.beat_symbols, lab.rhythm_starts, lab.rhythm_labels


def chunk_stats(x, bs, by, rs, rl, gate) -> list[dict]:
    """Per aligned 70 s chunk: beat counts, AF cover, and the gate's lowest window mean."""
    from ..data.loader import BEAT_MAP
    n = CASE_SEC * FS
    y = model_path(x)
    p = frame_scores(y, gate)
    per = BLEN // QLEN
    out = []
    for c0 in range(0, len(x) - n + 1, n):
        m = (bs >= c0) & (bs < c0 + n)
        cls = Counter(BEAT_MAP.get(s, "?") for s in by[m])
        k0 = c0 // QLEN
        means = [float(np.mean(p[k0 + (s // QLEN):k0 + (s // QLEN) + per])) for s in window_starts(n)]
        line = C.GATE_MIN_P["morphology"]
        # rhythm in force over the whole chunk: the last change at or before c0, and none inside
        before = rl[rs <= c0]
        inside = (rs > c0) & (rs < c0 + n)
        rhythm = str(before[-1]) if len(before) and not inside.any() else ""
        out.append({"start": c0, "beats": int(m.sum()), "N": cls["N"], "PAC": cls["PAC"],
                    "PVC": cls["PVC"], "min_mean": min(means) if means else 0.0,
                    "passed": sum(m_ >= line for m_ in means), "rhythm": rhythm})
    return out


def pick(cands: list[tuple]) -> dict[str, tuple]:
    """cands: (record, stats). One chunk per kind, never the same chunk twice."""
    used, out = set(), {}

    def take(kind, rows, key):
        rows = [r for r in rows if (r[0], r[1]["start"]) not in used]
        if rows:
            r = max(rows, key=key)
            used.add((r[0], r[1]["start"]))
            out[kind] = r

    rows = [(rec, s) for rec, stats in cands for s in stats]
    take("regular", [r for r in rows if r[1]["beats"] >= 60 and r[1]["N"] == r[1]["beats"]],
         lambda r: r[1]["min_mean"])
    # ectopic and AF cases: every window passing first, so their beats are in the output
    take("pvc", [r for r in rows if r[1]["PVC"] > 0], lambda r: (r[1]["passed"] == N_WIN, r[1]["PVC"]))
    take("pac", [r for r in rows if r[1]["PAC"] > 0], lambda r: (r[1]["passed"] == N_WIN, r[1]["PAC"]))
    take("af", [r for r in rows if r[1]["rhythm"].upper().startswith("(AFIB") and r[1]["beats"] >= 40],
         lambda r: (r[1]["passed"] == N_WIN, r[1]["min_mean"]))
    # some windows passed and some refused, so a refused window sits between passed ones
    take("noisy", [r for r in rows if r[1]["beats"] >= 40],
         lambda r: (0 < r[1]["passed"] < N_WIN, -r[1]["min_mean"]))
    return out


# --------------------------------------------------------------- writing
def _r(v, nd):
    return [round(float(a), nd) for a in v]


def case_json(kind: str, why: str, source: str, raw: np.ndarray, res: dict) -> dict:
    return {"case": kind, "why": why, "source": source, "n_samples": int(len(raw)),
            "raw_mv": _r(raw, 6),
            "model_path_mv": _r(res["model_path"], 7),
            "p_usable": _r(res["p_usable"], 6),
            "windows": [{**w, "mean_p_usable": round(w["mean_p_usable"], 6),
                         "min_argmax_margin": round(w["min_argmax_margin"], 6)} for w in res["windows"]],
            "beats": res["beats"]}


WHY = {
    "regular": "the cleanest stretch with every beat normal: the plain path",
    "pvc": "the most PVCs: classes and runs through overlapping windows",
    "pac": "the most PACs",
    "af": "atrial fibrillation: irregular, and must not look like noise",
    "noisy": "the stretch the gate likes least: windows refused, beats lost",
    "flat": "all zeros: the normalisation's 1e-8 stops a division by zero; the gate and model still answer",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=Path("checkpoints/beat_segmenter.pt"))
    ap.add_argument("--tflite", action="store_true", help="also run exports/*.tflite and compare")
    ap.add_argument("--records-per-patient", type=int, default=1, help="records scanned per patient")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    t0 = time.time()

    for p_, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p_.exists():
            print(f"no {what} at {p_}")
            return 1
    gate, beat = torch_models(a.gate_ckpt, a.beat_ckpt)

    from ..data.loader import list_records
    from ..eval.eval_beats_model import icentia_records
    try:
        names = list_records("icentia11k", a.raw)
    except FileNotFoundError as e:
        print(f"icentia11k: {e}\nIs the data drive connected?")
        return 1
    plan = icentia_records(names, a.records_per_patient, C.MAX_RECORDS_PER_PATIENT["beat"])
    print(f"scanning {len(plan)} Icentia11k validation records the beat cache did not read ...", flush=True)
    cands, raws = [], {}
    for i, (_, name) in enumerate(plan):
        try:
            x, bs, by, rs, rl = read_raw(name, a.raw)
        except (FileNotFoundError, OSError, StopIteration) as e:
            print(f"  {name}: NOT READ ({type(e).__name__})")
            continue
        raws[name] = x
        cands.append((name, chunk_stats(x, bs, by, rs, rl, gate)))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(plan)}", flush=True)
    chosen = pick(cands)
    missing = [k for k in ("regular", "pvc", "pac", "af", "noisy") if k not in chosen]

    n = CASE_SEC * FS
    cases, checks = [], []
    tfl = tflite_models(Path("exports/quality_gate.tflite"), Path("exports/beat_segmenter.tflite")) if a.tflite else None
    streams = [(k, f"icentia11k {r} from sample {s['start']} ({s['start'] / FS:.0f} s)",
                np.round(raws[r][s["start"]:s["start"] + n], 6)) for k, (r, s) in chosen.items()]
    streams.append(("flat", "made up", np.zeros(n)))
    for kind, source, raw in streams:
        res = run_case(raw, gate, beat)
        cases.append(case_json(kind, WHY[kind], source, raw, res))
        line = (f"  {kind:<8} {source:<46} windows passed {sum(w['passed'] for w in res['windows'])}"
                f"/{len(res['windows'])}, beats {len(res['beats'])}")
        if tfl is not None:
            rt = run_case(raw, *tfl)
            dp = float(np.max(np.abs(rt["p_usable"] - res["p_usable"]))) if len(res["p_usable"]) else 0.0
            same = (rt["beats"] == res["beats"]
                    and [w["passed"] for w in rt["windows"]] == [w["passed"] for w in res["windows"]])
            checks.append({"case": kind, "max_p_usable_diff": dp, "same_windows_and_beats": bool(same)})
            line += f"; TFLite: P(usable) differs by {dp:.2e}, beats {'the same' if same else 'DIFFER'}"
        print(line, flush=True)

    f = filter_coefficients()
    doc = {
        "what": "the app's beat path from the raw signal: filters, gate frames, beat windows, beats",
        "path": PATH,
        "sample_rate_hz": FS,
        "case_seconds": CASE_SEC,
        "filters": {"sos": f["sos"].tolist(), "zi": f["zi"].tolist(),
                    "order": "one cascade: the band-pass sections, then the notch section",
                    "block_samples": f["block_samples"], "lookahead_samples": f["lookahead_samples"],
                    "initial_state": "forward: zi times the first sample; each backward pass: zi times "
                                     "its newest forward sample",
                    "final_after": "a sample is final lookahead_samples to lookahead_samples + "
                                   "block_samples after it arrives; at a case's end the last blocks "
                                   "are filtered back from its last sample"},
        "frame_samples": QLEN, "window_samples": BLEN, "window_stride_samples": STRIDE,
        "gate_line": C.GATE_MIN_P["morphology"], "gate_combiner": C.GATE_COMBINER,
        "dedup_seconds": C.BEAT_DEDUP_SEC, "min_region_samples": int(round(C.BEAT_MIN_REGION_MS * FS / 1000)),
        "tolerances": {
            "model_path_mv": 1e-6,
            "p_usable": 1e-4,
            "passed": "equal, except windows marked near_line (mean within 1e-3 of the line)",
            "beats": "equal, sample and class, after dedup. A window whose min_argmax_margin "
                     "is under 1e-3 has a sample where two classes nearly tie: a beat there "
                     "may move by a sample or change class in float32",
        },
        "checkpoints": {"gate": str(a.gate_ckpt), "beat": str(a.beat_ckpt)},
        "expected_from": "PyTorch, float32 models on float64 filtering",
        "tflite_check": checks or "not run (use --tflite)",
        "cases_not_found": missing,
        "cases": cases,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc))
    size = a.out.stat().st_size / 1e6
    print(f"\nwrote {a.out} ({size:.1f} MB): {len(cases)} cases"
          + (f"; not found: {', '.join(missing)}" if missing else ""))
    bad = [c["case"] for c in checks if not c["same_windows_and_beats"] or c["max_p_usable_diff"] > 1e-4]
    if bad:
        print(f"TFLite differs from PyTorch on: {', '.join(bad)}")
    print(f"{time.time() - t0:.0f} s. The test split was not opened.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
