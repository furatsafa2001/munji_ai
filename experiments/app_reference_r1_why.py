"""Why did R1 of app_reference_match.py differ? Reads only (14 December 2026).

    python experiments/app_reference_r1_why.py        # every window R1 listed in runs/app_reference_match.json

Why. Step 3's part 2 (14 December, Safa's Mac, torch, the exported checkpoints) passed R2 and R3 on every source,
and R1 on Icentia11k, EDB and Fantasia (22,732 beat windows). R1 failed on CinC 2015: in 1 of its 9,605 beat windows
the replay's beat model gave other beats than the reference's. Both cut the same 20 s of the reference's filtered
signal, normalise it the same way (data.preprocess.normalize) and read the mask the same way (clean_mask, then
mask_to_events). What differs is how the model is called: the reference runs the window alone and takes the argmax
of the softmax probabilities (export_tflite.SampleProbabilities, as the TFLite file gives them); the replay runs it
among up to 64 windows (beat_check_eval.BATCH) and takes the argmax of the logits.

For each window R1 listed, this runs the reference on that stretch again, then the window four ways: alone and in
the replay's batch, each read from the probabilities and from the logits. It prints the beats each way, the samples
whose class differs between the reference's way and the replay's, and at those samples the margin between the two
most likely classes. Torch runs on one thread, as part 2's workers did (OMP_NUM_THREADS=1): float32 sums can come
out otherwise on more threads, and a near tie with them.

Expected (written before running): the input is the same both ways (the same float32 samples, bit for bit), the
beats differ by one beat, and at the samples that flip the two top classes nearly tie (a probability margin under
1e-3, the near-tie line of exports/beat_path_raw_golden.json): float32 work done in another batch size and read
from another output, which part 1's G4 excuses and R1, as written, does not. Then the reference needs no fix, and
R1's FAIL stands as written with this as its reason. If the input differs, or the margin at the flipping samples is
not small, the cause is in the wiring, and the reference is fixed before step 4.

Result (14 December 2026, Safa's Mac, one thread): as expected. cinc/b841l, the stretch 0 to 300 s, the window from
250 s: the same input bit for bit; one beat a sample apart (the reference 67011, the replay 67012); one sample flips
(4528 of the window), where the two top classes tie within 1.5e-7 in probability and 3.4e-6 in logits; the largest
probability difference between the window alone and in its batch (29 windows) is 2.4e-6. The batch makes the
difference, not the output read: alone, the probabilities and the logits both give the reference's beats; in the
batch, neither does. The reference's traced beats come back exactly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
NEAR_TIE = 1e-3
HOLTER = {"icentia_new": "icentia11k", "edb": "edb", "fantasia": "fantasia"}


def stretch_raw(key: str, start_s: float, end_s: float, a) -> np.ndarray:
    """The stretch's raw signal, read as app_reference_match.py read it (cinc_job, holter_job)."""
    import app_reference_match as AM

    tag, name = key.split("/", 1)
    i, j = int(round(start_s * FS)), int(round(end_s * FS))
    if tag == "cinc":
        import detector_compare as D
        import wfdb

        from munji_ai.eval import eval_rules_challenge2015 as E

        path = next(p for p in D.cinc_records(a.cinc_dir) if Path(p).stem == name)
        rec = wfdb.rdrecord(str(Path(path).with_suffix("")))
        raw = np.nan_to_num(np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * FS), E._pick_lead(rec.sig_name)], float))
    else:
        raw = AM.raw_250(HOLTER[tag], name, a.extra if tag == "icentia_new" else a.raw)
    return raw[i:j]


def _beats(mask: np.ndarray, s: int) -> list:
    from munji_ai.models.beat_segmenter import clean_mask
    from munji_ai.train.train_beat import mask_to_events

    return [s + int(p) for p, _ in mask_to_events(clean_mask(np.asarray(mask)[None])[0])]


def window_ways(raw: np.ndarray, s: int, models, gate_ckpt: Path, beat_ckpt: Path) -> dict:
    """The window starting at sample s of this stretch, the four ways (module docstring)."""
    import app_reference_match as AM
    import beat_check_eval as BC
    import torch

    from munji_ai.data.preprocess import normalize

    ref = AM.reference_run(raw, models)
    x = np.array(ref._x.a[:ref._x.n])
    n, blen = x.size, C.window_samples("beat")
    traced = [e for e in AM.trace_of(ref, "beat") if int(round(e["t"] * FS)) - blen == s]
    ref_beats = sorted(int(c) for c, _ in traced[0]["beats"]) if traced else None
    p5 = np.asarray(BC.RG.gate_blocks(gate_ckpt, x), np.float64)
    starts = BC.beat_windows(n, p5, np.ones(n, bool))
    if s not in starts:
        return {"window_s": s / FS, "note": "the replay does not analyse this window", "reference_beats": ref_beats}
    k = starts.index(s)
    chunk = starts[(k // BC.BATCH) * BC.BATCH:(k // BC.BATCH + 1) * BC.BATCH]
    xb = np.stack([normalize(x[t:t + blen]) for t in chunk]).astype(np.float32)
    z = normalize(x[s:s + blen]).astype(np.float32)
    seg = BC.segmenter(beat_ckpt)
    with torch.no_grad():
        lb = seg(torch.from_numpy(xb))[chunk.index(s)]                  # (classes, samples), in the batch
        l1 = seg(torch.from_numpy(z[None]))[0]                          # alone
        pb, p1 = torch.softmax(lb, dim=0).numpy().T, torch.softmax(l1, dim=0).numpy().T
    lb, l1 = lb.numpy().T, l1.numpy().T
    p_ref = np.asarray(models.beat(z[None], np.array([s], np.int64)))[0]  # the reference's own call
    ways = {"reference (alone, probabilities)": np.argmax(p_ref, -1), "alone, logits": np.argmax(l1, -1),
            "batch, probabilities": np.argmax(pb, -1), "replay (batch, logits)": np.argmax(lb, -1)}
    beats = {w: _beats(m, s) for w, m in ways.items()}
    flip = np.flatnonzero(ways["reference (alone, probabilities)"] != ways["replay (batch, logits)"])
    top2 = np.sort(p_ref, -1)[:, -2:]
    margins = (top2[:, 1] - top2[:, 0])[flip]
    lt = np.sort(lb, -1)[:, -2:]
    ref_set, rep_set = set(beats["reference (alone, probabilities)"]), set(beats["replay (batch, logits)"])
    return {"window_s": s / FS, "same_input": bool(np.array_equal(xb[chunk.index(s)], z)),
            "batch_size": len(chunk), "reference_beats_traced": ref_beats,
            "beats_same_as_traced": ref_beats == beats["reference (alone, probabilities)"],
            "only_reference": sorted(ref_set - rep_set), "only_replay": sorted(rep_set - ref_set),
            "ways_beats_equal_to_reference": {w: b == beats["reference (alone, probabilities)"]
                                              for w, b in beats.items()},
            "flip_samples": [int(v) for v in flip],
            "flip_prob_margin_max": float(margins.max()) if margins.size else None,
            "flip_logit_margin_max": float((lt[:, 1] - lt[:, 0])[flip].max()) if flip.size else None,
            "max_prob_diff_alone_vs_batch": float(np.max(np.abs(p1 - pb))),
            "near_tie": bool(margins.size and margins.max() < NEAR_TIE)}


def main(argv=None) -> int:
    import app_reference_match as AM
    import beat_check_eval as BC
    import beat_check_more as M
    import detector_compare as D

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=AM.OUT)
    ap.add_argument("--models", choices=("torch", "tflite"), default="torch")
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--exports", type=Path, default=Path("exports"))
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=M.EXTRA)
    ap.add_argument("--cinc-dir", type=Path, default=D.CINC_DIR)
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--threads", type=int, default=1, help="torch threads (part 2's workers ran on 1)")
    a = ap.parse_args(argv)
    import torch

    torch.set_num_threads(a.threads)

    from munji_ai.inference.app_reference import load_models

    res = json.loads(a.results.read_text())
    todo = [(key, st, s) for key, r in (res.get("records") or {}).items() for st in r.get("stretches", [])
            for s in st.get("beats_differ", [])]
    print(f"{len(todo)} window(s) where R1's beats differed, in {a.results}")
    if not todo:
        return 0
    models = load_models(a.models, a.checkpoints, a.exports)
    for key, st, s in todo:
        raw = stretch_raw(key, st["start"], st["end"], a)
        w = window_ways(raw, int(s), models, a.gate_ckpt, a.beat_ckpt)
        print(f"\n{key}, stretch {st['start']:.0f} to {st['end']:.0f} s, window from {w['window_s']:.1f} s "
              f"(of the stretch)")
        for k, v in w.items():
            if k != "window_s":
                print(f"  {k}: {v}")
        if "note" in w:
            verdict = w["note"]
        elif not w["only_reference"] and not w["only_replay"]:
            verdict = "the difference did not come back here (float32 work depends on threads and batches)"
        elif w["near_tie"] and w["same_input"]:
            verdict = "near tie: float32 work in another batch size or output, as expected"
        else:
            verdict = "NOT a near tie, or not the same input: look at the wiring"
        print(f"  -> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
