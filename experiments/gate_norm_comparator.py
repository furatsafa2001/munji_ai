"""Does the gate's normalisation change the comparator's decisions? (item 3, 11 Dec 2026)

    python experiments/gate_norm_comparator.py
    python experiments/gate_norm_comparator.py --patients 5      # a quick look, not judged

Why
---
The app normalises every 5 s gate frame by itself (inference/pipeline.py,
exports/quality_gate.json). The comparator's alert evaluation, bar C
(experiments/comparator_alert.py, 29 Nov), scored the gate on 20 s windows
normalised as a whole and then cut into 5 s pieces (eval/gated_beat.gate_scores
with renormalize off). On the beat model's validation windows the two ways
decided 110 of 19,007 windows differently at 0.90 (0.6%; median difference in
P(usable) 0.001, largest 0.164; eval/gate_beat_windows.py, 11 Dec). That does
not say what happens on the comparator's own data, so this measures it there
before anything is said to Safa.

What runs
---------
Bar C's data and code, unchanged: Icentia11k validation patients on this
machine (data/template_pairs.plan; the test split is left out by name before
anything is read), the template from each patient's first record, and the rule
over the later records (template_pairs.later_records), through
comparator_alert.record_rule. Each record runs twice on the same beats and the
same comparator scores; only the gate differs:
- old: 20 s windows normalised as a whole, cut into 5 s (bar C as it ran);
- app: every 5 s piece normalised by itself (gate_scores renormalize=True;
  equal to normalising the raw piece, since normalisation commutes).
The comparator is the PyTorch checkpoint when it is on this machine, otherwise
exports/template_comparator.tflite with the threshold and size limits of
exports/template_comparator.json (the export matched PyTorch on validation).

Counted, old against app: the 20 s windows whose gate decision flips (each
way), the beats inside them, the alert episodes found by one way and not the
other, false alerts and alerts in unlabelled signal, and bar C itself (the
30 s stretches per rhythm group, their alerts, specificity and verdict).

The wide-baseline model is checked in code, not run: its path
(models/wide_baseline.py, train/train_wide_baseline.py) reads no gate and no
gate normalisation, so no decision of it can change. The script prints what it
found in those files.

Not measured here: bar C used back-to-back 20 s windows, while the app gates
beat windows every 10 s. That is a separate difference from the normalisation.

Expected answer (written 11 Dec 2026, before any run)
------------------------------------------------------
- 20 s windows: under 1% flip at 0.90, both ways, slightly more newly passed
  than newly refused (on the beat windows the app way passed 98.1% against
  97.9%).
- Alert episodes: at most 2 differ between the two ways in all; false alerts
  and alerts in unlabelled signal move by at most 1 each.
- Bar C: the same verdict both ways; each group's specificity moves by under
  0.5 points.
- Wide baseline: 0 decisions can change.

What the answer decides (fixed before the run)
----------------------------------------------
If the verdict changes, or more than 2% of windows flip, or more than 2 alert
episodes differ, bar C is run again the app's way and its numbers are replaced
wherever they are written. Otherwise bar C's numbers stand, and Safa gets the
counts.

Reads only; writes checkpoints/gate_norm/comparator_gate_norm.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.models import template_comparator as M  # noqa: E402

import comparator_alert as CA  # noqa: E402

FS = C.TARGET_FS
LINE = C.GATE_MIN_P["morphology"]
OUT = Path("checkpoints/gate_norm")
WIDE_FILES = ("munji_ai/models/wide_baseline.py", "munji_ai/train/train_wide_baseline.py")
GATE_WORDS = ("gate_scores", "quality_gate", "GATE_MIN_P", "normalize(", "normalize_rows")


# ------------------------------------------------------------------ pieces
class GateBoth:
    """Two gate functions for record_rule, old way and app way, that keep each
    window's mean P(usable) so the flips can be counted afterwards."""

    def __init__(self, score):
        self.score = score            # score(X, renormalize) -> (n, 4) P(usable)
        self.p = {"old": [], "app": []}

    def fn(self, way: str):
        def gate(X):
            p = np.asarray(self.score(X, way == "app"), float).mean(axis=1)
            self.p[way].append(p)
            return p >= LINE
        return gate


def flips(p_old: np.ndarray, p_app: np.ndarray) -> dict:
    """Windows whose decision at the line differs; 'passed' = newly passed the app's way."""
    po, pa = np.asarray(p_old, float), np.asarray(p_app, float)
    o, a = po >= LINE, pa >= LINE
    d = np.abs(pa - po)
    return {"windows": int(len(po)), "old_pass": int(o.sum()), "app_pass": int(a.sum()),
            "passed": int((~o & a).sum()), "refused": int((o & ~a).sum()),
            "median_diff": float(np.median(d)) if len(d) else 0.0,
            "max_diff": float(d.max()) if len(d) else 0.0}


def episode_diff(ep_a: list, ep_b: list) -> tuple:
    """(in a with no overlap in b, in b with no overlap in a)."""
    def overlaps(e, others):
        return any(not (e[1] < o[0] or o[1] < e[0]) for o in others)
    return (sum(not overlaps(e, ep_b) for e in ep_a), sum(not overlaps(e, ep_a) for e in ep_b))


def alert_kinds(r: dict) -> dict:
    jd = r.get("judged", [True] * len(r["true"]))
    return {"alerts": len(r["episodes"]),
            "false": sum((not t) and j for t, j in zip(r["true"], jd)),
            "unlabelled": sum((not t) and (not j) for t, j in zip(r["true"], jd))}


def stretch_changes(st_old: list, st_app: list) -> int:
    """30 s stretches of the same grid whose usable or alert differ."""
    a = {s["start"]: (s["usable"], s["alert"]) for s in st_old}
    b = {s["start"]: (s["usable"], s["alert"]) for s in st_app}
    return sum(a.get(k) != b.get(k) for k in set(a) | set(b))


def wide_baseline_check(root: Path) -> list:
    """Lines saying whether the wide-baseline files read the gate or its normalisation."""
    out = []
    for f in WIDE_FILES:
        p = root / f
        if not p.exists():
            out.append(f"  {f}: not found")
            continue
        text = p.read_text(encoding="utf-8")
        hits = [w for w in GATE_WORDS if w in text]
        mods = sorted(set(re.findall(r"^\s*from (\S+) import", text, re.M)
                          + re.findall(r"^\s*import (\S+)", text, re.M)))
        out.append(f"  {f}: {'reads ' + ', '.join(hits) if hits else 'no gate, no gate normalisation'}"
                   f" (imports {', '.join(mods)})")
    return out


class Memo:
    """The comparator scores each record's beats once; the second way reuses them."""

    def __init__(self, fn):
        self.fn, self.key, self.val = fn, None, None

    def __call__(self, beats, tpl):
        k = hashlib.sha1(np.ascontiguousarray(beats).tobytes() + np.ascontiguousarray(tpl).tobytes()).hexdigest()
        if k != self.key:
            self.key, self.val = k, np.asarray(self.fn(beats, tpl), float)
        return self.val


# ------------------------------------------------------------------ models
def comparator(ckpt: Path, tflite: Path, meta: Path):
    """(score_fn, threshold, size limits, what) from the checkpoint if present, else TFLite."""
    if ckpt.exists():
        from munji_ai.train import train_template_comparator as T
        model, ck = T.load_model(ckpt, "cpu")
        lim = ck.get("info", {}).get("size_limits")

        def score(beats, tpl):
            out = [T.predict(model, M.pair_inputs(beats[i:i + 20000], tpl, FS), "cpu")
                   for i in range(0, len(beats), 20000)]
            return np.concatenate(out) if out else np.zeros(0)
        return score, float(ck["threshold"]), lim, f"{ckpt} (PyTorch, epoch {ck.get('epoch')})"
    if not (tflite.exists() and meta.exists()):
        return None, None, None, f"neither {ckpt} nor {tflite} with {meta}"
    from munji_ai.export.export_tflite import interpreter, run_one
    d = json.loads(meta.read_text())
    it = interpreter(tflite)

    def score(beats, tpl):
        X = M.pair_inputs(beats, tpl, FS) if len(beats) else np.zeros((0, 2, 1), np.float32)
        return np.array([float(np.asarray(run_one(it, x)).reshape(-1)[0]) for x in X])
    return score, float(d["decision"]["threshold"]), d["size_check"]["limits"], f"{tflite} (TFLite)"


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    from munji_ai.data.loader import BEAT_MAP, load_record
    from munji_ai.data.windows import rhythm_intervals
    from munji_ai.eval.gated_beat import gate_scores

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--ckpt", type=Path, default=CA.OUT / "template_comparator.pt")
    ap.add_argument("--tflite", type=Path, default=Path("exports/template_comparator.tflite"))
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--patients", type=int, default=None, help="only the first N val patients (not judged)")
    a = ap.parse_args(argv)
    t0 = time.time()

    print("THE GATE'S NORMALISATION AND THE COMPARATOR (bar C's data, old way against the app's way)")
    print("wide-baseline model, checked in code:")
    wl = wide_baseline_check(Path(__file__).resolve().parents[1])
    print("\n".join(wl))

    if not a.gate_ckpt.exists():
        print(f"missing {a.gate_ckpt}")
        return 1
    score_fn, thr, limits, what = comparator(a.ckpt, a.tflite, a.tflite.with_suffix(".json"))
    if score_fn is None:
        print(f"no comparator: {what}")
        return 1
    print(f"comparator {what}, threshold {thr:.3f}, size limits {limits}")
    score = Memo(score_fn)
    gates = GateBoth(lambda X, ren: gate_scores(X, a.gate_ckpt, renormalize=ren))

    try:
        jobs = TP.plan(("icentia11k",), a.raw).get("val", [])
    except FileNotFoundError as e:
        print(f"icentia11k: {e}\nIs the data drive connected?")
        return 1
    if a.patients:
        jobs = jobs[:a.patients]
    per = {"old": {}, "app": {}}
    ep_only = {"old": 0, "app": 0}
    st_changed, no_tpl, unread = 0, 0, []
    for k, (key, pid, names) in enumerate(jobs):
        try:
            first = load_record(key, names[0], a.raw)
        except (FileNotFoundError, OSError) as e:
            unread.append(names[0])
            print(f"  {names[0]}: NOT READ ({type(e).__name__})")
            continue
        tpl, wide = TP.make_template(first, FS)
        if wide is None:
            no_tpl += 1
            continue
        recs = {"old": [], "app": []}
        for name in TP.later_records(names):
            try:
                rec = load_record(key, name, a.raw)
            except (FileNotFoundError, OSError) as e:
                unread.append(name)
                print(f"  {name}: NOT READ ({type(e).__name__})")
                continue
            cls = np.array([BEAT_MAP.get(s, "?") for s in rec.beat_symbols])
            lab_t = np.asarray(rec.beat_samples) / FS
            iv = rhythm_intervals(rec)

            def rhythm_at(sec, iv=iv):
                s = int(sec * FS)
                for lo, hi, lab in iv:
                    if lo <= s < hi:
                        return lab
                return None
            for way in ("old", "app"):
                recs[way].append(CA.record_rule(rec.signal, lab_t, cls, rhythm_at, wide, score,
                                                gates.fn(way), thr, limits=limits))
            o, p = episode_diff(recs["old"][-1]["episodes"], recs["app"][-1]["episodes"])
            ep_only["old"] += o
            ep_only["app"] += p
            st_changed += stretch_changes(recs["old"][-1]["stretches"], recs["app"][-1]["stretches"])
        for way in recs:
            per[way][pid] = recs[way]
        if (k + 1) % 10 == 0 or k + 1 == len(jobs):
            print(f"  {k + 1}/{len(jobs)} patients, {time.time() - t0:.0f} s", flush=True)

    p_old = np.concatenate(gates.p["old"]) if gates.p["old"] else np.zeros(0)
    p_app = np.concatenate(gates.p["app"]) if gates.p["app"] else np.zeros(0)
    fl = flips(p_old, p_app)
    lines_o, ok_o = CA.summarise(per["old"])
    lines_a, ok_a = CA.summarise(per["app"])
    kinds = {w: {k2: sum(alert_kinds(r)[k2] for recs in per[w].values() for r in recs)
                 for k2 in ("alerts", "false", "unlabelled")} for w in per}
    nw = max(fl["windows"], 1)
    share = (fl["passed"] + fl["refused"]) / nw

    print(f"\n20 s WINDOWS at {LINE:.2f}: {fl['windows']}")
    print(f"  passed the old way {fl['old_pass']} ({100 * fl['old_pass'] / nw:.1f}%), "
          f"the app's way {fl['app_pass']} ({100 * fl['app_pass'] / nw:.1f}%)")
    print(f"  decided differently: {fl['passed'] + fl['refused']} ({100 * share:.2f}%): "
          f"newly passed {fl['passed']}, newly refused {fl['refused']}")
    print(f"  P(usable) difference: median {fl['median_diff']:.4f}, largest {fl['max_diff']:.3f}")
    print("\nALERTS")
    for w, name in (("old", "old way"), ("app", "app's way")):
        kk = kinds[w]
        print(f"  {name:<10} alerts {kk['alerts']}, false {kk['false']}, in unlabelled signal {kk['unlabelled']}")
    print(f"  episodes found only the old way {ep_only['old']}, only the app's way {ep_only['app']}")
    print(f"  30 s stretches whose usable or alert changed: {st_changed}")
    print("\nBAR C, OLD WAY (as it ran on 29 Nov, on this machine's patients)")
    print("\n".join(lines_o))
    print(f"  -> {'PASS' if ok_o else 'FAIL'}")
    print("\nBAR C, THE APP'S WAY")
    print("\n".join(lines_a))
    print(f"  -> {'PASS' if ok_a else 'FAIL'}")
    if no_tpl:
        print(f"\n{no_tpl} patients left out: no template from the first record")
    if unread:
        print(f"WARNING: {len(unread)} records not read. Check the data drive is connected.")

    rerun = (ok_o != ok_a) or share > 0.02 or (ep_only["old"] + ep_only["app"]) > 2
    judged = not a.patients
    print("\nTHE ANSWER (rule fixed before the run)")
    if not judged:
        print("  a quick look (--patients): not judged")
    elif rerun:
        print("  -> bar C must run again the app's way, and its numbers be replaced where they are written")
    else:
        print("  -> bar C's numbers stand: the normalisation changes too little to matter here")
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"windows": fl, "share_flipped": share, "alerts": kinds, "episodes_only": ep_only,
           "stretches_changed": st_changed, "bar_c_old": {"passed": ok_o, "lines": lines_o},
           "bar_c_app": {"passed": ok_a, "lines": lines_a}, "wide_baseline": wl,
           "comparator": what, "patients": len(per["old"]), "no_template": no_tpl,
           "unread": unread, "judged": judged, "rerun_bar_c": bool(rerun) if judged else None}
    (OUT / "comparator_gate_norm.json").write_text(json.dumps(out, indent=1))
    print(f"\n{time.time() - t0:.0f} s. The test split was not opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
