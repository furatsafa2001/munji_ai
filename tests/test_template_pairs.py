"""template_pairs on synthetic records, without Icentia.

Checks:
  detection   40 s windows tile the record: every beat found once
  labels      a label meets the detected peak within 75 ms, or none
  template    made as the app makes it, but not from a stretch with a
              ventricular beat; the wide template is centred on R
  pairs       caps kept; half the normal beats fast when there are fast ones;
              no beat next to an unlabelled gap; every window centred on its
              detected peak; ventricular beats look unlike the template to the
              current rule, normal ones alike; later records are later in hours;
              the same seed gives the same beats
  no template a record without a calm one-shape stretch gives none
  one record  beats come from after the template
  plan        test-split patients are left out before anything is read
  build       the arrays and the summary file

    python tests/test_template_pairs.py
"""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai.data import template_pairs as T  # noqa: E402
from munji_ai.data.loader import Record  # noqa: E402
from munji_ai.data.splits import assign  # noqa: E402
from munji_ai.rules import beat_match as bm  # noqa: E402

FS = 250
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def g(tt, c, w, a):
    return a * np.exp(-0.5 * ((tt - c) / w) ** 2)


def synth(seconds, plan, seed=0, gap=None):
    """plan(t) -> (rr seconds, label) for the next beat. gap: (start, end) s
    where beats stay in the signal but lose their labels."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    times, labs = [], []
    t = 0.7
    while t < seconds - 0.8:
        rr, lab = plan(t, rng)
        t_beat = t
        lo, hi = max(0, int((t_beat - 0.4) * FS)), min(n, int((t_beat + 0.7) * FS))
        w = tt[lo:hi]
        if lab == "V":
            x[lo:hi] += g(w, t_beat, 0.035, -1.4) + g(w, t_beat + 0.30, 0.06, 0.4)
        else:
            x[lo:hi] += g(w, t_beat, 0.012, 1.0) + g(w, t_beat + 0.25, 0.04, 0.3)
        times.append(t_beat)
        labs.append(lab)
        t += rr
    x += 0.05 * np.sin(2 * np.pi * 0.25 * tt) + rng.normal(0, 0.015, n)
    s = np.round(np.array(times) * FS).astype(np.int64)
    y = np.array(labs)
    if gap is not None:
        keep = (np.array(times) < gap[0]) | (np.array(times) > gap[1])
        s, y = s[keep], y[keep]
    return x, s, y, np.array(times)


def rec(name, x, s, y):
    return Record(dataset="icentia11k", name=name, patient="icentia11k:" + name.split("_")[0], signal=x, fs=FS,
                  beat_samples=s, beat_symbols=y, rhythm_starts=np.zeros(0, np.int64),
                  rhythm_labels=np.zeros(0, dtype=object))


def calm_with_early_v(t, rng):
    if 4.5 <= t < 5.4:
        return 0.86, "V"
    return 0.86 + rng.normal(0, 0.01), "N"


def busy(t, rng):
    """PVC every 8th beat, a PAC now and then, a minute of sinus at 120."""
    k = int(t / 0.86)
    if 300 <= t < 360:
        return 0.5 + rng.normal(0, 0.005), "N"
    if k % 8 == 0:
        return 0.86 * 1.6, "V"
    if k % 13 == 0:
        return 0.86 * 1.3, "S"
    return 0.86 + rng.normal(0, 0.01), "N"


def test_pieces():
    print("pieces")
    x, s, y, times = synth(400, busy, 1)
    peaks = T.detect_all(x, FS)
    near = T.match_labels(s, peaks, FS)
    found = np.mean(near >= 0)
    check("40 s windows find the beats", found > 0.99, f"{100 * found:.1f}%")
    check("each beat once (no two peaks within 200 ms)", np.all(np.diff(peaks) > 0.2 * FS))
    lab = np.array([100, 1000, 5000])
    check("a label meets the nearest peak within 75 ms, or none",
          list(T.match_labels(lab, np.array([90, 1030, 4800]), FS)) == [90, -1, -1]
          and list(T.match_labels(lab, np.array([1018]), FS)) == [-1, 1018, -1])
    pre, W, lag = T.wide_sizes(FS)
    check("wide window: 300 ms before, 500 ms after, 40 ms room", (pre, W, lag) == (75, 201, 10))
    names = [f"p00001_s{i:02d}" for i in range(50)]
    lr = T.later_records(names)
    check("3 later records, spread over the wear", lr == ["p00001_s01", "p00001_s25", "p00001_s49"], str(lr))
    check("fewer than 3 later: all of them", T.later_records(names[:3]) == names[1:3])


def test_template():
    print("template")
    x0, s0, y0, _ = synth(360, calm_with_early_v, 2)
    r0 = rec("p00002_s00", x0, s0, y0)
    tpl, wide = T.make_template(r0, FS)
    check("a template is made", tpl is not None)
    check("not from the first stretch, which holds a ventricular beat", tpl is not None and tpl.start == 10.0,
          f"{tpl.start if tpl else None}")
    pre = T.wide_sizes(FS)[0]
    check("wide template: 201 samples, R at 300 ms", wide is not None and wide.size == 201
          and abs(int(np.argmax(wide)) - pre) <= 2, f"{int(np.argmax(wide)) if wide is not None else None}")
    vt = rec("p00003_s00", *synth(120, lambda t, r: (0.45, "V"), 3)[:3])
    check("all ventricular at 133: no template", T.make_template(vt, FS) == (None, None))
    return r0


def test_pairs(r0):
    print("pairs")
    x1, s1, y1, t1 = synth(600, busy, 4, gap=(100.0, 105.0))
    x2, s2, y2, _ = synth(300, busy, 5)
    r1, r2 = rec("p00002_s01", x1, s1, y1), rec("p00002_s05", x2, s2, y2)
    caps = {"V": 30, "N": 40, "S": 10}
    res = T.patient_pairs(r0, [r1, r2], FS, np.random.default_rng(7), caps)
    cls = np.array(res["cls"])
    check("caps kept", [int((cls == c).sum()) for c in "VNS"] == [30, 40, 10],
          str([int((cls == c).sum()) for c in "VNS"]))
    bpm = np.array(res["bpm"])
    check("half the normal beats at 100 bpm or more", int(((cls == "N") & (bpm >= 100)).sum()) == 20)
    pk = np.array(res["peak"])
    recs = np.array(res["record"])
    in_gap = (recs == "p00002_s01") & (pk / FS > 100.0 - 2.0) & (pk / FS < 105.0 + 2.0)
    check("no beat next to the unlabelled gap", not in_gap.any())
    check("every label within 75 ms of its detected peak", np.all(np.abs(res["label_offset"]) <= 0.075 * FS))
    pre, W, lag = T.wide_sizes(FS)
    beat = np.asarray(res["beat"], float)
    check("windows of 221 samples", beat.shape == (80, W + 2 * lag))
    nb = beat[cls == "N"]
    centre = np.abs(np.argmax(nb, axis=1) - (pre + lag))
    check("normal beats centred on their peak", np.median(centre) <= 2, f"median off {np.median(centre)}")
    shape, size = np.asarray(res["shape"]), np.asarray(res["size"])
    unlike = bm.unlike(shape, size)
    check("current rule: ventricular unlike, normal alike",
          unlike[cls == "V"].mean() > 0.9 and unlike[cls == "N"].mean() < 0.05,
          f"V {unlike[cls == 'V'].mean():.2f} N {unlike[cls == 'N'].mean():.2f}")
    hours = np.array(res["hours"])
    check("the later record is later in hours", hours[recs == "p00002_s05"].min() > hours[recs == "p00002_s01"].max())
    check("both later records are used", set(recs) == {"p00002_s01", "p00002_s05"})
    again = T.patient_pairs(r0, [r1, r2], FS, np.random.default_rng(7), caps)
    check("same seed, same beats", list(again["peak"]) == list(res["peak"]))
    one = T.patient_pairs(r0, [], FS, np.random.default_rng(1), caps)
    check("one record only: beats from after the template",
          len(one["cls"]) > 0 and min(one["peak"]) / FS >= one["tpl_end"] + 60.0, f"{len(one['cls'])} beats")
    return res, r1, r2


def test_plan():
    print("plan")
    names = [f"p{i:05d}_s{j:02d}" for i in range(80) for j in (1, 0)]
    pl = T.plan(["icentia11k"], Path("."), names_of=lambda k, r: names)
    test_pids = [f"icentia11k:p{i:05d}" for i in range(80) if assign(f"icentia11k:p{i:05d}") == "test"]
    planned = [pid for items in pl.values() for _, pid, _ in items]
    check("some synthetic patients fall in the test split", len(test_pids) > 0, f"{len(test_pids)}")
    check("none of them is planned", not set(test_pids) & set(planned))
    check("every other patient is", len(planned) == 80 - len(test_pids))
    check("records in order, patch-on first",
          all(nm == sorted(nm) and nm[0].endswith("_s00") for items in pl.values() for _, _, nm in items))


def test_build(r0, res, r1, r2):
    print("build")
    other = T.patient_pairs(r0, [r2], FS, np.random.default_rng(3), {"V": 5, "N": 5, "S": 0})
    fake = {"icentia11k:p00002": dict(res), "icentia11k:p00009": dict(other),
            "icentia11k:p00011": {"no_template": True}}

    def run(job):
        r = dict(fake[job[1]])
        r.update(dataset=job[0], patient=job[1])
        return r

    jobs = {"train": [("icentia11k", p, [], Path("."), 0) for p in fake]}
    with tempfile.TemporaryDirectory() as td:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            info = T.build(jobs, Path(td), workers=1, run=run)
        out = buf.getvalue()
        a = np.load(Path(td) / "template_pairs_train.npz")
        check("two patients kept, one without a template left out",
              list(a["patient"]) == ["icentia11k:p00002", "icentia11k:p00009"]
              and info["splits"]["train"]["no_template"] == 1)
        check("rows: 80 + 10 beats, labels from classes",
              len(a["cls"]) == 90 and np.array_equal(a["label"], (a["cls"] == "V").astype(np.int8)))
        check("pidx points at each beat's patient", int((a["pidx"] == 0).sum()) == 80 and int((a["pidx"] == 1).sum()) == 10)
        check("templates kept per patient", a["tpl"].shape == (2, bm.sizes(FS)[1]) and a["tpl_wide"].shape == (2, 201))
        check("beats stored as float16", a["beat"].dtype == np.float16)
        js = json.loads((Path(td) / "template_pairs.json").read_text())
        check("settings and counts saved", js["settings"]["caps"] == T.CAPS and js["splits"]["train"]["beats"]["V"] == 35)
        check("summary printed with the current rule's numbers", "current rule: unlike" in out and "normal, 100+" in out)
        check("and by patient", "normal beats called unlike, by patient (1 with 10+)" in out
              and "PVCs the detector missed, by patient (2 with 10+)" in out
              and "N_unlike_by_patient" in js["splits"]["train"])
        check("columns do not run together", "   28" not in out and all(
            len(ln) < 110 for ln in out.splitlines()))


def main() -> int:
    test_pieces()
    r0 = test_template()
    res, r1, r2 = test_pairs(r0)
    test_plan()
    test_build(r0, res, r1, r2)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
