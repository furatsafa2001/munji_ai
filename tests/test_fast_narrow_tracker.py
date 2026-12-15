"""rules/fast_narrow.FastNarrowTracker against experiments/fast_narrow_template.

The tracker is the streaming form of the two rows chosen on 25 November 2026
(FINAL_ALERT, FINAL_REPORT). It must give the same alerts and the same report
entries, at the same times, as the experiment that produced every result:

    template given   the experiment's patch-on template handed to the tracker
                     (as the phone hands back a stored one): identical events
    template learnt  the tracker learns its own: the same template, and the
                     same events (the experiment applies its template to the
                     beats before it as well; the tracker cannot, so records
                     here have a calm start)
    chunks           the same events whatever the size of the pushed chunks
    timing           an alert is out one stride after its window
    template update  with beat_match.TemplateUpdater on (config.TEMPLATE_UPDATE),
                     the same events as the experiment's --template-update, the
                     template given or learnt; a beat whose shape drifted
                     after patch-on, then an SVT in the new shape: no alert
                     without the update, an alert with it; and the same after
                     the phone stores and gives back the updater's state

On synthetic records (no PhysioNet), and on real ones when they are on disk.
Long real records are opt-in:

    python tests/test_fast_narrow_tracker.py
    python tests/test_fast_narrow_tracker.py --records shdbaf:127 ltafdb:42 ltafdb:204
    python tests/test_fast_narrow_tracker.py --template-update --records shdbaf:127 ltafdb:42 ltafdb:204
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as bm  # noqa: E402
from munji_ai.rules.fast_narrow import FastNarrowTracker  # noqa: E402

spec = importlib.util.spec_from_file_location("svt_test", ROOT / "tests" / "test_fast_narrow_template.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
G, T = F.G, F.G.T
FS = F.FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def times(a) -> list:
    return [round(float(v), 4) for v in a]


def offline(rec, step, span, update=False):
    """The experiment: (alerts, report entries, the analysed signal, its template)."""
    r = G.process(rec, span, step, update=update)
    b = T.beats_and_template(rec, step, annotated_span=span)
    tpl = None if b["first"] is None else bm.Template(np.asarray(b["first"][2], float), b["fs"],
                                                      b["first"][0], b["first"][1])
    return times(r["alerts"][G.FINAL_ALERT]), times(r["alerts"][G.FINAL_REPORT]), b["x"], tpl


def online(x, step, template=None, chunk=FS, record_when=False, update=False, state=None, feed_from=None):
    """The tracker: (alerts, report entries, template events, alert emit sample counts).
    feed_from: hand the updater only the beats from then on, as the experiment
    does (the end of its template); a template given back gets every beat."""
    tr = FastNarrowTracker(FS, step, template, update=update, updater_state=state)
    if feed_from is not None:
        tr._feed_from = feed_from
    ev, when, n = [], [], 0
    for i in range(0, len(x), chunk):
        part = x[i:i + chunk]
        n += part.size
        got = tr.push(part)
        ev += got
        when += [(e.t, n) for e in got if e.kind == "alert"]
    ev += tr.finish()
    alerts = times(e.t for e in ev if e.kind == "alert")
    reports = times(sorted(e.t for e in ev if e.kind == "report"))
    learnt = [e for e in ev if e.kind == "template"]
    return alerts, reports, learnt, when, tr


def compare(label, rec, step=None, span=False, learn=True, chunks=(FS,), update=False):
    step = step or G.POS_STEP
    a0, r0, x, tpl = offline(rec, step, span, update=update)
    ff = tpl.end if update and tpl is not None else None
    a1, r1, _, when, _ = online(x, step, tpl, chunk=chunks[0], update=update, feed_from=ff)
    check(f"{label}: template given, the same alerts and report entries", (a1, r1) == (a0, r0),
          f"experiment {a0} / {r0}, tracker {a1} / {r1}")
    for c in chunks[1:]:
        a2, r2, _, _, _ = online(x, step, tpl, chunk=c, update=update, feed_from=ff)
        check(f"{label}: the same with chunks of {c} samples", (a2, r2) == (a1, r1))
    if when:
        late = max(n - round(t * FS) for t, n in when)
        check(f"{label}: each alert out within one stride and one chunk of its window",
              late <= int(round(step * FS)) + chunks[0], f"{late} samples")
    if learn:
        a3, r3, learnt, _, tr = online(x, step, None, chunk=chunks[0], update=update)
        learnt = [e for e in learnt if not e.info.get("renewed")]
        same_tpl = (tpl is None and not learnt) or (tpl is not None and len(learnt) == 1
                                                    and np.array_equal(tr.template.waveform, tpl.waveform)
                                                    and (tr.template.start, tr.template.end) == (tpl.start, tpl.end))
        check(f"{label}: template learnt, the same template and the same events", same_tpl and (a3, r3) == (a0, r0),
              f"template {None if tr.template is None else (tr.template.start, tr.template.end)}, events {a3} / {r3}")
    return a0, r0


def synthetic() -> None:
    rec = F.record
    print("synthetic records")
    # SVT: abrupt start and end at 180: the alert and the report
    x, _, _ = F.ecg(F.SVT, 3)
    a, r = compare("SVT at 180", rec(x, [0, 151, 241], ["(N", "(SVTA", "(N"], "cu90"), chunks=(FS, 37, 10 * FS))
    check("SVT at 180: one alert and one report entry", len(a) == 1 and len(r) == 1, f"{a} {r}")
    x, _, _ = F.ecg(F.RAMP, 1)
    a, r = compare("sinus speeding up and slowing down", rec(x, [0], ["(N"], "cu91"))
    check("sinus speeding up and slowing down: nothing", not a and not r, f"{a} {r}")
    x, _, _ = F.ecg(F.AF_IRREG, 5)
    compare("irregular AF", rec(x, [0, 151, 241], ["(N", "(AFIB", "(N"], "cu92"))
    x, _, _ = F.ecg(F.VT_NEW, 4)
    a, r = compare("VT with a new shape", rec(x, [0, 151, 241], ["(N", "(VT", "(N"], "cu93"))
    check("VT with a new shape: nothing", not a and not r, f"{a} {r}")
    x, _, _ = F.ecg(F.SLOW, 2)
    compare("SVT at 130", rec(x, [0, 151, 241], ["(N", "(SVTA", "(N"], "cu94"))
    x, _, _ = F.ecg(F.HOVER, 8)
    compare("SVT hovering around 150", rec(x, [0, 151], ["(N", "(SVTA"], "cu95"))
    x, _, _ = F.ecg(F.EXER, 9)
    compare("exercise leap past 100", rec(x, [0], ["(N"], "cu96"))
    x, _, _ = F.ecg(F.IRREG, 12)
    compare("irregular at 170", rec(x, [0, 151, 241], ["(N", "(SVTA", "(N"], "cu97"))
    x, _, _ = F.ecg(F.WITH_RUN, 4)
    compare("fast rhythm with 4 wide beats", rec(x, [0, 151, 156, 157.5, 243], ["(N", "(SVTA", "(VT", "(SVTA", "(N"],
                                                     "cu98"))
    # gradual start, abrupt end: a report entry that has to wait for the end
    x, _, _ = F.ecg([F.REST, (75, 170, 90, 12, 0), (170, 170, 90, 12, 0), (75, 75, 60, 12, 0)], 6)
    a, r = compare("gradual start, abrupt end", rec(x, [0], ["(N"], "cu99"))
    check("gradual start, abrupt end: a report entry (waited for the end), no alert", not a and len(r) == 1, f"{a} {r}")
    # atrial tachycardia with variable conduction: the report through the RR multiples
    rng = np.random.default_rng(21)
    rest = list(np.arange(1.0, 150.0, 0.8))
    k = np.tile([1, 2], 130)
    flip = rng.random(k.size) < 0.1
    k[flip] = 3 - k[flip]
    at = list(rest[-1] + np.cumsum(k * 0.25 + rng.normal(0, 0.005, k.size)))
    bt = np.array(rest + at + list(at[-1] + np.arange(0.8, 60.0, 0.8)))
    a, r = compare("atrial tachycardia, variable conduction",
                   rec(F.ecg_beats(bt, bt[-1] + 1.0, seed=21), [0, rest[-1], at[-1]], ["(N", "(SVTA", "(N"], "cu89"))
    check("atrial tachycardia, variable conduction: a report entry, no alert", not a and len(r) >= 1, f"{a} {r}")
    # two SVTs 20 s apart: one episode; 3 minutes apart: two
    two = [F.REST, (180, 180, 60, 12, 0), (75, 75, 20, 12, 0), (180, 180, 60, 12, 0), (75, 75, 180, 12, 0),
           (180, 180, 60, 12, 0), (75, 75, 60, 12, 0)]
    x, _, _ = F.ecg(two, 11)
    a, r = compare("three SVTs, 20 s and 3 min apart", rec(x, [0], ["(N"], "cu88"))
    # an SVT, then 10 minutes calm: the run's beats leave the tracker's memory (3 minutes) while it is
    # still the newest run; a second SVT after that must be judged as the experiment judges it
    late = [F.REST, (180, 180, 60, 12, 0), (75, 75, 600, 12, 0), (180, 180, 60, 12, 0), (75, 75, 60, 12, 0)]
    x, _, _ = F.ecg(late, 13)
    a, r = compare("SVT, 10 minutes calm, SVT", rec(x, [0], ["(N"], "cu86"))
    check("SVT, 10 minutes calm, SVT: two alerts", len(a) == 2, str(a))
    # the 24 h sets' 5 s stride
    x, _, _ = F.ecg(F.SVT, 3)
    compare("SVT at 180, 5 s stride", rec(x, [0, 151, 241], ["(N", "(SVTA", "(N"], "cu87"), step=5.0)


def _g(tt, c, w, a):
    return a * np.exp(-0.5 * ((tt - c) / w) ** 2)


SHAPE_A = lambda w, c: _g(w, c, 0.012, 1.0) + _g(w, c + 0.25, 0.04, 0.3)                  # noqa: E731  patch-on
SHAPE_B = lambda w, c: (_g(w, c, 0.008, 0.4) - _g(w, c + 0.025, 0.012, 1.1)               # noqa: E731  later
                        + _g(w, c + 0.06, 0.01, 0.3) - _g(w, c + 0.25, 0.04, 0.25))


SHAPE_V = lambda w, c: _g(w, c, 0.035, -1.4) + _g(w, c + 0.30, 0.06, 0.4)              # noqa: E731  VT


def drift_ecg(parts, seed=0):
    """[(bpm, seconds, shape)] -> signal: steady rates, each part in one beat shape."""
    rng = np.random.default_rng(seed)
    n = int((sum(p[1] for p in parts) + 2.0) * FS)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    t = 1.0
    for bpm, sec, shp in parts:
        t0 = t
        while t < t0 + sec:
            lo, hi = max(0, int((t - 0.4) * FS)), min(n, int((t + 0.7) * FS))
            x[lo:hi] += shp(tt[lo:hi], t)
            t += 60.0 / bpm + rng.normal(0, 0.004)
    return x + 0.05 * np.sin(2 * np.pi * 0.25 * tt) + rng.normal(0, 0.015, n)


def template_update() -> None:
    print("template update")
    step = G.POS_STEP
    # patch-on in shape A, the beat drifts to shape B, then an SVT at 180 in shape B
    x = drift_ecg([(72, 60, SHAPE_A), (72, 1000, SHAPE_B), (180, 90, SHAPE_B), (72, 60, SHAPE_B)], 5)
    rec = F.record(x, [0], ["(N"], "cu85")
    svt0 = 1061.0
    a0, r0, _, tpl = offline(rec, step, False)
    a1, r1, _, _, _ = online(x, step, tpl)
    check("drift, then SVT: without the update, the same as the experiment", (a1, r1) == (a0, r0),
          f"experiment {a0} / {r0}, tracker {a1} / {r1}")
    check("drift, then SVT: without the update, no alert (the beats no longer keep the patch-on template)",
          not a0, str(a0))
    au, ru, _, _ = offline(rec, step, False, update=True)
    a2, r2, ev2, _, tr2 = online(x, step, tpl, update=True)
    check("drift, then SVT: with the update, the same as the experiment's --template-update", (a2, r2) == (au, ru),
          f"experiment {au} / {ru}, tracker {a2} / {r2}")
    check("drift, then SVT: with the update, one alert, in the SVT", len(au) == 1 and svt0 <= au[0] <= svt0 + 90, str(au))
    renew = [e for e in ev2 if e.info.get("renewed")]
    check("a new current template, after the drift and before the SVT, sent to be stored",
          len(renew) == 1 and 61 + 600 < renew[0].t < svt0 and "updater" in renew[0].info,
          str([round(e.t, 1) for e in renew]))
    # learnt by the tracker, it hands the updater the beats after the template, as the experiment does
    # (given back, every beat: the template is from an earlier wear)
    _, up = G.updated_corr(T.beats_and_template(rec, step))
    a3, r3, ev3, _, tr3 = online(x, step, None, update=True)
    made = [round(e.t, 3) for e in ev3 if e.info.get("renewed")]
    check("template learnt by the tracker: the same events and the new template at the same time as the experiment",
          (a3, r3) == (au, ru) and made == [round(v[0], 3) for v in up.log], f"{a3} / {r3}, {made}")
    a4, r4, _, _, _ = online(x, step, tpl, chunk=10 * FS, update=True)
    check("the same with chunks of 10 s", (a4, r4) == (a2, r2))
    # every check of the synthetic records, with the update on (too short to make a template)
    xs, _, _ = F.ecg(F.SVT, 3)
    compare("SVT at 180, update on", F.record(xs, [0, 151, 241], ["(N", "(SVTA", "(N"], "cu83"), chunks=(FS, 37),
            update=True)
    compare("drift, then SVT, update on, through compare", rec, update=True)
    # after the update, a VT in a new wide shape: no alert, and no template made from it
    xv = drift_ecg([(72, 60, SHAPE_A), (72, 1000, SHAPE_B), (180, 90, SHAPE_V), (72, 400, SHAPE_B)], 6)
    recv = F.record(xv, [0], ["(N"], "cu84")
    av, rv, _, tplv = offline(recv, step, False, update=True)
    a7, r7, ev7, _, _ = online(xv, step, tplv, update=True)
    made = [round(e.t, 1) for e in ev7 if e.info.get("renewed")]
    check("drift, then VT in a new shape: no alert, no report, no template made from or after it, as the experiment",
          not a7 and not r7 and (a7, r7) == (av, rv) and all(t < svt0 for t in made), f"{a7} / {r7}, {made}")
    # the phone stores the state and gives it back: the tracker's clock starts again
    import json
    state = json.loads(json.dumps(renew[0].info["updater"]))
    tail = x[int(renew[0].t * FS):]
    a5, _, _, _, tr5 = online(tail, step, state=state)
    a6, _, _, _, _ = online(tail, step, tpl)
    check("given back the stored state: the SVT alerts; given back the patch-on template alone: it does not",
          len(a5) == 1 and not a6 and tr5.updater is not None, f"{a5} / {a6}")


def pieces() -> None:
    print("pieces")
    from munji_ai.rules import fast_narrow as fn
    check("every rule setting matches fast_narrow_template",
          (fn.FAST_BPM, fn.SVT_BPM, fn.SUSTAIN, fn.SHARE, fn.VT_RUN, fn.STABILITY_MS, fn.ONSET_DROP, fn.RUN_RR,
           fn.ONSET_BEFORE, fn.LZ_SEC, fn.LZ_BIN, fn.LZ_RANGE, fn.LZ_ZERO, fn.LZ_MIN, fn.LZ_RR_MIN, fn.LZ_AF,
           fn.ORG_P, fn.ORG_STEP, fn.ORG_TOL, fn.ORG_KMAX, fn.ORG_COVER, fn.ORG_SHARE, fn.ORG_MIN_RR)
          == (G.FAST_BPM, G.SVT_BPM, G.SUSTAIN, G.SHARE, G.VT_RUN, T.STABILITY_MS, T.ONSET_DROP, T.RUN_RR,
              T.ONSET_BEFORE, G.LZ_SEC, G.LZ_BIN, G.LZ_RANGE, G.LZ_ZERO, G.LZ_MIN, G.LZ_RR_MIN, G.LZ_AF,
              G.ORG_P, G.ORG_STEP, G.ORG_TOL, G.ORG_KMAX, G.ORG_COVER, G.ORG_SHARE, G.ORG_MIN_RR))
    rng = np.random.default_rng(3)
    same = True
    for _ in range(40):
        rr = rng.uniform(0.25, 1.0, int(rng.integers(5, 120)))
        a, b = fn.af_score(rr), G.af_score(rr)
        same &= (np.isnan(a) and np.isnan(b)) or a == b
        same &= fn.organized_rr(rr) == G.organized_rr(rr)[0]
    check("Lorenz score and RR multiples, on 40 random series", same)
    try:
        FastNarrowTracker(FS, 2.5, bm.Template(np.zeros(bm.sizes(128)[1]), 128, 0.0, 10.0))
        check("a template at another fs is refused", False)
    except ValueError:
        check("a template at another fs is refused", True)


def through_decision_layer() -> None:
    """Tracker events into the decision layer, as the app chains them."""
    from munji_ai.decision.decision_layer import DecisionLayer
    print("through the decision layer")
    for label, parts, seed, want in (("SVT at 180", F.SVT, 3, (1, 1)), ("sinus speeding up and slowing down", F.RAMP, 1, (0, 0))):
        x, _, _ = F.ecg(parts, seed)
        tr, dl, alerts = FastNarrowTracker(FS), DecisionLayer(), []
        for i in range(0, len(x), FS):
            alerts += dl.on_fast_narrow(tr.push(x[i:i + FS]))
        alerts += dl.on_fast_narrow(tr.finish())
        r = dl.report()["fast_narrow"]
        got = (sum(a.kind == "fast_narrow" for a in alerts), len(r["entries"]))
        check(f"{label}: fast_narrow alerts and report entries {want}", got == want, str(got))
        if want[0]:
            req = dl.take_recording_requests()
            onset = F.REST[2]                  # the SVT starts after 150 s of rest
            check(f"{label}: the ECG kept holds the start",
                  len(req) == want[0] and all(q.start < onset < q.t for q in req),
                  str([(q.start, q.t, q.end) for q in req]))


def real(keys, update=False) -> None:
    from munji_ai.data.loader import load_record
    print("real records (when on disk)" + (", with the template update" if update else ""))
    done = 0
    for key in keys:
        ds, name = key.split(":", 1)
        try:
            rec = G.read_shdb(Path("data/shdbaf") / name) if ds == "shdbaf" else load_record(ds, name, C.RAW_DIR)
        except Exception as e:                        # noqa: BLE001  not downloaded here
            print(f"  skipped {key}: {type(e).__name__}")
            continue
        step = 5.0 if ds in G.LONG_SETS else G.POS_STEP
        a, r = compare(key, rec, step=step, span=ds in G.SPAN_SETS, learn=False, update=update)
        print(f"    {key}: {len(a)} alerts, {len(r)} report entries")
        done += 1
    if not done:
        print("  (no real records found: the synthetic checks above still hold)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # cu02, not cu01: cu01 is in the test split (munji_ai/data/test_guard.py)
    ap.add_argument("--records", nargs="*", default=["cudb:cu02", "vfdb:426", "vfdb:607"],
                    help="dataset:record; shdbaf from data/shdbaf")
    ap.add_argument("--template-update", action="store_true",
                    help="the real records also with the template update on (tracker = experiment --template-update)")
    a = ap.parse_args(argv)
    pieces()
    synthetic()
    template_update()
    through_decision_layer()
    real(a.records)
    if a.template_update:
        real(a.records, update=True)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
