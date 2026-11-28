"""template_update on synthetic wears, without Icentia, VFDB or CUDB.

Checks:
  drift      the patient's beat changes shape a day later: 'fixed' calls most
             normal beats unlike; 'relearn' and 'relearn/10' make a new
             template and call almost none unlike; PVCs stay unlike; no new
             template from PVCs
  AIVR       a regular ventricular rhythm at 85 bpm with the shape of the
             patient's PVCs is refused as a template, and stays unlike
  VT         sustained VT at 130: no new template during it or within 5
             minutes after it, even when the beat changes shape after it
  fixed      never makes a template
  VT record  vt_record on a rhythm-annotated record: no unsafe template

    python tests/test_template_update.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

spec = importlib.util.spec_from_file_location("template_update", ROOT / "experiments" / "template_update.py")
U = importlib.util.module_from_spec(spec)
sys.modules["template_update"] = U
spec.loader.exec_module(U)

from munji_ai.data.loader import Record  # noqa: E402

FS = 250
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def g(tt, c, w, a):
    return a * np.exp(-0.5 * ((tt - c) / w) ** 2)


SHAPES = {
    "A": lambda w, c: g(w, c, 0.012, 1.0) + g(w, c + 0.25, 0.04, 0.3),                       # patch-on
    "B": lambda w, c: (g(w, c, 0.008, 0.4) - g(w, c + 0.025, 0.012, 1.1) + g(w, c + 0.06, 0.01, 0.3)
                       - g(w, c + 0.25, 0.04, 0.25)),                                       # a day later
    "V1": lambda w, c: g(w, c, 0.035, -1.4) + g(w, c + 0.30, 0.06, 0.4),                     # the PVC
    "V2": lambda w, c: -g(w, c, 0.04, 1.2) + g(w, c + 0.08, 0.03, 0.5),                      # a VT
    "V3": lambda w, c: g(w, c, 0.03, 1.3) - g(w, c + 0.06, 0.03, 0.8),   # a VT the current rule calls not unlike
}


def synth(seconds, plan, seed=0):
    """plan(t, k, rng) -> (rr, label, shape) of the beat at t."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    times, labs = [], []
    t, k = 0.7, 0
    while t < seconds - 0.8:
        rr, lab, shp = plan(t, k, rng)
        lo, hi = max(0, int((t - 0.4) * FS)), min(n, int((t + 0.7) * FS))
        x[lo:hi] += SHAPES[shp](tt[lo:hi], t)
        times.append(t)
        labs.append(lab)
        t += rr
        k += 1
    x += 0.05 * np.sin(2 * np.pi * 0.25 * tt) + rng.normal(0, 0.015, n)
    return x, np.round(np.array(times) * FS).astype(np.int64), np.array(labs)


def rec(name, x, s, y, starts=(), labels=()):
    return Record(dataset="icentia11k", name=name, patient=name.split("_")[0], signal=x, fs=FS,
                  beat_samples=s, beat_symbols=y, rhythm_starts=np.array([int(a * FS) for a in starts], np.int64),
                  rhythm_labels=np.array(labels, dtype=object))


def sinus(shape, pvc_every=0, rate=70, fast=None):
    """Sinus of one shape, a premature PVC (V1) every pvc_every beats, a fast
    stretch (start, end, bpm) of the same sinus shape."""
    base = 60.0 / rate

    def plan(t, k, rng):
        if fast and fast[0] <= t < fast[1]:
            return 60.0 / fast[2] + rng.normal(0, 0.004), "N", shape
        if pvc_every and k % pvc_every == pvc_every - 1:
            return base * 1.6, "V", "V1"
        nxt = (k + 1) % pvc_every == pvc_every - 1 if pvc_every else False
        return (base * 0.65 if nxt else base) + rng.normal(0, 0.008), "N", shape
    return plan


def test_drift():
    print("drift")
    first = rec("p00500_s00", *synth(600, sinus("A", 20), 1))
    later = rec("p00500_s10", *synth(2700, sinus("B", 15, fast=(1900, 2020, 115)), 2))
    res = U.patient(first, [later], FS)
    c = {v: res[v]["counts"] for v in U.VARIANTS}

    def share(v, a, b):
        return c[v][a] / max(c[v][b], 1)
    check("fixed: most normal beats unlike once the beat changed", share("fixed", "N_unlike", "N") > 0.5,
          f"{100 * share('fixed', 'N_unlike', 'N'):.0f}%")
    check("fixed never makes a template", res["fixed"]["updates"] == 0)
    check("relearn: a new template within minutes, few normal beats unlike",
          res["relearn"]["updates"] >= 1 and share("relearn", "N_unlike", "N") < 0.15,
          f"{res['relearn']['updates']} new, {100 * share('relearn', 'N_unlike', 'N'):.0f}%")
    check("relearn/10: a new template once the change has lasted, fewer unlike than fixed",
          res["relearn/10"]["updates"] >= 1
          and share("relearn/10", "N_unlike", "N") < share("fixed", "N_unlike", "N") - 0.2,
          f"{res['relearn/10']['updates']} new, {100 * share('relearn/10', 'N_unlike', 'N'):.0f}%")
    for v in ("relearn", "relearn/10"):
        check(f"{v}: PVCs still unlike", share(v, "V_unlike", "V") > 0.9, f"{100 * share(v, 'V_unlike', 'V'):.0f}%")
        check(f"{v}: fast sinus (after the change) alike", share(v, "Nf_alike", "Nf") > 0.8,
              f"{100 * share(v, 'Nf_alike', 'Nf'):.0f}%")
        check(f"{v}: no template from PVCs", res[v]["mostly_v"] == 0)
    check("the PVC store keeps only PVC timing (refusals none here)",
          res["relearn"]["refused"] == 0, f"refused {res['relearn']['refused']}")


def test_aivr():
    print("AIVR")

    def plan(t, k, rng):
        if 400 <= t < 1300:
            return 60.0 / 85 + rng.normal(0, 0.004), "V", "V1"
        return sinus("A", 10)(t, k, rng)
    first = rec("p00501_s00", *synth(300, sinus("A", 25), 3))
    later = rec("p00501_s01", *synth(1800, plan, 4))
    res = U.patient(first, [later], FS)
    check("relearn: the PVC-shaped rhythm is refused as a template", res["relearn"]["refused"] >= 1,
          f"refused {res['relearn']['refused']}")
    for v in ("relearn", "relearn/10"):
        r = res[v]
        check(f"{v}: no template from it", r["mostly_v"] == 0, f"new {r['updates']}, from PVCs {r['mostly_v']}")
        check(f"{v}: and its beats stay unlike", r["counts"]["V_unlike"] / r["counts"]["V"] > 0.9,
              f"{100 * r['counts']['V_unlike'] / r['counts']['V']:.0f}%")


def vt_plan(t, k, rng):
    if 300 <= t < 360:
        return 60.0 / 130 + rng.normal(0, 0.003), "V", "V2"
    return 60.0 / 70 + rng.normal(0, 0.008), "N", ("A" if t < 300 else "B")


def test_vt():
    print("VT")
    x, s, y = synth(1200, vt_plan, 5)
    t, ext = (lambda p: (p[0] / FS, p[1]))(U.bm.beat_windows(x, U.TP.detect_all(x, FS), FS))
    tpl = U.bm.first_template(t, ext, FS)
    keep = t >= tpl.end
    for v in ("relearn", "relearn/10"):
        (verd,), up = U.run([(t[keep], ext[keep])], tpl.waveform, FS, v)
        times = [t1 for t1, *_ in up.log]
        check(f"{v}: no new template during VT or within 5 minutes after",
              all(not (300 <= t1 <= 360 + U.GUARD_SEC) for t1 in times) and len(times) >= 1,
              f"new at {[round(x) for x in times]} s")
        un, _ = verd
        tk = t[keep]
        in_vt = (tk >= 301) & (tk < 359)
        check(f"{v}: VT beats unlike", un[in_vt].mean() > 0.9, f"{100 * un[in_vt].mean():.0f}%")

    # a VT whose beats the current rule does not call unlike: the guard must hold all the same
    def hidden(t, k, rng):
        p = vt_plan(t, k, rng)
        return (p[0], p[1], "V3") if p[2] == "V2" else p
    xh, _, _ = synth(1200, hidden, 8)
    th, eh = (lambda p: (p[0] / FS, p[1]))(U.bm.beat_windows(xh, U.TP.detect_all(xh, FS), FS))
    tph = U.bm.first_template(th, eh, FS)
    kh = th >= tph.end
    _, uph = U.run([(th[kh], eh[kh])], tph.waveform, FS, "relearn")
    check("a VT the rule misses still holds learning off for 5 minutes",
          all(not (300 <= t1 <= 360 + U.GUARD_SEC) for t1, *_ in uph.log), f"new at {[round(a) for a, *_ in uph.log]} s")

    r = rec("vt_case", x, s, y, starts=(0, 300, 360), labels=("(N", "(VT", "(N"))
    out = U.vt_record(r, FS)
    check("vt_record: templates made, none unsafe, VT beats unlike",
          not out.get("no_template") and all(out[v]["unsafe"] == 0 for v in U.VARIANTS)
          and out["relearn"]["updates"] >= 1 and out["fixed"]["vt_unlike"] > 0.9,
          str({v: (out[v]["updates"], out[v]["unsafe"], round(out[v]["vt_unlike"], 2)) for v in U.VARIANTS}))


def test_short_vt():
    print("a 6 s VT inside a slower 10 s stretch (VFDB 610)")

    def plan(t, k, rng):
        if 300 <= t < 306:
            return 60.0 / 140 + rng.normal(0, 0.003), "V", "V3"      # looks like the template to the rule
        return 60.0 / 70 + rng.normal(0, 0.008), "N", ("A" if t < 300 else "B")
    x, s, y = synth(1500, plan, 11)
    t, ext = (lambda p: (p[0] / FS, p[1]))(U.bm.beat_windows(x, U.TP.detect_all(x, FS), FS))
    tpl = U.bm.first_template(t, ext, FS)
    keep = t >= tpl.end
    spans = U.fast_spans(t[keep], FS)
    check("the run is found beat by beat", len(spans) == 1 and 299 <= spans[0][0] <= 301 and 305 <= spans[0][1] <= 307,
          str([(round(a, 1), round(b, 1)) for a, b in spans]))
    for v in ("relearn", "relearn/10"):
        _, up = U.run([(t[keep], ext[keep])], tpl.waveform, FS, v)
        when = [round(t0) for _, t0, *_ in up.log]
        check(f"{v}: no learning until 5 minutes after it, then the new beat is learnt",
              when and min(when) >= 306 + U.GUARD_SEC - U.BLOCK_SEC, f"learnt from {when} s")


def test_slow_vt_risk():
    """The risk left open: a ventricular rhythm under 100 bpm, in a patient
    with no PVC before it, passes every guard. It must at least be reported."""
    print("slow ventricular rhythm, no PVC before it")
    import contextlib
    import io

    def plan(t, k, rng):
        if 300 <= t < 900:
            return 60.0 / 90 + rng.normal(0, 0.003), "V", "V2"
        return 60.0 / 70 + rng.normal(0, 0.008), "N", "A"
    x, s, y = synth(1200, plan, 9)
    out = U.vt_record(rec("slow_case", x, s, y, starts=(0, 300, 900), labels=("(N", "(VT", "(N")), FS)
    w = out["relearn"]["why"]
    check("it is learnt, and reported as unsafe with its rate and interval",
          out["relearn"]["unsafe"] >= 1 and w and w[0]["bpm"] < 100 and w[0]["intervals"][0][0] == "VT",
          str(w[:1]))
    out["dataset"] = "test"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        U.vt_report([out])
    check("the report prints each unsafe template once per variant",
          buf.getvalue().count("unsafe: test slow_case relearn:") == out["relearn"]["unsafe"])


def test_pieces():
    print("pieces")
    x, s, y = synth(120, sinus("A", 10), 6)
    r = rec("p00502_s00", x, s, y)
    p, ext = U.beats_of(r, FS)
    cls, bpm = U.labelled(r, p, FS)
    check("labels reach their detected beats", (cls == "V").sum() >= 0.9 * (y == "V").sum() - 1
          and (cls == "N").sum() > 0.8 * (y == "N").sum(), f"V {int((cls == 'V').sum())}/{int((y == 'V').sum())}")
    check("corr of a wave with itself is 1", abs(U.corr(ext[0], ext[0]) - 1.0) < 1e-9)


def main() -> int:
    test_pieces()
    test_drift()
    test_aivr()
    test_vt()
    test_short_vt()
    test_slow_vt_risk()
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
