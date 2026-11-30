"""The notch sign (rules/notch_sign.py) on synthetic signals, no data needed.

    python tests/test_notch_sign.py

Synthetic sinus rhythm with tremor laid on it must keep its own beats (the
VF/VT alert held); VF, fast VT and beats too small to see must not (the alert
sent). Real data decides in the bars (docs/notch_sign.md); this checks the
code does what the method says.
"""

import sys
from pathlib import Path

import numpy as np
from scipy import signal as sig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer  # noqa: E402
from munji_ai.rules import notch_sign as N  # noqa: E402

ok = True
FS = C.TARGET_FS


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def g(u, c, s, a):
    return a * np.exp(-0.5 * ((u - c) / s) ** 2)


def sinus(sec, bpm=75.0, amp=1.0, seed=0, wide=False):
    """P, QRS (q, R, s) and T; wide: a 160 ms ventricular complex. Returns the
    signal and the beat times."""
    r = np.random.default_rng(seed)
    n = int(sec * FS)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    t, times = 0.5, []
    while t < sec - 0.6:
        times.append(t)
        lo, hi = max(0, int((t - 0.4) * FS)), min(n, int((t + 0.6) * FS))
        u = tt[lo:hi]
        if wide:
            x[lo:hi] += g(u, t, 0.04, amp) - g(u, t + 0.09, 0.05, 0.7 * amp)
        else:
            x[lo:hi] += (g(u, t - 0.16, 0.025, 0.12 * amp) + g(u, t - 0.025, 0.008, -0.15 * amp)
                         + g(u, t, 0.010, amp) + g(u, t + 0.025, 0.010, -0.25 * amp) + g(u, t + 0.28, 0.06, 0.3 * amp))
        t += 60.0 / bpm * (1 + 0.03 * r.standard_normal())
    return x + r.normal(0, 0.01, n), np.array(times)


def vf(sec, amp=1.0, seed=1):
    """Dominant frequency about 5.25 Hz (Clayton 1995), wandering, with harmonics."""
    r = np.random.default_rng(seed)
    n = int(sec * FS)
    tt = np.arange(n) / FS
    f = 5.25 + 1.8 * np.cumsum(r.standard_normal(n)) / np.sqrt(n)
    ph = 2 * np.pi * np.cumsum(f) / FS
    a = amp * (1 + 0.3 * np.sin(2 * np.pi * 0.3 * tt))
    return a * (np.sin(ph) + 0.3 * np.sin(2 * ph + 1) + 0.15 * np.sin(3 * ph + 2)) + r.normal(0, 0.01, n)


def level(x):
    q = 5 * FS
    return float(np.median([np.sqrt(np.mean(x[i:i + q] ** 2)) for i in range(0, len(x) - q + 1, q)]))


def tremor(n, hz, rms):
    tt = np.arange(n) / FS
    y = np.sin(2 * np.pi * hz * tt + 0.3 * np.sin(2 * np.pi * 0.2 * tt))
    return y / np.sqrt(np.mean(y ** 2)) * rms


def ends_of(x):
    return np.arange(C.WINDOW_SEC["shockable"], len(x) / FS + 1e-9, C.WINDOW_STRIDE_SEC["shockable"])


def unique_beats(wl):
    seen = {}
    for w in wl:
        for t, un, pl in (w or []):
            seen.setdefault(round(t, 2), (t, un, pl))
    return sorted(seen.values())


def layer(x, tpl, positive_from=30.0):
    """The decision layer with the check on, ShockableNet positive from
    positive_from s, the notch beats sent with every window. Returns (VF/VT
    alerts, held episodes)."""
    dl = DecisionLayer(DecisionConfig(own_beat_check=True))
    ends = ends_of(x)
    out = []
    for te, b in zip(ends, N.notch_windows(x, FS, tpl, ends)):
        out += dl.on_shockable(float(te), 0.9 if te >= positive_from else 0.1, None, usable=True,
                               lead_off=False, beats=b)
    return [a for a in out if a.kind in ("VF/VT", "VF", "VT")], len(dl.vfvt_held)


def main() -> int:
    print("The band\n")
    _, h = sig.sosfreqz(N._sos(FS), worN=[4.0, 5.25, 9.0, 12.0, 17.0, 30.0], fs=FS)
    db = 20 * np.log10(np.abs(h) ** 2 + 1e-15)               # zero phase: the filter runs twice
    check("tremor and VF (4 to 9 Hz) at least 50 dB down", db[:3].max() <= -50, str(np.round(db, 1)))
    check("tremor's top (12 Hz) at least 20 dB down", db[3] <= -20, f"{db[3]:.1f} dB")
    check("the QRS's best band (17 Hz, Thakor 1984) and 30 Hz within 1 dB", db[4:].min() >= -1.0, str(np.round(db[4:], 2)))

    print("\nThe patient's template in the band\n")
    clean, times = sinus(120)
    _, wide = TP.templates_from_signal(clean, FS)
    tpl = N.hf_template(wide, FS) if wide is not None else None
    check("from the app's patch-on template: a template", tpl is not None)
    if tpl is None:
        print("\nFAILURES ABOVE")
        return 1
    check("its shape spans 120 ms (31 samples at 250 Hz), its level above 0",
          len(tpl.wave) == 31 and tpl.spk > 0, f"{len(tpl.wave)} {tpl.spk:.4f}")
    check("no template, no beats (the check cannot hold)",
          N.notch_beats(clean[:1250], FS, None) is None and N.notch_windows(clean, FS, None, [5.0, 7.5]) == [None, None])

    print("\nThe patient's own beats under tremor\n")
    inner = [t for t in times if 5.2 < t < 119.0]

    def found(x):
        b = unique_beats(N.notch_windows(x, FS, tpl, ends_of(x)))
        own = np.array([t for t, un, _ in b if not un])
        hit = sum(bool(own.size) and np.min(np.abs(own - t)) < 0.04 for t in inner)
        return hit, len(own), len(b) - len(own)

    hit, n_own, n_other = found(clean)
    check("clean: every beat found, all the patient's own", hit == len(inner) and n_other == 0,
          f"{hit}/{len(inner)}, other {n_other}")
    L = level(clean)
    for hz in (4.0, 6.0, 9.0):
        for snr in (6.0, 0.0, -6.0):
            hit, n_own, n_other = found(clean + tremor(len(clean), hz, L / 10 ** (snr / 20)))
            check(f"tremor {hz:g} Hz at {snr:+g} dB: every beat found, all own", hit == len(inner) and n_other == 0,
                  f"{hit}/{len(inner)}, other {n_other}")

    print("\nThe decision layer with the notch beats (check on)\n")
    for hz, snr in ((4.0, 6.0), (6.0, -6.0), (9.0, -6.0)):
        al, held = layer(clean + tremor(len(clean), hz, L / 10 ** (snr / 20)), tpl)
        check(f"tremor {hz:g} Hz at {snr:+g} dB, ShockableNet positive for 90 s: held, no alert",
              al == [] and held == 1, f"{len(al)} alerts, {held} held")
    for amp in (0.5, 1.0, 2.0, 4.0):
        al, held = layer(vf(120, amp), tpl)
        check(f"VF ({amp:g} mV): the alert, nothing held", len(al) == 1 and held == 0, f"{len(al)} alerts, {held} held")
    x = np.concatenate([clean[:int(60 * FS)], vf(60, 1.0)])
    x = x + tremor(len(x), 5.0, L)
    al, held = layer(x, tpl, positive_from=30.0)
    check("tremor (ShockableNet positive, held) then VF from 60 s: the alert by 65.5 s (the own beats gone "
          "3 s, then the next 2.5 s window)", len(al) == 1 and held == 1 and al[0].t <= 65.5 + 1e-9,
          f"{[a.t for a in al]}, held {held}")
    al, held = layer(x, tpl, positive_from=60.0)
    dl0 = DecisionLayer(DecisionConfig(own_beat_check=False))
    a0 = [a for te in ends_of(x) for a in dl0.on_shockable(float(te), 0.9 if te >= 60 else 0.1, None,
                                                         usable=True, lead_off=False) if a.kind == "VF/VT"]
    check("VF straight out of tremor with sinus beats: no delay against the check off",
          len(al) == 1 and a0 and al[0].t == a0[0].t, f"{[a.t for a in al]} / {[a.t for a in a0]}")
    for bpm in (200.0, 140.0):
        x, _ = sinus(120, bpm=bpm, wide=True, seed=2)
        al, held = layer(x, tpl)
        check(f"wide VT at {bpm:g} bpm: the alert", len(al) == 1 and held == 0)
    x, _ = sinus(120, bpm=180, seed=3)
    al, held = layer(x, tpl)
    check("beats of the patient's own shape at 180 bpm: the alert (every interval must be over 0.4 s)",
          len(al) == 1 and held == 0)
    x, _ = sinus(120, amp=0.4, seed=4)
    al, held = layer(x + tremor(len(x), 5.0, L), tpl)
    check("QRS at 0.4 x the template's size under tremor: not seen, so the alert (never held on doubt)",
          len(al) == 1 and held == 0)

    print("\nPan-Tompkins' T-wave rule\n")
    x2, t2 = sinus(120, amp=2.0, seed=5)                           # today's QRS twice the template's
    tt2 = np.arange(len(x2)) / FS
    y = x2.copy()
    for t in t2:
        lo, hi = int((t + 0.2) * FS), min(len(y), int((t + 0.5) * FS))
        y[lo:hi] += g(tt2[lo:hi], t + 0.33, 0.006, -0.8)              # a sharp notch on every T wave
    e2 = ends_of(y)
    off = N.sent_beats(N.notch_windows(y, FS, tpl, e2, t_wave=False))
    on = N.sent_beats(N.notch_windows(y, FS, tpl, e2, t_wave=True))
    check("a sharp notch on every T wave, 0.33 s after the QRS: without the rule a second sharp peak per beat",
          len(off) > 1.8 * len(on), f"{len(off)} vs {len(on)}")
    reach = (C.NOTCH_EDGE_SEC + C.NOTCH_T_WAVE_MS / 1000.0, e2[-1] - C.NOTCH_EDGE_SEC)   # what the windows report
    want = len([t for t in t2 if reach[0] <= t <= reach[1]])
    check("... with it, one per beat, all the patient's own", all(not b[1] for b in on)
          and abs(len(on) - want) <= 1, f"{len(on)} of {want}")
    y = x2.copy()
    pacs = t2[10::7]
    for t in pacs:
        lo, hi = int(t * FS), min(len(y), int((t + 0.7) * FS))
        y[lo:hi] += g(tt2[lo:hi], t + 0.33, 0.010, 2.0) + g(tt2[lo:hi], t + 0.355, 0.010, -0.5)
    on = N.sent_beats(N.notch_windows(y, FS, tpl, ends_of(y), t_wave=True))
    own = np.array([b[0] for b in on if not b[1]])
    check("a premature beat with a full QRS 0.33 s after a beat is kept (as slope as steep: not a T wave)",
          int((np.diff(own) <= 0.4).sum()) >= len(pacs) - 2, f"{int((np.diff(own) <= 0.4).sum())} of {len(pacs)}")

    print("\nThe app's way: one window at a time\n")
    ends = ends_of(clean)
    wl = N.notch_windows(clean, FS, tpl, ends)
    i = 10
    lo = int(round((ends[i] - 5.0) * FS))
    one = N.notch_beats(clean[lo:lo + 5 * FS], FS, tpl, t0=lo / FS)
    check("one window alone gives the same beats as the batch", len(one) == len(wl[i]) and all(
        abs(a[0] - b[0]) < 1e-9 and a[1] == b[1] for a, b in zip(one, wl[i])), f"{one} {wl[i]}")
    edge, first = C.NOTCH_EDGE_SEC, C.NOTCH_EDGE_SEC + C.NOTCH_T_WAVE_MS / 1000.0
    check("no beat within 0.1 s of a window's end, nor in its first 0.46 s (the T-wave rule looks back 360 ms)",
          all(e - 5.0 + first - 1e-9 <= t <= e - edge for e, w in zip(ends, wl) for t, _, _ in w))
    sent = N.sent_beats(wl)
    want = len([t for t in times if first <= t <= ends[-1] - edge])
    check("... the overlapping windows still give every beat once",
          abs(len(sent) - want) <= 1 and np.min(np.diff([b[0] for b in sent])) > 0.5, f"{len(sent)} of {want}")

    print("\nThe development check's counting (experiments/notch_dev.py)\n")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import notch_dev as D

    check("nearest label within 0.15 s (bxb's match window)",
          list(D.near([1.0, 2.12, 3.2], [1.02, 2.0, 3.0])) == [0, 1, -1])
    lab_t = np.arange(6.0, 20.0, 1.0)
    lab_c = np.array(["N"] * len(lab_t))
    lab_c[4] = "S"
    own = np.sort(np.r_[lab_t[lab_t != 11.0], 12.3, 10.35])          # N at 11 s missed; false at 10.35 and 12.3
    c = D.count(own, lab_t, lab_c, 25.0)
    check("found normal beats, false own beats, short pairs split", c["normal"] == 13 and c["found"] == 12
          and c["false"] == 2 and c["false_pair"] == 2 and c["early"] == 0, str(c))
    check("... both false beats 0.3 to 0.35 s after a labelled beat: in the T-wave zone",
          c["false_t"] == 2 and c["pair_t"] == 2, str(c))
    t2 = np.concatenate([lab_t, [15.35]])
    c2 = np.concatenate([lab_c, np.array(["S"])])
    o = np.argsort(t2)
    c = D.count(t2[o], t2[o], c2[o], 25.0)
    check("two labelled beats 0.35 s apart: an early beat", c["early"] == 1 and c["false_pair"] == 0, str(c))
    ends = ends_of(clean)
    h = D.holdable(N.notch_windows(clean, FS, tpl, ends), ends)
    check("clean sinus rhythm: every span hold-able", h["spans"] > 30 and h["held"] == h["spans"], dict(h))

    print("\nKnown limit (reported, not judged)\n")
    v = vf(120, 1.0)
    sp = np.zeros_like(v)
    sp[(np.arange(0.5, 119, 60 / 70) * FS).astype(int)] = 5.0
    al, held = layer(v + sp, tpl)
    print(f"  LIMIT  pacing spikes at 70 bpm during VF: {'held, no alert' if held else 'alert'}. "
          "Pacemakers are outside MUNJI's use; see docs/notch_sign.md.")

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
