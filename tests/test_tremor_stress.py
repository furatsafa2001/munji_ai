"""The tremor stress test's pieces, on synthetic signals (no data needed).

    python tests/test_tremor_stress.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import tremor_stress as TS  # noqa: E402

from munji_ai.data import tremor_bank as TB  # noqa: E402

from munji_ai import config as C  # noqa: E402

ok = True
FS = TS.FS


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def sine(hz, sec, fs=FS, amp=1.0, phase=0.0):
    t = np.arange(int(sec * fs)) / fs
    return amp * np.sin(2 * np.pi * hz * t + phase)


def main() -> int:
    rng = np.random.default_rng(0)

    print("Reading tremordb (text files, a table in the header)\n")
    import tempfile
    hea_text = """rofh 6 100
g2rof.rit format? gain? ...
s6rof.let format? gain?
s12rof.let format? gain?
#-----------------------------------------------------------
# SUBJ   FILE      RANGE VELOCITY LASER  RATE SAMPLES
# g1
# g2     g2rof.rit 2.0   m/s      0-1    100  6000
# s6     s6rof.let 1.0   m/s      0-1    100  5000
# s7     s7rof.rit 0.5   mm/s     0-0.2  100  4000
# s12    s12rof.let 2.0   m/s      0-1    100  6000
# RATE: sampling rate in Hz
"""
    rows = TB.header_rows(hea_text)
    check("the header's table: file, rate and samples; empty rows skipped",
          rows == [("g2rof.rit", 100.0, 6000), ("s6rof.let", 100.0, 5000), ("s7rof.rit", 100.0, 4000),
                   ("s12rof.let", 100.0, 6000)], str(rows))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "tremordb" / "rofh"
        d.mkdir(parents=True)
        (d / "rofh.hea").write_text(hea_text)
        tt = np.arange(6000) / 100.0
        (d / "g2rof.rit").write_text("\n".join(f"{v:.3f}" for v in 0.2 * np.sin(2 * np.pi * 5 * tt)) + "\n")
        (d / "s6rof.let").write_text("\n".join(f"  {v:.7e}" for v in 0.1 * np.sin(2 * np.pi * 2 * tt[:5000])))
        (d / "s7rof.rit").write_text("\n".join(f"{v:.3f}" for v in np.sin(tt[:3999])))       # one short
        (d / "s12rof.let").write_text("\n".join(f"{v:.3f}" for v in np.sin(2 * np.pi * 5 * tt)))
        got = {r["name"]: r for r in TB.load_tremor(Path(td) / "tremordb")}
    check("both number styles read; resampled to 250 Hz", got["g2rof.rit"]["sec"] == 60.0
          and abs(got["g2rof.rit"]["peak_hz"] - 5.0) < 0.3, str({k: v.get("sec") for k, v in got.items()}))
    check("a recording outside 4 to 9 Hz is listed, not kept",
          not got["s6rof.let"]["kept"] and got["g2rof.rit"]["kept"])
    check("a file shorter than the header says is listed as an error",
          "error" in got["s7rof.rit"] and not got["s7rof.rit"]["kept"], got["s7rof.rit"].get("error", ""))
    check("low-amplitude subjects (9-16) are left out", "s12rof.let" not in got)
    check("tremordb names: DBS off, medication off; subject and side",
          [bool(TB.OFF_RE.match(n)) for n in ("g2rof.rit", "s6r15of.let", "v4r60of.rit", "g2ren.rit",
                                              "s6ref.let", "s7ron.rit")] == [True] * 3 + [False] * 3
          and TB.OFF_RE.match("s6r15of.let").group(2) == "6")

    print("\nTremor frequency and bands\n")
    x = sine(5.0, 60) + 0.2 * rng.normal(size=60 * FS)
    check("main frequency of a 5 Hz tremor", abs(TB.peak_hz(x, FS) - 5.0) < 0.3, f"{TB.peak_hz(x, FS):.2f}")
    for f in (1.5, 2.0):
        z = TB.unit_tremor(x, f)
        check(f"played {f}x faster: {5 * f:.1f} Hz, unit SD", abs(TB.peak_hz(z, FS) - 5 * f) < 0.4
              and abs(z.std() - 1) < 1e-6, f"{TB.peak_hz(z, FS):.2f} Hz")
    check("the bands cover 4 to 12 Hz", [round(TB.PD_RANGE_HZ[0] * f) for f in TB.BANDS.values()][0] == 4
          and max(TB.BANDS.values()) * 6 == 12)

    print("\nThe tremor track and the artifact\n")
    pieces = [TB.unit_tremor(sine(hz, 60, phase=p) + 0.1 * rng.normal(size=60 * FS), 1.0)
              for hz, p in ((4.5, 0.0), (5.0, 1.0), (5.5, 2.0))]
    n = 10 * 60 * FS
    tr = TB.tremor_track(pieces, n, np.random.default_rng(1))
    check("track: the length asked for, finite", len(tr) == n and np.isfinite(tr).all())
    check("... its main frequency stays in the pieces' range", 4.3 <= TB.peak_hz(tr, FS) <= 5.7,
          f"{TB.peak_hz(tr, FS):.2f} Hz")
    jump = np.max(np.abs(np.diff(tr)))
    check("... no step at the joins (cross-faded)", jump < 5 * np.max(np.abs(np.diff(pieces[0]))), f"{jump:.3f}")
    check("... the same seed gives the same track",
          np.array_equal(tr, TB.tremor_track(pieces, n, np.random.default_rng(1))))
    noise = rng.normal(size=n)
    b = TB.bursts(noise, tr)
    check("muscle bursts: off where the tremor is negative, on where positive",
          np.all(b[tr <= 0] == 0) and np.mean(b[tr > 0] != 0) > 0.99)
    for kind in TB.KINDS:
        a = TB.artifact(kind, tr, noise, np.random.default_rng(2))
        check(f"{kind}: zero mean, unit RMS, after the app's filter", abs(a.mean()) < 1e-9 and abs(TB.rms(a) - 1) < 1e-6)
    m = TB.artifact("motion", tr, noise, np.random.default_rng(2))
    check("motion keeps the tremor frequency", 4.3 <= TB.peak_hz(m, FS) <= 5.7)
    bb = TB.artifact("bursts", tr, noise, np.random.default_rng(2))
    env = np.abs(bb)
    from scipy.signal import welch
    f, p = welch(env - env.mean(), fs=FS, nperseg=4 * FS)
    sel = (f >= 1) & (f <= 20)
    check("bursts come once per tremor cycle (their envelope beats at the tremor frequency)",
          4.3 <= f[sel][np.argmax(p[sel])] <= 5.7, f"{f[sel][np.argmax(p[sel])]:.2f} Hz")

    print("\nSignal-to-noise ratio\n")
    clean = sine(1.2, 600) * 0.8 + rng.normal(size=600 * FS) * 0.1
    for snr in TS.SNRS:
        a = TS.at_snr(clean, m[:len(clean)], snr)
        got = 20 * np.log10(TB.rms(clean) / TB.rms(a))
        check(f"scaled to {snr:.0f} dB (clean, steady signal)", abs(got - snr) < 0.1, f"{got:.3f}")
    noisy = clean.copy()
    noisy[100 * FS:160 * FS] += rng.normal(size=60 * FS) * 30.0              # a minute of large noise
    lvl = TS.ecg_level(noisy)
    check("the typical level ignores a minute of large noise in the record",
          abs(lvl - TS.ecg_level(clean)) / TS.ecg_level(clean) < 0.05 and TB.rms(noisy) > 5 * lvl,
          f"record RMS {TB.rms(noisy) / lvl:.1f}x the level")
    ws = TS.window_snr(noisy, TS.at_snr(noisy, m[:len(noisy)], 24.0))
    outside = np.r_[ws[:100 * FS // TS.QWIN], ws[160 * FS // TS.QWIN:]]
    check("... so the windows outside it sit at the level asked for (24 dB)",
          abs(np.median(outside) - 24.0) < 1.0, f"median {np.median(outside):.2f} dB")
    w = TS.window_snr(clean, TS.at_snr(clean, m[:len(clean)], 6.0))
    check("each 5 s window's own SNR, centred on the level asked for",
          len(w) == len(clean) // TS.QWIN and abs(np.median(w) - 6.0) < 1.0, f"median {np.median(w):.2f}")

    print("\nThe decision layer, driven as the app drives it\n")
    st = np.arange(1, 41) * 2.5
    sp = np.where((st >= 50) & (st < 65), 0.9, 0.1)
    al = TS.drive(st, sp, [])
    check("ShockableNet over threshold in 6 windows in a row: one VF/VT alert", [g for _, g in al] == ["VF/VT"], str(al))
    sp = np.where((st >= 50) & (st < 57.5), 0.9, 0.1)
    check("3 windows only: no alert", TS.drive(st, sp, []) == [])
    beats = [(i * 0.5, True, True) for i in range(1, 160)]                      # 120 bpm, unlike, 80 s
    t_b, u_b, p_b = (np.array(v) for v in zip(*beats))
    p5 = np.ones(len(np.arange(0, 100 * FS, TS.QWIN)))
    bw = TS.beat_windows(100 * FS, t_b, u_b.astype(bool), p_b.astype(bool), p5)
    check("beat windows: 20 s every 10 s, each with its beats", [w[0] for w in bw][:3] == [20.0, 30.0, 40.0]
          and len(bw[0][1]) == 40 and all(w[2] for w in bw), f"{len(bw[0][1])} beats")
    al = TS.drive([], [], bw)
    check("unlike beats at 120 bpm held 30 s: one WCT alert", [g for _, g in al] == ["WCT"], str(al))
    p5_bad = p5.copy()
    p5_bad[4:10] = 0.2                                                           # 20 to 50 s rejected
    al = TS.drive([], [], TS.beat_windows(100 * FS, t_b, u_b.astype(bool), p_b.astype(bool), p5_bad))
    check("the gate rejects the middle of the run: no 30 s of usable beats, no alert", al == [], str(al))
    al = TS.drive([], [], TS.beat_windows(100 * FS, t_b, u_b.astype(bool), np.zeros(len(t_b), bool), p5))
    check("beats of impossible size: no alert", al == [], str(al))

    t_b2 = np.arange(1, 160) * 0.8                                               # 75 bpm, alike
    sb = TS.window_beats(st, t_b2, np.zeros(len(t_b2), bool), np.ones(len(t_b2), bool))
    check("each ShockableNet window carries the beats inside it", len(sb) == len(st)
          and all(all(w - 5 < b[0] <= w for b in bs) for w, bs in zip(st, sb)) and len(sb[3]) == 6, str(len(sb[3])))
    sp = np.where(st >= 30, 0.9, 0.1)
    al = TS.drive(st, sp, [], shock_beats=sb, check=True)
    check("check on, ShockableNet positive while own beats keep coming: held, no alert",
          al == [] and TS.drive.held == 1, f"{al}, held {TS.drive.held}")
    al = TS.drive(st, sp, [], shock_beats=sb)
    check("as the app runs now (check off after bar S failed): the alert", [g for _, g in al] == ["VF/VT"]
          and not C.OWN_BEAT_CHECK)
    al = TS.drive(st, sp, [])
    check("the same without beats sent (check off): the alert", [g for _, g in al] == ["VF/VT"])

    check("why an alert was not held, from its evidence",
          [TS.why_not_held(e) for e in ({"own_beats": 1}, {"own_beats": 9, "own_max_gap": 3.4, "own_bpm": 80},
                                         {"own_beats": 30, "own_max_gap": 0.5, "own_bpm": 160},
                                         {"own_beats": 20},
                                         {"own_beats": 20, "own_max_gap": 1.0, "own_min_rr": 0.8,
                                          "own_share": 0.4})] == list(TS.WHY))
    check("... an interval of 0.4 s or less is 150 bpm or more, whatever the mean",
          TS.why_not_held({"own_beats": 20, "own_max_gap": 1.0, "own_bpm": 90, "own_min_rr": 0.35,
                           "own_share": 0.9}) == TS.WHY[2])
    u = TS.unique_beats([[(1.0, False, True), (2.0, True, True)], [(2.004, True, True), (3.0, False, True)], None])
    check("beats sent with overlapping windows counted once, one sample apart too",
          [b[0] for b in u] == [1.0, 2.0, 3.0], str(u))

    print("\nThe app's path with the notch-sign check (models replaced by stand-ins)\n")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_notch_sign as TN
    from munji_ai.data import template_pairs as TP

    ecg, _ = TN.sinus(120)
    _, wide = TP.templates_from_signal(ecg, FS)
    y = ecg + TN.tremor(len(ecg), 5.0, TN.level(ecg))
    app = object.__new__(TS.App)
    ends = np.arange(5.0, 120.0 + 1e-9, 2.5)
    app.gate_p = lambda x: np.ones(len(x) // TS.QWIN)
    app.shock_p = lambda x: (ends, np.where(ends >= 30, 0.9, 0.1))
    app.beats = lambda x, w: (np.zeros(0), np.zeros(0, bool), np.zeros(0, bool))
    r = app.run(y, wide, own_check=True, source="notch")
    check("tremor on sinus rhythm, ShockableNet positive from 30 s, notch beats sent: held, no alert",
          r["alerts"] == [] and r["held"] == 1 and r["own"] > 100, f"{r['alerts']} held {r['held']} own {r['own']}")
    r = app.run(y, wide, own_check=False, source="notch")
    check("... the same with the check off: the alert", [g for _, g in r["alerts"]] == ["VF/VT"])
    r = app.run(TN.vf(120), wide, own_check=True, source="notch")
    check("VF, the check on: the alert", [g for _, g in r["alerts"]] == ["VF/VT"] and r["held"] == 0)

    print("\nWhich alerts tremor caused\n")
    tre = [(100.0, "VF/VT"), (500.0, "VF/VT"), (130.0, "WCT")]
    cln = [(140.0, "VF/VT"), (100.0, "WCT")]
    check("same kind within 60 s of a clean alert: not tremor's; else tremor's",
          TS.caused(tre, cln) == [(500.0, "VF/VT")], str(TS.caused(tre, cln)))

    print("\nThe bars\n")
    s = TS.empty_stats()
    r = {"sec": 3600.0, "shock_pos": 1, "shock_n": 1440, "beats": 4000, "alerts": [(10.0, "VF/VT")],
         "p5": np.array([0.9, 0.9, 0.2, 0.9, 0.1, 0.9])}
    mine = TS.add_run(s, r, [], np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.2]), np.array([10, 10, 10, -3, -3, -3.0]))
    check("add_run: the alert is tremor's; windows judged only if usable before the tremor",
          mine == [(10.0, "VF/VT")] and s["VF/VT"] == 1 and s["not_judged"] == 1
          and (s["usable"], s["pass50"], s["unusable"], s["reject50"]) == (3, 2, 2, 1), str(s))

    def stats_for(alerts_per_level, hours=140.0, pass_=0.97, rej=0.95):
        st = {}
        for snr, n_al in alerts_per_level.items():
            v = TS.empty_stats()
            v.update(sec=hours * 3600, **{"VF/VT": n_al}, usable=1000, pass50=int(1000 * pass_),
                     unusable=1000, reject50=int(1000 * rej))
            st[("motion", "4-6 Hz", snr)] = v
        return st
    _, g, e = TS.bars(stats_for({24.0: 0, -6.0: 1}), ["motion"], ["4-6 Hz"], [24.0, -6.0])
    check("one alert in 140 h (0.17 per 24 h): bar E passes; gate 97% / 95%: bar G passes", g and e)
    _, g, e = TS.bars(stats_for({24.0: 0, -6.0: 2}), ["motion"], ["4-6 Hz"], [24.0, -6.0])
    check("two alerts in 140 h at one level (0.34 per 24 h): bar E fails", g and not e)
    _, g, e = TS.bars(stats_for({24.0: 0}, rej=0.85), ["motion"], ["4-6 Hz"], [24.0])
    check("the gate rejects 85% of unusable windows: bar G fails", not g and e)
    _, g, e = TS.bars(stats_for({24.0: 0}, pass_=0.94), ["motion"], ["4-6 Hz"], [24.0])
    check("the gate passes 94% of usable windows: bar G fails", not g)
    st = stats_for({24.0: 0})
    st[("motion", "4-6 Hz", 24.0)].update(unusable=0, reject50=0)
    _, g, _ = TS.bars(st, ["motion"], ["4-6 Hz"], [24.0])
    check("no unusable windows at all (a part run): bar G is not passed by default", not g)
    check("bar lines use the gate's targets and the wearable-defibrillator goal",
          TS.GATE_PASS == 0.95 and TS.GATE_CATCH == 0.90 and TS.PER_DAY == 0.29 and TS.USABLE_DB == 3.0
          and C.SHOCKABLE_THRESHOLD == 0.56)

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
