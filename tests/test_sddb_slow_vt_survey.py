"""sddb_slow_vt_survey on synthetic beats and fake WFDB tapes, without PhysioNet.

Checks the plumbing only, not real ECG:
  episodes   runs of V, E and r beats, joined across one other beat while 80% stay
             ventricular; two other beats, a gap over 2 s, bigeminy and
             salvos do not join; rates and lengths land in the right band;
             with joining off, the runs are vt_runs.find_runs' runs
  matcher    a record cut from a tape is found there, at its place, also
             off the sample grid, inverted, with channels swapped, or as a
             second digitisation running 0.4% to 0.8% fast or slow (drift
             measured); 3% off, another tape and a flat tape are not found;
             high r at scattered places is not a line
  whole run  fake SDDB tapes 30 (audited), 31 and 33, fake VFDB 419 and 422
             cut from 30, 420 cut from 33, and 418, which is in the test
             split, and 423 cut from no tape (422 runs 0.7% fast): 418 is
             never opened, 31 (no training record in it) is never read, 423
             is listed as not found, the audited file is used for 30, the slow
             VT episode is found, saved and drawn, and a second run reuses the map

    python tests/test_sddb_slow_vt_survey.py
"""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "experiments"))      # so the --workers processes can import it
spec = importlib.util.spec_from_file_location("sddb_slow_vt_survey", ROOT / "experiments" / "sddb_slow_vt_survey.py")
S = importlib.util.module_from_spec(spec)
sys.modules["sddb_slow_vt_survey"] = S
spec.loader.exec_module(S)

from munji_ai.data.vt_runs import find_runs  # noqa: E402

FS = 250
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ------------------------------------------------------------------ beats only
def seq(parts, t0=1.0):
    """parts: (pattern, bpm, count); the pattern repeats to `count` beats."""
    t, out_t, out_s = t0, [], []
    for pat, bpm, count in parts:
        for i in range(count):
            out_t.append(t)
            out_s.append(pat[i % len(pat)])
            t += 60.0 / bpm
    return np.array(out_t), np.array(out_s)


def gap(t, after, sec):
    t = t.copy()
    t[after + 1:] += sec
    return t


def test_episodes():
    print("episodes")
    t, s = seq([("N", 75, 60),
                ("V", 130, 44), ("N", 130, 1), ("V", 130, 43),   # 40 s at 130, one N inside
                ("N", 75, 30),
                ("V", 170, 43),                                     # 15 s at 170
                ("N", 75, 20), ("V", 110, 3), ("N", 75, 10),        # a triplet
                ("V", 125, 20), ("N", 125, 2), ("V", 125, 20),      # two N: two episodes
                ("N", 75, 10),
                ("VN", 110, 110),                                   # bigeminy, 60 s
                ("N", 75, 10),
                ("VVVN", 130, 80),                                  # salvos, 75% ventricular
                ("N", 75, 10)])
    eps = S.episodes(t, s)
    target = [e for e in eps if S.is_target(e)]
    check("one sustained slow VT episode", len(target) == 1, f"{len(target)}")
    e = target[0]
    check("it is the 130 bpm run with the one N joined",
          e["bridged"] == 1 and e["vent"] == 87 and abs(e["bpm"] - 130) < 0.5, f"{e['bpm']:.1f} bpm")
    check("its length is about 40 s", abs(e["dur"] - 87 * 60 / 130) < 0.01, f"{e['dur']:.1f} s")
    check("its band", (e["rate"] if "rate" in e else S.rate_band(e["bpm"])) == "120-150"
          and S.dur_band(e["dur"]) == "30 s or more")
    fast = [x for x in eps if S.rate_band(x["bpm"]) == "150 or more"]
    check("the 170 bpm run is fast and 10-30 s",
          len(fast) == 1 and S.dur_band(fast[0]["dur"]) == "10-30 s" and fast[0]["beats"] == 43)
    trip = [x for x in eps if x["beats"] == 3]
    check("the triplet at 110 counts", len(trip) == 1 and S.rate_band(trip[0]["bpm"]) == "100-120")
    two = [x for x in eps if abs(x["bpm"] - 125) < 0.5]
    check("two N in a row end an episode", len(two) == 2 and all(x["vent"] == 20 for x in two))
    big = [x for x in eps if abs(x["bpm"] - 110) < 0.5 and x["beats"] > 3]
    check("bigeminy makes no episode", not big)
    sal = [x for x in eps if abs(x["bpm"] - 130) < 0.5 and x is not e]
    check("salvos (75% ventricular) never make a sustained episode",
          sal and all(x["dur"] < S.SUSTAIN for x in sal), f"longest {max(x['dur'] for x in sal):.1f} s")
    check("every episode is 80% ventricular or more", all(x["vent"] / x["beats"] >= 0.8 for x in eps))

    # a gap over 2 s ends a run, inside a run and across a joined beat
    t2, s2 = seq([("N", 75, 10), ("V", 130, 30), ("N", 75, 10)])
    eps2 = S.episodes(gap(t2, 24, 2.5), s2)
    check("a 2.5 s gap splits a run", len(eps2) == 2 and {x["beats"] for x in eps2} == {15})
    t3, s3 = seq([("N", 75, 10), ("V", 130, 15), ("N", 130, 1), ("V", 130, 15), ("N", 75, 10)])
    check("a gap at the joined beat stops the join", len(S.episodes(gap(t3, 25, 2.5), s3)) == 2)
    check("without the gap it joins", len(S.episodes(t3, s3)) == 1)

    # joining off: the same runs as vt_runs.find_runs
    smp = np.round(t * FS).astype(int)
    ref = [(a, b) for a, b, _, _ in find_runs(s, smp, FS, min_beats=3, min_bpm=0.0)]
    got = [(int(smp[x["i0"]]), int(smp[x["i1"]])) for x in S.episodes(t, s, bridge=0)]
    check("joining off gives find_runs' runs", got == ref, f"{len(got)} vs {len(ref)}")

    t4, s4 = seq([("N", 75, 10), ("VrV", 130, 75), ("N", 75, 10)])
    e4 = [x for x in S.episodes(t4, s4) if S.is_target(x)]
    check("r (R-on-T PVC) counts as ventricular", len(e4) == 1 and e4[0]["vent"] == 75 and e4[0]["bridged"] == 0)
    check("hms and back", S.hms(S.sec_of("07:54:33")) == "07:54:33" and S.sec_of(None) is None)
    check("100 is not VT by rate, 150 is fast",
          S.rate_band(100.0) == "100 or less" and S.rate_band(150.0) == "150 or more"
          and S.rate_band(120.0) == "100-120" and S.rate_band(120.5) == "120-150")


# ------------------------------------------------------------------ fake tapes
def pulse(tt, c, w, a):
    return a * np.exp(-0.5 * ((tt - c) / w) ** 2)


def tape(seconds, seed, events=()):
    """Two-channel ECG-like signal, beat times and labels.

    events: (start, seconds, bpm, label): beats in that span come at that rate
    with that label; V beats are drawn wide.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    tt = np.arange(n) / FS
    x = np.zeros((n, 2))
    k = rng.uniform(0.7, 1.3)
    bt, bs, t = [], [], 0.6
    while t < seconds - 1.0:
        ev = next((e for e in events if e[0] <= t < e[0] + e[1]), None)
        if ev:
            rr, lab = 60.0 / ev[2] * rng.uniform(0.99, 1.01), ev[3]
        else:
            rr, lab = rng.uniform(0.70, 0.95), "N"
        bt.append(t)
        bs.append(lab)
        t += rr
    for c, lab in zip(bt, bs):
        lo, hi = max(0, int((c - 0.4) * FS)), min(n, int((c + 0.6) * FS))
        w = tt[lo:hi]
        if lab == "V":
            x[lo:hi, 0] += pulse(w, c, 0.04, 1.4 * k) - pulse(w, c + 0.08, 0.05, 0.6 * k) - pulse(w, c + 0.3, 0.06, 0.4 * k)
            x[lo:hi, 1] += -pulse(w, c, 0.05, 1.0 * k) + pulse(w, c + 0.3, 0.06, 0.3 * k)
        else:
            x[lo:hi, 0] += pulse(w, c, 0.012, 1.0 * k) + pulse(w, c + 0.25, 0.04, 0.3 * k)
            x[lo:hi, 1] += -0.6 * pulse(w, c, 0.014, 1.0 * k) + pulse(w, c + 0.25, 0.05, 0.2 * k)
    x += 0.1 * np.sin(2 * np.pi * 0.2 * tt)[:, None] + rng.normal(0, 0.02, x.shape)
    return x, np.array(bt), np.array(bs)


def stretched(x, start, speed, seconds):
    """A second digitisation of tape x: from `start` s, running at `speed`."""
    tt = start + speed * np.arange(int(seconds * FS)) / FS
    src = np.arange(len(x)) / FS
    return np.stack([np.interp(tt, src, x[:, c]) for c in range(x.shape[1])], axis=1)


def test_matcher():
    print("matcher")
    a, _, _ = tape(1800, 1)
    b, _, _ = tape(1800, 2)
    off = 797 * FS + 3                                   # off the 50 Hz grid
    ex = a[off:off + 600 * FS, 0]
    sn = S.snippets(S.prep(ex, FS))
    m = int(S.SNIP_SEC * S.MAP_FS)

    def chans(x):
        out = []
        for c in range(x.shape[1]):
            y = S.prep(x[:, c], FS).astype(np.float64)
            out.append((y, S.window_norms(y, m)))
        return out

    def fit(x, snips):
        return S.line_fit(S.hits_in(chans(x), snips))

    check("15 stretches, 5 s each", len(sn) == 15 and all(len(st) == m for _, st in sn))
    fa = fit(a, sn)
    check("found in its own tape: every stretch on the line", fa["n"] == 15, f"{fa['n']}")
    check("at its place", abs(fa["start"] - off / FS) < 0.05, f"{fa['start']:.3f} vs {off / FS:.3f}")
    check("drift of an exact cut is 0", abs(fa["drift_pct"]) < 0.01, f"{fa['drift_pct']:.4f}%")
    worst = 15
    for d in range(5):
        sd = S.snippets(S.prep(a[797 * FS + d: 797 * FS + d + 600 * FS, 0], FS))
        worst = min(worst, fit(a[:, :1], sd)["n"])
    check("a cut on any sample: still every stretch", worst == 15, f"{worst}")
    fb = fit(b, sn)
    check("another tape: far under the bar", fb["n"] <= S.AMBIG_MAX, f"{fb['n']}")
    sw = np.stack([a[:, 1], -a[:, 0]], axis=1)
    fs_ = fit(sw, sn)
    check("found with channels swapped and inverted", fs_["n"] == 15 and abs(fs_["start"] - off / FS) < 0.05)
    flat = np.zeros_like(a)
    flat[: 60 * FS] = a[: 60 * FS]
    check("a mostly flat tape does not match", fit(flat, sn)["n"] < S.LINE_MIN)
    for speed in (1.004, 1.008, 0.992):
        dz = stretched(a, 500.0, speed, 600)
        fz = fit(a, S.snippets(S.prep(dz[:, 0], FS)))
        check(f"a second digitisation {100 * (speed - 1):+.1f}% fast is found, drift measured",
              fz["n"] >= 12 and abs(fz["start"] - 500.0) < 0.5 and abs(fz["drift_pct"] - 100 * (speed - 1)) < 0.05,
              f"{fz['n']}/15 at {fz.get('start', 0):.2f} s, {fz.get('drift_pct', 0):+.3f}%")
    dz = stretched(a, 500.0, 1.03, 600)
    check("3% off is past the 2% allowed", fit(a, S.snippets(S.prep(dz[:, 0], FS)))["n"] < S.LINE_MIN)
    scattered = [{"pos": p, "hits": [[p + 100.0 + 50.0 * i, 0.99, 0]]} for i, p in enumerate(range(30, 600, 40))]
    check("high r at scattered places is not a line", S.line_fit(scattered)["n"] <= 2)
    on = [{"pos": p, "hits": [[5000.0 + 1.005 * p + (0.3 if i % 2 else -0.3), 0.6, 0],
                              [90000.0 - p, 0.95, 1]]} for i, p in enumerate(range(30, 600, 40))]
    fo = S.line_fit(on)
    check("a line wins over higher r off it", fo["n"] == 15 and abs(fo["drift_pct"] - 0.5) < 0.05,
          f"{fo['n']} {fo.get('drift_pct', 0):.3f}%")
    pos = [60.0, 180.0, 300.0, 420.0, 540.0]
    check("drift: a tape 1% faster reads +1%",
          abs(S.drift_pct(pos, [1000 + 1.01 * p for p in pos]) - 1.0) < 1e-9
          and abs(S.drift_pct(pos, [1000 + p for p in pos])) < 1e-9 and S.drift_pct([60.0], [1.0]) == 0.0)


# ------------------------------------------------------------------ whole run
def write(d, name, x, ann=None):
    import wfdb

    d.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(name, fs=FS, units=["mV", "mV"], sig_name=["ECG1", "ECG2"], p_signal=x,
                fmt=["16", "16"], write_dir=str(d))
    for ext, (smp, sym, aux) in (ann or {}).items():
        o = np.argsort(smp, kind="stable")
        wfdb.wrann(name, ext, np.asarray(smp)[o], symbol=list(np.asarray(sym)[o]),
                   aux_note=list(np.asarray(aux, dtype=object)[o]), fs=FS, write_dir=str(d))


def beats_ann(bt, bs, extra=()):
    smp = list(np.round(bt * FS).astype(int))
    sym, aux = list(bs), [""] * len(bs)
    for s, y, a in extra:
        smp.append(s)
        sym.append(y)
        aux.append(a)
    return smp, sym, aux


def test_whole_run():
    print("whole run")
    import wfdb

    vt = (1080.0, 40.0, 130.0, "V")                      # 18:00, 40 s at 130
    x30, bt30, bs30 = tape(1800, 30, [vt])
    vi = np.flatnonzero(bs30 == "V")
    bs30_atr = bs30.copy()
    bs30_atr[vi[len(vi) // 2]] = "N"                     # one mislabelled beat inside
    first = int(round(bt30[vi[0]] * FS))
    mid = int(round(bt30[vi[len(vi) // 2]] * FS))
    atr = beats_ann(bt30, bs30_atr, [(first - 1, "+", "(VT"), (mid + 2, "~", "")])
    ari = beats_ann(bt30, np.where(bs30 == "V", "N", bs30))   # the unaudited file missed the VT
    x31, bt31, bs31 = tape(1200, 31, [(600.0, 40.0, 130.0, "V")])
    x33, bt33, bs33 = tape(1800, 33, [(900.0, 20.0, 170.0, "V"), (1300.0, 2.0, 110.0, "V")])

    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw"
        write(raw / "sddb", "30", x30, {"atr": atr, "ari": ari})
        write(raw / "sddb", "31", x31, {"ari": beats_ann(bt31, bs31)})
        write(raw / "sddb", "33", x33, {"ari": beats_ann(bt33, bs33)})
        write(raw / "vfdb", "419", x30[300 * FS + 7: 900 * FS])
        write(raw / "vfdb", "422", stretched(x30, 1200.0, 1.007, 500))   # digitised again, 0.7% fast
        write(raw / "vfdb", "420", x33[100 * FS: 700 * FS])
        write(raw / "vfdb", "423", tape(600, 423)[0])            # from no tape here
        (raw / "vfdb" / "418.hea").write_text("418 2 250 1000\n418.dat 16 200 16 0 0 0 0 ECG1\n"
                                              "418.dat 16 200 16 0 0 0 0 ECG2\n")   # no .dat: opening it fails
        check("the fake VFDB splits are the real ones",
              S.vfdb_split("418") == "test" and all(S.vfdb_split(v) != "test" for v in ("419", "420", "422", "423")))

        opened, beats_read = [], []
        real = {f: getattr(wfdb, f) for f in ("rdrecord", "rdheader", "rdann")}

        def spy(f):
            def inner(name, *a, **k):
                opened.append(str(name))
                return real[f](name, *a, **k)
            return inner

        for f in real:
            setattr(wfdb, f, spy(f))
        real_read = S.read_beats

        def read_spy(stem, name):
            beats_read.append(name)
            return real_read(stem, name)

        S.read_beats = read_spy
        args = ["--raw", str(raw), "--map-file", str(Path(td) / "map.json"), "--workers", "1",
                "--episodes-file", str(Path(td) / "ep.json"), "--plot", "--out", str(Path(td) / "p.pdf")]
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = S.main(args)
            out = buf.getvalue()
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = S.main(args[:-3])
            out2 = buf2.getvalue()
        finally:
            for f, fn in real.items():
                setattr(wfdb, f, fn)
            S.read_beats = real_read

        if rc != 0:
            print(out)
        check("runs", rc == 0 and rc2 == 0)
        check("the test record 418 is never opened", not any("418" in p for p in opened))
        mp = json.loads((Path(td) / "map.json").read_text())
        check("419 and 422 are found in tape 30, 420 in 33",
              mp["vfdb"]["419"]["sddb"] == "30" and mp["vfdb"]["422"]["sddb"] == "30"
              and mp["vfdb"]["420"]["sddb"] == "33")
        check("419 found at its place", abs(mp["vfdb"]["419"]["start"] - (300 + 7 / FS)) < 0.05,
              f"{mp['vfdb']['419']['start']:.3f}")
        check("tape 31 is skipped and its beats never read",
              mp["sddb"]["31"]["vfdb"] == [] and "31" not in beats_read)
        check("one patient in two VFDB records is noted", "VFDB 419 and 422 all come from SDDB 30" in out)
        r423 = mp["vfdb"]["423"]
        check("423 is not found, and listed so", r423["sddb"] is None and r423["n"] < S.LINE_MIN
              and "\n  423   train  -" in out)
        check("every stretch's best places in every tape are kept",
              mp["version"] == 3 and set(mp["hits"]) == {"419", "420", "422", "423"}
              and all(len(mp["hits"][v][s]) == 15 for v in mp["hits"] for s in ("30", "31", "33")))
        r419, r422 = mp["vfdb"]["419"], mp["vfdb"]["422"]
        check("419: every stretch on the line, no drift, VF onset counted from its start",
              r419["n"] == 15 and abs(r419["drift_pct"]) < 0.02 and r419["resid"] < 0.1
              and abs(r419["vf_min"] - (S.sec_of("07:54:33") - r419["start"]) / 60) < 1e-6,
              f"{r419['n']} {r419['drift_pct']:.4f}% {r419['resid']:.3f} s")
        check("422, digitised again 0.7% fast: found, drift +0.7%",
              r422["sddb"] == "30" and abs(r422["drift_pct"] - 0.7) < 0.05 and abs(r422["start"] - 1200) < 0.5,
              f"{r422['n']} {r422['drift_pct']:.3f}% from {r422['start']:.2f} s")
        ep = json.loads((Path(td) / "ep.json").read_text())["episodes"]
        check("one sustained slow VT episode, from the audited file",
              len(ep) == 1 and ep[0]["record"] == "30" and ep[0]["ann"] == "atr", f"{len(ep)}")
        if ep:
            e = ep[0]
            check("at 18:00, about 40 s, 130 bpm, one beat joined",
                  abs(e["start"] - bt30[vi[0]]) < 0.01 and 38 <= e["dur"] <= 41
                  and abs(e["bpm"] - 130) < 3 and e["bridged"] == 1,
                  f"{S.hms(e['start'])} {e['dur']:.1f} s {e['bpm']:.1f} bpm {e['bridged']} joined")
        check("the non-beat marks do not cut it (+ and ~ inside)", len(ep) == 1 and ep[0]["beats"] > 80)
        check("tape 33 is read from its unaudited file", "33  (vfdb 420)  ari unaudited" in out)
        check("the 170 bpm run is in the fast row", "150 or more" in out and "1 (1)" in out)
        check("the rhythm mark is listed", "(VT:1" in out)
        pdf = Path(td) / "p.pdf"
        check("one page drawn", pdf.exists() and pdf.stat().st_size > 1000 and "1 pages" in out)
        check("the second run reuses the map", "matching" in out and "matching" not in out2)
        par = ["--raw", str(raw), "--map-file", str(Path(td) / "map2.json"), "--workers", "2", "--remap",
               "--episodes-file", str(Path(td) / "ep2.json")]
        with contextlib.redirect_stdout(io.StringIO()):
            rc3 = S.main(par)
        same = rc3 == 0 and json.loads((Path(td) / "map2.json").read_text()) == mp
        check("two workers give the same map", same)


def main() -> int:
    test_episodes()
    test_matcher()
    test_whole_run()
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
