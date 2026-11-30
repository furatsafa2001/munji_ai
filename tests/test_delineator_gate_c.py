"""Gate C on synthetic beats and WFDB records, without PhysioNet.

Beat trains with known rates and QRS widths, and records whose QRS are
rectangular pulses read by a stand-in delineator (a threshold), so the checks
are about plumbing: reading QRS runs off a mask, chunked inference, the
baseline, the 30 s decisions and alerts for VT, sinus tachycardia, bundle
branch block and slow VT, scoring through template_wct, and the script end
to end on CUDB- and NSRDB-like records. They say nothing about how well the
delineator works on real ECG.

    python tests/test_delineator_gate_c.py
"""

import contextlib
import importlib.util
import io
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("delineator_gate_c", ROOT / "experiments" / "delineator_gate_c.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

FS = 250
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def train(parts, t0=1.0):
    """[(bpm, seconds, qrs ms)] -> beat times (s) and widths (ms)."""
    t, ts, ws = t0, [], []
    for bpm, sec, w in parts:
        end = t + sec
        while t < end:
            ts.append(t)
            ws.append(w)
            t += 60.0 / bpm
    return np.array(ts), np.array(ws, float), t + 1.0


def alerts_for(parts):
    t, w, dur = train(parts)
    base, _, _ = G.baseline(t, w, [])
    dec = G.decisions(t, w, base, dur, G.POS_STEP, 100.0)
    return {name: G.config_alerts(dec, c, G.POS_STEP) for name, c in G.CONFIGS}, base


def pulses(times, widths, sec):
    """Rectangular QRS of the given widths, and a stand-in delineator."""
    x = np.zeros(int(sec * FS))
    for c, w in zip(times, widths):
        h = w / 2000.0
        x[int(round((c - h) * FS)):int(round((c + h) * FS))] = 1.0
    return x


def threshold(y):
    y = np.asarray(y)
    return np.where(y > 0.5 * max(float(y.max()), 1e-9), 2, 0).astype(np.int8)


def main() -> int:
    from munji_ai.data.delineation import qrs_bounds
    print("pieces")
    rng = np.random.default_rng(0)
    same = True
    for _ in range(20):
        m = np.repeat(rng.integers(0, 4, 60), rng.integers(1, 30, 60))
        a, b = G.qrs_spans(m, FS), qrs_bounds(m, FS)
        same &= np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    check("qrs_spans reads the same QRS as delineation.qrs_bounds", same)

    x = (np.sin(np.arange(60 * FS) / 37.0) > 0.7).astype(float)
    check("chunked inference equals whole-record inference (local stand-in)",
          np.array_equal(G.predict_chunked(threshold, x, FS, 7.0, 1.0), threshold(x)))

    t, w, _ = train([(150, 10, 200), (75, 40, 90)])
    base, when, n = G.baseline(t, w, [])
    check("baseline skips fast beats", base == 90.0 and n == 30, f"{base}, {n}")
    t, w, _ = train([(75, 15, 200), (75, 40, 90)])
    base, _, _ = G.baseline(t, w, [(0.0, 16.0)])
    check("baseline skips a blocked stretch (a ventricular rhythm label)", base == 90.0, str(base))
    t, w, _ = train([(75, 6, 90)])
    check("no baseline from fewer than 10 resting beats", np.isnan(G.baseline(t, w, [])[0]))

    print("rules")
    al, base = alerts_for([(75, 120, 90), (150, 60, 150), (75, 60, 90)])
    a = al[G.PRIMARY]
    check("sustained VT at 150 bpm, 60 ms wider: one alert, about 30 s in", a.size == 1 and 145 <= a[0] <= 160,
          str(a))
    al, _ = alerts_for([(75, 120, 90), (140, 90, 92), (75, 60, 90)])
    check("sinus tachycardia at 140, same width: no alert from the change", al[G.PRIMARY].size == 0
          and al["change, over 100 bpm"].size == 0)
    al, _ = alerts_for([(75, 120, 140), (130, 90, 140), (75, 60, 140)])
    check("BBB with a fast rhythm: width 120 ms alerts, the change does not",
          al["width 120 ms, over 120 bpm"].size == 1 and al[G.PRIMARY].size == 0)
    al, _ = alerts_for([(75, 120, 90), (110, 90, 150), (75, 60, 90)])
    check("slow VT at 110: only the 100 bpm variant alerts", al["change, over 100 bpm"].size == 1
          and al[G.PRIMARY].size == 0)
    al, _ = alerts_for([(75, 120, 90), (150, 10, 150), (75, 60, 90)])
    check("VT for 10 s: no alert", all(v.size == 0 for v in al.values()))
    # as the template rule and the rate engine: the trimmed mean lets the 30 s hold a few slower beats
    al, _ = alerts_for([(75, 120, 90), (150, 20, 150), (75, 60, 90)])
    check("VT for 20 s at 150 in 30 s: alerts, as the template rule would (scored as VT under 30 s)",
          al[G.PRIMARY].size == 1)
    al, _ = alerts_for([(75, 60, 90), (150, 50, 150), (75, 70, 90), (150, 50, 150), (75, 40, 90)])
    check("two episodes apart: two alerts (re-armed)", al[G.PRIMARY].size == 2, str(al[G.PRIMARY]))

    print("one record")
    from munji_ai.data.loader import Record
    tt, ww, dur = train([(75, 120, 90), (150, 60, 160), (75, 90, 90)])
    rec = Record(dataset="cudb", name="cu99", patient="cudb:cu99", signal=pulses(tt, ww, dur), fs=FS,
                 beat_samples=np.zeros(0, np.int64), beat_symbols=np.zeros(0, "<U2"),
                 rhythm_starts=np.array([0, int(121 * FS), int(181 * FS)]),
                 rhythm_labels=np.array(["(N", "(VT", "(N"], dtype=object))
    r = G.process(rec, threshold, negative=False, step=G.POS_STEP)
    check("beats found and the baseline is the resting width", abs(r["n_beats"] - tt.size) <= 1
          and abs(r["baseline"] - 90) <= 8, f"{r['n_beats']}/{tt.size}, {r['baseline']}")
    ep = r["episodes"][0] if r["episodes"] else {}
    check("one VT episode of 60 s, change about +70, baseline learnt before it", len(r["episodes"]) == 1
          and abs(ep["dur"] - 60) < 1 and abs(ep["change"] - 70) <= 8 and ep["baseline"] == "before", str(ep))
    sc = G.T.score([r], G.PRIMARY)
    check("scored as the template rule: 1 of 1 caught, no false alert", sc["long"] == [1, 1]
          and not sc["false"], f"{sc['long']}, {dict(sc['false'])}")

    print("end to end")
    import wfdb
    from munji_ai.data.loader import _patient_id
    from munji_ai.data.registry import get
    from munji_ai.data.splits import assign

    def free(ds, names):
        return next(n for n in names if assign(_patient_id(get(ds), n)) != "test")
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td)
        cu = free("cudb", [f"cu{k:02d}" for k in range(50, 99)])
        ns = free("nsrdb", [str(k) for k in range(90000, 90100)])
        (raw / "cudb").mkdir()
        (raw / "nsrdb").mkdir()
        x = pulses(tt, ww, dur)
        wfdb.wrsamp(cu, fs=250, units=["mV"], sig_name=["ECG"], p_signal=x[:, None], fmt=["16"],
                    write_dir=str(raw / "cudb"))
        wfdb.wrann(cu, "atr", np.array([0, int(121 * 250), int(181 * 250)]), ["+", "+", "+"],
                   aux_note=["(N", "(VT", "(N"], write_dir=str(raw / "cudb"))
        tn, wn, dn = train([(70, 300, 90), (115, 120, 92), (70, 120, 90)])
        y = pulses(tn, wn, dn)
        n128 = int(dn * 128)
        y128 = np.interp(np.arange(n128) / 128.0, np.arange(y.size) / 250.0, y)
        wfdb.wrsamp(ns, fs=128, units=["mV"], sig_name=["ECG1"], p_signal=y128[:, None], fmt=["16"],
                    write_dir=str(raw / "nsrdb"))
        wfdb.wrann(ns, "atr", np.round(tn * 128).astype(int), ["N"] * tn.size, write_dir=str(raw / "nsrdb"))

        import torch
        from munji_ai.models import delineator as Dm
        ck = raw / "delineator.pt"
        torch.save({"state_dict": Dm.build().state_dict(), "epoch": 0, "trained_on": "nothing"}, ck)
        args = ["--checkpoint", str(ck), "--raw", str(raw), "--positives", "cudb", "--negatives", "nsrdb"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = G.main(args)
        check("runs with an untrained model and gives a verdict", rc in (0, 1, 2) and "GATE C" in out.getvalue(),
              f"rc {rc}")
        real = Dm.predict_long
        Dm.predict_long = lambda model, y, **kw: threshold(y)
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = G.main(args)
        finally:
            Dm.predict_long = real
        text = out.getvalue()
        line = next((ln for ln in text.splitlines() if ln.startswith("1   " + G.PRIMARY)), "")
        check("the stand-in catches the VT and gives no false alert on sinus tachycardia",
              "1/1" in line and line.rstrip().endswith("0.00"), line)
        check("one episode is not more than 8: FAIL, with the episode-count note", rc == 2
              and "NOTE" in text and "PRIMARY  ->  FAIL" in text, f"rc {rc}")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
