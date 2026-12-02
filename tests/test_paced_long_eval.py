"""Long paced records through MUNJI (experiments/paced_long_eval.py), on fake MITDB records.

    python tests/test_paced_long_eval.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import paced_long_eval as E  # noqa: E402

from munji_ai import config as C  # noqa: E402

ok = True
FS_IN = 360


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def paced(sec, fs, bpm=70.0, amp=1.0, seed=0):
    """Wide (paced-like) beats in mV, and their sample indices."""
    n = int(sec * fs)
    tt = np.arange(n) / fs
    x = np.random.default_rng(seed).normal(0, 0.01, n)
    t, idx = 0.6, []
    while t < sec - 0.6:
        idx.append(int(round(t * fs)))
        x += amp * (np.exp(-0.5 * ((tt - t) / 0.025) ** 2) - 0.4 * np.exp(-0.5 * ((tt - t - 0.07) / 0.025) ** 2)
                    + 0.3 * np.exp(-0.5 * ((tt - t - 0.32) / 0.07) ** 2))
        t += 60.0 / bpm
    return x, np.array(idx)


def write_mitdb(raw: Path, name: str, leads, sec=600.0, vt_at=None):
    import wfdb

    x, idx = paced(sec, FS_IN, seed=int(name))
    d = raw / "mitdb"
    d.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(name, fs=FS_IN, units=["mV", "mV"], sig_name=list(leads), p_signal=np.stack([x, 0.5 * x], axis=1),
                fmt=["212", "212"], write_dir=str(d))
    samples, symbols, aux = [0], ["+"], ["(P"]
    samples += idx.tolist()
    symbols += ["/"] * len(idx)
    aux += [""] * len(idx)
    if vt_at is not None:
        samples.append(int(vt_at * FS_IN) + 1)
        symbols.append("+")
        aux.append("(VT")
    order = np.argsort(samples, kind="stable")
    wfdb.wrann(name, "atr", sample=np.asarray(samples)[order], symbol=[symbols[i] for i in order],
               aux_note=[aux[i] for i in order], write_dir=str(d))
    return x, idx


class FakeApp:
    """The app's three models, faked: P(shockable) 0.95 between a and b s, every beat like the template."""

    def __init__(self, a=None, b=None):
        self.a, self.b = a, b

    def gate_p(self, x):
        return np.ones(len(x) // C.window_samples("quality"))

    def shock_p(self, x):
        win, stride = C.window_samples("shockable"), C.stride_samples("shockable")
        t = (np.arange(0, len(x) - win + 1, stride) + win) / C.TARGET_FS
        p = np.zeros(len(t))
        if self.a is not None:
            p[(t >= self.a) & (t <= self.b)] = 0.95
        return t, p

    def beats(self, x, wide):
        t = np.arange(1.0, len(x) / C.TARGET_FS - 1.0, 60.0 / 70.0)
        return t, np.zeros(len(t), bool), np.ones(len(t), bool)


def main() -> int:
    print("Matching beats to labels\n")
    m = E.near(np.array([100, 200, 300]), np.array([90, 238, 500]), 37)
    check("within 150 ms at 250 Hz (37 samples)", m.tolist() == [True, False, False], str(m.tolist()))
    check("nothing to match against", not E.near(np.array([5]), np.array([]), 37).any())
    check("a label before every detection", E.near(np.array([0]), np.array([30, 900]), 37).tolist() == [True])
    check("only the paced records", E.RECORDS == ("102", "104", "107", "217")
          and E.RECORDS == tuple(getattr(C, "MITDB_PACED", E.RECORDS)))

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        write_mitdb(raw, "107", ("MLII", "V1"), vt_at=300.0)
        write_mitdb(raw, "102", ("V5", "V2"))

        print("\nReading a record\n")
        r = E.read_record(raw, "107")
        check("channel 0: MLII in 107", r["lead"] == "MLII")
        check("V5 in 102", E.read_record(raw, "102")["lead"] == "V5")
        check("resampled to 250 Hz", abs(len(r["x"]) - 600 * C.TARGET_FS) <= 2, str(len(r["x"])))
        check("beat labels only (the rhythm marks left out)", set(r["sym"].tolist()) == {"/"}
              and len(r["t"]) == len(r["sym"]) > 600)
        check("a VT rhythm mark is kept as an event", len(r["marks"]) == 1 and abs(r["marks"][0] - 300.0) < 0.01,
              str(r["marks"]))
        try:
            E.read_record(raw, "104")
            check("a missing record says how to download", False)
        except FileNotFoundError as e:
            check("a missing record says how to download", "download mitdb" in str(e))

        print("\nBeats and rate\n")
        lab = np.round(r["t"] * C.TARGET_FS).astype(np.int64)
        b = E.beat_hits(r["x"], r["t"], r["sym"], None)
        d = b["labels"]["/"]
        check("paced beats found", d["found"] / d["n"] > 0.99, f"{d['found']} of {d['n']}")
        check("their QRS size measured", 0.8 < d["qrs_mv"] < 2.0, f"{d['qrs_mv']:.2f} mV")
        check("few detections with no label", b["extra"] / b["minutes"] < 0.5, f"{b['extra']} in {b['minutes']:.0f} min")
        missing = np.zeros(len(r["x"]), bool)
        rw = E.rate_windows(r["x"], lab, missing, None, None)
        check("windows every 2.5 s, rate near 70", rw["windows"] > 200 and abs(np.nanmedian(rw["eng"]) - 70) < 2,
              f"{rw['windows']} windows, {np.nanmedian(rw['eng']):.1f} bpm")
        check("without a gate there is one decision layer", set(rw["alerts"]) == {"off"})
        p5 = np.ones(len(r["x"]) // C.window_samples("quality"))
        on = E.rate_windows(r["x"], lab, missing, None, p5)
        check("a gate that passes everything changes nothing", on["alerts"]["on"] == on["alerts"]["off"]
              and on["held"] == 0)
        x_slow = r["x"].copy()
        drop = (lab > 200 * C.TARGET_FS) & (lab < 260 * C.TARGET_FS)
        for p in lab[drop]:                             # beats missing from the signal: a slow stretch
            x_slow[max(0, p - 40):p + 120] = np.random.default_rng(int(p)).normal(0, 0.01, len(x_slow[max(0, p - 40):p + 120]))
        off = E.rate_windows(x_slow, lab, missing, None, np.zeros_like(p5))
        check("a gate that holds everything sends no rate alert", off["alerts"]["on"] == []
              and off["held"] == off["windows"] and len(off["alerts"]["off"]) > 0,
              f"{len(off['alerts']['off'])} alerts without the gate")
        rp = E.rate_part(r["x"], lab, r["t"], r["sym"], missing, 1.2, None)
        check("every minute of the record tagged paced", rp["minutes"]["paced"] >= 9 and rp["minutes"]["unpaced"] == 0,
              str(rp["minutes"]))
        check("each version runs: size and size05 the same at 1.2 mV", rp["size"] is rp["size05"]
              and rp["now"] is not rp["size"])
        check("paced minutes right (EC13)", np.mean(rp["now"]["ec13"]["paced"]) > 0.95,
              f"{np.mean(rp['now']['ec13']['paced']):.1%}")
        check("false rate alerts per 24 h reported without the gate", "false_24h|off" in rp["now"]
              and "false_24h|on" not in rp["now"])

        print("\nEmergency alerts (the app's path, models faked)\n")
        from munji_ai.data import template_pairs as TP

        _, wide = TP.templates_from_signal(r["x"], C.TARGET_FS, (), TP.TEMPLATE_SEARCH_SEC)
        tag = lambda t: "paced"                                             # noqa: E731
        al = E.alerts_part(FakeApp(), r["x"], wide, r["t"], r["sym"], r["marks"], tag)
        check("no shockable windows: no emergency", al["emergencies"] == [] and al["shock_pos"] == 0)
        al = E.alerts_part(FakeApp(290.0, 320.0), r["x"], wide, r["t"], r["sym"], r["marks"], tag)
        check("VF/VT next to the VT mark: alerted and explained", len(al["emergencies"]) == 1
              and al["unexplained"] == [], str(al["emergencies"]))
        al = E.alerts_part(FakeApp(500.0, 520.0), r["x"], wide, r["t"], r["sym"], r["marks"], tag)
        check("VF/VT far from any ventricular event: unexplained, in paced rhythm",
              len(al["unexplained"]) == 1 and al["unexplained"][0]["tag"] == "paced", str(al["unexplained"]))

        print("\nA whole record, without the models\n")
        rec = E.one_record("107", raw, None, None, float("nan"))
        check("rate, beats and the template, no alerts part", {"rate", "beats", "size_mv"} <= set(rec)
              and "alerts" not in rec and rec["template_tag"] == "paced", str(rec["template_tag"]))
        lines = E.report([rec, {"record": "104", "error": "not here"}])
        check("the report names the record, the lead and the missing one",
              lines[0].startswith("MITDB 107 (MLII)") and any(ln.startswith("MITDB 104: not here") for ln in lines))
        check("the pooled paced figure beside PTB-XL's", "All paced minutes" in lines[-1] and "85.2%" in lines[-1],
              lines[-1])
    check("any other MITDB record is refused (it is in a split)", E.main(["--records", "100"]) == 1)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
