"""The pacemaker test's pieces (experiments/pacemaker_test.py), no models needed.

    python tests/test_pacemaker_test.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pacemaker_test as P  # noqa: E402

ok = True
FS = 250


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def paced_ecg(sec: float, bpm: float = 70.0, seed: int = 1):
    """Wide paced complexes, each after a one-sample pacing spike."""
    import test_notch_sign as TN

    x, t = TN.sinus(sec, bpm=bpm, wide=True, seed=seed)
    for b in t:
        k = int((b - 0.04) * FS)
        if 0 <= k < len(x):
            x[k] += 2.0
    return x, t


class StandIn:
    """The app's three models replaced: gate always usable, ShockableNet
    positive in the given seconds, comparator calling every beat alike."""

    def __init__(self, positive=()):
        self.positive = positive
        self.device = "cpu"

    def gate_p(self, x):
        return np.ones(len(x) // (5 * FS))

    def shock_p(self, x):
        win, stride = 5 * FS, int(2.5 * FS)
        ends = (np.arange(0, len(x) - win + 1, stride) + win) / FS
        p = np.array([0.9 if any(a <= e <= b for a, b in self.positive) else 0.1 for e in ends])
        return ends, p

    def beats(self, x, wide):
        from munji_ai.data import template_pairs as TP

        p = TP.detect_all(x, FS) / FS
        return p, np.zeros(len(p), bool), np.ones(len(p), bool)


def main() -> int:
    print("Small parts\n")
    check("EC13: within 10% or 5 bpm", P.ec13_ok(64, 60) and P.ec13_ok(160, 146) and not P.ec13_ok(120, 60)
          and not P.ec13_ok(float("nan"), 60))
    t = np.arange(0.4, 300, 0.8)
    sym = np.array(["/" if x < 120 else "N" for x in t])
    tags = P.minute_tags(t, sym, 6)
    check("minutes: 2 paced, 3 unpaced, the last too short to say", list(tags) == [2, 2, 0, 0, 0, -1], str(tags))
    vs = np.array(["N"] * 20 + ["V"] * 4 + ["N"] * 20 + ["V"] * 2)
    vt = np.r_[np.arange(20) * 0.8, 16 + np.arange(4) * 0.5, 18 + np.arange(20) * 0.8, 34 + np.arange(2) * 0.5]
    ev = P.ventricular_events(vt, vs, [50.0])
    check("events: a run of 4 ventricular beats at 120 bpm and a VF mark; a pair is not one",
          len(ev) == 2 and abs(ev[0][0] - 16) < 1e-9 and ev[1][0] == 50.0, str(ev))
    check("explained within 60 s, not beyond", P.explained(70, ev) and not P.explained(200, ev))
    check("longest run", P.longest_run(np.array([1, 1, 0, 1, 1, 1, 0], bool)) == (3, 6)
          and P.longest_run(np.zeros(3, bool)) is None)
    b = P.p1(np.array([0.95, 0.97, 0.96, 0.94]), np.array([0.96, 0.97]))
    check("P1 passes when the paced mean is within two standard errors below", b["passed"], str(b))
    b = P.p1(np.array([0.70, 0.72, 0.71, 0.69]), np.array([0.96, 0.97]))
    check("P1 fails when it is far below", b["passed"] is False, str(b))
    b = P.p1_binary(np.array([1] * 90 + [0] * 10, bool), np.array([1] * 95 + [0] * 5, bool))
    check("P1 for records: 90% against 95%, n 100: within two standard errors (3%)", b["passed"], str(b))
    fr = P.false_rate_alerts([(100.0, "absence", "critical"), (500.0, "brady", "warning")],
                             [(110.0, "absence", "critical")])
    check("a rate alert the reference also raises within 30 s is not false", fr == [(500.0, "brady", "warning")])

    with tempfile.TemporaryDirectory() as td:
        import wfdb

        raw = Path(td)
        print("\nSDDB, a fake tape: 6 min unpaced, then 6 min paced\n")
        import test_notch_sign as TN

        x1, t1 = TN.sinus(360, bpm=72, seed=3)
        x2, t2 = paced_ecg(360, bpm=70)
        x = np.r_[x1, x2]
        beats = np.r_[t1, t2 + 360]
        sym = ["N"] * len(t1) + ["/"] * len(t2)
        d = raw / "sddb"
        d.mkdir()
        wfdb.wrsamp("32", fs=FS, units=["mV"], sig_name=["ECG"], p_signal=x[:, None], fmt=["16"],
                    adc_gain=[1000.0], baseline=[0], write_dir=str(d))
        wfdb.wrann("32", "atr", (beats * FS).astype(np.int64), sym, write_dir=str(d))
        looks = []
        res = P.part_sddb(StandIn(positive=[(540, 560)]), None, float("nan"), raw, "32", None, looks)
        check("hours by rhythm: 0.1 h paced, 0.1 h unpaced", abs(res["hours"]["paced"] - 0.1) < 0.02
              and abs(res["hours"]["unpaced"] - 0.1) < 0.02, str(res["hours"]))
        check("the patch-on template from the unpaced start", res["template_tag"] == "unpaced", str(res["template_tag"]))
        check("P1 computed on per-minute shares", res["bar_p1"]["passed"] is not None, str(res["bar_p1"]))
        em = [e for e in res["emergencies"] if e["kind"] == "VF/VT"]
        check("a VF/VT alert raised in the paced minutes is tagged paced and not explained",
              len(em) == 1 and em[0]["tag"] == "paced" and not em[0]["explained"], str(res["emergencies"]))
        check("... and pictured", len(looks) == 1 and "paced" in looks[0]["title"])
        lines, verdict = P.judge([res])
        check("bar P2 fails on it", verdict.get("P2 sddb 32") is False and any("FAIL" in ln or "failure" in ln
                                                                                for ln in lines), "\n".join(lines))
        res2 = P.part_sddb(StandIn(), None, float("nan"), raw, "32", [8.0, 12.0], [])
        check("the VFDB excerpt and after are left out", abs(res2["kept_h"] - 8 / 60) < 1e-6
              and res2["hours"]["paced"] < 0.05, str(res2["hours"]))

        print("\nVFDB (PM spans\n")
        v = raw / "vfdb"
        v.mkdir()
        wfdb.wrsamp("602", fs=FS, units=["mV"], sig_name=["ECG"], p_signal=x[:, None], fmt=["16"],
                    adc_gain=[1000.0], baseline=[0], write_dir=str(v))
        marks = [(0, "(N"), (100 * FS, "(PM"), (400 * FS, "(VT"), (420 * FS, "(PM")]
        wfdb.wrann("602", "atr", np.array([m[0] for m in marks]), ["+"] * 4, aux_note=[m[1] for m in marks],
                   write_dir=str(v))
        pm, bad = P.pm_spans(v / "602", FS, 720.0)
        check("(PM spans and the VT between them", pm == [(100.0, 400.0), (420.0, 720.0)] and bad == [(400.0, 420.0)],
              f"{pm} {bad}")

        print("\nPTB-XL, fake records\n")
        p = raw / "ptbxl"
        (p / "records500").mkdir(parents=True)
        rows = ["ecg_id,patient_id,strat_fold,scp_codes,pacemaker,filename_hr"]
        feats = ["ecg_id,RR_Mean_Global"]
        for i in range(1, 7):
            if i <= 3:
                y, _ = paced_ecg(10, bpm=70, seed=i)
                code, pm_ = "{'PACE': 100.0}", "ja"
            else:
                y, _ = TN.sinus(10, bpm=70, seed=i)
                code, pm_ = "{'NORM': 100.0}", ""
            y500 = np.repeat(y, 2)
            wfdb.wrsamp(f"r{i}", fs=500, units=["mV"], sig_name=["V5"], p_signal=y500[:, None], fmt=["16"],
                        adc_gain=[1000.0], baseline=[0], write_dir=str(p / "records500"))
            rows.append(f"{i},{i},{1 if i % 2 else 9},\"{code}\",{pm_},records500/r{i}")
            feats.append(f"{i},{60000 / 70:.1f}")
        (p / "ptbxl_database.csv").write_text("\n".join(rows) + "\n")
        (raw / "ptbxl_plus" / "features").mkdir(parents=True)
        (raw / "ptbxl_plus" / "features" / "12sl_features.csv").write_text("\n".join(feats) + "\n")
        paced, ctrl = P.ptbxl_rows(raw, 0)
        check("3 paced records, 3 unpaced drawn; 12SL's rate read", len(paced) == 3 and len(ctrl) == 3
              and abs(paced[0]["ref_bpm"] - 70) < 0.1, f"{len(paced)} {len(ctrl)}")
        res = P.part_ptbxl(StandIn(), None, float("nan"), raw, 0)
        s = res["summary"]
        check("every record read, P1 computed", res["errors"] == {"paced": 0, "unpaced": 0}
              and res["bar_p1"]["passed"] is not None, str(res["errors"]) + " " + str(res["bar_p1"]))
        check("... the unpaced rate right on all 3", s["unpaced"]["rate_ok"] == 1.0, str(s["unpaced"]))
        print(f"  INFO   synthetic paced beats with a spike: rate right {s['paced']['rate_ok']:.0%}, "
              f"counted twice {s['paced']['double']} of 3 (the real data decides)")
        lines, verdict = P.judge([res])
        check("the summary lines print", any("PTB-XL" in ln for ln in lines), "\n".join(lines))

    print("\n" + ("ALL CHECKS PASSED" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
