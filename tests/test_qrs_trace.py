"""The detector's trace (qrs_detect.detect_qrs, trace=...) and experiments/missed_beats_why.py.

    python tests/test_qrs_trace.py

The trace must change no beat; each line it names must be the one that stopped the beat, on windows built so
that one line does; and the experiment must run on fake records and change nothing outside --out.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import missed_beats_why as M  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def ecg(sec, times, amps, rng, noise=0.01):
    """Narrow beats in mV at the given times, with an S wave and a T wave, over noise."""
    n = int(round(sec * FS))
    x = rng.normal(0, noise, n)
    k = np.arange(-int(0.2 * FS), int(0.6 * FS))
    for t, a in zip(times, amps):
        i = int(round(t * FS)) + k
        m = (i >= 0) & (i < n)
        d = k[m] / FS
        x[i[m]] += a * (np.exp(-0.5 * (d / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((d - 0.03) / 0.012) ** 2)
                        + 0.25 * np.exp(-0.5 * ((d - 0.28) / 0.06) ** 2))
    return x


def snapshot(folder: str) -> dict:
    p = Path(folder)
    return {str(f): f.stat().st_mtime for f in p.rglob("*")} if p.exists() else {}


def main() -> int:
    print("The trace changes no beat\n")
    rng = np.random.default_rng(5)
    same, n, seen = 0, 0, set()
    for case in range(300):
        bpm = rng.uniform(25, 190)
        t = np.arange(rng.uniform(0.1, 1.0), 40, 60 / bpm)
        t = t[rng.random(len(t)) > rng.choice([0, 0.05, 0.3])]
        amps = rng.choice([1.0, 0.5, 0.3, 0.2, 0.12]) * rng.uniform(0.5, 1.5, len(t)) ** rng.choice([0, 1, 2])
        x = ecg(40, t, amps, rng, rng.choice([0.005, 0.02, 0.06]))
        if rng.random() < 0.5:
            a = int(rng.uniform(0, 38) * FS)
            b = a + int(rng.uniform(0.2, 3) * FS)
            x[a:b] += rng.uniform(0.5, 8) * np.sin(2 * np.pi * rng.uniform(1, 8) * np.arange(len(x[a:b])) / FS)
        ref = [None, None, 1.0, 0.4][int(rng.integers(0, 4))]
        trace = []
        p1, r1 = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, ref_amp_mv=ref, trace=trace)
        p2, r2 = Q.detect_qrs(x, FS, min_amp_mv=C.QRS_MIN_AMP_MV, count_rejected=True, ref_amp_mv=ref)
        n += 1
        same += bool(np.array_equal(p1, p2) and r1 == r2)
        seen |= {w for _, _, w in trace}
    check("300 random windows: the same beats and the same floor count, with the trace and without it", same == n,
          f"{same} of {n}")
    check("every event recorded is one of TRACE_EVENTS", seen <= set(Q.TRACE_EVENTS),
          f"{sorted(seen - set(Q.TRACE_EVENTS))}")
    check("... and the ones that can happen do (not the refractory or T-wave ones: find_peaks keeps candidates "
          "231 ms apart, and the T-wave check is off)",
          set(Q.TRACE_EVENTS) - seen <= {"refractory", "relearn: refractory", "T wave"},
          f"never seen: {sorted(set(Q.TRACE_EVENTS) - seen)}")

    print("\nReading a trace\n")
    check("under the floor at any time: EC13 floor", M.reason_of(["threshold", "search-back: floor"]) == "EC13 floor")
    check("passed a recovery's threshold, then the size rule: size rule",
          M.reason_of(["threshold", "relearn: size rule"]) == "size rule")
    check("a search-back took another one: took another",
          M.reason_of(["search-back took another beat"]) == "took another")
    check("under the threshold every time: threshold",
          M.reason_of(["threshold", "search-back: threshold"]) == "threshold")
    check("only the refractory period: other", M.reason_of(["refractory"]) == "other")
    tr = [(100, 95, "threshold"), (300, 290, "accepted: normal"), (500, 520, "search-back: size rule"),
          (500, 520, "threshold")]
    check("the candidate whose R is nearest the label is read", M.attribute(515, tr) == "size rule"
          and M.attribute(100, tr) == "threshold")
    check("no candidate within 150 ms: not candidate", M.attribute(900, tr) == "not candidate")
    check("an alert's main reason: the most beats, ties to the earlier reason",
          M.main_reason(["threshold", "size rule", "size rule"]) == "size rule"
          and M.main_reason(["threshold", "size rule"]) == "size rule" and M.main_reason([]) == "none")
    check("signal groups by the patch-on size", [M.group_of(v) for v in (0.3, 0.7, 1.4, None)] == list(M.GROUPS))

    print("\nWindows built so one line stops the beats\n")
    t = np.arange(0.5, 40, 60 / 70)
    ann = np.round(t * FS).astype(np.int64)
    rng = np.random.default_rng(0)
    x = ecg(40, t, np.full(len(t), 0.3), rng)
    a, b = int(0.2 * FS), int(0.8 * FS)
    x[a:b] += 2.0 * np.sin(2 * np.pi * 3 * np.arange(b - a) / FS)
    r = M.window_job(x, ann, "absence")
    check("a 2 mV artifact first, then 0.3 mV beats: the size rule, a re-learning undone, a false asystole",
          r["main"] == "size rule" and r["undone"] and r["finding"] and r["found"] == 0, f"{r['reasons']}")
    check("... and with the size rule off the asystole leaves the window (the what-if)",
          not r["finding_size_rule_off"] and r["same"])
    x = ecg(40, t, np.where(np.arange(len(t)) % 2 == 0, 1.0, 0.3), np.random.default_rng(1))
    r = M.window_job(x, ann, "brady")
    check("every other beat at 30% of the size: the size rule stops some, the levels stay high and the threshold "
          "stops the rest; a false sustained bradycardia", r["reasons"].get("size rule", 0) > 0 and r["finding"],
          f"{r['reasons']}")
    check("... gone with the size rule off", not r["finding_size_rule_off"])
    x = ecg(40, t, np.full(len(t), 0.10), np.random.default_rng(2), noise=0.005)
    r = M.window_job(x, ann, "absence")
    check("0.10 mV beats: the EC13 floor; a false asystole that stays with the size rule off",
          r["main"] == "EC13 floor" and r["finding"] and r["finding_size_rule_off"], f"{r['reasons']}")
    t2 = np.arange(0.5, 40, 60 / 140)
    ann2 = np.round(t2 * FS).astype(np.int64)
    x = ecg(40, t2, np.where(np.arange(len(t2)) % 2 == 0, 1.0, 0.2), np.random.default_rng(3))
    r = M.window_job(x, ann2, "brady")
    check("140 bpm, every other beat at 20%: under the threshold with no long gap to search back",
          set(r["reasons"]) == {"threshold"}, f"{r['reasons']}")

    print("\nThe script on fake records\n")
    import wfdb

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: snapshot(d) for d in ("checkpoints/beat_check", "data/beat_check_extra")}
        raw, out = tmp / "raw", tmp / "out"
        (raw / "edb").mkdir(parents=True)
        rng = np.random.default_rng(9)
        tt = np.arange(0.5, 300, 60 / 70)
        sig = ecg(300, tt, np.full(len(tt), 0.3), rng)
        a0 = int(100.2 * FS)
        sig[a0:a0 + int(0.6 * FS)] += 2.0 * np.sin(2 * np.pi * 3 * np.arange(int(0.6 * FS)) / FS)
        beats = np.round(tt * FS).astype(np.int64)
        wfdb.wrsamp("e0103", fs=FS, units=["mV"], sig_name=["V5"], p_signal=sig[:, None], fmt=["16"],
                    write_dir=str(raw / "edb"))
        wfdb.wrann("e0103", "atr", sample=beats, symbol=["N"] * len(beats), write_dir=str(raw / "edb"))
        s = int(100.0 * FS)
        lab = [int(v) for v in beats[(beats >= s) & (beats < s + M.WIN)] - s]
        left = {"records": {"edb/e0103": {"size_mv": 0.35, "left": [
            {"t": 140.0, "family": "absence", "start": s, "labels": lab},
            {"t": 240.0, "family": "brady", "start": int(200 * FS), "labels": []}]},
            "edb/e0104": {"size_mv": None, "left": []}}}
        lf = tmp / "alerts_left.json"
        args = ["--left", str(tmp / "none.json"), "--raw", str(raw), "--extra", str(tmp), "--workers", "1",
                "--out", str(out)]
        check("no alerts_left.json: refused", M.main(args) == 1)
        lf.write_text(json.dumps(left))
        args[1] = str(lf)
        rc = M.main(args)
        res = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
        rs = res.get("records", {}).get("edb/e0103", [])
        check("it runs: one record (the one with alerts), both alerts read, written only to --out",
              rc == 0 and len(rs) == 2 and list(res["records"]) == ["edb/e0103"]
              and all(snapshot(d) == v for d, v in before.items()), f"rc {rc}, notes {res.get('notes')}")
        check("the artifact window: the size rule, undone, the labels as alerts_left.json has them",
              rs and rs[0]["main"] == "size rule" and rs[0]["undone"] and rs[0]["labels_as_left"], f"{rs[:1]}")
        check("a window whose stored labels differ is flagged, not hidden", rs and not rs[1]["labels_as_left"])
        check("the summary names each line, the what-if and the checks",
              any("size rule" in ln for ln in res.get("lines", [])) and any("What if" in ln for ln in res["lines"])
              and any(ln.startswith("Checks:") for ln in res["lines"]), "\n" + "\n".join(res.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
