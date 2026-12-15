"""The detector's trace (qrs_detect.detect_qrs, trace=...) and experiments/missed_beats_why.py.

    python tests/test_qrs_trace.py

The trace must change no beat; each line it names must be the one that stopped the beat, on windows built so
that one line does; the size memory replayed from the trace must be the one the detector held; each memory
cause must come out on a window built to have it; and the experiment must run on fake records and change nothing
outside --out.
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
    same, n, seen, replayed, plain = 0, 0, set(), 0, 0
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
        seen |= {e[2] for e in trace}
        if ref is None:                                  # the app's setting: the memory starts empty
            plain += 1
            replayed += bool(M.memory_at(trace)[1])
    check("300 random windows: the same beats and the same floor count, with the trace and without it", same == n,
          f"{same} of {n}")
    check("every event recorded is one of TRACE_EVENTS", seen <= set(Q.TRACE_EVENTS),
          f"{sorted(seen - set(Q.TRACE_EVENTS))}")
    check("... and the ones that can happen do (not the refractory or T-wave ones: find_peaks keeps candidates "
          "231 ms apart, and the T-wave check is off; nor a memory restart, with MEMORY_TRUST off: "
          "tests/test_memory_trust.py; nor a beat carried or aged out, with no memory handed on: "
          "tests/test_memory_carry.py; nor a P wave turned down, with no P wave given: tests/test_p_wave.py; nor "
          "the fixes for the memory that goes on, both off: tests/test_carry_fix.py)",
          set(Q.TRACE_EVENTS) - seen <= {"refractory", "relearn: refractory", "T wave", "memory: restarted",
                                         "memory: carried", "memory: aged out",
                                         "P wave", "search-back: P wave", "relearn: P wave",
                                         "search-back: anchor", "search-back: shape", "relearn: shape",
                                         "memory: not added, shape"},
          f"never seen: {sorted(set(Q.TRACE_EVENTS) - seen)}")
    check("the memory replayed from the trace gives the median the detector held, at every event", replayed == plain,
          f"{replayed} of {plain} windows")

    print("\nReading a trace\n")
    check("under the floor at any time: EC13 floor", M.reason_of(["threshold", "search-back: floor"]) == "EC13 floor")
    check("passed a recovery's threshold, then the size rule: size rule",
          M.reason_of(["threshold", "relearn: size rule"]) == "size rule")
    check("a search-back took another one: took another",
          M.reason_of(["search-back took another beat"]) == "took another")
    check("under the threshold every time: threshold",
          M.reason_of(["threshold", "search-back: threshold"]) == "threshold")
    check("only the refractory period: other", M.reason_of(["refractory"]) == "other")
    tr = [(100, 95, "threshold", 0.2, None), (300, 290, "memory: first", 1.0, None),
          (300, 290, "accepted: normal", 1.0, 1.0), (500, 520, "search-back: size rule", 0.3, 1.0),
          (500, 520, "threshold", 0.3, 1.0)]
    check("the candidate whose R is nearest the label is read", M.attribute(515, tr) == "size rule"
          and M.attribute(100, tr) == "threshold")
    check("no candidate within 150 ms: not candidate", M.attribute(900, tr) == "not candidate")
    check("an alert's main reason: the most beats, ties to the earlier reason",
          M.main_reason(["threshold", "size rule", "size rule"]) == "size rule"
          and M.main_reason(["threshold", "size rule"]) == "size rule" and M.main_reason([]) == "none")
    check("signal groups by the patch-on size", [M.group_of(v) for v in (0.3, 0.7, 1.4, None)] == list(M.GROUPS))
    at, good = M.memory_at(tr)
    check("the memory at a size-rule event: the beats in it then", at == {3: [(290, 1.0)]} and good, f"{at}")
    check("... and a trace whose recorded median disagrees is caught",
          not M.memory_at([(1, 1, "memory: first", 1.0, None), (2, 2, "threshold", 0.1, 2.0)])[1])
    ann = np.array([100, 300, 500])
    check("a label within 150 ms gives its symbol, none farther", M.label_of(330, ann, ["N", "V", "N"]) == "V"
          and M.label_of(700, ann, ["N", "V", "N"]) is None)

    print("\nThe memory's causes, on built numbers\n")
    pos = np.arange(20) * 250
    sym = np.array(["N"] * 20, dtype=object)
    small = np.full(20, 0.3)
    cause, ratio, then, _ = M.memory_cause([(5100, 4.0)], 4.0, 10, pos, small, sym, 0.5)
    check("a memory of one peak with no label, 13x the beats: not labelled, and 13x the beats of its own time",
          cause == "not labelled" and abs(ratio - 4.0 / 0.3) < 1e-9 and abs(then - 4.0 / 0.3) < 1e-9,
          f"{cause} {ratio} {then}")
    sym_v = sym.copy()
    sym_v[2] = "V"
    sizes = small.copy()
    sizes[2] = 1.2
    cause, _, _, labs = M.memory_cause([(500, 1.2)], 1.2, 10, pos, sizes, sym_v, 0.5)
    check("a memory of one big V: other labels", cause == "other labels" and labs == ["V"], f"{cause} {labs}")
    sizes = small.copy()
    sizes[[1, 3]] = 1.0
    cause, _, _, _ = M.memory_cause([(250, 1.0), (750, 1.0)], 1.0, 10, pos, sizes, sym, 0.5)
    check("a memory of N beats over twice the window's usual size: big usual beats", cause == "big usual beats", cause)
    sizes = np.where(np.arange(20) < 10, 1.0, 0.3)
    cause, _, then, _ = M.memory_cause([(250, 1.0), (500, 1.0)], 1.0, 16, pos, sizes, sym, 0.5)
    check("1 mV beats then 0.3 mV, a memory of the first ones: beats got smaller, the size of their own time",
          cause == "beats got smaller" and abs(then - 1.0) < 1e-9, f"{cause} {then}")
    sizes = np.where(np.arange(20) % 2 == 0, 1.0, 0.3)
    cause, _, _, _ = M.memory_cause([(0, 1.0), (500, 1.0)], 1.0, 11, pos, sizes, sym, 0.5)
    check("every other beat at 0.3 of 1 mV: small among bigger", cause == "small among bigger", cause)
    cause, _, _, _ = M.memory_cause([(5100, 4.0), (500, 0.3)], 2.15, 10, pos, small, sym, 0.5)
    check("half the memory with no label: not labelled (ties go to it)", cause == "not labelled", cause)

    print("\nPicking the pictures\n")
    check("the patient behind a record", M.patient_of("icentia_new/p08717_s00") == "p08717"
          and M.patient_of("edb/e0105") == "e0105")
    items = [(f"icentia_new/p0{k:04d}_s00", 0) for k in range(10)] + [("icentia_new/p00000_s10", 0)]
    pick = M.spread(items, 3)
    check("spread: one alert a patient, the first, last and middle patients",
          [k for k, _ in pick] == ["icentia_new/p00000_s00", "icentia_new/p00004_s00", "icentia_new/p00009_s00"],
          f"{pick}")
    check("... never more than there are patients, nothing when asked for none",
          len(M.spread(items[:2], 5)) == 2 and M.spread(items, 0) == [])
    fake = {"icentia_new/p00001_s00": [{"main": "size rule", "memory_main": "other labels"},
                                       {"main": "threshold", "memory_main": "other labels"}],
            "icentia_new/p00002_s00": [{"main": "size rule", "memory_main": "not labelled"}]}
    check("choose_pictures: alerts whose main reason is the size rule, by what the memory held",
          M.choose_pictures(fake) == [("icentia_new/p00001_s00", 0), ("icentia_new/p00002_s00", 0)],
          f"{M.choose_pictures(fake)}")

    print("\nWindows built so one line stops the beats\n")
    t = np.arange(0.5, 40, 60 / 70)
    ann = np.round(t * FS).astype(np.int64)
    ns = ["N"] * len(ann)
    rng = np.random.default_rng(0)
    x = ecg(40, t, np.full(len(t), 0.3), rng)
    a, b = int(0.2 * FS), int(0.8 * FS)
    x[a:b] += 2.0 * np.sin(2 * np.pi * 3 * np.arange(b - a) / FS)
    r = M.window_job(x, ann, "absence", ns)
    check("a 2 mV artifact first, then 0.3 mV beats: the size rule, a re-learning undone, a false asystole",
          r["main"] == "size rule" and r["undone"] and r["finding"] and r["found"] == 0, f"{r['reasons']}")
    check("... and with the size rule off the asystole leaves the window (the what-if)",
          not r["finding_size_rule_off"] and r["same"])
    check("... the memory: the artifact went in first and holds it (not labelled)",
          r["memory_main"] == "not labelled" and r["first_in_memory"] == "not labelled" and r["replay_ok"],
          f"{r['memory']}, first {r['first_in_memory']}")
    check("... it alone, over twice the beats of its own time; the turned-down beats are N",
          set(r["held_n"]) == {1} and min(r["then_by"]["not labelled"]) > 2 and r["turned_labels"] == {"N": 44},
          f"held {sorted(set(r['held_n']))}, then {min(r['then_by'].get('not labelled', [0]))}, {r['turned_labels']}")
    x = ecg(40, t, np.where(np.arange(len(t)) % 2 == 0, 1.0, 0.3), np.random.default_rng(1))
    r = M.window_job(x, ann, "brady", ns)
    check("every other beat at 30% of the size: the size rule stops some, the levels stay high and the threshold "
          "stops the rest; a false sustained bradycardia", r["reasons"].get("size rule", 0) > 0 and r["finding"],
          f"{r['reasons']}")
    check("... gone with the size rule off", not r["finding_size_rule_off"])
    check("... the memory: small among bigger, the first beat in it an N",
          r["memory_main"] == "small among bigger" and r["first_in_memory"] == "N", f"{r['memory']}")
    x = ecg(40, t, np.where(t < 20, 1.0, 0.3), np.random.default_rng(4))
    r = M.window_job(x, ann, "absence", ns)
    check("1 mV beats, then 0.3 mV from 20 s: the beats got smaller, a false asystole",
          r["memory_main"] == "beats got smaller" and r["finding"], f"{r['memory']}, {r['reasons']}")
    check("... a full memory (8 beats) the size of the beats of its own time",
          set(r["held_n"]) == {8} and max(r["then_by"]["beats got smaller"]) <= 2,
          f"held {sorted(set(r['held_n']))}, then {r['then_by']}")
    sv = ["V"] + ["N"] * (len(ann) - 1)
    x = ecg(40, t, np.where(np.arange(len(t)) == 0, 2.5, 0.35), np.random.default_rng(5))
    r = M.window_job(x, ann, "absence", sv)
    check("a 2.5 mV V first, then 0.35 mV N beats: other labels (V), a false asystole",
          r["memory_main"] == "other labels" and r["first_in_memory"] == "V" and r["other_labels"].get("V")
          and r["finding"], f"{r['memory']}, {r['other_labels']}")
    x = ecg(40, t, np.full(len(t), 0.10), np.random.default_rng(2), noise=0.005)
    r = M.window_job(x, ann, "absence")
    check("0.10 mV beats: the EC13 floor; a false asystole that stays with the size rule off; no memory cause",
          r["main"] == "EC13 floor" and r["finding"] and r["finding_size_rule_off"] and not r["memory"],
          f"{r['reasons']}")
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
        a0 = int(100.25 * FS)                           # between two labels, 290 ms or more from each
        sig[a0:a0 + int(0.25 * FS)] += 2.0 * np.sin(2 * np.pi * 3 * np.arange(int(0.25 * FS)) / FS)
        beats = np.round(tt * FS).astype(np.int64)
        # record names from the train split: the test split stays closed (munji_ai/data/test_guard.py)
        wfdb.wrsamp("e0105", fs=FS, units=["mV"], sig_name=["V5"], p_signal=sig[:, None], fmt=["16"],
                    write_dir=str(raw / "edb"))
        wfdb.wrann("e0105", "atr", sample=beats, symbol=["N"] * len(beats), write_dir=str(raw / "edb"))
        s = int(100.0 * FS)
        lab = [int(v) for v in beats[(beats >= s) & (beats < s + M.WIN)] - s]
        left = {"records": {"edb/e0105": {"size_mv": 0.35, "left": [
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
        rs = res.get("records", {}).get("edb/e0105", [])
        check("it runs: one record (the one with alerts), both alerts read, written only to --out",
              rc == 0 and len(rs) == 2 and list(res["records"]) == ["edb/e0105"]
              and all(snapshot(d) == v for d, v in before.items()), f"rc {rc}, notes {res.get('notes')}")
        check("the artifact window: the size rule, undone, the labels as alerts_left.json has them",
              rs and rs[0]["main"] == "size rule" and rs[0]["undone"] and rs[0]["labels_as_left"], f"{rs[:1]}")
        check("... its symbols read from the record (N), and the memory holds the artifact (not labelled)",
              rs and rs[0]["symbols_ok"] and rs[0]["memory_main"] == "not labelled", f"{rs[0]['memory'] if rs else ''}")
        check("a window whose stored labels differ is flagged, not hidden", rs and not rs[1]["labels_as_left"])
        check("the summary names each line, the what-if and the checks",
              any("size rule" in ln for ln in res.get("lines", [])) and any("What if" in ln for ln in res["lines"])
              and any(ln.startswith("Checks:") for ln in res["lines"]), "\n" + "\n".join(res.get("lines", [])))
        hl = res.get("held_lines", [])
        pics = res.get("pictures", [])
        check("part 3 names the memory's size, the beats of its own time, the turned-down labels and the pictures",
              all(any(k in ln for ln in hl) for k in ("beats in the memory then", "of their own time",
                                                       "own labels", "Pictures:")), "\n" + "\n".join(hl))
        check("... one picture page, written under --out only",
              len(pics) == 1 and Path(pics[0]).exists() and Path(pics[0]).parent == out / M.PIC_DIR, f"{pics}")
        ml = res.get("memory_lines", [])
        check("the memory part names each cause, the first beats and its checks",
              all(any(k in ln for ln in ml) for k in ("not labelled beats", "other beat labels", "usual beats",
                                                       "got smaller", "small beat among", "first beat",
                                                       "Checks:")), "\n" + "\n".join(ml))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
