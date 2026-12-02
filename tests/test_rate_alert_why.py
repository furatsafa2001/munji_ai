"""Why the rate alerts and the labels disagree (experiments/rate_alert_why.py), on fake records.

    python tests/test_rate_alert_why.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import rate_alert_why as E  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def ecg(sec, amps, bpm=70.0, seed=0):
    """Narrow beats in mV, one amplitude per beat (cycled), and their sample indices."""
    n = int(sec * FS)
    tt = np.arange(n) / FS
    x = np.random.default_rng(seed).normal(0, 0.01, n)
    t, idx, k = 0.6, [], 0
    while t < sec - 0.6:
        a = amps[k % len(amps)]
        idx.append(int(round(t * FS)))
        x += a * (np.exp(-0.5 * ((tt - t) / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((tt - t - 0.03) / 0.012) ** 2)
                  + 0.25 * np.exp(-0.5 * ((tt - t - 0.28) / 0.06) ** 2))
        t += 60.0 / bpm
        k += 1
    return x, np.array(idx)


def write_icentia(raw: Path, name: str, x, labels):
    import wfdb

    d = raw / "icentia11k" / "p00" / name.split("_")[0]
    d.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(name, fs=FS, units=["mV"], sig_name=["ECG"], p_signal=np.asarray(x)[:, None], fmt=["16"],
                write_dir=str(d))
    wfdb.wrann(name, "atr", sample=np.asarray(labels), symbol=["N"] * len(labels), write_dir=str(d))


def main() -> int:
    print("The sorting\n")
    base = {"floor": 0, "missed": 0, "extra": 0, "extra_t": 0, "qrs_found": 1.2, "qrs_missed": float("nan")}
    check("floor first", E.sort_engine("absence", {**base, "floor": 2, "missed": 3, "qrs_missed": 0.1}) == "floor")
    check("missed, under half the found beats", E.sort_engine("brady", {**base, "missed": 3, "qrs_missed": 0.5}) == "half size")
    check("missed, full size", E.sort_engine("absence", {**base, "missed": 2, "qrs_missed": 0.9}) == "missed")
    check("one missed beat: other", E.sort_engine("absence", {**base, "missed": 1, "qrs_missed": 0.2}) == "other")
    check("extra beats where T waves sit", E.sort_engine("tachy", {**base, "extra": 4, "extra_t": 3}) == "T waves")
    check("extra beats elsewhere", E.sort_engine("tachy", {**base, "extra": 4, "extra_t": 2}) == "extra")
    check("tachy with no extra beats: other", E.sort_engine("tachy", base) == "other")
    g = {"ptp": 0.2, "beats_inside": 0, "unlabelled": 0}
    check("a quiet labelled gap is a real pause", E.sort_reference("absence", g) == "quiet")
    check("a beat inside the gap: unlabelled", E.sort_reference("absence", {**g, "ptp": 1.4, "beats_inside": 1}) == "unlabelled")
    check("signal but no beat: noise", E.sort_reference("absence", {**g, "ptp": 1.4}) == "noise")
    check("labelled brady with unlabelled beats", E.sort_reference("brady", {**g, "unlabelled": 3}) == "unlabelled")
    check("labelled brady the labels support", E.sort_reference("brady", g) == "labelled")
    check("beats within 150 ms", E.near([100, 200], [130, 260]).tolist() == [True, False]
          and E.near([5], []).tolist() == [False] and E.near([], [5]).size == 0)

    print("\nOne window\n")
    x, idx = ecg(40.0, [1.2])
    w = E.engine_window(x, idx)
    check("clean beats: all found, none extra", w["missed"] == 0 and w["extra"] == 0 and w["found"] == len(idx),
          f"{w['found']}/{w['annotated']}")
    x2, idx2 = ecg(40.0, [1.2] * 10 + [0.05] * 8 + [1.2] * 40)
    w2 = E.engine_window(x2, idx2)
    check("small beats after large ones: missed, under half their size", w2["missed"] >= 6
          and w2["qrs_missed"] < 0.5 * w2["qrs_found"] and E.sort_engine("absence", w2) == "half size",
          f"missed {w2['missed']}, {w2['qrs_missed']:.2f} against {w2['qrs_found']:.2f} mV")
    x3, idx3 = ecg(40.0, [0.12])
    w3 = E.engine_window(x3, idx3)
    check("beats under the EC13 floor: seen by the detector, rejected", w3["floor"] >= 2
          and E.sort_engine("absence", w3) == "floor", f"missed {w3['missed']}, floor {w3['floor']}")
    keep = np.r_[idx[:15], idx[22:]]
    g = E.reference_gap(x, keep, 1.2)
    check("beats nobody labelled inside the longest gap", g["gap_sec"] > 5 and g["beats_inside"] >= 5
          and E.sort_reference("absence", g) == "unlabelled", str(g))
    xq = x.copy()
    a, b = idx[15] - 50, idx[21] + 50
    xq[a:b] = np.random.default_rng(1).normal(0, 0.01, b - a)
    g = E.reference_gap(xq, keep, 1.2)
    check("a quiet stretch with no labels: a real pause", E.sort_reference("absence", g) == "quiet",
          f"peak to peak {g['ptp']:.2f} mV")

    print("\nOne record, end to end\n")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        x, idx = ecg(600.0, [1.2], seed=3)
        lab = idx[~((idx > 200 * FS) & (idx < 206 * FS))]            # 6 s of beats nobody labelled
        q0, q1 = int(400 * FS), int(408 * FS)
        x[q0:q1] = np.random.default_rng(2).normal(0, 0.01, q1 - q0)  # 8 s with no beat at all
        lab = lab[~((lab >= q0) & (lab < q1))]
        write_icentia(raw, "p00001_s00", x, lab)
        name, r, note = E.record_job(("p00001_s00", raw, 1.2))
        check("a record runs", r is not None, note)
        if r is not None:
            ref = r["reference"]
            unl = [a for a in ref if a["class"] == "unlabelled"]
            qt = [a for a in ref if a["class"] == "quiet"]
            check("the unlabelled stretch: a labelled alert, not caught", unl and not any(a["caught"] for a in unl),
                  str([(round(a["t"]), a["kind"], a["caught"]) for a in ref]))
            check("the quiet stretch: a real asystole, caught", qt and all(a["caught"] for a in qt),
                  str([(round(a["t"]), a["kind"], a["class"]) for a in ref]))
            check("no false engine alert on clean beats", not any(a["false"] for a in r["engine"]),
                  str([(round(a["t"]), a["kind"]) for a in r["engine"] if a["false"]]))
            check("size05 at 1.2 mV loses nothing here", all(a["caught05"] == a["caught"] for a in ref))
            per = {name: r}
            t = E.tally(per)
            lines = E.report(t, 1)
            check("the report counts labelled alerts by cause",
                  any("unlabelled" in ln and ln.strip().startswith("all:") for ln in lines), "\n".join(lines))
            files = E.pictures(per, raw, raw / "why")
            check("a picture per class", files and all(Path(f).exists() for f in files),
                  ", ".join(Path(f).name for f in files))
        res = {"fresh": ["p00001_s00"], "holter": {"records": {"icentia11k/p00001_s00": {"size_mv": 1.2}}}}
        (raw / "res.json").write_text(json.dumps(res))
        check("a patient not among the fresh ones is refused",
              E.main(["--raw", str(raw), "--results", str(raw / "res.json"), "--records", "p09999_s00"]) == 1)
        check("no results file: refused", E.main(["--results", str(raw / "none.json")]) == 1)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
