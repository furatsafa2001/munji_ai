"""experiments/gate_beat_filter_eval.py: the two filters on a built ECG, the comparison and its exemptions, the EC57
counts, a whole record through stand-in models, and the bars on made-up results (no data, no trained models).

    python tests/test_gate_beat_filter_eval.py

Expected (written 15 December 2026, before the first run)
    filtered      on a built 2-minute ECG with baseline wander and 60 Hz hum, the app's filter is within 10 uV of the
                  training filter after the first 30 s, and further from it in the first 30 s
    judged        a window is judged when it starts 30 s or more after the start and ends 30 s or more before the end
    pair          nearest pairs first, one to one, within the window given; b need not be sorted
    beat_pairs    the same beats: nothing differs, each moved 0; 1 and 37 samples off (148 ms): paired, moved 1 and
                  37; 38 samples off (152 ms): no partner either way; a class changed: one pair of another class; a
                  beat more: one with no partner
    ec57          a beat 100 ms off its label is matched, one 200 ms off is not; one detection matches one label; a
                  PVC labelled and detected as PVC is a true positive, detected as N a false negative, an N detected
                  as PVC a false positive
    compare       a path against itself: nothing differs; a judged window's beat moved by a sample: the same beats,
                  the move counted; moved by 38 samples, or its class changed, with no near tie: B1 lists it; with a
                  near tie: exempt; at a recording's end: reported apart; a window's gate mean moved across the line
                  by more than 1e-3: G1 lists it; within 1e-3: exempt
    read_raw      a record at 333 Hz comes back at 250 Hz (60 s stays 60 s, a 10 Hz sine stays 10 Hz); one at
                  250 Hz comes back as it is
    record_job    a built record through stand-in models (a gate that passes everything, a beat model with smooth
                  probabilities around every R peak): both filters give the same windows and the same beats as EC57
                  pairs them, each pair moved by a sample at most; every labelled beat in judged windows found both
                  ways (changed with B1 on 15 December 2026, before any run of the script: see its docstring)
    judge         made-up records that agree: PASS; one B1 or G1 difference: FAIL; a quick look or a source
                  missing: not judged
"""

import copy
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

spec = importlib.util.spec_from_file_location("gate_beat_filter_eval",
                                              ROOT / "experiments" / "gate_beat_filter_eval.py")
M = importlib.util.module_from_spec(spec)
sys.modules["gate_beat_filter_eval"] = M
spec.loader.exec_module(M)

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def raw_ecg(sec: float, seed: int = 0) -> tuple:
    """(raw mV, R samples): narrow QRS complexes at 72 bpm with T waves, baseline wander of 0.3 mV at 0.25 Hz and
    0.1 mV at 0.07 Hz, 60 Hz hum and a little noise, as tests/test_windowed_path.py builds its signal."""
    n = int(sec * FS)
    t = np.arange(n) / FS
    rng = np.random.default_rng(seed)
    r = np.arange(0.6, sec - 0.6, 60.0 / 72.0)
    x = 0.3 * np.sin(2 * np.pi * 0.25 * t) + 0.1 * np.sin(2 * np.pi * 0.07 * t) + 0.05 * np.sin(2 * np.pi * 60 * t)
    x += rng.normal(0, 0.01, n)
    for c in r:
        x += np.exp(-0.5 * ((t - c) / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((t - c - 0.03) / 0.012) ** 2)
        x += 0.25 * np.exp(-0.5 * ((t - c - 0.28) / 0.06) ** 2)
    return x, np.round(r * FS).astype(np.int64)


def stub_models():
    """A gate that passes every frame (0.95), and a beat model with smooth probabilities, as a trained one has: P(N)
    rises through 0.5 where the window's positive lobes, smoothed (a Gaussian of 8 samples) and scaled to its
    largest, pass half of it; so a beat's edge moves only where two classes nearly tie, which min_argmax_margin
    shows."""
    from scipy.ndimage import gaussian_filter1d

    def gate(frames):
        return np.full(len(frames), 0.95)

    def beat(windows):
        out = np.zeros((len(windows), windows.shape[1], len(C.BEAT_CLASSES)), np.float32)
        for i, w in enumerate(windows):
            g = gaussian_filter1d(np.clip(np.asarray(w, np.float64), 0.0, None), 8.0)
            g = g / (g.max() + 1e-12)
            pn = 1.0 / (1.0 + np.exp(-12.0 * (g - 0.5)))
            out[i, :, 0] = 1.0 - pn
            out[i, :, C.BEAT_CLASS_ID["N"]] = pn
        return out
    return gate, beat


def window(start, mean, beats, margin=0.9, passed=None):
    line = M.LINE["beat"]
    return {"start": start, "mean": mean, "passed": mean >= line if passed is None else passed, "margin": margin,
            "beats": beats}


def made_path(n, windows, rate=None, p=None):
    return {"p": np.full(n // M.QLEN, 0.95) if p is None else p, "windows": windows, "rate": rate or []}


def made_record(b1=(), g1_beat=(), hours=2.0):
    ec = {"labels": 100, "detected": 100, "matched": 100, "PAC": {"tp": 1, "fp": 0, "fn": 0},
          "PVC": {"tp": 2, "fp": 0, "fn": 0}}
    return {"n": int(hours * 3600 * FS), "windows": 700, "g1": {"beat": list(g1_beat), "rate": []},
            "g1_exempt": {"beat": 0, "rate": 0}, "both_passed": 690, "b1": list(b1),
            "b1_exempt": {"windows": 1, "unpaired": 0, "class": 1}, "b1_exempt_rows": [], "same": 689,
            "moved": {"0": 1300, "1": 20}, "ends": {"g1": 0, "b1": 0, "windows": 6},
            "p_usable": {"frames": 1400, "mean": 1e-6, "max": 1e-5}, "ec57": {"train": ec, "app": copy.deepcopy(ec)},
            "hours": hours, "distance": {"rms_uv": 0.5, "max_uv": 4.0}}


def main() -> int:
    print("filtered")
    raw, r = raw_ecg(120.0)
    sig = M.filtered(raw)
    d = M.distance(sig["train"], sig["app"])
    edge = int(M.EDGE_SEC * FS)
    head = float(np.max(np.abs(sig["train"][:edge] - sig["app"][:edge]))) * 1000.0
    check("after the first 30 s the app's filter is within 10 uV of the training filter",
          d["max_uv"] < 10.0, f"{d['max_uv']:.2f} uV at most, {d['rms_uv']:.2f} RMS")
    check("and further from it in the first 30 s", head > d["max_uv"], f"{head:.1f} uV")

    print("judged")
    n = 600 * FS
    check("30 s from the start and the end: judged; earlier or later: not",
          M.judged(30 * FS, M.BLEN, n) and not M.judged(29 * FS, M.BLEN, n)
          and M.judged(n - 30 * FS - M.BLEN, M.BLEN, n) and not M.judged(n - 29 * FS - M.BLEN, M.BLEN, n))

    print("pair")
    check("nearest pairs first, one to one", M.pair([100, 130], [120], 37.5) == [(1, 0)])
    check("b need not be sorted", M.pair([100, 500], [505, 99], 37.5) == [(0, 1), (1, 0)])
    check("outside the window: no pair", M.pair([100], [138], 37.5) == [] and M.pair([100], [137], 37.5) == [(0, 0)])

    print("beat_pairs")
    a = [[100, "N"], [400, "PVC"]]
    got = M.beat_pairs(a, copy.deepcopy(a))
    check("the same: nothing differs, each moved 0", not M.differs(got) and sorted(got["moved"]) == [0, 0])
    got = M.beat_pairs(a, [[101, "N"], [437, "PVC"]])
    check("1 and 37 samples off (148 ms): paired, moved 1 and 37", not M.differs(got)
          and sorted(got["moved"]) == [1, 37], str(got))
    got = M.beat_pairs(a, [[100, "N"], [438, "PVC"]])
    check("38 samples off (152 ms): no partner either way", got["only_train"] == [[400, "PVC"]]
          and got["only_app"] == [[438, "PVC"]] and not got["changed"], str(got))
    got = M.beat_pairs(a, [[100, "N"], [400, "N"]])
    check("a class changed: one pair of another class", got["changed"] == [[[400, "PVC"], [400, "N"]]]
          and not got["only_train"] and not got["only_app"], str(got))
    got = M.beat_pairs(a, a + [[700, "N"]])
    check("a beat more: one with no partner", got["only_app"] == [[700, "N"]] and not got["only_train"]
          and not got["changed"], str(got))

    print("ec57")
    keep = np.ones(10 * FS, bool)
    lab_s = [250, 500, 1000, 1500]
    lab_c = ["N", "PVC", "PVC", "N"]
    det = [[275, "N"], [525, "PVC"], [1025, "N"], [1500, "PVC"], [2000, "N"]]       # 25 samples: 100 ms
    e = M.ec57(det, lab_s, lab_c, keep)
    check("matched within 150 ms one to one: 4 of 4 labels, 5 detected", (e["labels"], e["detected"], e["matched"])
          == (4, 5, 4), str(e))
    check("PVC: 1 tp (as PVC), 1 fn (as N), 1 fp (an N as PVC)", e["PVC"] == {"tp": 1, "fp": 1, "fn": 1}, str(e))
    e2 = M.ec57([[275, "N"]], [250, 1000], ["N", "N"], keep)
    e3 = M.ec57([[275, "N"], [276, "N"]], [250], ["N"], keep)
    e4 = M.ec57([[275, "N"]], [250], ["N"], np.zeros(10 * FS, bool))
    check("200 ms off: not matched; two detections, one label: one match; outside keep: not counted",
          M.ec57([[300, "N"]], [250], ["N"], keep)["matched"] == 0 and e2["matched"] == 1 and e3["matched"] == 1
          and e4["labels"] == 0 and e4["detected"] == 0)

    print("compare")
    n = 600 * FS
    starts = list(range(0, n - M.BLEN + 1, 10 * FS))
    wins = [window(s, 0.95, [[s + 1000, "N"], [s + 3000, "N"]]) for s in starts]
    pa = made_path(n, wins)
    lab_s = [s + 1000 for s in starts]
    lab_c = ["N"] * len(lab_s)
    same = M.compare(n, pa, copy.deepcopy(pa), lab_s, lab_c)
    check("a path against itself: nothing differs", not same["b1"] and not same["g1"]["beat"] and not same["g1"]["rate"]
          and same["same"] == same["both_passed"] > 0 and list(same["moved"]) == ["0"],
          f"{same['same']} of {same['both_passed']}; moved {same['moved']}")
    k = starts.index(300 * FS)
    pb = copy.deepcopy(pa)
    pb["windows"][k]["beats"] = [[300 * FS + 1001, "N"], [300 * FS + 3000, "N"]]
    got = M.compare(n, pa, pb, lab_s, lab_c)
    check("a judged window's beat moved by a sample: the same beats, the move counted", not got["b1"]
          and got["same"] == got["both_passed"] and got["moved"].get("1") == 1, str(got["moved"]))
    pb["windows"][k]["beats"] = [[300 * FS + 1038, "N"], [300 * FS + 3000, "N"]]
    got = M.compare(n, pa, pb, lab_s, lab_c)
    check("moved by 38 samples, no near tie: B1 lists it", len(got["b1"]) == 1 and got["b1"][0]["start_sec"] == 300.0
          and len(got["b1"][0]["only_train"]) == len(got["b1"][0]["only_app"]) == 1)
    pb["windows"][k]["beats"] = [[300 * FS + 1000, "PVC"], [300 * FS + 3000, "N"]]
    got = M.compare(n, pa, pb, lab_s, lab_c)
    check("its class changed, no near tie: B1 lists it", len(got["b1"]) == 1 and len(got["b1"][0]["changed"]) == 1
          and got["same"] + len(got["b1"]) == got["both_passed"])
    pb["windows"][k]["margin"] = 5e-4
    got = M.compare(n, pa, pb, lab_s, lab_c)
    exempt = {"windows": 1, "unpaired": 0, "class": 1}
    check("the same with a near tie: exempt", not got["b1"] and got["b1_exempt"] == exempt
          and got["same"] + got["b1_exempt"]["windows"] == got["both_passed"], str(got["b1_exempt"]))
    pb = copy.deepcopy(pa)
    pb["windows"][0]["beats"] = [[1000, "PVC"], [3000, "N"]]
    got = M.compare(n, pa, pb, lab_s, lab_c)
    check("at the recording's start: reported apart", not got["b1"] and got["ends"]["b1"] == 1)
    pb = copy.deepcopy(pa)
    pb["windows"][k]["mean"], pb["windows"][k]["passed"] = 0.85, False
    got = M.compare(n, pa, pb, lab_s, lab_c)
    check("a gate mean across the line by more than 1e-3: G1 lists it", len(got["g1"]["beat"]) == 1)
    pa2 = copy.deepcopy(pa)
    pa2["windows"][k]["mean"], pa2["windows"][k]["passed"] = 0.9004, True
    pb = copy.deepcopy(pa2)
    pb["windows"][k]["mean"], pb["windows"][k]["passed"] = 0.8999, False
    got = M.compare(n, pa2, pb, lab_s, lab_c)
    check("within 1e-3 of the line: exempt", not got["g1"]["beat"] and got["g1_exempt"]["beat"] == 1)

    print("record_job")
    raw, r = raw_ecg(180.0, seed=2)
    keep_read, keep_models = M.read_raw, M.models
    try:
        M.read_raw = lambda ds, name, raw_root: (raw, r, np.array(["N"] * len(r)), FS)
        M.models = lambda g, b: stub_models()
        key, out, note = M.record_job(("edb", "made_up", "nowhere", "g.pt", "b.pt"))
    finally:
        M.read_raw, M.models = keep_read, keep_models
    check("the job ran", out is not None and not note, note)
    if out is not None:
        e = out["ec57"]
        check("both filters: the same windows passed and the same beats as EC57 pairs them", not out["b1"]
              and not out["g1"]["beat"] and not out["g1"]["rate"] and out["same"] == out["both_passed"] > 0,
              f"{out['same']} of {out['both_passed']}; exempt {out['b1_exempt']}")
        check("each pair moved by a sample at most", out["moved"] and max(int(m) for m in out["moved"]) <= 1,
              M.moved_line(out["moved"]))
        check("every labelled beat in judged windows found both ways", e["train"]["matched"] == e["train"]["labels"]
              == e["app"]["matched"] > 0, f"{e['train']['matched']} of {e['train']['labels']}")
        lines, passed, bars = M.judge({"edb/made_up": out}, [], True, [])
        check("judged: PASS", passed is True, "; ".join(x for x in lines if "->" in x))

    print("read_raw")
    keep_record = M.record
    try:
        t333 = np.arange(int(60 * 333)) / 333.0
        M.record = lambda ds, name, raw_root: (np.sin(2 * np.pi * 10.0 * t333), 333, np.array([250]), np.array(["N"]))
        x250, _, _, fs_in = M.read_raw("fantasia", "made_up", Path("nowhere"))
        M.record = lambda ds, name, raw_root: (raw, FS, r, np.array(["N"] * len(r)))
        same = M.read_raw("edb", "made_up", Path("nowhere"))[0]
    finally:
        M.record = keep_record
    peak = np.fft.rfftfreq(len(x250), 1.0 / FS)[np.argmax(np.abs(np.fft.rfft(x250)))]
    check("a 333 Hz record is brought to 250 Hz: 60 s, a 10 Hz sine still 10 Hz", fs_in == 333
          and abs(len(x250) - 60 * FS) <= 1 and abs(peak - 10.0) < 0.05, f"{len(x250)} samples, {peak:.3f} Hz")
    check("a 250 Hz record is left as it is", np.array_equal(same, raw))

    print("judge")
    per = {"icentia11k/a": made_record(), "edb/b": made_record(), "fantasia/c": made_record()}
    lines, passed, bars = M.judge(per, [], True, [])
    check("records that agree: PASS", passed is True, lines[-1])
    check("the EC57 lines are printed both ways", sum("(reported) EC57" in x for x in lines) == 6)
    p2 = copy.deepcopy(per)
    row = {"start_sec": 400.0, "only_train": [[100000, "N"]], "only_app": [], "changed": [], "margin": 0.5}
    p2["edb/b"] = made_record(b1=[row])
    got = M.judge(p2, [], True, [])
    check("one B1 difference: FAIL, the window named", got[1] is False and got[2]["B1"] is False
          and any("edb/b at 400 s (1 with no partner, 0 of another class)" in x for x in got[0]))
    check("the moves printed", any("(reported) the paired beats moved: 0 ms 1300, 4 ms 20 (largest 4 ms)" in x
                                   for x in lines), "; ".join(x for x in lines if "moved" in x)[:200])
    p2 = copy.deepcopy(per)
    p2["fantasia/c"] = made_record(g1_beat=[{"start_sec": 500.0, "train": 0.95, "app": 0.85}])
    check("one G1 difference: FAIL", M.judge(p2, [], True, [])[2]["G1"] is False)
    check("a quick look: not judged", M.judge(per, [], False, [])[1] is None)
    check("a source missing: not judged", M.judge(per, [], True, ["fantasia"])[1] is None)
    check("a record not read: not judged", M.judge(per, [("edb/x", "OSError: x")], True, [])[1] is None)

    print("main and the file")
    tmp = Path(tempfile.mkdtemp())
    check("no checkpoints: 1", M.main(["--checkpoints", str(tmp)]) == 1)
    text = (ROOT / "experiments" / "gate_beat_filter_eval.py").read_text()
    check("the file: no absolute path", not any(s in text for s in ("/Users/", "/home/", "/tmp/", "/mnt/", "C:\\")))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
