"""experiments/chip_hp_eval.py: the chip's high-pass at the spec's edge, the bars on made-up totals, and the two parts
on built data (no real data, no trained models).

    python tests/test_chip_hp_eval.py

Expected (ours, computed in the task's brief; written 22 December 2026, before the first run)
    T1  chip_front at 0.05 Hz, a steady sine's gain: 0.7071 (-3.01 dB) at 0.05 Hz, 0.995 at 0.5 Hz, 0.9988 at 1 Hz
        (each within 0.002)
    T2  its phase (scipy.signal.freqz of the same first-order filter): 45.0, 5.71 and 2.86 degrees at 0.05, 0.5 and
        1 Hz (within 0.05)
    T3  a steady level: zero from the first sample
    T4  tests/test_windowed_path.ecg(600, 250), the app's path against the whole-recording cascade
        (sosfiltfilt(app_sos(), x, padlen=0)) after 30 s, largest and RMS uV (each within 0.05): no chip 4.30 and 0.55;
        0.05 Hz 9.13 and 2.74; 0.023 Hz 6.44 and 1.41; 0.35 Hz 40.70 and 17.57
    T5  the same signal, the app's path with the chip against without it: 0.05 Hz 5.85 and 2.58; 0.023 Hz 2.69 and
        1.19; 0.35 Hz 40.07 and 17.46
    T6  the judging, on made-up totals: each bar passes at its edge and fails one past it (A1 to A4, B1 to B3)
    T7  the old scripts unchanged: tests/test_filter_window_eval.py and tests/test_gate_beat_filter_eval.py pass as
        before (started here, side by side, each on its own)
    and, so that each part compares the signals it says: Part A on the fake world of tests/test_filter_path_eval.py
    has the app's column and the chip's at 0.05 Hz; Part B on a built ECG measures the distance between the app's
    filter and the app's filter after the chip; record_job without filters still compares the training filter with
    the app's; a kept record is read back, and a quick try is not judged.

Added for F2, several values of --chip-hz (ours, computed in its brief; written 23 December 2026, before the first run)
    T4  0.02 Hz 6.13 and 1.27; 0.01 Hz 5.13 and 0.83
    T5  0.02 Hz 2.34 and 1.03; 0.01 Hz 1.17 and 0.52
    T8  --chip-hz 0.05 alone, on results kept the way F1 kept them (run_model and record_job, F1's signature): F1's
        columns (training, 4 s, chip) and verdict, the same text as with no option, and nothing is computed again
    T9  --chip-hz 0.02 0.01: two columns and a verdict line for each value; each recording read once, its training and
        app signals run once; each value's kept results in its own folder, the same to the byte as that value run
        alone, and F1's left as they were; a value whose result is missing is made again alone
    T10 the bars are the same objects for every value: the same codes, words and limits (0.29; 7, 125 and 9), and a
        limit moved in one place moves for both values
"""

import contextlib
import copy
import hashlib
import inspect
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy import signal as sig

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments", ROOT / "tests"):
    sys.path.insert(0, str(p))

import chip_hp_eval as E  # noqa: E402
import filter_window_eval as W  # noqa: E402
import gate_beat_filter_eval as G  # noqa: E402
import test_filter_path_eval as FT  # noqa: E402
import test_gate_beat_filter_eval as GT  # noqa: E402
import test_windowed_path as WT  # noqa: E402
from munji_ai import config as C  # noqa: E402
from munji_ai.inference.pipeline import app_model_path, app_sos  # noqa: E402

FS = C.TARGET_FS
F1_SIGNALS = "ad1701372c3c210cc54f8def774eadc28a9f61d745eef7e7847314fe064ddbb4"      # app_and_chip as F1 ran it
OLD_TESTS = ("test_filter_window_eval.py", "test_gate_beat_filter_eval.py")
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def near(got, want, tol) -> bool:
    return all(abs(g - w) <= tol for g, w in zip(got, want))


def made_shock(caught=83, false=8) -> dict:
    """14 December's sizes: 83 sustained episodes and 666.9143 h of whole days, on which 8 false alarms are 0.288 a
    patient-day and 9 are 0.324."""
    side = {"arrest": {"sus_caught": 83, "sus_episodes": 83}, "days": {"false": 4, "hours": 666.9143}}
    chip = {"arrest": {"sus_caught": caught, "sus_episodes": 83}, "days": {"false": false, "hours": 666.9143}}
    return {"train": side, "w4": copy.deepcopy(side), "chip": chip}


def made_af(caught=180, false=2) -> dict:
    side = {"noaf": {"false": 2, "hours": 437.5}, "ep": {"long_caught": 180, "long_episodes": 187}}
    chip = {"noaf": {"false": false, "hours": 437.5}, "ep": {"long_caught": caught, "long_episodes": 187}}
    return {"train": side, "w4": copy.deepcopy(side), "chip": chip}


def made_b(beat=0, rate=0, differ=0, **ec57) -> dict:
    """Three made-up records, one a source; the windows that differ are spread over two of them. ec57: changes to
    the chip side's counts in EDB, as matched=..., PVC_tp=..."""
    row = {"start_sec": 400.0, "only_train": [[100000, "N"]], "only_app": [], "changed": [], "margin": 0.5}
    gate = {"start_sec": 500.0, "train": 0.95, "app": 0.85}
    per = {"icentia11k/a": GT.made_record(b1=[row] * (differ // 2), g1_beat=[gate] * (beat // 2)),
           "edb/b": GT.made_record(b1=[row] * (differ - differ // 2), g1_beat=[gate] * (beat - beat // 2)),
           "fantasia/c": GT.made_record()}
    per["edb/b"]["g1"]["rate"] = [gate] * rate
    counts = {"labels": 100000, "detected": 100000, "matched": 99900, "PAC": {"tp": 700, "fp": 6200, "fn": 380},
              "PVC": {"tp": 3500, "fp": 74, "fn": 107}}
    for side in G.WAYS:
        per["edb/b"]["ec57"][side] = copy.deepcopy(counts)
    for k, v in ec57.items():
        c, _, what = k.partition("_")
        chip = per["edb/b"]["ec57"]["app"]
        if what:
            chip[c][what] += v
        else:
            chip[c] += v
    return per


def bar(rows, code):
    return next(r[3] for r in rows if r[0] == code)


def several_values(tmp: Path, w: dict) -> None:
    """T8 to T10, on the fake world for Part A and a built ECG for Part B. Nothing here reads real data."""
    from munji_ai.eval import af_alarm_rate as AF
    from munji_ai.eval import false_alarm_rate as FA

    raw, r = GT.raw_ecg(180.0, seed=2)
    tmp.mkdir()
    ckpt = {"gate": tmp / "g.pt", "beat": tmp / "b.pt"}
    for k, f in ckpt.items():
        f.write_text(k)
    f1, both = tmp / "keep", (0.02, 0.01)
    job = ("edb", "made_up", str(w["raw"]), str(ckpt["gate"]), str(ckpt["beat"]))
    calls = {}

    def count(where, name, real=None):
        """where.name counts its calls and still does its work (or real's)."""
        own = getattr(where, name)

        def counted(*a, **k):
            calls[name] = calls.get(name, 0) + 1
            return (real or own)(*a, **k)
        setattr(where, name, counted)
        return lambda: setattr(where, name, own)

    def run(*argv):
        calls.clear()
        return FT.quiet(E.main, ["--raw", str(w["raw"]), "--cache", str(w["cache"]), "--shock-models", str(w["sm"]),
                                 "--rhythm-models", str(w["rm"]), "--keep", str(f1), "--workers", "1", *argv])

    def files(folder):
        return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*__*.json"))}

    def last(text, what="VERDICT"):
        return [v for v in text.splitlines() if v.startswith(what)]

    def alone(hz, folder):
        """One value kept the way F1 kept 0.05 Hz: filter_window_eval's run_model and gate_beat_filter_eval's
        record_job, neither through this script's own passes."""
        for model, models in (("shockable", w["sm"]), ("rhythm", w["rm"])):
            FT.quiet(W.run_model, model, models, w["cache"], w["raw"], torch.device("cpu"), E.LOOKS, hz, False, None,
                     False, folder)
        _, got, note = G.record_job(job, lambda x: {"train": app_model_path(x, FS),
                                                    "app": app_model_path(W.chip_front(x, hz), FS)})
        assert got is not None, note
        E.R.keep(E.R.kept_file(folder / E.B_FOLDER, "edb", "made_up"), E.signature_b(ckpt, hz),
                 json.loads(json.dumps(got, default=float)))

    undo = [count(G, "read_raw", lambda *a: (raw, r, np.array(["N"] * len(r)), FS)),
            count(G, "models", lambda *a: GT.stub_models()), count(G, "checked", lambda *a: (ckpt, "")),
            count(G, "plan", lambda *a: ([("edb", "made_up")], [])), count(G, "path"), count(W, "read"),
            count(W, "windowed_model_path"), count(FA, "window_scores"), count(AF, "window_scores"),
            count(E, "app_model_path")]
    try:
        print("T8: --chip-hz 0.05 alone, from what F1 kept")
        check("F1's two signals are word for word as F1 ran them, so its kept results still count",
              hashlib.sha256(inspect.getsource(E.app_and_chip).encode()).hexdigest() == F1_SIGNALS)
        alone(0.05, f1)
        kept_f1 = files(f1)
        (_, text), work = run("--chip-hz", "0.05"), dict(calls)
        (_, default), again = run(), dict(calls)
        head = [v.split() for v in text.splitlines() if v.split()[:1] == ["training"]]
        check("the columns are F1's: training, 4 s, chip", head == [["training", "4", "s", "chip"]] * 2, str(head[:1]))
        check("nothing is computed again", all(set(c) == {"checked", "plan"} for c in (work, again)), str(work))
        check("the same text and verdict as with no option", text.splitlines()[:-1] == default.splitlines()[:-1]
              and len(last(text)) == 1, last(text)[0])
        f1_json = json.loads((f1 / E.OUT_FILE).read_text())
        totals = {m: d["totals"] for m, d in f1_json["part_a"].items()}
        rows = E.judge_a(totals["shockable"], totals["rhythm"]) + E.judge_b(f1_json["part_b"]["records"])
        check("and it is the verdict on what F1 kept", last(text) == ["VERDICT: " + E.verdict(rows)]
              and [v[0] for v in f1_json["rows"]] == list(E.ALL_BARS))

        print("T9: --chip-hz 0.02 0.01, one pass")
        (rc, text), work = run("--part", "A", "--chip-hz", "0.02", "0.01"), dict(calls)
        n = len([k for k in kept_f1 if not k.startswith(E.B_FOLDER)])
        head = [v.split() for v in text.splitlines() if v.split()[:1] == ["training"]]
        check("two columns beside the training filter and the app's", rc == 0
              and head == [["training", "4", "s", "0.02", "Hz", "0.01", "Hz"]] * 2, str(head[:1]))
        check("a verdict line for each value", "; ".join(last(text))
              == "; ".join(f"VERDICT: {hz:g} Hz: not judged (one part)" for hz in both), "; ".join(last(text)))
        check(f"Part A: {n} recordings read once each, with four signals scored and three filtered by the app's path",
              (work["read"], work["window_scores"], work["windowed_model_path"]) == (n, 4 * n, 3 * n), str(work))
        (rc, text), work = run("--part", "B", "--chip-hz", "0.02", "0.01"), dict(calls)
        check("Part B: the record read once, the app's filter once and each value once", rc == 0 and
              (work["read_raw"], work["app_model_path"], work["path"]) == (1, 3, 3), str(work))
        for hz in both:
            alone(hz, tmp / f"alone{hz:g}")
            mine, want = files(f1 / f"hz{hz:g}"), files(tmp / f"alone{hz:g}")
            check(f"{hz:g} Hz: kept in hz{hz:g}/, the same to the byte as run alone", mine == want
                  and len(mine) == n + 1, f"{len(mine)} files")
        check("what F1 kept is as it was", {k: v for k, v in files(f1).items() if not k.startswith("hz")} == kept_f1)
        gone = next((f1 / "hz0.01" / "rhythm").glob("*.json"))
        gone.unlink()
        E.R.kept_file(f1 / "hz0.02" / E.B_FOLDER, "edb", "made_up").unlink()
        (rc, text), work = run("--chip-hz", "0.02", "0.01"), dict(calls)
        check("a value whose result is missing is made again alone", rc == 0 and "(0.01 Hz only)" in text
              and (work["read"], work["read_raw"], work["path"]) == (1, 1, 2)
              and all(files(f1 / f"hz{hz:g}") == files(tmp / f"alone{hz:g}") for hz in both), str(work))
        check("the whole command names each value's verdict", [v.split(":")[1] for v in last(text)]
              == [" 0.02 Hz", " 0.01 Hz"], "; ".join(last(text)))

        print("T10: the same bars for every value")
        got = [json.loads((f1 / f"hz{hz:g}" / E.OUT_FILE).read_text())["rows"] for hz in both]
        words = [[v[:2] for v in rows] for rows in (f1_json["rows"], *got)]
        check("the same codes, words and limits as F1's", words[0] == words[1] == words[2] and len(words[0]) == 7)
        check("the limits are F1's: 0.29; 7, 125 and 9", (E.R.WCD_GOAL, E.MAX_BEAT_WINDOWS, E.MAX_DIFFER,
                                                           E.MAX_CLASS_BEATS) == (0.29, 7, 125, 9))
        limits = E.R.WCD_GOAL, E.MAX_DIFFER
        E.R.WCD_GOAL, E.MAX_DIFFER = -1.0, -1
        try:
            _, text = run("--chip-hz", "0.02", "0.01")
        finally:
            E.R.WCD_GOAL, E.MAX_DIFFER = limits
        moved = last(text, "  A2 "), last(text, "  B2 ")
        check("a limit moved in one place moves for both values", [len(v) for v in moved] == [2, 2]
              and all(v.endswith("FAIL") for v in moved[0] + moved[1]))
        for bad in (["0"], ["0.02", "200"]):
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    run("--chip-hz", *bad)
                stopped = False
            except SystemExit as e:
                stopped = e.code == 2
            check(f"--chip-hz {' '.join(bad)} is refused", stopped)
    finally:
        for u in undo:
            u()


def main() -> int:
    old = {t: subprocess.Popen([sys.executable, "-B", str(ROOT / "tests" / t)], cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8") for t in OLD_TESTS}

    print("T1 to T3: the chip's high-pass at the spec's edge")
    check("the spec's edge is 0.05 Hz, the look-ahead the app's 4 s", E.CHIP_SPEC_HZ == 0.05 and E.LOOKS == (4.0,))
    t = np.arange(600 * FS) / FS
    gains = []
    for hz in (0.05, 0.5, 1.0):
        s = np.sin(2 * np.pi * hz * t)
        y = W.chip_front(s, E.CHIP_SPEC_HZ)[100 * FS:]                  # 500 s: whole periods of each
        gains.append(float(np.sqrt(np.mean(y ** 2) / np.mean(s[100 * FS:] ** 2))))
    check("T1 gain 0.7071, 0.995 and 0.9988 at 0.05, 0.5 and 1 Hz", near(gains, (0.7071, 0.995, 0.9988), 0.002),
          ", ".join(f"{g:.4f}" for g in gains))
    b, a = sig.butter(1, E.CHIP_SPEC_HZ / (FS / 2.0), btype="high")
    _, h = sig.freqz(b, a, worN=[0.05, 0.5, 1.0], fs=FS)
    deg = np.degrees(np.angle(h))
    check("T2 phase 45.0, 5.71 and 2.86 degrees", near(deg, (45.0, 5.71, 2.86), 0.05),
          ", ".join(f"{d:.2f}" for d in deg))
    level = W.chip_front(np.full(500, 0.7), E.CHIP_SPEC_HZ)
    check("T3 a steady level: zero from the first sample", np.max(np.abs(level)) < 1e-9, f"{np.max(np.abs(level)):.1e}")

    print("T4, T5: the app's path on the synthetic ECG, uV largest and RMS after 30 s")
    x = WT.ecg(600, FS)
    full = sig.sosfiltfilt(app_sos(), x, padlen=0)
    plain = app_model_path(x, FS)
    got = WT.dist_uv(plain, full, FS)
    check("T4 no chip: 4.30 and 0.55", near(got, (4.30, 0.55), 0.05), f"{got[0]:.2f}, {got[1]:.2f}")
    for hz, from_full, from_app in ((0.05, (9.13, 2.74), (5.85, 2.58)), (0.023, (6.44, 1.41), (2.69, 1.19)),
                                    (0.02, (6.13, 1.27), (2.34, 1.03)), (0.01, (5.13, 0.83), (1.17, 0.52)),
                                    (0.35, (40.70, 17.57), (40.07, 17.46))):
        y = app_model_path(W.chip_front(x, hz), FS)
        g4, g5 = WT.dist_uv(y, full, FS), WT.dist_uv(y, plain, FS)
        check(f"T4 chip {hz:g} Hz, from the cascade: {from_full[0]:.2f} and {from_full[1]:.2f}",
              near(g4, from_full, 0.05), f"{g4[0]:.2f}, {g4[1]:.2f}")
        check(f"T5 chip {hz:g} Hz, from the app's path without it: {from_app[0]:.2f} and {from_app[1]:.2f}",
              near(g5, from_app, 0.05), f"{g5[0]:.2f}, {g5[1]:.2f}")

    print("T6: the bars, each at its edge and one past it")
    A = E.judge_a
    good = A(made_shock(), made_af())
    check("the bars are A1 to A4 and B1 to B3", [r[0] for r in good + E.judge_b(made_b())] == list(E.ALL_BARS))
    check("A1: 83 of 83 passes, 82 fails", bar(good, "A1") is True
          and bar(A(made_shock(caught=82), None), "A1") is False)
    check("A2: 8 false alarms (0.288 a patient-day) pass, 9 (0.324) fail", bar(good, "A2") is True
          and bar(A(made_shock(false=9), None), "A2") is False)
    check("A3: 180 (the training filter's) passes, 179 fails", bar(good, "A3") is True
          and bar(A(None, made_af(caught=179)), "A3") is False)
    check("A4: 2 (the training filter's) pass, 3 fail", bar(good, "A4") is True
          and bar(A(None, made_af(false=3)), "A4") is False)
    B = E.judge_b
    check("B1: 7 beat windows pass, 8 fail; one rate window fails", bar(B(made_b(beat=7)), "B1") is True
          and bar(B(made_b(beat=8)), "B1") is False and bar(B(made_b(rate=1)), "B1") is False)
    check("B2: 125 windows pass, 126 fail", bar(B(made_b(differ=125)), "B2") is True
          and bar(B(made_b(differ=126)), "B2") is False)
    check("B3: PVC and PAC tp and fp 9 beats off pass, 10 fail, either way",
          all(bar(B(made_b(**{k: 9 * s})), "B3") is True and bar(B(made_b(**{k: 10 * s})), "B3") is False
              for k in ("PVC_tp", "PVC_fp", "PAC_tp", "PAC_fp") for s in (1, -1)))
    check("B3: QRS the same to four places passes (4 beats of 100,000), one place off fails (10)",
          bar(B(made_b(matched=4)), "B3") is True and bar(B(made_b(matched=10)), "B3") is False
          and bar(B(made_b(detected=20)), "B3") is False)
    every = good + B(made_b(beat=7, differ=125))
    check("every bar at its edge: PASS", E.verdict(every).startswith("PASS"), E.verdict(every))
    v = E.verdict(A(made_shock(false=9), made_af()) + B(made_b(differ=126)))
    check("two bars past it: FAIL, with their names", v.startswith("FAIL: A2, B2 "), v)
    check("a part, or a bar with nothing to judge: not judged",
          E.verdict(good).startswith("not judged") and E.verdict(every, False, "a quick try").startswith("not judged")
          and E.verdict(A(made_shock(), made_af()) + B({})).startswith("not judged"))
    lines = E.lines_b(made_b(beat=8, differ=126), [])
    check("every window that differs is named", sum("edb/b at 400 s" in v or "icentia11k/a at 400 s" in v
                                                    for v in lines) == 126 and sum("at 500 s" in v for v in lines) == 8)

    print("Part B on a built ECG")
    raw, r = GT.raw_ecg(180.0, seed=2)
    keep = G.read_raw, G.models, G.checked, G.plan, E.signature_b
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        reads = []

        def read(ds, name, raw_root):
            reads.append(name)
            return raw, r, np.array(["N"] * len(r)), FS

        try:
            G.read_raw, G.models = read, lambda g, b: GT.stub_models()
            _, got, note = E.chip_job(("edb", "made_up", "nowhere", "g.pt", "b.pt"))
            chip = got and got[0.05]
            _, as_f1, _ = G.record_job(("edb", "made_up", "nowhere", "g.pt", "b.pt"), E.app_and_chip)
            _, before, _ = G.record_job(("edb", "made_up", "nowhere", "g.pt", "b.pt"))
            G.checked = lambda c, e: ({"gate": Path("g.pt"), "beat": Path("b.pt")}, "")
            G.plan = lambda raw_root, *lims: ([("edb", "made_up")], [])
            E.signature_b = lambda ckpt, hz: "made up"
            args = SimpleNamespace(checkpoints=tmp, exports=tmp, max_records=None, raw=tmp, keep=tmp, fresh=False,
                                   workers=1)
            reads.clear()
            (first, notes, missing), _ = FT.quiet(E.run_b, args, (0.05,))
            (again, _, _), _ = FT.quiet(E.run_b, args, (0.05,))
        finally:
            G.read_raw, G.models, G.checked, G.plan, E.signature_b = keep
        app = app_model_path(raw, FS)
        want = G.distance(app, app_model_path(W.chip_front(raw, 0.05), FS))
        check("it compares the app's filter with and without the chip", chip is not None and chip["distance"] == want,
              note or f"{want['rms_uv']:.2f} uV RMS, {want['max_uv']:.2f} uV at most")
        check("chip_job at 0.05 Hz gives what F1's record_job gave", as_f1 is not None and chip == as_f1)
        two = G.filtered(raw)
        check("record_job without filters: the training filter against the app's, as before",
              before["distance"] == G.distance(two["train"], two["app"]))
        check("a kept record is read back, not made again", reads == ["made_up"] and first == again
              and list(first[0.05]) == ["edb/made_up"] and not notes and not missing)

        print("Part A on the fake world")
        w = FT.fake_world(tmp / "world")
        argv = ["--part", "A", "--max-records", "1", "--raw", str(w["raw"]), "--cache", str(w["cache"]),
                "--shock-models", str(w["sm"]), "--rhythm-models", str(w["rm"]), "--keep", str(tmp / "keep")]
        seen, real = [], W.chip_front
        W.chip_front = lambda xx, hz, dhpf=False: seen.append((hz, dhpf)) or real(xx, hz, dhpf)
        try:
            rc, text = FT.quiet(E.main, argv)
        finally:
            W.chip_front = real
        kept = sorted(p.parent.name for p in (tmp / "keep").rglob("*.json"))
        check("the chip's high-pass at 0.05 Hz, its digital one off", seen and set(seen) == {(0.05, False)},
              str(sorted(set(seen))))
        check("both models run and kept, chip beside the app's filter, a quick try not judged", rc == 0
              and set(kept) == {"shockable", "rhythm"} and "every count, the app's filter" in text
              and "VERDICT: not judged (a quick try; one part)" in text, text.strip().splitlines()[-2])

        several_values(tmp / "several", w)

    print("T7: the old scripts")
    for name, p in old.items():
        text, _ = p.communicate(timeout=900)
        last = text.strip().splitlines()[-1] if text.strip() else ""
        check(f"T7 {name} passes as before", p.returncode == 0 and last in ("ALL CHECKS PASSED", "ALL PASS"), last)

    text = (ROOT / "experiments" / "chip_hp_eval.py").read_text()
    check("the script: no absolute path", not any(s in text for s in ("/Users/", "/home/", "/tmp/", "/mnt/", "C:\\")))

    print("\n" + ("ALL PASS" if ok else "SOME FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
