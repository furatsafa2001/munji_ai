"""experiments/gate_beat_filter_why.py: the three signals and the two parts of their distance on built ECGs, the hum,
the cause, a beat's detail, a window looked at with made-up answers, and a whole record with a hum stretch through
stand-in models, from step 4's job to the pictures (no data, no trained models).

    python tests/test_gate_beat_filter_why.py

Expected (written 15 December 2026, before the first run)
    parts       a clean built ECG: both parts under 2 uV after the first 30 s; with 0.3 mV of 50 Hz hum the notch part
                over 10 uV and the look-ahead part under 2 uV; with 60 Hz hum the notch part over 2 uV (the training
                filter keeps some of it); a 3 mV step: the look-ahead part near it over 4 times what it is far from it
    hum         0.3 mV of 50 Hz reads 300 uV within 5% at 50 Hz and under 5 uV at 60 Hz; the same for 60 Hz
    cause       as the app: notch; as training: look-ahead; as neither: both; as both: unclear
    detail      in a window of three beats, the one with the lowest peak and the shortest region is the weakest
                (chance 1 in 3), its region and peak read back, and the other signals' run and peak there
    look        made-up beats: the whole-recording cascade's beats as the training filter's: look-ahead; as the app's:
                notch; step 4's row found again (reproduced)
    record      a built record with 0.5 mV of 50 Hz hum from 60 to 120 s, a gate that turns a frame down where it sees
                50 Hz: step 4 names gate windows over the hum; looked at again, every one is reproduced and its cause
                is the notch, and the windows wholly inside the hum read 500 uV of it; main writes the results and
                the pictures
"""

import copy
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

for mod in ("gate_beat_filter_eval", "gate_beat_filter_why"):
    spec = importlib.util.spec_from_file_location(mod, ROOT / "experiments" / f"{mod}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[mod] = m
    spec.loader.exec_module(m)
G, W = sys.modules["gate_beat_filter_eval"], sys.modules["gate_beat_filter_why"]

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def raw_ecg(sec: float, seed: int = 0) -> tuple:
    """(raw mV, time s): narrow QRS complexes at 72 bpm with T waves, baseline wander and a little noise."""
    n = int(sec * FS)
    t = np.arange(n) / FS
    rng = np.random.default_rng(seed)
    x = 0.3 * np.sin(2 * np.pi * 0.25 * t) + 0.1 * np.sin(2 * np.pi * 0.07 * t) + rng.normal(0, 0.01, n)
    for c in np.arange(0.6, sec - 0.6, 60.0 / 72.0):
        x += np.exp(-0.5 * ((t - c) / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((t - c - 0.03) / 0.012) ** 2)
        x += 0.25 * np.exp(-0.5 * ((t - c - 0.28) / 0.06) ** 2)
    return x, t


def stub_models():
    """A gate that turns a frame down (0.5) where 50 Hz is over 5% of the frame's spread, else 0.95; the beat model
    of test_gate_beat_filter_eval.py (smooth probabilities around every positive lobe)."""
    from scipy.ndimage import gaussian_filter1d

    k = int(round(50 * W.QLEN / FS))

    def gate(frames):
        f = np.asarray(frames, np.float64)
        amp = np.abs(np.fft.rfft(f, axis=1))[:, k] * 2.0 / f.shape[1]
        return np.where(amp > 0.05 * (f.std(axis=1) + 1e-12), 0.5, 0.95)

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


def probs_with(regions_: list) -> np.ndarray:
    """(BLEN, classes): background everywhere but the given (first, end, peak) runs of N."""
    pr = np.zeros((W.BLEN, len(C.BEAT_CLASSES)), np.float32)
    pr[:, 0] = 1.0
    for a, e, peak in regions_:
        pr[a:e, 0] = 1.0 - peak
        pr[a:e, C.BEAT_CLASS_ID["N"]] = peak
    return pr


def main() -> int:
    print("parts")
    x, t = raw_ecg(240.0)
    far = (60 * FS, 90 * FS)
    clean = W.parts(W.signals(x), *far)
    check("a clean ECG: both parts under 2 uV", clean["notch_uv"] < 2 and clean["lookahead_uv"] < 2, str(clean))
    h50 = W.parts(W.signals(x + 0.3 * np.sin(2 * np.pi * 50 * t)), *far)
    check("0.3 mV of 50 Hz: the notch part over 10 uV, the look-ahead part under 2 uV",
          h50["notch_uv"] > 10 and h50["lookahead_uv"] < 2, str(h50))
    h60 = W.parts(W.signals(x + 0.3 * np.sin(2 * np.pi * 60 * t)), *far)
    check("0.3 mV of 60 Hz: the notch part over 2 uV (the training filter keeps some)", h60["notch_uv"] > 2, str(h60))
    s_step = W.signals(x + 3.0 * (t >= 120.0))
    near, away = W.parts(s_step, 112 * FS, 128 * FS), W.parts(s_step, *far)
    check("a 3 mV step: the look-ahead part near it over 4 times what it is far away",
          near["lookahead_uv"] > 4 * away["lookahead_uv"], f"{near['lookahead_uv']:.2f} and {away['lookahead_uv']:.2f}")

    print("hum")
    a = W.hum(x + 0.3 * np.sin(2 * np.pi * 50 * t), 60 * FS, 80 * FS)
    b = W.hum(x + 0.3 * np.sin(2 * np.pi * 60 * t), 60 * FS, 80 * FS)
    check("0.3 mV of 50 Hz reads 300 uV at 50 Hz, little at 60", abs(a["50"] - 300) < 15 and a["60"] < 5, str(a))
    check("0.3 mV of 60 Hz reads 300 uV at 60 Hz, little at 50", abs(b["60"] - 300) < 15 and b["50"] < 5, str(b))

    print("cause")
    check("as the app: notch; as training: look-ahead; neither: both; both: unclear",
          (W.cause(True, False), W.cause(False, True), W.cause(False, False), W.cause(True, True))
          == ("notch", "look-ahead", "both", "unclear"))

    print("detail")
    pr = probs_with([(500, 530, 0.99), (1500, 1530, 0.98), (2500, 2516, 0.60)])
    other = probs_with([(500, 530, 0.99), (1500, 1530, 0.98), (2503, 2513, 0.55)])
    probs = {"train": pr, "whole": pr, "app": other}
    d = W.detail([2508, "N"], "train", 0, probs)
    check("the beat with the lowest peak and the shortest region: the weakest, chance 1 in 3", d["found"]
          and d["weakest"] and abs(d["chance"] - 1 / 3) < 1e-9 and d["region"] == 16 and abs(d["peak"] - 0.6) < 1e-6,
          str({k: d.get(k) for k in ("region", "peak", "weakest", "chance")}))
    check("the other signals there: the app's run of 10 samples, peak 0.55; whole's 16",
          d["elsewhere"]["app"]["longest_run"] == 10 and abs(d["elsewhere"]["app"]["peak"] - 0.55) < 1e-6
          and d["elsewhere"]["whole"]["longest_run"] == 16, str(d["elsewhere"]))
    d2 = W.detail([515, "N"], "train", 0, probs)
    check("a strong beat is not the weakest", d2["found"] and not d2["weakest"])

    print("look")
    n, s = 120 * FS, 40 * FS
    sig = {k: np.zeros(n) for k in W.SIGNALS}
    raw = np.zeros(n)
    two = probs_with([(500, 530, 0.99), (2500, 2516, 0.60)])
    one = probs_with([(500, 530, 0.99)])
    row = {"start_sec": s / FS, "only_train": [[s + 2508, "N"]], "only_app": [], "changed": [], "margin": 0.4}
    win = {"key": "edb/x", "kind": "B1", "start": s, "row": row}
    got, pic = W.look("edb/x", win, raw, sig, {}, {"train": {s: two}, "whole": {s: two}, "app": {s: one}})
    check("whole as training: look-ahead; step 4's row found again", got["cause"] == "look-ahead" and got["reproduced"]
          and len(got["beats"]) == 1 and got["beats"][0]["kept_by"] == "train", str({k: got[k] for k in ("cause",)}))
    got, _ = W.look("edb/x", win, raw, sig, {}, {"train": {s: two}, "whole": {s: one}, "app": {s: one}})
    check("whole as the app: notch", got["cause"] == "notch")
    bad = copy.deepcopy(win)
    bad["row"]["only_train"] = [[s + 2600, "N"]]
    got, _ = W.look("edb/x", bad, raw, sig, {}, {"train": {s: two}, "whole": {s: one}, "app": {s: one}})
    check("another row than step 4's: not reproduced", not got["reproduced"])

    print("record")
    raw, t = raw_ecg(240.0, seed=3)
    raw = raw + 0.5 * np.sin(2 * np.pi * 50 * t) * ((t >= 60) & (t < 120))
    keep = (G.read_raw, G.models, G.checked)
    tmp = Path(tempfile.mkdtemp())
    try:
        G.read_raw = lambda ds, name, root: (raw, np.array([], np.int64), np.array([], str), FS)
        G.models = lambda g, b: stub_models()
        key, step4, note = G.record_job(("edb", "made_up", "nowhere", "g.pt", "b.pt"))
        check("step 4's job ran and named gate windows over the hum", step4 is not None and step4["g1"]["beat"]
              and step4["g1"]["rate"], note or f"{len(step4['g1']['beat'])} beat, {len(step4['g1']['rate'])} rate")
        wins = W.named({key: step4})
        check("named: G1 beat windows first, then G1 rate", [w["kind"] for w in wins][:1] == ["G1 beat"]
              and sorted({w["kind"] for w in wins}) == sorted({"G1 beat", "G1 rate"} | {w["kind"] for w in wins}))
        _, rows, note = W.record_job(("edb", "made_up", "nowhere", "g.pt", "b.pt", wins))
        check("looked at again: every window reproduced, its cause the notch", rows is not None
              and all(r["reproduced"] and r["cause"] == "notch" for r, _ in rows),
              note or "; ".join(f"{r['start_sec']:.0f} s {r['cause']}" for r, _ in rows[:4]))
        inside = [r for r, _ in rows or [] if r["kind"] == "G1 beat" and 60 <= r["start_sec"] <= 100]
        check("the hum read in the windows wholly inside it: 50 Hz 500 uV within 5%", inside
              and all(abs(r["hum_uv"]["50"] - 500) < 25 for r in inside),
              ", ".join(f"{r['hum_uv']['50']:.0f}" for r in inside))
        (tmp / "results.json").write_text(json.dumps({"records": {key: step4}}, default=float))
        G.checked = lambda c, e: ({"gate": Path("g.pt"), "beat": Path("b.pt")}, "")
        code = W.main(["--results", str(tmp / "results.json"), "--workers", "1", "--out", str(tmp / "why"),
                       "--pictures", "2"])
        out = json.loads((tmp / "why" / W.OUT_FILE).read_text())
        pics = sorted((tmp / "why" / "pictures").glob("*.png"))
        check("main: the results and 2 pictures written", code == 0 and out["rows"] and len(pics) == 2,
              f"{len(pics)} pictures")
        check("main: E1 and E2 printed", sum(x.startswith(("E1.", "E2.")) for x in out["lines"]) == 2)
        G.checked = lambda c, e: (None, "refused")
        check("main: refused checkpoints: 1", W.main(["--results", str(tmp / "results.json")]) == 1)
        check("main: no results: 1", W.main(["--results", str(tmp / "nothing.json")]) == 1)
    finally:
        G.read_raw, G.models, G.checked = keep

    print("the file")
    text = (ROOT / "experiments" / "gate_beat_filter_why.py").read_text()
    check("no absolute path", not any(s in text for s in ("/Users/", "/home/", "/tmp/", "/mnt/", "C:\\")))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
