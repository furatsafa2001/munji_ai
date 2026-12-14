"""The raw-signal golden generator (export/raw_golden.py), without data or checkpoints.

    python tests/test_raw_golden.py
"""

import sys
from pathlib import Path

import numpy as np
import scipy.signal as sig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C                                  # noqa: E402
from munji_ai.data import preprocess as pp                        # noqa: E402
from munji_ai.export import raw_golden as G                       # noqa: E402
from munji_ai.inference.pipeline import app_model_path, app_sos    # noqa: E402

FS = C.TARGET_FS
N_CLS = len(C.BEAT_CLASSES)


def ecg_like(sec, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * FS)) / FS
    x = 0.8 + 0.1 * np.sin(2 * np.pi * 0.3 * t) + 0.02 * rng.standard_normal(t.size)
    for b in np.arange(0.4, sec, 0.8):
        x += 1.2 * np.exp(-0.5 * ((t - b) / 0.012) ** 2)
    return x + 0.05 * np.sin(2 * np.pi * 60 * t)


def test_coefficients_are_the_apps():
    f = G.filter_coefficients()
    assert np.array_equal(f["sos"], app_sos()) and f["sos"].shape == (5, 6)
    assert np.array_equal(f["zi"], sig.sosfilt_zi(f["sos"]))
    assert f["block_samples"] == 125 and f["lookahead_samples"] == 1000


def test_filter_is_the_pipelines():
    x = ecg_like(30)
    assert np.allclose(G.model_path(x), app_model_path(x, FS), atol=1e-12)


def test_filter_in_pieces_is_the_same():
    """What the app does on a stream: push pieces of any size, carry the state, flush at the end."""
    x = ecg_like(30, seed=1)
    for size in (250, 37, 1, len(x)):
        s, out = G.StreamFilter(), []
        for i in range(0, len(x), size):
            out.append(s.push(x[i:i + size]))
        out.append(s.flush())
        assert np.allclose(np.concatenate(out), G.model_path(x), atol=1e-12), size


def test_a_block_is_final_once_its_look_ahead_is_there():
    x = ecg_like(20, seed=2)
    f = G.filter_coefficients()
    s, given = G.StreamFilter(), 0
    for sec in range(1, 21):
        given += len(s.push(x[(sec - 1) * FS:sec * FS]))
        ready = sec * FS - f["lookahead_samples"]
        assert given == max(0, ready // f["block_samples"] * f["block_samples"]), sec
    assert given + len(s.flush()) == len(x)


def test_the_first_device_path_is_not_the_apps():
    from munji_ai.inference.pipeline import causal_model_path
    x = ecg_like(30, seed=3)
    assert np.max(np.abs(G.model_path(x) - causal_model_path(x, FS))[30 * FS // 3:]) > 1e-3


def test_window_grid():
    assert G.window_starts(CASE := G.CASE_SEC * FS) == [0, 2500, 5000, 7500, 10000, 12500]
    assert G.N_WIN == 6
    assert G.window_starts(5000) == [0] and G.window_starts(4999) == []
    assert CASE // G.QLEN == 14


def test_frames_normalised_one_by_one():
    x = ecg_like(12)
    seen = []

    def gate(F):
        seen.append(F.copy())
        return np.full(len(F), 0.5)

    p = G.frame_scores(x, gate)
    assert len(p) == 2                                # 12 s: two whole 5 s frames
    for i in range(2):
        assert np.allclose(seen[0][i], pp.normalize(x[i * G.QLEN:(i + 1) * G.QLEN]), atol=1e-6)
    assert seen[0].dtype == np.float32


def test_dedup():
    W = [{"passed": True, "beats": [[100, "N"], [300, "N"], [2600, "PVC"]]},
         {"passed": False, "beats": [[2700, "N"]]},                       # refused: counts nothing
         {"passed": True, "beats": [[2637, "N"], [2638, "N"], [3000, "PAC"]]}]
    # 2637 is 37 samples (0.148 s) after 2600: dropped. 2638 is 0.152 s after: kept.
    assert G.dedup(W) == [[100, "N"], [300, "N"], [2600, "PVC"], [2638, "N"], [3000, "PAC"]]


def fake_beat(W):
    """A class-1 run at samples 100..119 of every window; elsewhere background."""
    P = np.zeros((len(W), G.BLEN, N_CLS), np.float32)
    P[:, :, 0] = 0.9
    P[:, :, 1] = 0.1
    P[:, 100:120, 0], P[:, 100:120, 1] = 0.2, 0.8
    return P


def test_run_case_all_pass():
    raw = ecg_like(G.CASE_SEC)
    res = G.run_case(raw, lambda F: np.full(len(F), 0.95), fake_beat)
    assert [w["start"] for w in res["windows"]] == G.window_starts(len(raw))
    assert all(w["passed"] for w in res["windows"])
    assert res["windows"][1]["frames"] == [2, 3, 4, 5]
    assert res["windows"][0]["beats"] == [[110, C.BEAT_CLASSES[1]]]
    assert [b[0] for b in res["beats"]] == [s + 110 for s in G.window_starts(len(raw))]
    assert abs(res["windows"][0]["min_argmax_margin"] - 0.6) < 1e-6


def test_run_case_line_and_refusals():
    raw = ecg_like(G.CASE_SEC)
    line = C.GATE_MIN_P["morphology"]

    def gate(F):                                      # frames 0-3 at the line, then low
        p = np.full(len(F), 0.5)
        p[:4] = line
        return p

    res = G.run_case(raw, gate, fake_beat)
    assert [w["passed"] for w in res["windows"]] == [True, False, False, False, False, False]
    assert res["windows"][0]["near_line"] and not res["windows"][1]["near_line"]
    assert res["beats"] == [[110, C.BEAT_CLASSES[1]]]
    assert all(w["beats"] for w in res["windows"])    # every window's beats are given


def test_flat_line_does_not_divide_by_zero():
    res = G.run_case(np.zeros(G.CASE_SEC * FS), lambda F: np.full(len(F), 0.5), fake_beat)
    assert np.all(res["model_path"] == 0) and len(res["windows"]) == 6


def test_pick():
    def st(start, beats, N=0, PAC=0, PVC=0, mm=0.95, passed=6, rhythm="(N"):
        return {"start": start, "beats": beats, "N": N, "PAC": PAC, "PVC": PVC,
                "min_mean": mm, "passed": passed, "rhythm": rhythm}
    cands = [("a", [st(0, 80, N=80, mm=0.97), st(17500, 80, N=70, PVC=10, mm=0.91),
                    st(35000, 80, N=60, PVC=20, mm=0.5, passed=3)]),
             ("b", [st(0, 70, N=60, PAC=10), st(17500, 90, N=90, rhythm="(AFIB", mm=0.93),
                    st(35000, 50, N=50, mm=0.2, passed=0)])]
    got = {k: (r, s["start"]) for k, (r, s) in G.pick(cands).items()}
    assert got["regular"] == ("a", 0)
    assert got["pvc"] == ("a", 17500)                 # all windows pass beats more PVCs refused
    assert got["pac"] == ("b", 0)
    assert got["af"] == ("b", 17500)
    assert got["noisy"] == ("a", 35000)               # mixed beats all refused
    assert len(set(got.values())) == len(got)


def test_case_json_keys():
    raw = ecg_like(G.CASE_SEC)
    res = G.run_case(raw, lambda F: np.full(len(F), 0.95), fake_beat)
    c = G.case_json("regular", "why", "made up", raw, res)
    assert len(c["raw_mv"]) == len(c["model_path_mv"]) == G.CASE_SEC * FS
    assert len(c["p_usable"]) == 14 and len(c["windows"]) == 6
    assert set(c["windows"][0]) == {"start", "frames", "mean_p_usable", "passed", "near_line",
                                    "min_argmax_margin", "beats"}


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL  {name}: {e}")
    print("all passed" if not fails else f"{fails} failed")
    sys.exit(1 if fails else 0)
