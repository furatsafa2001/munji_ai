"""experiments/gate_norm_comparator.py without data or checkpoints.

    python tests/test_gate_norm_comparator.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import gate_norm_comparator as G  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data import preprocess as pp  # noqa: E402

LINE = C.GATE_MIN_P["morphology"]
CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


@check("flips are counted each way, at the line (>= passes)")
def _():
    po = np.array([0.95, 0.89, LINE, 0.50, 0.91])
    pa = np.array([0.95, 0.91, 0.89, 0.50, LINE])
    f = G.flips(po, pa)
    assert f["windows"] == 5 and f["old_pass"] == 3 and f["app_pass"] == 3
    assert f["passed"] == 1 and f["refused"] == 1, f
    assert abs(f["max_diff"] - 0.02) < 1e-9


@check("the two gate functions keep each way's window means apart")
def _():
    calls = []

    def score(X, ren):
        calls.append(ren)
        return np.tile(np.array([[0.93, 0.93, 0.83, 0.83]]) + (0.04 if ren else 0.0), (len(X), 1))
    g = G.GateBoth(score)
    X = np.zeros((3, 5000), np.float32)
    assert not g.fn("old")(X).any()                  # mean 0.88: refused
    assert calls == [False]
    assert g.fn("app")(X).all() and calls == [False, True]
    assert np.allclose(g.p["old"][0], 0.88) and np.allclose(g.p["app"][0], 0.92)


@check("episodes found by one way only: overlap counts as the same episode")
def _():
    a = [(10.0, 40.0), (100.0, 130.0)]
    b = [(35.0, 60.0), (300.0, 330.0)]
    assert G.episode_diff(a, b) == (1, 1)
    assert G.episode_diff(a, a) == (0, 0)
    assert G.episode_diff([], b) == (0, 2)


@check("alert kinds: false only when judged, unlabelled when not")
def _():
    r = {"episodes": [1, 2, 3, 4], "true": [True, False, False, False], "judged": [True, True, False, True]}
    assert G.alert_kinds(r) == {"alerts": 4, "false": 2, "unlabelled": 1}


@check("stretches compared on the same grid")
def _():
    s1 = [{"start": 0.0, "usable": True, "alert": False}, {"start": 30.0, "usable": True, "alert": True}]
    s2 = [{"start": 0.0, "usable": False, "alert": False}, {"start": 30.0, "usable": True, "alert": True}]
    assert G.stretch_changes(s1, s2) == 1 and G.stretch_changes(s1, s1) == 0


@check("the comparator scores a record's beats once for both ways")
def _():
    n = []

    def fn(b, t):
        n.append(1)
        return np.arange(len(b), dtype=float)
    m = G.Memo(fn)
    b, t = np.ones((4, 10)), np.ones(5)
    assert np.array_equal(m(b, t), m(b.copy(), t.copy())) and len(n) == 1
    m(b * 2, t)
    assert len(n) == 2


@check("the app's way equals normalising each raw 5 s piece (renormalising a normalised window)")
def _():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal(5000)) * 0.01 + rng.standard_normal(5000) * 0.1
    w = pp.normalize(x)
    for i in range(4):
        a = pp.normalize(w[i * 1250:(i + 1) * 1250])
        b = pp.normalize(x[i * 1250:(i + 1) * 1250])
        assert np.allclose(a, b, atol=1e-6)


@check("the wide-baseline files read no gate (what the script reports)")
def _():
    lines = G.wide_baseline_check(ROOT)
    assert len(lines) == 2 and all("no gate, no gate normalisation" in s for s in lines), lines


@check("bar C's own pieces are imported unchanged (record_rule, summarise)")
def _():
    assert G.CA.record_rule.__module__ == "comparator_alert" and callable(G.CA.summarise)


if __name__ == "__main__":
    bad = 0
    for name, fn in CHECKS:
        try:
            fn()
            print(f"ok    {name}")
        except AssertionError as e:
            bad += 1
            print(f"FAIL  {name}: {e}")
    print("\nALL CHECKS PASSED" if not bad else f"\n{bad} FAILED")
    sys.exit(1 if bad else 0)
