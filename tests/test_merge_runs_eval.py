"""experiments/merge_runs_eval.py without data or checkpoints.

    python tests/test_merge_runs_eval.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import merge_runs_eval as M  # noqa: E402

CHECKS = []
W = M.WIN


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def probs(regions, length=W):
    """Background everywhere, then (start, end, {class: p}) regions; the rest of the mass on background."""
    P = np.zeros((length, 4))
    P[:, 0] = 1.0
    for s, e, cl in regions:
        P[s:e] = 0.0
        for c, v in cl.items():
            P[s:e, c] = v
        P[s:e, 0] = 1.0 - sum(cl.values())
    return P


@check("a beat split between N and PAC: today two short runs, both dropped; merge one beat")
def _():
    P = probs([(1000, 1010, {1: 0.6, 2: 0.3}), (1010, 1018, {1: 0.3, 2: 0.6})])
    assert M.centres(M.now_mask(P)) == []
    mm = M.merge_mask(P)
    assert M.centres(mm) == [1009]
    assert set(mm[1000:1018].tolist()) == {1}          # N: summed 0.6*10 + 0.3*8 = 8.4 against 6.6 for PAC


@check("the class of a joined run is the one with the highest summed probability")
def _():
    P = probs([(2000, 2006, {1: 0.55, 3: 0.40}), (2006, 2020, {1: 0.40, 3: 0.55})])
    assert set(M.merge_mask(P)[2000:2020].tolist()) == {3}


@check("a short run of one class stays dropped; the 60 ms rule still holds")
def _():
    P = probs([(500, 510, {1: 0.9})])
    assert M.centres(M.now_mask(P)) == [] and M.centres(M.merge_mask(P)) == []


@check("beats apart stay apart; a clean beat is the same both ways")
def _():
    P = probs([(1000, 1025, {1: 0.9}), (1200, 1225, {3: 0.9})])
    assert M.centres(M.now_mask(P)) == M.centres(M.merge_mask(P)) == [1012, 1212]
    assert np.array_equal(M.now_mask(P), M.merge_mask(P))


@check("joined runs report how many classes they hold")
def _():
    P = probs([(100, 110, {1: 0.9}), (110, 120, {2: 0.9}), (300, 320, {1: 0.9})])
    assert M.joined_runs(P) == [(100, 120, 2), (300, 320, 1)]


@check("beats far from labels: only the owned part, away from the edges")
def _():
    labels = [1000, 3000]
    assert M.far_beats([1010, 2000, 3500, 10], labels, 0, W) == 2      # 2000 and 3500; 10 is at the edge
    assert M.far_beats([2000, 3500], labels, 2500, W) == 1


@check("counts back out of beat_scores' rates")
def _():
    sc = {"per_class": {"X": {"sensitivity": 0.9, "precision": 0.75, "support": 10}}}
    assert M.counts(sc, "X") == (9, 1, 3)


@check("the bars as the docstring fixes them")
def _():
    def sc(q, pac_s, pac_p, pvc_s, pvc_p, f1):
        return {"per_class": {"QRS (any beat)": {"sensitivity": q}, "PAC": {"sensitivity": pac_s, "precision": pac_p},
                              "PVC": {"sensitivity": pvc_s, "precision": pvc_p}}, "macro_f1": f1}
    base = sc(0.996, 0.806, 0.831, 0.833, 0.950, 0.897)
    good = sc(0.997, 0.802, 0.831, 0.834, 0.946, 0.897)
    b = M.bars(base, good, 16.2, 16.2)
    assert all(ok for ok, _ in b.values()), b
    assert not M.bars(base, base, 16.2, 16.2)["A"][0]                      # not higher
    assert not M.bars(base, good, 16.2, 16.3)["B"][0]                      # more far beats
    assert not M.bars(base, sc(0.997, 0.800, 0.831, 0.833, 0.950, 0.897), 1, 1)["C"][0]   # PAC sens -0.006
    assert not M.bars(base, sc(0.997, 0.806, 0.831, 0.833, 0.950, 0.896), 1, 1)["C"][0]   # macro F1 lower


@check("today's extraction is exactly clean_mask on the argmax")
def _():
    from munji_ai.models.beat_segmenter import clean_mask
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(4) * 0.3, size=W)
    assert np.array_equal(M.now_mask(P), np.asarray(clean_mask(P.argmax(axis=1))).astype(np.uint8))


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
