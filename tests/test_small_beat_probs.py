"""experiments/small_beat_probs.py without data or checkpoints.

    python tests/test_small_beat_probs.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import small_beat_probs as S  # noqa: E402

CHECKS = []
W = S.WIN


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def probs(regions, length=W, base=0.02):
    """Probabilities: background everywhere, then (start, end, class, q) regions where
    1 - P(background) = q, all on that class."""
    P = np.zeros((length, 4))
    P[:, 0] = 1 - base
    P[:, 1] = base
    for s, e, c, q in regions:
        P[s:e] = 0.0
        P[s:e, 0] = 1 - q
        P[s:e, c] = q
    return P


def mask(beats, length=W):
    """Expert mask: (centre, class) painted with the training half-widths."""
    y = np.zeros(length, np.uint8)
    for c, k in beats:
        h = S.HALF.get(k, S.HALF[S.N])
        y[max(0, c - h):c + h + 1] = k
    return y


@check("the constants: 150 ms is 37 samples, the mask half-widths 12 and 18, runs under 15 dropped")
def _():
    assert S.TOL == 37 and S.HALF[S.N] == 12 and S.HALF[S.PAC] == 12 and S.HALF[S.PVC] == 18
    assert S.MIN_RUN == 15


@check("a caught beat, a missed beat with a clear peak, and one the model does not see")
def _():
    y = mask([(1000, S.N), (2000, S.N), (3000, S.PVC)])
    P = probs([(990, 1011, 1, 0.9),               # caught: a 21-sample N run
               (1995, 2006, 1, 0.35),             # under argmax: q 0.35, background wins
               (3000, 3001, 3, 0.04)])            # nothing there
    rows, extra, fm = S.window_rows(P, y, 0, W)
    by = {r["centre"]: r for r in rows}
    assert not by[1000]["missed"] and by[2000]["missed"] and by[3000]["missed"]
    assert abs(by[2000]["peak"] - 0.35) < 1e-9 and S.clear(dict(by[2000], size_mv=0.2))
    assert by[3000]["peak"] < 0.1 and not by[3000]["deleted"]


@check("a run argmax made but post-processing deleted counts as deleted (within 150 ms)")
def _():
    y = mask([(1500, S.N)])
    P = probs([(1490, 1500, 1, 0.8)])             # 10 samples: deleted; centre 1495, 5 from the beat
    rows, _, _ = S.window_rows(P, y, 0, W)
    assert rows[0]["missed"] and rows[0]["deleted"] and rows[0]["peak"] > 0.7


@check("ignore-marked beats are never judged, but count as labels for the cost")
def _():
    y = mask([(1000, S.N)])
    y[2000 - 12:2013] = S.IGN
    P = probs([(990, 1011, 1, 0.9), (1995, 2005, 1, 0.4), (4000, 4010, 1, 0.4)])
    rows, extra, _ = S.window_rows(P, y, 0, W)
    assert [r["centre"] for r in rows] == [1000]
    assert extra[0.3] == [4000 + int(np.argmax(P[4000:4010, 1]))]     # near the ignore beat: not extra
    assert extra[0.5] == []


@check("extra peaks: far from labels and from model beats, and only in the owned part")
def _():
    y = mask([(1000, S.N)])
    P = probs([(990, 1011, 1, 0.9), (1030, 1034, 1, 0.6), (3000, 3021, 1, 0.9), (4500, 4504, 1, 0.25)])
    rows, extra, fm = S.window_rows(P, y, 0, W)
    assert len(extra[0.5]) == 0                   # 1030 is near the label; 3000 is a model beat
    assert fm == [3010]                           # the model's own beat far from labels
    assert len(extra[0.2]) == 1 and len(extra[0.3]) == 0
    _, extra2, fm2 = S.window_rows(P, y, 0, 2500)
    assert extra2[0.2] == [] and fm2 == []        # outside the owned part


@check("owned spans: overlapping windows split at the midpoint, isolated windows whole")
def _():
    sp = S.owned_spans([0, 2500, 20000])
    assert sp[0] == (0, 3750) and sp[1] == (1250, 5000) and sp[2] == (0, 5000)
    sp = S.owned_spans([2500, 0])                  # any order
    assert sp[1] == (0, 3750) and sp[0] == (1250, 5000)


@check("beats at a window edge are left out")
def _():
    y = mask([(5, S.N), (W - 5, S.N), (2500, S.N)])
    rows, _, _ = S.window_rows(probs([]), y, 0, W)
    assert [r["centre"] for r in rows] == [2500]


@check("bins and the reading rule as the docstring fixes them")
def _():
    assert S.prob_bin(0.5) == "0.5 or more" and S.prob_bin(0.49) == "0.3 to 0.5" and S.prob_bin(0.05) == "under 0.1"
    assert S.size_bin(0.29) == "under 0.3 mV" and S.size_bin(0.3) == "0.3 to 0.5 mV" and S.size_bin(0.5) == "0.5 mV and over"
    mk = lambda pk, d=False, mv=0.2: {"peak": pk, "deleted": d, "size_mv": mv}   # noqa: E731
    assert "sees them" in S.reading([mk(0.3), mk(0.05, True), mk(0.05), mk(0.05)])
    assert "does not see" in S.reading([mk(0.05)] * 4 + [mk(0.3)])
    assert "mixed" in S.reading([mk(0.3), mk(0.05), mk(0.05)])
    assert "nothing to read" in S.reading([mk(0.9, mv=0.8)])


@check("patient groups by the patch-on QRS")
def _():
    assert S.group_of(0.3) == S.GROUPS[1] and S.group_of(0.5) == S.GROUPS[2]
    assert S.group_of(None) == S.GROUPS[3] and S.group_of(float("nan")) == S.GROUPS[3]


@check("the table counts each size bucket and all sizes")
def _():
    ms = [{"peak": 0.6, "deleted": False, "size_mv": 0.2}, {"peak": 0.05, "deleted": True, "size_mv": 0.7}]
    lines = S.table(ms)
    assert len(lines) == 1 + len(S.SIZE_BINS) + 1
    assert lines[-1].split()[2] == "2"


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
