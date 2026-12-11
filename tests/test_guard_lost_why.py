"""Why the template guard did not keep two real pauses (experiments/guard_lost_why.py), on built signals: the guard's
run window by window, as template_guard_eval.py runs it; a pause lost with the template standing (a guard that never
calls it stale), explained in the window of now_p's alert; a pause lost with the template stale, where the window is
now_p's; and the run.

    python tests/test_guard_lost_why.py
"""

import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import guard_lost_why as L  # noqa: E402
import template_guard_eval as G  # noqa: E402
import test_template_guard as TG  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import beat_match as BMT  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
CHECK = L.CHECK
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def switches() -> tuple:
    return tuple(getattr(Q, s) for s in G.SWITCHES)


def run(v: str, *args) -> tuple:
    """guard_run and template_guard_eval.version_run, version v, on the same record."""
    try:
        G.set_version(v)
        return L.guard_run(*args), G.version_run(*args)
    finally:
        G.restore()


def main() -> int:
    xr, br, p_all = TG.pause_record()                       # 200 s, 96 bpm, a real pause from 147.2 to 154.7 s
    tpl_p = TG.median_shape(xr, p_all[p_all < int(50 * FS)])  # learnt on the P waves: the beats do not fit it
    tpl_q = TG.median_shape(xr, br[br < int(50 * FS)])        # the beats' own shape
    skip, cov = np.zeros(len(xr), bool), np.ones(len(xr), bool)
    sym = np.asarray(["N"] * len(br), dtype=object)

    print("The guard's run, window by window\n")
    got = {(v, k): run(v, xr, br, skip, None, br, cov, None, tp)
           for v in (L.NOW, L.GUARDED) for k, tp in (("p", tpl_p), ("q", tpl_q))}
    check("now_p and carry_g, with the template the beats fit and one they do not: every alert, window and count as "
          "template_guard_eval.version_run gives them", all(all(m[k] == t[k] for k in t) for m, t in got.values()))
    wp = [w for _, w in sorted(got[(L.GUARDED, "p")][0]["windows"].items())]
    on = [w["on"] for w in wp]
    i0 = on.index(False) if False in on else len(on)
    check("carry_g, the template learnt on the P waves: the template and the memory handed on until the guard calls "
          "it stale (its checks then over 30 not alike), then neither, to the end",
          0 < i0 < len(on) and all(on[:i0]) and not any(on[i0:]) and wp[i0]["bad"] > BMT.UPD_MONITOR_BAD
          and all(w["handed"] is not None for w in wp[:i0]) and all(w["handed"] is None for w in wp[i0:]),
          f"stale from the window ending at {(i0 * C.RULES_STRIDE_SEC + C.RULES_WINDOW_SEC):.1f} s, "
          f"{wp[i0]['bad'] if i0 < len(wp) else None} of {wp[i0]['checks'] if i0 < len(wp) else None}")
    wq = got[(L.GUARDED, "q")][0]["windows"].values()
    wn = got[(L.NOW, "p")][0]["windows"].values()
    check("... with the beats' own template: never stale, no check not alike; the app today: no guard, no memory",
          all(w["on"] and w["bad"] == 0 for w in wq)
          and all(w["on"] and w["checks"] is None and w["handed"] is None for w in wn))

    print("\nA pause lost with the template standing\n")
    keep_bad = BMT.UPD_MONITOR_BAD
    BMT.UPD_MONITOR_BAD = BMT.UPD_MONITOR_N                 # a guard that never calls the template stale
    try:
        rec = L.assemble(xr, br, skip, None, br, cov, 0.7, None, tpl_p, sym=sym, real=lambda f, x, a: True)
    finally:
        BMT.UPD_MONITOR_BAD = keep_bad
    out, strips = L.explain_record("icentia_new/p9_s00", rec)
    lines = L.why_lines(out)
    gaps = [round(r["gap_labelled"][0] / FS, 2) for r in out]
    check("the pause, labelled and real (its pause and its asystole alert), lost by carry_g with the template "
          "standing: found again on now_p's windows; the guard's verdict and its checks said; the replay of the window "
          "finds what the run found",
          len(out) == 2 and all(abs(g - TG.GAP[0]) < 0.05 for g in gaps) and len(strips) == 2
          and all(r["guard"]["on"] and r["guard"]["checks"] == BMT.UPD_MONITOR_N and r["guard"]["bad"] > keep_bad
                  and r["guard"]["since"] == C.RULES_WINDOW_SEC for r in out)
          and all(r["detail"]["carry"]["kinds"] == r["carry_ours"]["kinds"] for r in out),
          f"{[(r['t'], r['family'], r['guard']) for r in out]}")
    check("... what carry_g did: the P waves in the gap counted (by search-back, its memory empty), no beat of now_p's "
          "missed, no pause found; so the expected answer's a and d, not b and c",
          all(r["detail"]["extra"] and r["missed"] == [] and not (L.ABSENCE & set(r["carry_ours"]["kinds"]))
              and r["parts"] == {"a": True, "b": False, "c": False, "d": True} for r in out),
          f"{[(len(r['detail']['extra']), r['carry_ours']['kinds']) for r in out]}")
    check("the lines: the guard, both windows, the waves counted, the memory, the fits; then the totals",
          any(ln.startswith("  the guard: the template standing (100 of the last 100 checks not alike; so since 40 s)")
              for ln in lines)
          and any(ln.startswith("  carry_g counted ") for ln in lines)
          and any(ln.startswith("  the waves it counted in the gap, taken by {'accepted: search-back'") for ln in lines)
          and "  the expected answer: a yes, b no, c no, d yes" in lines
          and "Of the 2 lost alerts: carry_g had the template in 2, not in 0" in lines and "  all four: 0" in lines,
          "\n".join(lines))

    print("\nA pause lost with the template stale\n")
    rec2 = L.assemble(xr, br, skip, None, br, cov, 0.7, None, tpl_p, sym=sym, real=lambda f, x, a: True)
    kept, _ = L.explain_record("icentia_new/p8_s00", rec2)
    check("the guard as it is, stale long before the pause: carry_g keeps it, nothing lost", kept == [])
    fake = copy.deepcopy(rec2)
    fake["runs"][L.GUARDED]["eng"][CHECK] = [e for e in fake["runs"][L.GUARDED]["eng"][CHECK] if e[1] != "absence"]
    out2, strips2 = L.explain_record("icentia_new/p8_s00", fake)
    lines2 = L.why_lines(out2)
    check("its alerts taken away (lost with the template stale): the verdict said; the window ran as now_p's, so "
          "nothing counted or missed, the pause found, no window of the 60 s before differing; parts b only",
          len(out2) == 2 and len(strips2) == 2 and not any(r["guard"]["on"] for r in out2)
          and all(r["parts"] == {"a": False, "b": True, "c": False, "d": False} and r["differ"] == []
                  and r["detail"]["now"] == r["detail"]["carry"] for r in out2)
          and any(ln.startswith("  the guard: the template stale (") for ln in lines2)
          and "  the window ran as now_p's (no memory, no template): it found what now_p found" in lines2,
          "\n".join(lines2))
    check("the switches put back", switches() == G.DEFAULTS and BMT.UPD_MONITOR_BAD == keep_bad)

    print("\nThe pieces\n")
    js = {"records": {
        "icentia_new/a": {L.NOW: {CHECK: {"caught_real": {"absence": 2}}}, L.GUARDED: {CHECK: {"caught_real": {
            "absence": 1}}}},
        "icentia_new/b": {L.NOW: {CHECK: {"caught_real": {"brady": 1}}}, L.GUARDED: {CHECK: {"caught_real": {
            "brady": 1}}}},
        "cinc/c1": {L.NOW: {"true": True, "raised": {CHECK: True}},
                    L.GUARDED: {"true": True, "raised": {CHECK: False}}},
        "cinc/c2": {L.NOW: {"true": True, "raised": {CHECK: True}},
                    L.GUARDED: {"true": True, "raised": {CHECK: True}}}}}
    check("from the verdict: the records with fewer real alerts matched by carry_g, and the CinC true alarms it lost",
          L.lost_from_verdict(js) == ([("icentia_new/a", ["absence"])], ["c1"]))
    check("the line that turned a beat down: the shape check, then the P-wave check, else missed_beats_why's",
          L.why_not(["threshold", "search-back: shape"]) == "shape check"
          and L.why_not(["threshold", "search-back: P wave"]) == "P-wave check"
          and L.why_not(["size rule", "search-back: size rule"]) == "size rule")
    step = int(C.RULES_STRIDE_SEC * FS)
    wins = {0: {"on": True}, step: {"on": True}, 2 * step: {"on": False}, 3 * step: {"on": False},
            5 * step: {"on": False}}
    check("since when a verdict stood: the first window of the run, none skipped between",
          L.stood_since(wins, 3 * step) == (2 * step + WIN) / FS and L.stood_since(wins, step) == WIN / FS
          and L.stood_since(wins, 5 * step) == (5 * step + WIN) / FS and L.stood_since(wins, 4 * step) is None)

    print("\nThe run\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "verdict.json").write_text(json.dumps({"records": {
            "icentia_new/p9_s00": {L.NOW: {CHECK: {"caught_real": {"absence": 2}}},
                                   L.GUARDED: {CHECK: {"caught_real": {"absence": 0}}}, "labelled": rec["labelled"]},
            "icentia_new/p5_s00": {L.NOW: {CHECK: {"caught_real": {}}}, L.GUARDED: {CHECK: {"caught_real": {}}}},
            "cinc/c9": {L.NOW: {"true": True, "raised": {CHECK: True}},
                        L.GUARDED: {"true": True, "raised": {CHECK: False}}}}}))
        for f in ("gate.pt", "beat.pt"):
            (tmp / f).write_text("stub")
        keep, asked = L.rerun, []
        try:
            L.rerun = lambda ds, name, raw, gate, beat: asked.append((ds, name)) or rec
            args = ["--verdict", str(tmp / "verdict.json"), "--gate-ckpt", str(tmp / "gate.pt"), "--beat-ckpt",
                    str(tmp / "beat.pt"), "--extra", str(tmp), "--out", str(tmp / "out")]
            code = L.main(args)
            no = L.main(["--verdict", str(tmp / "none.json"), "--out", str(tmp / "out2")])
        finally:
            L.rerun = keep
        res = json.loads((tmp / "out" / L.OUT_FILE).read_text())
        check("it reruns the record with a lost alert only, explains each, names the CinC alarm it does not explain, "
              "writes the results and a page of pictures, only under --out; no verdict: refused",
              code == 0 and no == 1 and asked == [("icentia11k", "p9_s00")]
              and [r["key"] for r in res["results"]] == ["icentia_new/p9_s00"] * 2
              and res["notes"] == ["cinc/c9: a true alarm lost, not explained here"] and len(res["pictures"]) == 1
              and Path(res["pictures"][0]).exists() and not (tmp / "out2").exists(),
              f"code {code}, {[r['key'] for r in res['results']]}, notes {res['notes']}")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
