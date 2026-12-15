"""experiments/beat_check_v3_why.py: its cases, places, the check's rule on some beats, the causes and the expected
answer, on made-up beats and results (no data, no models).

    python tests/test_beat_check_v3_why.py

Expected (written 15 December 2026, before the first run)
    cases_of        from a made-up run: a REAL bradycardia and an UNSURE absence caught without the check and missed
                    with it are cases; a REAL absence caught both ways and a NOT one lost are not; a clean built pause
                    weaker with the check is a case on every source; a not clean one only on the new patients, as the
                    control, up to its number; one not weaker, or not built, is not; CinC is left out; records sorted,
                    the control last, numbered in order
    built_places    a block pause, beats 1 s apart: 200 ms after the R of a beat taken out is taken out, 200 ms
                    before it P left, 300 ms after the beat before the gap T before, 200 ms before the beat after P
                    after, 500 ms past a beat taken out between; an asystole pause has no P left anywhere and 200 ms
                    before the R of a beat taken out is taken out
    holds           a 4.5 s gap gives a pause: not held; a beat in its middle holds it, taken away it does not; beats at
                    37.5 bpm give a bradycardia, P waves between them hold it, taken away they do not
    built_cause     one leftover in the middle: the build's leftover; a leftover near the edge and a P wave in the
                    middle: the patient's waves or noise; two needed together: both together; none inside: no beat
                    inside
    alone_of        the second case: taken out no, P left yes
    is_p_wave       at a P place, or called one by the P-wave check: yes; between with the check not known: no
    p_alone         the P waves in the middle alone hold it; with none, no
    far_from        within 150 ms of a beat (38 samples): no; further: yes; no beats: every one
    runs_of         the same beats as train_beat.mask_to_events, centre and class
    chosen          the window holding the gap whole, centred nearest it; for a bradycardia the one ending nearest
    gate_p          the mean of the blocks; no gate: None
    expected        each E as the rows say; nothing to judge it on where there are no rows of its kind
    report, draw    run on made-up rows and pictures; an earlier run's pages are removed
    main            no run file: 1, nothing written
    the file        no absolute path in it
Added 15 December 2026, before these tests' first run (the shape of the waves counted)
    shape_at        a wide rounded wave is wider and has less slope per mV than a narrow one; a narrow wave of a third
                    the size has the same slope per mV within 5%
    add_shape       a wide wave among narrow beats is rounder and wider; a small narrow one is neither; the patient's
                    own beats summed up
    shape_back      a rounder wave in the middle of a gap: taken away, the pause comes back; one near its edge does not
                    hold it alone
    expected        E7 and E8 as the rows say; nothing to judge on with no rows of their kind
"""

import importlib.util
import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

spec = importlib.util.spec_from_file_location("beat_check_v3_why", ROOT / "experiments" / "beat_check_v3_why.py")
M = importlib.util.module_from_spec(spec)
sys.modules["beat_check_v3_why"] = M
spec.loader.exec_module(M)

OURS, CHECK = M.OURS, M.CHECK
FS = M.FS
N = int(40 * FS)                                             # a 40 s rate window
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ------------------------------------------------------------------ made-up run results
def labelled(t, family, real=True, unsure=False):
    return {"t": t, "family": family, "real_new": real, "unsure": unsure, "gap": [0, 1], "verdict": "REAL"}


def built(o, c, clean=True, centre=400 * FS, built_=True):
    return {"built": built_, "clean": clean, "centre": centre, "kind": "block", "gap_sec": 4.5, "gap": [1, 2],
            "left_max_mv": 0.1, "engines": {OURS: {"kind": o}, CHECK: {"kind": c}}}


def record(alerts, hits_o, hits_c, pauses):
    return {"labelled": alerts, OURS: {"hits": hits_o}, CHECK: {"hits": hits_c}, "pauses": pauses}


def test_cases_of():
    js = {"records": {
        "icentia_new/p1": record([labelled(72.5, "brady"), labelled(580.0, "absence", False, True),
                                  labelled(900.0, "absence"), labelled(950.0, "brady", False)],
                                 [True, True, True, True], [False, False, True, False],
                                 [built("pause", None), built("pause", "pause"), built("pause", None, False, 800 * FS),
                                  built("pause", None, True, 900 * FS, False), built("pause", None, False, 950 * FS)]),
        "edb/e1": record([], [], [], [built("pause", None, True, 100 * FS), built("pause", None, False, 200 * FS)]),
        "cinc/a1": record([labelled(10.0, "brady")], [True], [False], []),
    }}
    cases = M.cases_of(js, control=1)
    got = [(c["key"], c["what"]) for c in cases]
    want = [("edb/e1", "clean"), ("icentia_new/p1", "real"), ("icentia_new/p1", "unsure"),
            ("icentia_new/p1", "clean"), ("icentia_new/p1", "control")]
    check("cases_of: lost alerts, clean weaker pauses, the control last", got == want, str(got))
    check("cases_of: numbered in order", [c["n"] for c in cases] == list(range(len(cases))))
    check("cases_of: the control's first by time", cases[-1]["pause"]["centre"] == 800 * FS)
    check("cases_of: control 0 leaves it out", [c["what"] for c in M.cases_of(js, control=0)].count("control") == 0)
    check("cases_of: control 5 takes both", [c["what"] for c in M.cases_of(js, control=5)].count("control") == 2)


# ------------------------------------------------------------------ places
def test_built_places():
    g, taken = (1000, 2250), [1250, 1500, 1750, 2000]
    code = M.built_places(4000, taken, g, "block")
    name = {k: M.BUILT_PLACES[int(code[k])] for k in (1550, 1450, 1075, 2200, 1625)}
    check("built_places: block, 200 ms after a beat taken out is taken out", name[1550] == "taken out", name[1550])
    check("built_places: block, 200 ms before it is P left", name[1450] == "P left", name[1450])
    check("built_places: 300 ms after the beat before is T before", name[1075] == "T before", name[1075])
    check("built_places: 200 ms before the beat after is P after", name[2200] == "P after", name[2200])
    check("built_places: 500 ms past a beat taken out is between", name[1625] == "between", name[1625])
    code = M.built_places(4000, taken, g, "asystole")
    check("built_places: asystole, no P left", not np.any(code == M.BUILT_PLACES.index("P left")))
    check("built_places: asystole, 200 ms before a beat taken out is taken out",
          M.BUILT_PLACES[int(code[1450])] == "taken out")


# ------------------------------------------------------------------ the check's rule
def gap_beats():
    """Beats 1 s apart in a 40 s window, with a 4.5 s gap from 15.5 s to 20 s."""
    return np.asarray(list(range(125, 4000, 250)) + list(range(5000, N, 250)), np.int64)


def test_holds():
    b = gap_beats()
    check("holds: a 4.5 s gap is a pause, not held", not M.holds(b, [], N, "absence"))
    b2 = np.sort(np.r_[b, 4437])
    check("holds: a beat in its middle holds it", M.holds(b2, [], N, "absence"))
    check("holds: that beat taken away, not held", not M.holds(b2, [4437], N, "absence"))
    slow = np.arange(100, N, 400)                            # 37.5 bpm
    check("holds: 37.5 bpm is a bradycardia, not held", not M.holds(slow, [], N, "brady"))
    p = slow[:-1] + 200
    both = np.sort(np.r_[slow, p])
    check("holds: P waves between the beats hold it", M.holds(both, [], N, "brady"))
    check("holds: those taken away, not held", not M.holds(both, p, N, "brady"))


def test_built_cause():
    b = gap_beats()
    t_out, p_left, between = (M.BUILT_PLACES.index(k) for k in ("taken out", "P left", "between"))
    w = np.sort(np.r_[b, 4437])
    check("built_cause: one leftover in the middle", M.built_cause(w, [4437], [t_out], N) == "the build's leftover")
    w = np.sort(np.r_[b, 4025, 4437])
    cause = M.built_cause(w, [4025, 4437], [t_out, p_left], N)
    check("built_cause: a leftover near the edge, a P wave in the middle", cause == "the patient's waves or noise",
          cause)
    alone = M.alone_of(w, [4025, 4437], [t_out, p_left], N, "absence", M.BUILT_PLACES)
    check("alone_of: taken out no, P left yes", alone == {"taken out": False, "P left": True}, str(alone))
    wide = np.asarray(list(range(125, 4000, 250)) + list(range(5625, N, 250)), np.int64)     # 3875 to 5625: 7 s
    w = np.sort(np.r_[wide, 4458, 5041])
    cause = M.built_cause(w, [4458, 5041], [t_out, between], N)
    check("built_cause: two needed together", cause == "both together", cause)
    check("built_cause: none inside", M.built_cause(b, [], [], N) == "no beat inside")


def test_p_waves():
    rows = [{"place": "P left"}, {"place": "between", "is_p": True}, {"place": "between", "is_p": None},
            {"place": "P"}, {"place": "T", "is_p": False}]
    got = [M.is_p_wave(r) for r in rows]
    check("is_p_wave: by place or by the P-wave check", got == [True, True, False, True, False], str(got))
    w = np.sort(np.r_[gap_beats(), 4025, 4437])
    rows = [{"place": "taken out", "is_p": False}, {"place": "between", "is_p": True}]
    check("p_alone: the P wave in the middle alone holds it", M.p_alone(w, [4025, 4437], rows, N, "absence"))
    rows = [{"place": "taken out", "is_p": False}, {"place": "between", "is_p": False}]
    check("p_alone: with no P wave, no", not M.p_alone(w, [4025, 4437], rows, N, "absence"))


def test_far_from():
    beats = [100, 200, 300]
    got = M.far_from(beats, [100, 160, 230, 260, 400, 50], 38).tolist()
    check("far_from: within 38 samples no, further yes", got == [False, True, False, True, True, True], str(got))
    check("far_from: no beats, every one", M.far_from([], [1, 2], 38).tolist() == [True, True])
    check("far_from: one beat", M.far_from([100], [90, 200], 38).tolist() == [False, True])


def test_runs_of():
    from munji_ai.train.train_beat import mask_to_events

    rng = np.random.default_rng(0)
    mask = np.repeat(rng.choice([0, 1, 2, 3, 255], 300, p=[0.5, 0.2, 0.1, 0.1, 0.1]), rng.integers(1, 20, 300))
    ours = [((a + b) // 2, M.C.BEAT_CLASSES[c]) for a, b, c in M.runs_of(mask)]
    check("runs_of: mask_to_events's beats", ours == mask_to_events(mask), f"{len(ours)} beats")


def test_chosen_and_gate():
    half = N // 2
    held = [{"start": 0, "whole": False, "end_sec": 40.0}, {"start": 1000, "whole": True, "end_sec": 44.0},
            {"start": 1625, "whole": True, "end_sec": 46.5}]
    check("chosen: whole, centred nearest the gap", M.chosen(held, mid=1625 + half)["start"] == 1625)
    check("chosen: whole beats nearer", M.chosen(held, mid=0 + half)["start"] == 1000)
    check("chosen: a bradycardia, ending nearest", M.chosen(held, t=43.0)["start"] == 1000)
    check("gate_p: the mean of the blocks", M.gate_p(np.r_[np.ones(4), np.zeros(4)], 0, N) == 0.5)
    check("gate_p: no gate", M.gate_p(None, 0, N) is None)


# ------------------------------------------------------------------ the answer
def beat(place, alike=False, is_p=False):
    return {"t": 1.0, "place": place, "mv": 0.2, "was_mv": None, "model": [{"cls": "N", "p": 0.9}],
            "alike": alike, "is_p": is_p}


def rows_made_up():
    nb, lb = "the patient's waves or noise", "the build's leftover"
    return [
        {"n": 0, "record": "icentia_new/p1", "what": "clean", "at_sec": 400.0, "kind": "block", "gap_sec": 4.5,
         "clean": True, "left_max_mv": 0.1, "cause": nb, "p_alone": True, "alone": {"P left": True},
         "inside": [beat("P left", is_p=True)], "noise_mv": 0.01, "window_sec": 380.0},
        {"n": 1, "record": "edb/e1", "what": "clean", "at_sec": 100.0, "kind": "block", "gap_sec": 4.5, "clean": True,
         "left_max_mv": 0.1, "cause": "both together", "p_alone": False,
         "inside": [beat("taken out"), beat("between")]},
        {"n": 2, "record": "edb/e2", "what": "clean", "at_sec": 100.0, "kind": "asystole", "gap_sec": 4.5,
         "clean": True, "left_max_mv": 0.1, "cause": lb, "p_alone": False, "inside": [beat("taken out")]},
        {"n": 3, "record": "icentia_new/p2", "what": "control", "at_sec": 50.0, "kind": "block", "gap_sec": 4.5,
         "clean": False, "left_max_mv": 0.3, "cause": lb, "inside": [beat("taken out")]},
        {"n": 4, "record": "icentia_new/p3", "what": "control", "at_sec": 50.0, "kind": "block", "gap_sec": 4.5,
         "clean": False, "left_max_mv": 0.3, "cause": lb, "inside": [beat("taken out")]},
        {"n": 5, "record": "icentia_new/p4", "what": "real", "family": "brady", "verdict": "REAL", "at_sec": 72.5,
         "cause": "the beats it counted", "p_alone": True, "alone": {"P": False, "between": True},
         "labelled": {"beats": 25, "bpm": 37.5, "findings": ["extreme_bradycardia"]},
         "beat_model": {"beats": 50, "bpm": 75.0, "findings": []}, "missed": 0, "window_sec": 40.0,
         "inside": [beat("P"), beat("P"), beat("between", is_p=True), beat("T"), beat("between")]},
        {"n": 6, "record": "icentia_new/p5", "what": "unsure", "family": "absence", "verdict": "UNSURE",
         "at_sec": 580.0, "cause": "the beats it counted", "inside": [beat("between"), beat("T")]},
    ]


def test_expected():
    e = {k: held for k, _, held in M.expected(rows_made_up())}
    check("expected: E1 every case found again", e["E1"] is True)
    check("expected: E2 two of three clean held by more than the build's leftover", e["E2"] is True)
    check("expected: E3 one of those two by the P waves alone, not more than half", e["E3"] is False)
    check("expected: E4 the control by the build's leftover", e["E4"] is True)
    check("expected: E5 four of five P waves or at a T place", e["E5"] is True)
    check("expected: E6 no beat inside alike", e["E6"] is True)
    rows = rows_made_up()
    rows[6]["inside"] = [beat("between", alike=True)]
    rows[0]["cause"] = "not found again"
    e = {k: held for k, _, held in M.expected(rows)}
    check("expected: a case not found again fails E1", e["E1"] is False)
    check("expected: a beat alike fails E6", e["E6"] is False)
    rows[6]["inside"] = [beat("between", alike=None)]
    check("expected: E6 with no patient's beat to compare: nothing to judge it on",
          {k: h for k, _, h in M.expected(rows)}["E6"] is None)
    e = {k: held for k, _, held in M.expected([r for r in rows_made_up() if r["what"] in ("clean",)])}
    check("expected: no rows of a kind, nothing to judge it on",
          e["E4"] is None and e["E5"] is None and e["E6"] is None)


def test_report_and_draw():
    lines = M.report(rows_made_up(), [], True)
    text = "\n".join(lines)
    check("report: every group and the expected answer", all(s in text for s in (
        "CLEAN BUILT PAUSES", "REAL LABELLED ALERTS LOST", "UNSURE ABSENCES LOST", "CONTROL", "E6.")))
    check("report: a quick look is not checked", "not checked" in "\n".join(M.report(rows_made_up(), [], False)))
    many = dict(rows_made_up()[5], inside=[beat("P")] * 9)
    check("report: at most LIST_BEATS beats a case", "3 more in the results file" in "\n".join(M.case_lines(many)))
    x = np.sin(np.arange(N) / 20.0) * 0.5
    strips = [M.strip_of(x, 100.0, [100, 400], [100, 250, 400], [(250, "P left", True)], [300], (200, 600), "a\nb"),
              M.strip_of(x, 200.0, [100, 400], [100, 250, 400], [(250, "between", False)], [], None, "c",
                         around=np.asarray([250]))]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "why"
        out.mkdir()
        (out / "page_9.png").write_bytes(b"old")
        files = M.draw(strips, out)
        check("draw: one page, the earlier run's removed",
              len(files) == 1 and Path(files[0]).exists() and not (out / "page_9.png").exists(), str(files))


def gauss(n, at, sd, mv):
    k = np.arange(n)
    return mv * np.exp(-0.5 * ((k - at) / sd) ** 2)


def test_shape():
    n = 4000
    x = gauss(n, 1000, 3, 1.0) + gauss(n, 2000, 6, 0.3) + gauss(n, 3000, 3, 0.33)
    w, sh = M.shape_at(x, [1000, 2000, 3000])
    check("shape_at: the wide wave is wider", w[1] > w[0], f"{w.round(0)}")
    check("shape_at: the wide wave has less slope per mV", sh[1] < sh[0], f"{sh.round(1)}")
    check("shape_at: a third the size, the same slope per mV within 5%", abs(sh[2] / sh[0] - 1) < 0.05,
          f"{sh[2]:.1f} and {sh[0]:.1f}")
    own = [500, 1000, 1500]
    x = sum(gauss(n, r, 3, 1.0) for r in own) + gauss(n, 2500, 6, 0.3) + gauss(n, 3200, 3, 0.3)
    rows = [{"place": "P left"}, {"place": "between"}]
    rounder, wider, own_s = M.add_shape(rows, x, [2500, 3200], own)
    check("add_shape: the wide wave rounder and wider, the small narrow one neither",
          rounder.tolist() == [True, False] and wider.tolist() == [True, False], f"{rounder} {wider}")
    check("add_shape: into the rows", rows[0]["rounder"] and not rows[1]["rounder"] and rows[0]["width_ms"] > 0)
    check("add_shape: the patient's own beats", own_s["n"] == 3 and len(own_s["sharp"]) == 3, str(own_s))
    b = np.sort(np.r_[gap_beats(), 4025, 4437])
    back = M.shape_back(b, [4025, 4437], [False, True], [False, True], N, "absence")
    check("shape_back: the rounder one in the middle taken away, it comes back", back["rounder"] and back["either"])
    back = M.shape_back(b, [4025, 4437], [True, False], [True, False], N, "absence")
    check("shape_back: the one near the edge does not hold it alone", not back["rounder"])


def test_expected_shape():
    rows = rows_made_up()
    for r in rows:
        if r["what"] == "clean":
            r["shape_back"] = {"rounder": bool(r.get("p_alone")), "wider": False, "either": bool(r.get("p_alone"))}
    e = {k: held for k, _, held in M.expected(rows)}
    check("expected: E7 the P-wave pause back", e["E7"] is True)
    check("expected: E8 the leftover pause not back", e["E8"] is True)
    rows[2]["shape_back"] = {"rounder": True, "wider": False, "either": True}
    e = {k: held for k, _, held in M.expected(rows)}
    check("expected: E8 fails when the leftover pause comes back", e["E8"] is False)
    e = {k: held for k, _, held in M.expected([r for r in rows_made_up() if r["what"] != "clean"])}
    check("expected: no clean rows, E7 and E8 nothing to judge on", e["E7"] is None and e["E8"] is None)
    lines = M.case_lines(dict(rows[0], own_shape={"n": 30, "width_ms": [40.0, 50.0, 60.0], "sharp": [30.0, 40.0, 50.0]},
                              inside=[dict(beat("P left", is_p=True), width_ms=80.0, sharp=12.0, rounder=True,
                                           wider=True)]))
    check("case_lines: the shape line", any("rounder 1, wider 1 of 1" in ln for ln in lines), lines[-2])


def test_main_and_file():
    with tempfile.TemporaryDirectory() as d:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = M.main(["--run", str(Path(d) / "none.json"), "--out", str(Path(d) / "out")])
        check("main: no run file, 1 and nothing written", code == 1 and not (Path(d) / "out").exists(),
              buf.getvalue().strip())
    text = (ROOT / "experiments" / "beat_check_v3_why.py").read_text()
    check("the file: no absolute path", not any(s in text for s in ("/Users/", "/home/", "/root/", "/mnt/", "/tmp/")))


if __name__ == "__main__":
    for fn in (test_cases_of, test_built_places, test_holds, test_built_cause, test_p_waves, test_far_from,
               test_runs_of, test_chosen_and_gate, test_expected, test_report_and_draw, test_shape,
               test_expected_shape, test_main_and_file):
        print(fn.__name__)
        fn()
    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
