"""The carry fixes tested again (experiments/carry_recheck_eval.py), on built records, a fake PhysioNet and a stand-in
beat model: the runner and what it saw, the alerts on a gap, the labelled alerts judged by the local check, the true
pauses built into a record and run on their stretch, a record's job, the new patients' selection, the verdict's bars,
the pictures and the script.

    python tests/test_carry_recheck_eval.py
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

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import memory_carry_eval as E  # noqa: E402
import real_check as RC  # noqa: E402
import real_check_eval as RCE  # noqa: E402
import real_recount as RR  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_memory_trust_eval as TT  # noqa: E402
import test_rate_alert_why as T  # noqa: E402
import test_real_check_eval as TR  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.data.preprocess import bandpass  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
CHECK = BC.CHECK
CANDIDATES = [v for v, _, _ in G.STEPS]
EARLIER = TGT.EARLIER + (TG.SELECTION_FILE, RCE.SELECTION_FILE)
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def long_record(sec=720.0, qrs=0.3, seed=0) -> tuple:
    """test_memory_trust_eval.record, longer: qrs mV beats at 70 bpm, labelled; a 2 mV artifact at 100 s, not
    labelled; a real 8 s pause at 200 s, labelled by its missing beats."""
    x, idx = T.ecg(sec, [qrs], seed=seed)
    a0 = int(100.0 * FS)
    x[a0:a0 + int(0.6 * FS)] += 2.0 * np.sin(2 * np.pi * 3 * np.arange(int(0.6 * FS)) / FS)
    k0, k1 = int(200 * FS), int(208 * FS)
    x[k0:k1] = np.random.default_rng(4).normal(0, 0.01, k1 - k0)
    return x, idx[(idx < k0) | (idx >= k1)]


def runs_of(args, looks=()) -> dict:
    out = {}
    for v in G.VERSIONS:
        TG.set_version(v)
        out[v] = G.version_run(*args, looks=looks)
    TG.restore()
    return out


def pause_row(kind_now, kind_a, kind_g, t=100.0, group="under", built=True) -> dict:
    """A built pause's row as pause_case gives it, each version's alert on it given."""
    got = {v: {"kind": k, "t": None if k is None else t, "in_window": k}
           for v, k in zip(G.VERSIONS, (kind_now, kind_a, kind_g))}
    return {"centre": 1000, "start": 0, "kind": "asystole", "gap_sec": 8.0, "built": built, "gap": [0, 2000],
            "gap_len_sec": 8.0, "errors": [], "local": {"verdict": RC.REAL, "why": "quiet"}, "labels": kind_now,
            "versions": got, "same_ref": True}


def main() -> int:
    print("The versions\n")
    check("now_p, carry_a, carry_g as template_guard_eval runs them; judged carry_a, then carry_g (ties); each kind "
          "and length built in turn; after the seven earlier runs' selections",
          G.VERSIONS == ("now_p", "carry_a", "carry_g") and G.VERSIONS == TG.RUN
          and CANDIDATES == ["carry_a", "carry_g"]
          and sorted(G.CASES) == sorted((k, g) for k in ("asystole", "block") for g in (4.5, 8.0))
          and G.AFTER == RCE.AFTER + (RCE.SELECTION_FILE,) and len(G.AFTER) == 7 and len(set(G.AFTER)) == 7
          and G.SELECTION_FILE not in G.AFTER)

    print("\nOne version on one signal, and what it saw\n")
    x, idx = TT.record()
    args = TGT.inputs(x, idx)
    span = (int(195 * FS), int(210 * FS))
    runs = runs_of(args, [span])
    same = []
    for v in G.VERSIONS:
        TG.set_version(v)
        a = TG.version_run(*args)
        TG.restore()
        same.append(all(a[k] == runs[v][k] for k in a))
    check("every version: every alert, window and count as template_guard_eval.version_run gives them", all(same))
    check("... and the switches put back after", TGT.switches() == TG.DEFAULTS)
    starts = [[sn["start"] for sn in runs[v]["ref_seen"]] for v in G.VERSIONS]
    ends = [int(round(t * FS)) - WIN for t, _, _ in runs["now_p"]["ref"]]
    check("what it saw in the window of each labelled alert: one for each, that window's, the beats counted in it",
          all(s == ends for s in starts) and ends
          and all(sn["start"] <= p < sn["start"] + WIN for v in G.VERSIONS for sn in runs[v]["ref_seen"]
                  for p in sn["peaks"]), f"{ends}")
    lk = runs["now_p"]["looked"][0]
    check("the first window holding a span whole (195 to 210 s, the real 8 s pause at 200 s in it): the window from "
          "172.5 s; every version showed an asystole there, its gap over the pause",
          all(runs[v]["looked"][0]["start"] == int(172.5 * FS) and runs[v]["looked"][0]["absence"] == "asystole"
              and RR.overlap(runs[v]["looked"][0]["gap"], (int(200 * FS), int(208 * FS))) > RR.OVERLAP
              for v in G.VERSIONS), f"{lk['start'] / FS} s, {lk['absence']}, gap {lk['gap']}")
    far = runs_of(args, [(0, WIN + 5)])
    check("a span no window holds whole: nothing", all(far[v]["looked"] == [None] for v in G.VERSIONS))
    kinds = []
    for gap_sec in (4.5, 8.0):
        t = np.arange(0.5, 40.0, 0.85)
        t = t[(t < 15.0) | (t > 15.0 + gap_sec)]
        rep = R.analyse(bandpass(E.ecg_at(40.0, t, np.full(len(t), 1.0)), C.MODEL_BAND), FS)
        found = [f.kind for f in rep.findings if f.kind in ("pause", "asystole")]
        kinds.append((found, G.kind_of(rep.gap_at)))
    check("kind_of: the kind rate_engine finds for the gap it measured (a pause near 4.5 s, an asystole near 8 s)",
          kinds == [(["pause"], "pause"), (["asystole"], "asystole")], f"{kinds}")

    print("\nThe alerts on a gap\n")
    alerts = [(10.0, "absence", (1000, 2000)), (12.5, "absence", (1000, 3000)), (15.0, "brady", None),
              (20.0, "absence", (5000, 7000))]
    check("the strongest alert overlapping the gap, and when the first came", G.on_gap(alerts, (1000, 3000))
          == {"kind": "asystole", "t": 10.0} and G.on_gap(alerts[:1], (1000, 3000)) == {"kind": "pause", "t": 10.0})
    o = RR.OVERLAP
    check("overlapping by more than 150 ms only; none on another gap",
          G.on_gap(alerts, (3000 - o, 4000)) == {"kind": None, "t": None}
          and G.on_gap(alerts, (3000 - o - 1, 4000))["kind"] == "asystole"
          and G.on_gap(alerts, (8000, 9000)) == {"kind": None, "t": None})
    got = {"now_p": {"kind": "asystole"}, "carry_a": {"kind": "pause"}, "carry_g": {"kind": "asystole"}}
    check("weaker: a fix's pause where now_p's is an asystole, or none where now_p has one; nothing where now_p has "
          "none", G.weaker(got) == ["carry_a"]
          and G.weaker({v: {"kind": k} for v, k in zip(G.VERSIONS, ("pause", None, "asystole"))}) == ["carry_a"]
          and G.weaker({v: {"kind": k} for v, k in zip(G.VERSIONS, (None, None, "pause"))}) == [])

    print("\nThe labelled alerts, judged by the local check\n")
    sig, beats, _ = TR.record(minutes=12, qrs=1.0, p_mv=0.15, rr=0.85)
    y, kept, gap = G.build_pause(sig, beats, int(450 * FS), "asystole", 8.0)
    t_alert = (gap[1] + int(10 * FS)) / FS
    hole = (int(600 * FS), int(605 * FS))
    lab = [{"t": t_alert, "family": "absence", "real": True, "why": "quiet", "gap": list(gap)},
           {"t": 606.0, "family": "absence", "real": True, "why": "quiet", "gap": list(hole)},
           {"t": 300.0, "family": "brady", "real": True, "why": "ok", "gap": [0, 1]}]
    small, sbeats, _ = TR.record(minutes=12, qrs=0.3, p_mv=0.05, rr=0.85)
    j1 = G.judged_local(y, kept, lab[:1], 1.0)[0]
    j2 = G.judged_local(small, sbeats[(sbeats <= hole[0]) | (sbeats >= hole[1])], lab[1:], 0.3)
    j3 = G.judged_local(sig, beats[(beats <= hole[0]) | (beats >= hole[1])], lab[1:2], 1.0)[0]
    check("a built 8 s asystole: REAL, with its window's start, the recall and nothing found inside",
          j1["real_new"] and not j1["unsure"] and j1["verdict"] == RC.REAL and j1["real_old"]
          and j1["start"] == int(round(t_alert * FS)) - WIN and j1["recall"] >= RC.RECALL_MIN and j1["found"] == [],
          f"{j1['verdict']} ({j1['why_new']}), recall {j1['recall']}")
    check("labels taken away over 0.3 mV beats that go on: NOT, the beats found inside; over 1 mV beats, NOT as "
          "size05 sorts it (beats in the gap); brady as size05 called it",
          j2[0]["verdict"] == RC.NOT and not j2[0]["real_new"] and not j2[0]["unsure"] and len(j2[0]["found"]) >= 4
          and j3["verdict"] == RC.NOT and j3["why_new"] == "unlabelled" and j3["found"] == []
          and j2[1]["real_new"] and j2[1]["verdict"] == RC.REAL and "found" not in j2[1],
          f"{j2[0]['verdict']} ({j2[0]['why_new']}), {len(j2[0]['found'])} found; {j3['verdict']} ({j3['why_new']})")
    moved = [gap[0] + int(100 * FS), gap[1] + int(100 * FS)]
    labelled = [dict(j1), dict(j1, t=t_alert + 100, real_new=False, unsure=True, verdict=RC.UNSURE, gap=moved), j2[1]]
    eng = [(t_alert, "absence", gap), (t_alert + 105, "absence", tuple(moved)),
           (300.0, "brady", None)]
    m = G.matches_local(labelled, eng, [(a["t"], a["family"], a["gap"]) for a in labelled])
    m2 = G.matches_local(labelled, eng[:1], [(a["t"], a["family"], a["gap"]) for a in labelled])
    check("matched: REAL, UNSURE apart, each alert's hit; one lost shows in hits and the UNSURE count only",
          m["caught_real"] == {"absence": 1, "brady": 1} and m["caught_unsure"] == {"absence": 1}
          and m["hits"] == [True, True, True] and m2["hits"] == [True, False, False]
          and m2["caught_unsure"] == {} and m2["caught_real"] == {"absence": 1}, f"{m2}")

    print("\nThe windows a pause is built in\n")
    skip = np.zeros(len(sig), bool)
    w = G.pause_windows(beats, skip, len(sig))
    cs = [c for c, _ in w]
    check("a 12 min record at 70 bpm: 4 windows, each with 300 s before it and 20 s after, a minute apart at least, "
          "the median interval from 0.75 to 1.5 s",
          len(w) == 4 and all(c - WIN // 2 - G.HISTORY_SEC * FS >= 0 and c + WIN // 2 + G.AFTER_SEC * FS <= len(sig)
                              for c in cs)
          and all(abs(a - b) >= RCE.SPACING_SEC * FS for i, a in enumerate(cs) for b in cs[i + 1:])
          and all(RCE.RR_BUILD_MIN <= rr <= RC.RR_RANGE[1] for _, rr in w), f"{[c / FS for c in cs]}")
    fast, fbeats, _ = TR.record(minutes=12, qrs=1.0, rr=0.6)
    check("at 100 bpm a beat cannot come out whole: none", G.pause_windows(fbeats, np.zeros(len(fast), bool),
                                                                           len(fast)) == [])
    sk = skip.copy()
    sk[int(440 * FS):int(470 * FS)] = True
    gapped = beats[(beats < int(500 * FS)) | (beats > int(503 * FS))]
    w2 = G.pause_windows(gapped, sk, len(sig))
    check("none over a left-out sample or a labelled gap over 2 s",
          w2 and all(not sk[c - WIN // 2:c + WIN // 2].any() for c, _ in w2)
          and all(not (c - WIN // 2 <= int(501 * FS) < c + WIN // 2) for c, _ in w2), f"{[c / FS for c, _ in w2]}")

    print("\nA pause built\n")
    ya, ka, ga = G.build_pause(sig, beats, int(450 * FS), "asystole", 8.0)
    yb, kb, gb = G.build_pause(sig, beats, int(450 * FS), "block", 8.0)
    gone = beats[(beats > ga[0]) & (beats < ga[1])]
    near = np.zeros(len(sig), bool)
    for b in gone:
        near[b - int(RCE.PRE_ASYS * FS) - 1:b + int(RCE.POST * FS) + 2] = True
    inner = slice(ga[0] + int(0.45 * FS), ga[1] - int(0.25 * FS))
    check("8 s: the gap from a labelled beat to the first 8 s on, the beats between gone with their labels, the "
          "signal elsewhere unchanged", ga == gb and (ga[1] - ga[0]) / FS >= 8.0 and len(gone) >= 8
          and np.array_equal(np.sort(np.r_[ka, gone]), beats) and np.array_equal(ya[~near], sig[~near]),
          f"{(ga[1] - ga[0]) / FS:.2f} s, {len(gone)} beats out")
    check("asystole: quiet between; block: the P waves left going on (larger there)",
          np.ptp(ya[inner]) < 0.2 and np.ptp(yb[inner]) > np.ptp(ya[inner]) + 0.05,
          f"{np.ptp(ya[inner]):.3f} and {np.ptp(yb[inner]):.3f} mV")
    long_gap = G.build_pause(sig, beats, int(450 * FS), "asystole", 45.0)
    check("a gap longer than the window holds: not built, said why",
          long_gap[0] is None and long_gap[1] == "no gap of that length in the window")

    print("\nA built pause on its stretch, every version\n")
    tpl, wide, pw = CF.learnt(sig)
    size = TP.patient_qrs_mv(wide, FS)
    valid = np.ones(len(sig), bool)
    model = TB.Sees(thr=1e9)
    rows = []
    for (c, _), (kind, gap_sec) in zip(w, G.CASES):
        rows.append(G.pause_case("rec", sig, beats, skip, valid, c, kind, gap_sec, size, pw, tpl, None, model))
    want = {4.5: "pause", 8.0: "asystole"}
    check("each kind and length: built; the labels, and every version, alert as its length says (a pause under 6 s, "
          "an asystole over it), first a few seconds after it starts; the window it was built in shows the same; "
          "judge_local REAL; no picture",
          all(r["built"] and r["labels"] == want[r["gap_sec"]] and st is None and r["same_ref"]
              and r["local"]["verdict"] == RC.REAL and not r["errors"]
              and all(r["versions"][v]["kind"] == want[r["gap_sec"]] == r["versions"][v]["in_window"]
                      and r["gap"][0] / FS + 3.0 < r["versions"][v]["t"] < r["gap"][1] / FS + 2 * C.RULES_STRIDE_SEC
                      for v in G.VERSIONS) for r, st in rows),
          "; ".join(f"{r['kind']} {r['gap_len_sec']:.1f} s: "
                    + ", ".join(f"{v} {r['versions'][v]['kind']} at {r['versions'][v]['t']}" for v in G.VERSIONS)
                    for r, _ in rows))
    check("... and the switches put back after", TGT.switches() == TG.DEFAULTS)
    keep = G.version_run

    def drops_guarded(*a, **k):
        r = keep(*a, **k)
        if Q.TEMPLATE_GUARD:
            r["eng"][CHECK] = [e for e in r["eng"][CHECK] if e[1] != "absence"]
        return r

    G.version_run = drops_guarded
    try:
        c0 = w[2][0]
        row, st = G.pause_case("rec", sig, beats, skip, valid, c0, "asystole", 8.0, size, pw, tpl, None, model)
    finally:
        G.version_run = keep
    s0 = c0 - WIN // 2
    check("carry_g sending nothing on it: a picture of the window it was built in, first in order, with the beats each "
          "version counted there and the gap",
          row["versions"]["carry_g"]["kind"] is None and row["versions"]["now_p"]["kind"] == "asystole"
          and st is not None and st["rank"] == 0 and st["start"] == s0 and len(st["x"]) == WIN
          and st["gap"] == [row["gap"][0] - s0, row["gap"][1] - s0] and set(st["marks"]) == set(G.VERSIONS)
          and all(st["marks"][v] and all(not (st["gap"][0] < p < st["gap"][1]) for p in st["marks"][v])
                  for v in G.VERSIONS) and "carry_g none" in st["title"], st["title"] if st else "no picture")

    print("\nA record's job\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cands = BM.candidates()
            pid = cands[20]
            xr, ir = long_record()
            TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", xr, ir)
            job = ("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra", None, "x.pt")
            tag, name, r, note = G.record_job(job + (0, True))
            r1 = G.record_job(job + (1, True))[2]
            r0 = G.record_job(job + (0, False))[2]
    finally:
        BC.segmenter = keep_seg
    check("run", r is not None and r1 is not None and r0 is not None, note)
    ab = [a for a in r["labelled"] if a["family"] == "absence"]
    check("0.3 mV beats, a 2 mV artifact at 100 s, a real 8 s pause at 200 s: the pause REAL by judge_local, matched "
          "by every version; the artifact's false absence now_p's alone",
          any(a["real_new"] and a["verdict"] == RC.REAL for a in ab)
          and all(r[v][CHECK]["caught_real"].get("absence", 0) >= 1 for v in G.VERSIONS)
          and sum(r["now_p"][CHECK]["false"].values()) > sum(r["carry_a"][CHECK]["false"].values())
          and r["same_ref"] and r["group"] == "under" and r["size_mv"] < 0.5,
          f"absences {[(round(a['t']), a['verdict']) for a in ab]}; false "
          + json.dumps({v: r[v][CHECK]["false"] for v in G.VERSIONS}))
    built = [p for p in r["pauses"] if p["built"]]
    check("four pauses built, CASES in turn (turned by one for the next record); now_p alerts on each, every fix as "
          "strongly; no picture",
          len(built) == 4 and [(p["kind"], p["gap_sec"]) for p in r["pauses"]] == list(G.CASES)
          and [(p["kind"], p["gap_sec"]) for p in r1["pauses"]] == list(G.CASES[1:] + G.CASES[:1])
          and all(p["versions"]["now_p"]["kind"] and not G.weaker(p["versions"]) for p in built)
          and not r["strips"] and all(p["rr_sec"] >= RCE.RR_BUILD_MIN for p in built),
          "; ".join(f"{p['kind']} {p['gap_sec']}: " + ", ".join(f"{v} {p['versions'][v]['kind']}" for v in G.VERSIONS)
                    for p in built))
    check("without build: the same results, no pause", r0["pauses"] == [] and all(r0[v] == r[v] for v in G.VERSIONS)
          and r0["labelled"] == r["labelled"])
    check("the switches put back after every job", TGT.switches() == TG.DEFAULTS)

    print("\nThe new patients\n")
    order = CF.pool()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(EARLIER[:6]):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        fetched = []

        def stub(p, ex):
            fetched.append(p)
            return ""

        try:
            G.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
            refused = False
        except FileNotFoundError:
            refused = True
        check("without real_check_eval.py's selection: refused (no knowing which patients are new)",
              refused and not fetched)
        (extra / "icentia11k" / RCE.SELECTION_FILE).write_text(json.dumps({"accepted": order[6:7], "skipped": {
            order[7]: "PhysioNet has no .atr"}}))
        sel = G.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        saved = json.loads((extra / "icentia11k" / G.SELECTION_FILE).read_text())
        check("the next in carry_fix_eval.pool()'s order after all seven took or skipped, kept in its own file; the "
              "earlier runs' selection files as they were", sel["accepted"] == order[8:10] and sel["left_out"] == 8
              and saved["accepted"] == order[8:10] and saved["after"] == list(G.AFTER)
              and TG.SELECTION_FILE == "selection_template_guard.json" and TG.AFTER == CF.AFTER + (CF.SELECTION_FILE,),
              f"{sel}")

    print("\nThe verdict\n")
    syn = TG.synthetic(TB.Sees(thr=1e9))
    big = copy.deepcopy(r)
    big["strips"] = []
    big["pauses"] = [pause_row("asystole", "asystole", "asystole") for _ in range(30)]
    cinc_dir = None
    with tempfile.TemporaryDirectory() as tmp:
        cinc_dir = Path(tmp)
        TD.write_cinc(cinc_dir, "a100l", "Asystole", True, stop_at=288.0)
        keep_seg = BC.segmenter
        BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
        try:
            cinc = G.cinc_job((str(cinc_dir / "a100l.hea"), None, "x.pt"))[2]
        finally:
            BC.segmenter = keep_seg
    per = {"icentia_new/a": big, "icentia_new/b": copy.deepcopy(big), "edb/e": copy.deepcopy(big),
           "fantasia/f": copy.deepcopy(big), "cinc/a100l": cinc, "cinc/b187l": copy.deepcopy(cinc),
           "icentia_seen/p04800_s00": copy.deepcopy(r)}
    keep_min = G.MIN_ALERTED
    lines, passed, chosen = G.verdict(per, syn, True)
    check("both lose nothing, cut false alerts and alert on every built pause now_p alerts on: both PASS; the tie goes "
          "to carry_a; judge_local's verdicts, the built pauses, b187l and the record looked at reported",
          passed == dict.fromkeys(CANDIDATES, True) and chosen == "carry_a"
          and any(ln.startswith("  I. built true pauses: 120 built in 4 records; now_p alerts on 120") for ln in lines)
          and any(ln.startswith("(reported) judge_local on the labelled absences") for ln in lines)
          and any(ln.startswith("  asystole 8.0: 120;") for ln in lines)
          and any("b187l" in ln for ln in lines)
          and any("looked at already) p04800_s00" in ln for ln in lines), "\n" + "\n".join(lines))
    bad = copy.deepcopy(per)
    bad["edb/e"]["pauses"][3] = pause_row("asystole", "asystole", "pause")
    lines, passed, chosen = G.verdict(bad, syn, True)
    check("carry_g sending a pause where now_p sends an asystole on one built pause: it FAILS (bar I), named; "
          "carry_a passes and goes on",
          passed == {"carry_a": True, "carry_g": False} and chosen == "carry_a"
          and any("MISSED OR WEAKER (1): e at 0 s (asystole 8.0 s: asystole -> pause)" in ln for ln in lines),
          "\n".join(ln for ln in lines if "I. built" in ln))
    bad = copy.deepcopy(per)
    bad["fantasia/f"]["pauses"][0] = pause_row("pause", None, "pause")
    check("carry_a sending nothing on one: it FAILS",
          G.verdict(bad, syn, True)[1] == {"carry_a": False, "carry_g": True})
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b", "edb/e", "fantasia/f"):
        bad[k]["pauses"] = [pause_row(None, "pause", None) for _ in range(30)]
    lines, passed, _ = G.verdict(bad, syn, True)
    check("now_p alerting on none of them: bar I not judged, so neither is either version; carry_a's alerts on them "
          "reported", passed == dict.fromkeys(CANDIDATES) and any("not judged (now_p alerts on fewer than" in ln
                                                                  for ln in lines)
          and any("carry_a alerts on 120 built pauses now_p does not" in ln for ln in lines))
    G.MIN_ALERTED = 200
    try:
        check("fewer than MIN_ALERTED built pauses now_p alerts on: not judged",
              G.verdict(per, syn, True)[1] == dict.fromkeys(CANDIDATES))
    finally:
        G.MIN_ALERTED = keep_min
    bad = copy.deepcopy(per)
    hit = next(i for i, a in enumerate(bad["edb/e"]["labelled"]) if a["real_new"] and a["family"] == "absence")
    bad["edb/e"]["carry_g"][CHECK]["caught_real"]["absence"] = 0
    bad["edb/e"]["carry_g"][CHECK]["hits"][hit] = False
    lines, passed, _ = G.verdict(bad, syn, True)
    check("a REAL labelled alert lost by one: it FAILS (bar D), named with its QRS size",
          passed == {"carry_a": True, "carry_g": False} and any("REAL ALERTS LOST: e (absence, QRS" in ln
                                                                for ln in lines))
    bad = copy.deepcopy(per)
    bad["edb/e"]["now_p"][CHECK]["caught_unsure"] = {"absence": 1}
    lines, passed, _ = G.verdict(bad, syn, True)
    check("an UNSURE absence lost by both: reported (named), not judged",
          passed == dict.fromkeys(CANDIDATES, True)
          and sum("UNSURE absences matched 1 -> 0" in ln and "fewer in e (absence" in ln for ln in lines) == 2)
    bad = copy.deepcopy(per)
    bad["cinc/b187l"]["carry_a"]["raised"][CHECK] = False
    check("b187l's true alarm lost by one: it FAILS (bar B)", G.verdict(bad, syn, True)[1]
          == {"carry_a": False, "carry_g": True})
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        for v in CANDIDATES:
            bad[k][v][CHECK]["false"] = dict(bad[k]["now_p"][CHECK]["false"])
    lines, passed, chosen = G.verdict(bad, syn, True)
    check("no cut on the new patients: both FAIL, nothing goes on", passed == dict.fromkeys(CANDIDATES, False)
          and chosen is None and lines[-1] == "-> none passes: everything stays as it is")
    bad = copy.deepcopy(per)
    bad["icentia_new/a"]["pauses"][0] = dict(pause_row(None, None, None, built=False), why_not="error: Boom: x")
    check("a built pause's stretch that did not run: bar A fails, both FAIL",
          G.verdict(bad, syn, True)[1] == dict.fromkeys(CANDIDATES, False))
    check("a quick look is not judged", G.verdict(per, syn, False)[1:] == (dict.fromkeys(CANDIDATES), None))
    check("no Fantasia: not judged", G.verdict({k: v for k, v in per.items() if not k.startswith("fantasia")},
                                               syn, True)[1:] == (dict.fromkeys(CANDIDATES), None))
    t = G.pause_tally(per)
    check("the tally: by kind and length, by patch-on QRS, the records with no window", t["by_case"]["asystole 8.0"][
        "built"] == 120 and t["by_group"]["under"] == {"built": 120, "alerted": 120, "carry_a": 0, "carry_g": 0}
        and t["records"] == 4 and t["no_window"] == 0, f"{t}")

    print("\nThe pictures\n")
    strips = [st, st, copy.deepcopy(st)]
    strips[2]["gap"], strips[2]["rank"] = None, 2
    with tempfile.TemporaryDirectory() as tmp:
        files = G.draw(strips, Path(tmp) / "pics")
        check("drawn: a page of up to four, with a gap and without", len(files) == 1 and Path(files[0]).exists()
              and Path(files[0]).stat().st_size > 10000)
    check("the pictures in order: built pauses missed, REAL lost, UNSURE lost",
          [s["rank"] for s in G.ordered_strips({"a": {"strips": [dict(rank=2), dict(rank=0)]},
                                                "b": {"strips": [dict(rank=1)]}})] == [0, 1, 2])

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/carry_recheck", "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = long_record(seed=3)
        for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1):
            TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
        for nme in TM.names_not_test("fantasia", [f"f{g}{a}{k:02d}" for g in (1, 2) for a in "oy"
                                                  for k in range(1, 11)], 1):
            TM.write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(EARLIER):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        for p in G.SEEN[:1]:
            TM.write(extra / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)

        def stub(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        keep = BM.fetch, G.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, G.MIN_ALERTED
        BM.fetch, G.N_ICENTIA, TG.synthetic, G.MIN_ALERTED = stub, 2, (lambda model: syn), 8
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        try:
            check("download only: the 2 new patients fetched, then stops", G.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / G.SELECTION_FILE).read_text())["accepted"]
                  == [order[7], order[8]])
            check("no quality gate: refused", G.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = G.main(args)
        finally:
            BM.fetch, G.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, G.MIN_ALERTED = keep
        res = json.loads((out / G.OUT_FILE).read_text()) if (out / G.OUT_FILE).exists() else {}
        n_built = sum(p["built"] for r_ in res.get("records", {}).values() for p in r_.get("pauses", []))
        check("a judged run on fake data, every record 0.3 mV with an artifact: both cut its false absence and lose "
              "nothing, the built pauses alerted on by all; both PASS, carry_a goes on (the tie); the one looked at "
              "reported; written only to --out",
              rc == 0 and len(res.get("records", {})) == 6 and res.get("judged") is True
              and res.get("passed") == dict.fromkeys(CANDIDATES, True) and res.get("chosen") == "carry_a"
              and res.get("seen") == list(G.SEEN[:1]) and n_built == 16 and res["pauses"]["records"] == 4
              and res.get("pictures") == [] and TGT.switches() == TG.DEFAULTS
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}, built {n_built}\n" + "\n".join(res.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
