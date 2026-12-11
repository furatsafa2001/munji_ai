"""Part C's evaluation (experiments/prob_search_eval.py), on built windows and records and stand-in beat models: the
probabilities and where they are read, the candidates, the strict and plain searches, what it switches and puts back,
a record's job and a CinC alarm's over the six versions, the choice.

    python tests/test_prob_search_eval.py
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import prob_search_eval as M  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_carry_recheck_eval as TC  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_gap_search as TGS  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import rate_engine as R  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
STEP = int(C.RULES_STRIDE_SEC * FS)
BLEN = C.window_samples("beat")
CHECK, OURS = BC.CHECK, BC.OURS
AS_IMPORTED = {"BC.beat_model_beats": BC.beat_model_beats, "CF.streamed": CF.streamed, "CF.reports": CF.reports,
               "GS.search": GS.search, "GS._look": GS._look, "GSE.RUN": GSE.RUN, "GSE.STEPS": GSE.STEPS,
               "GSE.set_version": GSE.set_version, "GSE.restore": GSE.restore, "GSE.reports": GSE.reports,
               "TG.set_version": TG.set_version, "TG.RUN": TG.RUN, "G.STEPS": G.STEPS}
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not cond else ""))


def unchanged() -> bool:
    now = {"BC.beat_model_beats": BC.beat_model_beats, "CF.streamed": CF.streamed, "CF.reports": CF.reports,
           "GS.search": GS.search, "GS._look": GS._look, "GSE.RUN": GSE.RUN, "GSE.STEPS": GSE.STEPS,
           "GSE.set_version": GSE.set_version, "GSE.restore": GSE.restore, "GSE.reports": GSE.reports,
           "TG.set_version": TG.set_version, "TG.RUN": TG.RUN, "G.STEPS": G.STEPS}
    return (all(now[k] is AS_IMPORTED[k] or now[k] == AS_IMPORTED[k] for k in now) and GS.GAP_SEARCH is False
            and TGT.switches() == TG.DEFAULTS and not M._PATCHED and not GSE._KEEP and M._V[0] == M.BASE
            and M._CUR[0] is None)


class Sure(TB.Sees):
    """TB.Sees, background sure away from its beats (logit 10): q near 0 there, near 1 on its beats."""

    def forward(self, xb):
        out = super().forward(xb)
        out[:, 0] *= 10.0
        return out


def q_at(n: int, beats, high=0.95, low=0.02, half=10) -> np.ndarray:
    """A probability trace: high within half samples of each beat, low elsewhere."""
    q = np.full(n, low, np.float32)
    for b in beats:
        q[max(0, b - half):b + half + 1] = high
    return q


def window(beat_t, qrs=1.0, extra=None, seed=7) -> np.ndarray:
    x = TGS.ecg(C.RULES_WINDOW_SEC, beat_t, qrs, seed=seed)
    if extra is not None:
        x = x + extra
    return x


def through(x, q, versions, detector=None, tpl=None, pw=None) -> dict:
    """{version: report} of carry_fix_eval.reports on the window x, q registered for it, inside M.versions()."""
    out = {}
    M._PROBS.clear()
    M.register(x, q)
    try:
        if detector is not None:
            R.detect_beats = detector
        with M.versions():
            for v in versions:
                TG.set_version(v)
                out[v], _ = CF.reports(x, np.zeros(0, np.int64), False, None, STEP, pw, tpl)
            TG.restore()
    finally:
        R.detect_beats = TGS.DETECT
        M._PROBS.clear()
    return out


def kept_found(rep) -> list:
    return [] if rep.gap_search is None else [e for iv in rep.gap_search.intervals for e in iv.found if e["kept"]]


def boom(*a, **k):
    raise RuntimeError("boom")


def main() -> int:
    print("What it runs\n")
    check("now_p, gap_p, strict and plain at 0.5 and 0.3; only the strict ones chosen, 0.5 first; gap_search_eval.py's "
          "patients, sources, built pauses and bars; the pictures where a strict version loses",
          M.RUN == ("now_p", "gap_p", "strict_05", "strict_03", "plain_05", "plain_03") and M.THRESHOLDS == (0.5, 0.3)
          and M.STRICT == ("strict_05", "strict_03") and M.CANDS == M.RUN[1:]
          and M.PROB == {"strict_05": (0.5, True), "strict_03": (0.3, True), "plain_05": (0.5, False),
                         "plain_03": (0.3, False)}
          and [s[0] for s in M.STEPS] == list(M.CANDS) and [s[0] for s in M.DRAW_STEPS] == list(M.STRICT)
          and M.SOURCES == GSE.SOURCES and GSE.PAUSES_PER_RECORD == 8
          and GSE.SELECTION_FILE == "selection_gap_search.json" and M.LAG == int(round(0.04 * FS))
          and M.REFRACTORY == GS.REFRACTORY
          and unchanged())

    print("\nThe probabilities\n")
    n = 3 * BLEN
    q, dist = np.full(n, np.nan, np.float32), np.full(n, np.inf)
    for s in (0, BLEN // 2, BLEN):
        M.own(q, dist, s, np.full(BLEN, float(s), np.float32))
    centre_owner = [q[int(t * FS)] for t in (4.0, 12.0, 16.0, 26.0, 34.0)]
    q2, dist2 = np.full(n, np.nan, np.float32), np.full(n, np.inf)
    M.own(q2, dist2, BLEN, np.ones(BLEN, np.float32))
    check("each sample from the window whose centre is nearest (20 s windows every 10 s); none where no window ran",
          centre_owner == [0.0, 0.0, BLEN / 2, BLEN, BLEN] and np.isnan(q2[:BLEN]).all()
          and (q2[BLEN:2 * BLEN] == 1).all() and np.isnan(q2[2 * BLEN:]).all(), f"{centre_owner}")

    t = np.arange(0.5, 99.0, 60.0 / 70.0)
    x = TGS.ecg(100.0, t, 1.0, seed=3)
    p5 = np.full(len(x) // C.window_samples("quality"), 0.95)
    p5[8:10] = 0.1                                       # 40 to 50 s refused: windows 30, 40 out
    model = Sure(thr=4.0)
    want = M._BC_BEATS(x, p5, None, model)
    got = M.beat_model_beats_q(x, p5, None, model)
    with torch.no_grad():
        from munji_ai.data.preprocess import normalize
        o = model(torch.from_numpy(normalize(x[:BLEN])[None].astype(np.float32)))
        direct = (1.0 - torch.softmax(o, dim=1)[0, 0]).numpy()
    check("the beat check's beats, cover and errors exactly, and q = 1 - P(background) of the owned window from the "
          "same run; a window the gate refused gives none",
          np.array_equal(want[0], got[0]) and np.array_equal(want[1], got[1]) and want[2] == got[2] == []
          and len(got[0]) > 50 and np.allclose(got[3][:BLEN // 2 + BLEN // 4], direct[:BLEN // 2 + BLEN // 4])
          and np.isnan(got[3][~got[1]]).all() and not np.isnan(got[3][got[1]]).any() and not got[1].all())

    M._PROBS.clear()
    sig = np.arange(1000, dtype=np.float32)
    qq = np.arange(1000, dtype=np.float32) / 1000
    M.register(sig, qq)
    a = M.window_q(sig[200:300])
    b = M.window_q(sig[200:300].copy())
    c = M.window_q(np.arange(100, dtype=np.float32))
    other = np.zeros(500)
    M.register(other, np.ones(500, np.float32))
    d = M.window_q(other[10:20])
    many = [np.zeros(10) for _ in range(M.KEEP_PROBS + 3)]
    for s_ in many:
        M.register(s_, np.zeros(10, np.float32))
    e = M.window_q(sig[200:300])
    M._PROBS.clear()
    check("a window that is a slice of a signal the model ran on gets its part of q (float32 too); a copy or another "
          "signal gets none; only the latest signals are kept",
          a is not None and np.allclose(a, qq[200:300]) and b is None and c is None and d is not None
          and (d == 1).all() and e is None and len(many) > M.KEEP_PROBS)

    print("\nThe candidates\n")
    xc = window(np.arange(0.5, 39.5, 1.0))
    bp = np.abs(M.Q._preprocess(xc, FS)[0])
    beats = TGS.at(np.arange(0.5, 39.5, 1.0))
    qc = q_at(len(xc), beats)
    lo, hi = int(10.2 * FS), int(14.7 * FS)
    got = M.candidates(qc, lo, hi, 0.5, bp)
    qd = qc.copy()
    qd[int(12.3 * FS):int(12.3 * FS) + 5] = 0.97          # a second run 0.2 s after a beat: refractory, lower q kept?
    got2 = M.candidates(qd, lo, hi, 0.5, bp)
    low = M.candidates(np.full(len(xc), 0.4, np.float32), lo, hi, 0.5, bp)
    check("one candidate a run at q 0.5 or more, on R (within a few samples of the true R); only inside the part "
          "searched; two within the refractory period: the higher q",
          [r for r, _ in got] and all(abs(r - b_) <= 3 for (r, _), b_ in zip(got, beats[(beats >= lo) & (beats < hi)]))
          and len(got) == int(((beats >= lo) & (beats < hi)).sum()) == 5 and len(got2) == 5
          and any(abs(qq_ - 0.97) < 1e-6 for _, qq_ in got2) and low == [], f"{got} {got2}")

    print("\nThe search\n")
    tm = np.arange(0.5, C.RULES_WINDOW_SEC - 0.3, 60.0 / 70.0)
    xm = TGS.ecg(C.RULES_WINDOW_SEC, tm, 0.4, seed=7)
    det = TGS.missing(tm[(tm > 18) & (tm < 22)])
    tpl, pw = TGS.patch_on(0.4)
    qm = q_at(len(xm), TGS.at(tm))
    reps = through(xm, qm, M.RUN, det, tpl, pw)
    sent = {v: TGS.sent(r[OURS]) for v, r in reps.items()}
    found = {v: len(kept_found(r[OURS])) for v, r in reps.items()}
    check("beats from 18 to 22 s the detector misses, q high on them: now_p sends the pause; every search takes it "
          "away (the strict ones with the beats alike the patient's beats next to the gap); put back after",
          sent["now_p"] == ["pause"] and all(sent[v] == [] for v in M.CANDS)
          and all(found[v] >= 3 for v in M.PROB)
          and reps["strict_05"][OURS].gap_search.outcome == {"pause": GS.WITHHELD}
          and unchanged(), f"{sent} {found}")

    q_low = q_at(len(xm), TGS.at(tm[(tm < 18) | (tm > 22)]))
    reps = through(xm, q_low, ("now_p", "strict_03", "plain_03"), det, tpl, pw)
    check("the same beats with q under 0.3 on them (the model does not see them): nothing found, the pause sent",
          all(TGS.sent(r[OURS]) == ["pause"] for r in reps.values())
          and all(kept_found(reps[v][OURS]) == [] for v in ("strict_03", "plain_03")))

    t_gap = np.r_[np.arange(0.5, 17.0, 60.0 / 70.0), np.arange(22.5, 39.7, 60.0 / 70.0)]
    blip_at = 19.6
    k = np.arange(int(0.125 * FS))
    blip = np.zeros(WIN)
    blip[int(blip_at * FS):int(blip_at * FS) + len(k)] = 0.2 * np.sin(2 * np.pi * 8 * k / FS)
    xb = window(t_gap, 1.0, blip, seed=9)
    tpl1, pw1 = TGS.patch_on(1.0)
    qb = q_at(len(xb), list(TGS.at(t_gap)) + [int((blip_at + 0.03) * FS)], half=12)
    reps = through(xb, qb, M.RUN, None, tpl1, pw1)
    sent = {v: TGS.sent(r[OURS]) for v, r in reps.items()}
    downs = [e for iv in reps["strict_05"][OURS].gap_search.intervals for e in iv.found]
    check("a true pause with a movement inside that the model gives a beat's probability (EDB e0112's kind): the plain "
          "search takes the pause away; the strict one turns the movement down as not alike the beats next to the gap "
          "and sends the pause",
          sent["now_p"] == ["pause"] and sent["plain_05"] == [] and sent["plain_03"] == []
          and sent["strict_05"] == ["pause"] and sent["strict_03"] == ["pause"]
          and downs and all(e["why"] == M.NOT_ALIKE and e["unlike"] for e in downs), f"{sent} {downs}")

    q_gap = qb.copy()
    q_gap[int(18.0 * FS):int(20.0 * FS)] = np.nan
    reps = through(xb, q_gap, ("now_p", "strict_05", "plain_05"), None, tpl1, pw1)
    nopr = [iv.unsure for iv in reps["plain_05"][OURS].gap_search.intervals]
    check("no probability over part of the interval searched (the beat model did not cover it): UNSURE, the pause "
          "sent", all(TGS.sent(r[OURS]) == ["pause"] for r in reps.values()) and M.NO_PROB in nopr, f"{nopr}")

    M._TALLY.clear()
    M._PROBS.clear()
    try:
        with M.versions():
            TG.set_version("strict_05")
            lost, _ = CF.reports(xb, np.zeros(0, np.int64), False, None, STEP, pw1, tpl1)
            TG.restore()
        t_ = M.plain(M._TALLY["record"]["strict_05"])
    finally:
        M._TALLY.clear()
    check("a window whose probabilities are not found: an error (bar A), every finding sent; put back",
          TGS.sent(lost[OURS]) == ["pause"] and lost[OURS].gap_search.why.startswith("error: LookupError")
          and t_["errors"] == 1 and unchanged(), f"{t_}")

    keep_loc = GS.local_templates
    try:
        GS.local_templates = lambda *a_, **k_: None
        reps = through(xm, qm, ("strict_05", "plain_05"), det, tpl, pw)
    finally:
        GS.local_templates = keep_loc
    check("no beat learnt next to the gap: strict is UNSURE and sends; plain still judges",
          TGS.sent(reps["strict_05"][OURS]) == ["pause"]
          and GS.NO_LOCAL in [iv.unsure for iv in reps["strict_05"][OURS].gap_search.intervals]
          and TGS.sent(reps["plain_05"][OURS]) == [])

    keep_judge = GS._judge
    try:
        GS._judge = boom
        reps = through(xm, qm, ("strict_05",), det, tpl, pw)
    finally:
        GS._judge = keep_judge
    check("a search that ends in an error: sent, the error kept, gap_search._look put back",
          TGS.sent(reps["strict_05"][OURS]) == ["pause"] and reps["strict_05"][OURS].gap_search.why
          == "error: RuntimeError: boom" and GS._look is M._GS_LOOK and unchanged())

    print("\nWhat it switches and puts back\n")
    with M.versions():
        inside = (TG.RUN == G.VERSIONS == M.RUN and GSE.RUN == M.RUN and G.STEPS == M.STEPS
                  and BC.beat_model_beats is M.beat_model_beats and CF.streamed is M.streamed
                  and GS.search is M.prob_search and CF.reports is M.reports and TG.set_version is M.set_version)
        sw = {}
        for v in M.RUN:
            TG.set_version(v)
            sw[v] = (GS.GAP_SEARCH, M._V[0])
        TG.restore()
        with M.versions(M.DRAW_STEPS):
            nested = G.STEPS == M.STEPS
    check("inside: six versions, the search on in all but now_p, the beat model's probabilities kept, one level only; "
          "all put back after", inside and nested and all(sw[v] == (v != "now_p", v) for v in M.RUN) and unchanged(),
          f"{sw}")
    try:
        with M.versions():
            TG.set_version("plain_03")
            raise RuntimeError("inside")
    except RuntimeError:
        pass
    check("an error inside: all put back", unchanged())

    print("\nThe synthetic streams\n")
    calls = []

    class Counted(Sure):
        def forward(self, xb_):
            calls.append(len(xb_))
            return super().forward(xb_)

    ts = np.r_[np.arange(0.5, 60.0, 60.0 / 70.0), np.arange(64.6, 120.0, 60.0 / 70.0)]
    xs = TGS.ecg(120.0, ts, 1.0, seed=5)
    tpl_s, _, pw_s = CF.learnt(xs)
    M._MODEL[0] = Counted(thr=4.0)
    M._TALLY.clear()
    try:
        with M.versions():
            alerts = {}
            for v in ("now_p", "strict_05", "plain_03"):
                TG.set_version(v)
                alerts[v] = [k_ for _, k_ in CF.streamed(xs, pw_s, tpl_s)["alerts"]]
            TG.restore()
        st = {v: M.plain(t_) for v, t_ in M._TALLY.get("synthetic", {}).items()}
    finally:
        M._MODEL[0] = None
        M._STREAM_Q.clear()
        M._PROBS.clear()
        M._TALLY.clear()
    check("a stream with a true pause: the beat model run once on it for every version, its probabilities found by "
          "the search (no error), the search ran and the pause is sent in each",
          len(calls) == 1 and all("pause" in a_ or "asystole" in a_ for a_ in alerts.values())
          and st["strict_05"]["searched"] > 0 and st["strict_05"]["errors"] == 0 and st["plain_03"]["errors"] == 0
          and unchanged(), f"{calls} {alerts} {st}")

    print("\nThe choice\n")

    def per_of(f5, f3):
        return {f"icentia_new/p{i}": {"hours": 24.0, "strict_05": {CHECK: {"false": {"brady": a_}}},
                                      "strict_03": {CHECK: {"false": {"brady": b_}}}} for i, (a_, b_) in
                enumerate(zip(f5, f3))}

    clear = M.choose({"strict_05": True, "strict_03": True}, per_of([10] * 30, [6] * 30))
    tie = M.choose({"strict_05": True, "strict_03": True}, per_of([10] * 30, [10] * 30))
    f5 = np.random.default_rng(1).integers(5, 15, 30)
    swing = np.tile([-2, 2], 15)
    swing[0] = -3                                           # 0.3 one fewer in all: its interval reaches zero
    mixed = M.choose({"strict_05": True, "strict_03": True}, per_of(f5, f5 + swing))
    only3 = M.choose({"strict_05": False, "strict_03": True, "plain_03": True}, per_of([1], [0]))
    none_ = M.choose({"strict_05": False, "strict_03": False, "plain_05": True, "plain_03": True}, per_of([1], [0]))
    check("both strict pass: 0.3 only when it takes away more with its interval above zero, else 0.5 (a tie 0.5); one "
          "passes: it; no strict passes: nothing, whatever plain does",
          clear[0] == "strict_03" and tie[0] == "strict_05" and mixed[0] == "strict_05" and only3[0] == "strict_03"
          and none_[0] is None, f"{clear} {tie} {mixed} {only3} {none_}")

    print("\nA record's job and a CinC alarm's\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: Sure(thr=4.0)
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pid = BM.candidates()[20]
            xr, ir = TC.long_record(sec=900.0)
            TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", xr, ir)
            job = ("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra", None, "x.pt", 0, True)
            tag, name, r, note = M.record_job(job)
            TD.write_cinc(tmp, "a100l", "Asystole", True, stop_at=288.0)
            ctag, cname, cinc, cnote = M.cinc_job((str(tmp / "a100l.hea"), None, "x.pt"))
    finally:
        BC.segmenter = keep_seg
    check("run", r is not None and cinc is not None, f"{note} {cnote}")
    if r is None or cinc is None:
        print("\nFAILED")
        return 1
    pr, pb = r["prob_search"]["record"], r["prob_search"]["built"]
    errs = sum(t_["errors"] for w in r["prob_search"].values() for t_ in w.values())
    check(f"a 15 min record, six versions, eight built pauses ({time.time() - t0:.0f} s): every analysed window of "
          "each version tallied; the same windows searched in every version that searches; no error; the probabilities "
          "found in every window searched",
          set(M.RUN) <= set(r) and len(r["pauses"]) == 8 and all(p["built"] for p in r["pauses"])
          and all(pr[v]["windows"] == r[v]["used"] for v in M.RUN)
          and len({pr[v]["searched"] for v in M.CANDS}) == 1 and pr["gap_p"]["searched"] > 0
          and len({pb[v]["windows"] for v in M.RUN}) == 1 and errs == 0 and "gap_search" not in r
          and not any("LookupError" in s_ for w in r["prob_search"].values() for t_ in w.values()
                      for s_ in t_["error_text"]) and unchanged(),
          f"{[(v, pr[v]['windows'], r[v]['used'], pr[v]['searched']) for v in M.RUN]} errors {errs}")
    check("the CinC alarm: six versions, tallied, no error", set(M.RUN) <= set(cinc)
          and sum(t_["errors"] for w in cinc["prob_search"].values() for t_ in w.values()) == 0
          and "cinc" in cinc["prob_search"] and unchanged())

    per = {f"icentia_new/{name}": r, f"cinc/{cname}": cinc}
    syn = {"cases": {v: {} for v in M.RUN}, "streams": {v: {} for v in M.RUN}, "event": {}, "p_wave": {},
           "template": {}, "block": {}}
    gsyn = {"slow": {}, "noise": {}, "errors": [], "prob_search": {}}
    lines, passed, chosen, why, bars = M.judge(per, syn, gsyn, judged=False)
    with M.versions():
        extra = M.group_lines(per) + M.search_lines(per, gsyn)
    check("a quick look: every candidate's bars worked out the same way carry_recheck_eval.step does, none judged, "
          "nothing chosen; the lines by patch-on QRS and the search's tally printed; all put back",
          all(passed[v] is None for v in M.CANDS) and chosen is None and set(bars) == set(M.CANDS)
          and not any("disagree" in ln for ln in lines) and any("RESULTS BY PATCH-ON QRS" in ln for ln in extra)
          and any(ln.strip().startswith("strict_05") for ln in extra) and unchanged(), "\n".join(lines[-5:]))

    print("\nThe script\n")
    order = CF.pool()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/prob_search", "checkpoints/gap_search",
                                              "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = TC.long_record(sec=600.0, seed=3)
        for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1):
            TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
        for nme in TM.names_not_test("fantasia", [f"f{g}{a_}{k:02d}" for g in (1, 2) for a_ in "oy"
                                                  for k in range(1, 11)], 1):
            TM.write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(GSE.AFTER):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        mine = order[len(GSE.AFTER):len(GSE.AFTER) + 2]
        for p in mine:
            TM.write(extra / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        refused = M.main(args)                                  # no selection file of gap_search_eval.py yet
        (extra / "icentia11k" / GSE.SELECTION_FILE).write_text(json.dumps({"accepted": mine, "skipped": {}}))
        syn = {"cases": {v: {} for v in M.RUN}, "streams": {v: {} for v in M.RUN}, "event": {}, "p_wave": {},
               "template": {}, "block": {}}
        gsyn = {"slow": {}, "noise": {}, "errors": []}

        def no_fetch(p, ex):
            raise AssertionError("fetched")

        keep = (BM.fetch, GSE.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, GSE.gap_synthetic,
                GSE.MIN_PAUSE_ALERTED)
        BM.fetch, GSE.N_ICENTIA, TG.synthetic, GSE.gap_synthetic, GSE.MIN_PAUSE_ALERTED = (
            no_fetch, 2, (lambda model: syn), (lambda: dict(gsyn)), 4)
        t0 = time.time()
        try:
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: Sure(thr=4.0)
            rc = M.main(args)
        finally:
            (BM.fetch, GSE.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, GSE.gap_synthetic,
             GSE.MIN_PAUSE_ALERTED) = keep
        res = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
        recs = res.get("records", {})
        lines = res.get("lines", [])
        check("without gap_search_eval.py's selection: refused; with it, its patients and nothing fetched; a judged "
              "run on fake data (every record 0.3 mV with a 2 mV artifact and a real 8 s pause): the six versions in "
              "every record and alarm, the search's tally kept, the lines by patch-on QRS printed, a verdict for each "
              "candidate, no strict version passes (no false alert to take away: bar F) so nothing is built; written "
              "only to --out; the rest as it was",
              refused == 1 and rc == 0 and len(recs) == 5 and res.get("judged") is True
              and set(res.get("passed", {})) == set(M.CANDS) and all(v is False for v in res["passed"].values())
              and res.get("chosen") is None and lines[-1] == "-> no strict version passes: nothing is built"
              and all(set(M.RUN) <= set(r_) and "prob_search" in r_ for r_ in recs.values())
              and any("RESULTS BY PATCH-ON QRS" in ln for ln in lines) and res.get("icentia") == mine
              and all(TB.snapshot(d) == v for d, v in before.items()) and unchanged(),
              f"rc {rc}, notes {res.get('notes')}, {time.time() - t0:.0f} s\n" + "\n".join(lines))

    print("\nALL CHECKS PASSED" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
