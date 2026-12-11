"""The run of the template guard and the size gate (experiments/template_guard_eval.py), on fake records, a fake
PhysioNet and a stand-in beat model.

    python tests/test_template_guard_eval.py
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
import memory_carry_eval as E  # noqa: E402
import memory_trust_eval as MT  # noqa: E402
import p_wave_eval as PE  # noqa: E402
import template_guard_eval as G  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_memory_trust_eval as TT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

FS = C.TARGET_FS
CHECK = BC.CHECK
CANDIDATES = [v for v, _, _ in G.STEPS]
EARLIER = (BM.SELECTION_FILE, MT.SELECTION_FILE, E.SELECTION_FILE, PE.SELECTION_FILE, CF.SELECTION_FILE)
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def switches() -> tuple:
    return tuple(getattr(Q, s) for s in G.SWITCHES)


def inputs(x, idx, turn=False) -> tuple:
    """One record on the model path, as version_run takes it, with a stand-in beat model that sees no beat; its
    template as learnt, or upside down (turn: a template the beats do not fit)."""
    xm = PE.on_path(x)
    bm, covered, _ = BC.beat_model_beats(xm, None, None, TB.Sees(thr=1e9))
    tpl, _, pw = CF.learnt(xm)
    if turn:
        tpl.waveform = -tpl.waveform
    return xm, idx, np.zeros(len(xm), bool), None, bm, covered, pw, tpl


def runs_of(args) -> dict:
    """Every version run on one record (inputs())."""
    out = {}
    for v in G.RUN:
        G.set_version(v)
        out[v] = G.version_run(*args)
    G.restore()
    return out


def write_seen(extra: Path, x, idx) -> None:
    for p in G.SEEN:
        TM.write(extra / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)


def main() -> int:
    print("Every version on one record\n")
    check("the versions run: the app today, carry_a, carry_g; carry_s built from them; judged carry_s, then carry_g "
          "(ties); the switches as the app has them", G.RUN == ("now_p", "carry_a", "carry_g")
          and G.VERSIONS == G.RUN + ("carry_s",) and CANDIDATES == ["carry_s", "carry_g"]
          and G.FLAGS["now_p"] == (False,) * 4 and G.FLAGS["carry_a"] == (True, True, False, False)
          and G.FLAGS["carry_g"] == (True, True, False, True) and G.DEFAULTS == (True, False, False, False, False)
          and switches() == G.DEFAULTS and G.SIZE_MV == C.SMALL_QRS_MV == 0.5)
    x, idx = TT.record()
    args = inputs(x, idx)
    runs = runs_of(args)
    eng = {v: [(round(t), f) for t, f, _ in runs[v]["eng"][BC.OURS]] for v in G.RUN}
    ref = [(round(t), f) for t, f, _ in runs["now_p"]["ref"]]
    check("0.3 mV beats, a 2 mV artifact at 100 s, a real 8 s pause at 200 s: the same labelled alerts in every "
          "version, every version catches the pause", all(runs[v]["ref"] == runs["now_p"]["ref"] for v in G.RUN)
          and ref and all(set(ref) <= set(eng[v]) for v in G.RUN), f"labelled {ref}")
    same = []
    for v in ("now_p", "carry_a"):
        CF.set_version(v)
        cf = CF.version_run(*args)
        CF.restore()
        same.append(all(cf[k] == runs[v][k] for k in cf) and runs[v]["without"] == 0)
    check("the app today and carry_a: every alert, window and count as carry_fix_eval.version_run gives them, never "
          "without the template", all(same))
    check("carry_g with the template the beats fit: never stale, every alert carry_a's (the artifact's false absence "
          "kept out)", runs["carry_g"]["without"] == 0 and runs["carry_g"]["eng"] == runs["carry_a"]["eng"]
          and len(eng["now_p"]) > len(ref) and eng["carry_a"] == ref, f"{eng}")
    turned = runs_of(inputs(x, idx, turn=True))
    check("... with it upside down: stale within the first 70 s, then every window the app today's, so every alert "
          "is now_p's, the false absence at 100 s with them", 0 < turned["carry_g"]["without"]
          and turned["carry_g"]["used"] - turned["carry_g"]["without"] <= 12
          and turned["carry_g"]["eng"] == runs["now_p"]["eng"],
          f"{turned['carry_g']['without']} of {turned['carry_g']['used']} windows without it")
    check("... and the switches put back after", switches() == G.DEFAULTS)
    xb, tb = PE.heart_block(0.6, sec=300.0, path=False)
    hb = runs_of(inputs(xb, np.sort(np.round(tb * FS).astype(np.int64))))
    brady = [t for t, f, _ in hb["now_p"]["ref"] if f == "brady"]
    when = {v: [t for t, f, _ in hb[v]["eng"][BC.OURS] if f == "brady"] for v in G.RUN}
    check("a heart block after sinus rhythm, P waves of 0.6 mV: every version sends the bradycardia at the labelled "
          "moments", brady and all(when[v] == brady for v in G.RUN), f"{when}")

    print("\nThe size gate\n")
    check("carry_s runs carry_a at a patch-on QRS of 0.5 mV or more; under it, with no template or no size, now_p",
          G.sized(0.5) and G.sized(1.2) and not G.sized(0.499) and not G.sized(None) and not G.sized(float("nan")))

    print("\nThe new patients\n")
    order, cands = CF.pool(), BM.candidates()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        fetched = []

        def stub(p, ex):
            fetched.append(p)
            return "PhysioNet has no .atr" if p == order[10] else ""

        (extra / "icentia11k").mkdir(parents=True)
        for name, take in zip(EARLIER[:4], ((0, 2), (2, 4), (4, 6), (6, 8))):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[take[0]:take[1]], "skipped": {}}))
        try:
            G.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
            refused = False
        except FileNotFoundError:
            refused = True
        check("without carry_fix_eval.py's selection: refused (no knowing which patients are new)",
              refused and not fetched)
        (extra / "icentia11k" / CF.SELECTION_FILE).write_text(json.dumps({"accepted": order[8:9], "skipped": {
            order[9]: "in a beat cache"}}))
        sel = G.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("the next in carry_fix_eval.pool()'s order after all five took or skipped, skipped as they skip",
              sel["accepted"] == [order[11], order[12]] and sel["left_out"] == 10
              and sel["skipped"].get(order[10]) == "PhysioNet has no .atr", f"{sel}")
        n = len(fetched)
        again = G.select_new(extra, 2, raw, set(), log=lambda m: None, fetcher=stub)
        check("kept in its own file: a second run takes the same ones and fetches nothing",
              again["accepted"] == sel["accepted"] and len(fetched) == n
              and (extra / "icentia11k" / G.SELECTION_FILE).exists())
    n_val = len(cands)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        (extra / "icentia11k").mkdir(parents=True)
        for name, take in zip(EARLIER, ((0, 300), (300, 600), (600, 900), (900, 1200), (1200, n_val + 128))):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[take[0]:take[1]], "skipped": {}}))
        sel = G.select_new(extra, 3, raw, set(), log=lambda m: None, fetcher=lambda p, ex: "")
        saved = json.loads((extra / "icentia11k" / G.SELECTION_FILE).read_text())
        check("after the val patients and carry_fix_eval.py's train ones: the next train-split patients numbered "
              "p02000 and up, in the same order; never a test-split one; each patient's split saved",
              sel["accepted"] == order[n_val + 128:n_val + 131] and sel["split"] == {"train": 3}
              and saved["split"] == dict.fromkeys(sel["accepted"], "train"), f"{sel['accepted']} {sel['split']}")

    print("\nA record, CinC 2015 and the synthetic cases, every version\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recs = {}
            for name, scale in (("small", 1.0), ("big", 3.0)):
                pid = cands[11 + int(scale)]
                xr, ir = TT.record()
                TM.write(tmp / "extra" / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", scale * xr, ir)
                tag, _, recs[name], note = G.record_job(("icentia_new", "icentia11k", f"{pid}_s00", tmp / "extra",
                                                         None, "x.pt"))
                check(f"the record at {0.3 * scale:.1f} mV: run", recs[name] is not None, note)
            rs, rb = recs["small"], recs["big"]
            check("the 0.3 mV record: a template learnt, its patch-on QRS under 0.5 mV, so carry_s is now_p's results; "
                  "the pause real by real_check and caught on its gap by every version",
                  rs["template"] and rs["size_mv"] < 0.5 and not rs["sized"] and rs["carry_s"] == rs["now_p"]
                  and rs["same_ref"] and any(a["family"] == "absence" and a["real_new"] for a in rs["labelled"])
                  and all(rs[v][CHECK]["caught_real"].get("absence", 0) >= 1 for v in G.VERSIONS),
                  f"QRS {rs['size_mv']:.2f} mV")
            check("the same record at 0.9 mV: 0.5 mV or more, so carry_s is carry_a's results; carry_g never stale, "
                  "as carry_a; the pause caught by every version", rb["template"] and rb["size_mv"] >= 0.5
                  and rb["sized"] and rb["carry_s"] == rb["carry_a"] and rb["carry_g"]["without"] == 0
                  and rb["carry_g"][CHECK] == rb["carry_a"][CHECK]
                  and all(rb[v][CHECK]["caught_real"].get("absence", 0) >= 1 for v in G.VERSIONS),
                  f"QRS {rb['size_mv']:.2f} mV; false alerts " + json.dumps({v: rb[v][CHECK]["false"]
                                                                            for v in G.VERSIONS}))
            cdir = tmp / "cinc"
            cdir.mkdir()
            TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
            tag, name, c, note = G.cinc_job((str(cdir / "a100l.hea"), None, "x.pt"))
            check("CinC 2015: a true asystole raised by every version, judged on the same windows; its patch-on QRS "
                  "0.5 mV or more, so carry_s is carry_a's", c is not None and c["template"] and c["sized"]
                  and c["carry_s"] == c["carry_a"] and all(c[v]["raised"][CHECK] for v in G.VERSIONS)
                  and len({c[v]["windows"] for v in G.VERSIONS}) == 1 and c["now_p"]["windows"] > 0
                  and c["carry_g"]["without"] == 0, note or str(c))
        syn = G.synthetic(TB.Sees(thr=1e9))
        check("synthetic: every right answer kept, every heart block read at the ventricles' rate with a bradycardia "
              "alert, by every candidate; one known limit apart; a template for most streams",
              all(not PE.lost_synthetic(syn, "now_p", v) and not PE.h_lines(syn, "now_p", v)[1] for v in CANDIDATES)
              and len(PE.known_limit(syn)) == 1 and sum(syn["template"].values()) > len(syn["template"]) // 2,
              "; ".join(x for v in CANDIDATES for x in PE.lost_synthetic(syn, "now_p", v) + PE.h_lines(
                  syn, "now_p", v)[1]))
        check("... carry_s's streams carry_a's at 0.5 mV or more and now_p's under it, by each stream's patch-on size",
              all(syn["streams"]["carry_s"][n] == syn["streams"]["carry_a" if syn["sized"][n] else "now_p"][n]
                  for n in syn["event"]) and 0 < sum(syn["sized"].values()),
              f"{sum(syn['sized'].values())} of {len(syn['sized'])} streams at 0.5 mV or more")
        lost = copy.deepcopy(syn)
        n0 = next(n for n, b in syn["block"].items() if b["judged"])
        lost["streams"]["carry_g"][n0]["alerts"] = []
        lost["streams"]["carry_g"][n0]["block_brady"] = []
        check("... a heart block's alerts lost by one: named by C and by H",
              PE.lost_synthetic(lost, "now_p", "carry_g") and PE.h_lines(lost, "now_p", "carry_g")[1] == [n0])
        check("the switches put back after every job", switches() == G.DEFAULTS)
    finally:
        BC.segmenter = keep_seg

    print("\nThe verdict\n")
    big = copy.deepcopy(rs)                    # the 0.3 mV record's results, as if its patch-on QRS were 0.9 mV:
    big.update(size_mv=0.9, sized=True)        # its false absence (beats over 0.5 mV leave a gap unreadable instead)
    big["carry_s"] = copy.deepcopy(big["carry_a"])
    per = {"icentia_new/a": big, "icentia_new/b": copy.deepcopy(big), "edb/e": copy.deepcopy(big),
           "fantasia/f": copy.deepcopy(big), "cinc/a100l": c, "cinc/b187l": copy.deepcopy(c),
           "icentia_seen/p02161": copy.deepcopy(rs)}
    lines, passed, chosen = G.verdict(per, syn, True)
    check("both lose nothing and cut false alerts: both PASS; a tie goes to carry_s (the fewer changes); carry_a, the "
          "size split, carry_g's windows without the template, b187l and the record looked at reported",
          passed == dict.fromkeys(CANDIDATES, True) and chosen == "carry_s"
          and any(ln.startswith("(reported) carry_a") for ln in lines)
          and any("(where carry_s runs carry_a)" in ln for ln in lines)
          and "  Icentia11k, new patients: 2 at 0.5 mV or more, 0 under, 0 with no template, of 2" in lines
          and any(ln.startswith("  Icentia11k, new patients: 0.0% of") for ln in lines)
          and any("b187l" in ln and "carry_g" in ln for ln in lines)
          and any("looked at already) p02161" in ln and "carry_g without it in 0%" in ln for ln in lines),
          "\n" + "\n".join(lines))
    fewer = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        fewer[k]["now_p"][CHECK]["false"] = {"absence": 3}
        fewer[k]["carry_s"][CHECK]["false"] = {"absence": 1}
    check("both pass, carry_g with fewer false alerts on the new patients: it goes on",
          G.verdict(fewer, syn, True)[1:] == (dict.fromkeys(CANDIDATES, True), "carry_g"))
    bad = copy.deepcopy(per)
    bad["edb/e"]["carry_g"][CHECK]["caught_real"]["absence"] = 0
    lines, passed, chosen = G.verdict(bad, syn, True)
    check("a real alert lost by one: it FAILS, named with its QRS size; the other still passes",
          passed == {"carry_s": True, "carry_g": False} and chosen == "carry_s"
          and any("REAL ALERTS LOST: e (absence, QRS" in ln for ln in lines))
    bad = copy.deepcopy(per)
    bad["cinc/b187l"]["carry_s"]["raised"][CHECK] = False
    check("b187l's true alarm lost by one: it FAILS (bar B)", G.verdict(bad, syn, True)[1]
          == {"carry_s": False, "carry_g": True})
    bad = copy.deepcopy(per)
    for k in ("icentia_new/a", "icentia_new/b"):
        for v in CANDIDATES:
            bad[k][v][CHECK]["false"] = dict(bad[k]["now_p"][CHECK]["false"])
    lines, passed, chosen = G.verdict(bad, syn, True)
    check("no cut on the new patients: both FAIL, nothing goes on", passed == dict.fromkeys(CANDIDATES, False)
          and chosen is None and lines[-1] == "-> none passes: everything stays as it is")
    bad = copy.deepcopy(per)
    bad["fantasia/f"]["carry_g"]["hr_ok"] = int(0.9 * bad["fantasia/f"]["now_p"]["hr_ok"])
    check("the rate within EC13 lower by more than 0.5 points: that one FAILS",
          G.verdict(bad, syn, True)[1] == {"carry_s": True, "carry_g": False})
    check("a heart block's alerts lost in the synthetic streams: that one FAILS",
          G.verdict(per, lost, True)[1] == {"carry_s": True, "carry_g": False})
    check("a quick look is not judged", G.verdict(per, syn, False)[1:] == (dict.fromkeys(CANDIDATES), None))
    check("no Fantasia: not judged", G.verdict({k: v for k, v in per.items() if not k.startswith("fantasia")},
                                               syn, True)[1:] == (dict.fromkeys(CANDIDATES), None))

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/template_guard", "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = TT.record(seed=3)
        for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1):
            TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
        for nme in TM.names_not_test("fantasia", [f"f{g}{a}{k:02d}" for g in (1, 2) for a in "oy"
                                                  for k in range(1, 11)], 1):
            TM.write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        (extra / "icentia11k").mkdir(parents=True)
        for name, take in zip(EARLIER, ((0, 2), (2, 3), (3, 4), (4, 5), (5, 6))):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[take[0]:take[1]], "skipped": {}}))
        write_seen(extra, x, idx)

        def stub(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        keep = BM.fetch, G.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, G.synthetic
        BM.fetch, G.N_ICENTIA, G.synthetic = stub, 2, (lambda model: syn)
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        try:
            check("download only: the 2 new patients fetched, then stops", G.main(args + ["--download-only"]) == 0
                  and json.loads((extra / "icentia11k" / G.SELECTION_FILE).read_text())["accepted"]
                  == [order[6], order[7]])
            check("no quality gate: refused", G.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc = G.main(args)
        finally:
            BM.fetch, G.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, G.synthetic = keep
        res = json.loads((out / G.OUT_FILE).read_text()) if (out / G.OUT_FILE).exists() else {}
        check("a judged run on fake data, every record 0.3 mV: carry_g PASSES and goes on, carry_s is the app today's "
              "there and FAILS (no cut); the three looked at reported; written only to --out",
              rc == 0 and len(res.get("records", {})) == 8 and res.get("judged") is True
              and res.get("passed") == {"carry_s": False, "carry_g": True} and res.get("chosen") == "carry_g"
              and res.get("seen") == list(G.SEEN) and switches() == G.DEFAULTS
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}\n" + "\n".join(res.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
