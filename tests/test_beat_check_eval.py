"""The beat model check (experiments/beat_check_eval.py), on fake records and a stand-in beat model.

    python tests/test_beat_check_eval.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import detector_compare as D  # noqa: E402
import size05_real_eval as S5  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def snapshot(folder) -> dict:
    """What a real output folder holds: each file and when it last changed (empty when there is none)."""
    p = Path(folder)
    return {str(f): f.stat().st_mtime_ns for f in p.rglob("*")} if p.exists() else {}


class Sees(torch.nn.Module):
    """A stand-in beat model: class N for 40 ms either side of every local maximum of the normalised window over
    thr. every: a beat every that many seconds whatever the window holds (a model that sees beats everywhere).
    fail: raise, as a broken model would."""

    def __init__(self, thr=8.0, every=None, fail=False):
        super().__init__()
        self.thr, self.every, self.fail = thr, every, fail

    def forward(self, xb):
        if self.fail:
            raise RuntimeError("broken")
        x = xb.numpy()
        n, length = x.shape
        out = np.zeros((n, 4, length), np.float32)
        out[:, 0] = 1.0
        half = int(0.04 * FS)
        for i in range(n):
            v = x[i]
            if self.every:
                cs = np.arange(int(0.3 * FS), length, int(self.every * FS))
            else:
                cs = np.flatnonzero((v[1:-1] > self.thr) & (v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:])) + 1
            for c in cs:
                out[i, 0, max(0, c - half):c + half + 1] = 0.0
                out[i, 1, max(0, c - half):c + half + 1] = 5.0
        return torch.from_numpy(out)


def near(a, b, tol):
    a, b = np.sort(np.asarray(a)), np.sort(np.asarray(b))
    return a.size == b.size and bool(np.all(np.abs(a - b) <= tol))


# ------------------------------------------------------------------ fake pooled results
def holter_rec(ours_false, check_false, errors=0, hours=24.0, learnt=False):
    return {"hours": hours, "windows": int(hours * 1440), "whole": int(hours * 1400), "labelled": 5,
            "held": {BC.CHECK: 50, BC.CHECK_ASYS: 60}, "errors": ["x"] * errors, "learnt": learnt,
            "cand": {BC.OURS: {"false": {"brady": ours_false} if ours_false else {}, "eng": 9, "caught": 5},
                     BC.CHECK: {"false": {"brady": check_false} if check_false else {}, "eng": 9, "caught": 5},
                     BC.CHECK_ASYS: {"false": {"brady": check_false} if check_false else {}, "eng": 9,
                                     "caught": 5}}}


def cinc_rec(kind, true, ours, chk):
    return {"kind": kind, "true": true, "lead": "V", "raised": {BC.OURS: ours, BC.CHECK: chk, BC.CHECK_ASYS: chk},
            "windows": 5, "whole": 5, "errors": []}


def fake_per(sel=(10, 4), conf=(10, 4), nsrdb=(1, 1), lose=None, errors=0, cinc=True, learnt_sel=None):
    per = {}
    if cinc:
        for kind in D.CINC_KINDS:
            for k in range(2):
                name = f"{kind[0]}{k:03d}s"
                per[f"cinc/{name}"] = cinc_rec(kind, True, True, name != lose)
            per[f"cinc/{kind[0]}900s"] = cinc_rec(kind, False, True, False)
    for i in range(3):
        if sel:
            per[f"sel/p{i:05d}_s00"] = holter_rec(*sel, errors=errors if i == 0 else 0)
        if learnt_sel:
            per[f"sel/p{i + 50:05d}_s00"] = holter_rec(*learnt_sel, learnt=True)
        if conf:
            per[f"conf/p{i + 10:05d}_s00"] = holter_rec(*conf)
        if nsrdb:
            per[f"nsrdb/1626{i}"] = holter_rec(*nsrdb)
    return per


SYN_OK = {"x": {BC.OURS: ["pause"], BC.CHECK: ["pause"], BC.CHECK_ASYS: ["pause"], "errors": []}}


def main() -> int:
    from munji_ai.rules import rate_engine as R

    print("\nThe beat windows the app analyses\n")
    n = int(600 * FS)
    blk = C.window_samples("quality")
    starts = BC.beat_windows(n)
    check("no gate: one 20 s window every 10 s", starts == list(range(0, n - 5000 + 1, 2500)), f"{len(starts)}")
    p5 = np.ones(n // blk)
    p5[10:14] = 0.0                                                 # 50 to 70 s unusable
    valid = np.ones(n, bool)
    valid[int(100 * FS):int(101 * FS)] = False                      # no signal 100 to 101 s
    got = BC.beat_windows(n, p5, valid)
    want = [s for s in range(0, n - 5000 + 1, 2500)
            if p5[s // blk:s // blk + 4].mean() >= C.GATE_MIN_P["morphology"] and valid[s:s + 5000].all()]
    check("the gate at the morphology line, and only where the device had signal", got == want
          and int(40 * FS) not in got and int(30 * FS) in got and int(70 * FS) in got
          and int(80 * FS) in got and int(90 * FS) not in got, f"{len(got)} of {len(starts)}")
    check("a window the gate scores exactly at the line passes",
          int(40 * FS) in BC.beat_windows(n, np.full(n // blk, C.GATE_MIN_P["morphology"])))

    print("\nThe beat model's beats\n")
    x, idx = T.ecg(120.0, [1.2], seed=5)
    bm, covered, errors = BC.beat_model_beats(x, None, None, Sees())
    check("a clean ECG: every beat once, though each is in two windows", near(bm, idx, int(0.05 * FS)) and not errors,
          f"{len(bm)} of {len(idx)}")
    check("no gate on 120 s: every sample covered", covered.all())
    xg = x.copy()
    g0, g1 = int(40 * FS), int(60 * FS)
    xg[g0:g1] = np.random.default_rng(10).normal(0, 0.01, g1 - g0)          # 20 s of sensor noise only
    bm2, _, _ = BC.beat_model_beats(xg, None, None, Sees(every=0.4))
    inside = bm2[(bm2 > g0 + int(0.5 * FS)) & (bm2 < g1 - int(0.5 * FS))]
    far = [b for b in bm2 if np.min(np.abs(idx - b)) > int(0.05 * FS)]
    check("a model that marks a beat every 0.4 s: none survives the EC13 floor in sensor noise", inside.size == 0,
          f"{inside.size} inside the noise")
    print(f"  (elsewhere {len(far)} of its {bm2.size} marks pass the floor away from a QRS, on T waves: the floor is "
          f"no shape test, so the beat model's own marks are what the bars test)")
    p5 = np.ones(len(x) // blk)
    p5[:8] = 0.0                                                    # the first 40 s fail the gate
    bm3, cov3, _ = BC.beat_model_beats(x, p5, None, Sees())
    check("windows the gate fails give no beats and are not covered",
          not cov3[:int(30 * FS)].any() and cov3[int(40 * FS):].all() and bm3.min() >= int(30 * FS) - 20)
    bm4, cov4, err4 = BC.beat_model_beats(x, None, None, Sees(fail=True))
    check("a model that fails: reported, nothing covered, no beats", err4 and not cov4.any() and bm4.size == 0,
          err4[0] if err4 else "")

    print("\nThe rule\n")
    rep = R.RateReport(findings=[R.Finding("extreme_bradycardia", "critical", 30.0), R.Finding("pause", "warning", 4.0),
                                 R.Finding("asystole", "critical", 8.0), R.Finding("extreme_tachycardia", "critical", 190.0),
                                 R.Finding("fast_narrow", "warning", 180.0)])
    none_seen = R.RateReport(bpm=70.0)
    out = BC.checked(rep, none_seen, False)
    check("the beat model gives nothing slow: brady and pause dropped; asystole, tachycardia and fast-narrow kept",
          out.kinds() == {"asystole", "extreme_tachycardia", "fast_narrow"} and len(rep.findings) == 5)
    check("asystole checked too: dropped as well",
          BC.checked(rep, none_seen, True).kinds() == {"extreme_tachycardia", "fast_narrow"})
    slow = R.RateReport(findings=[R.Finding("sustained_bradycardia", "warning", 38.0)])
    check("the beat model gives a brady finding of any tier: ours's brady kept",
          "extreme_bradycardia" in BC.checked(rep, slow, False).kinds())
    gap = R.RateReport(findings=[R.Finding("asystole", "critical", 9.0)])
    check("the beat model gives an absence finding: the pause kept (and asystole, checked)",
          {"pause", "asystole"} <= BC.checked(rep, gap, True).kinds())
    check("nothing is ever added", BC.checked(R.RateReport(), gap, True).findings == [])

    w30, i30 = T.ecg(40.0, [1.2], bpm=30.0, seed=7)
    r = BC.reports(w30, i30, True)
    check("a true 30 bpm, the beat model sees the same: kept", r[BC.CHECK].kinds() == r[BC.OURS].kinds()
          and "extreme_bradycardia" in r[BC.OURS].kinds())
    r = BC.reports(w30, np.arange(150, len(w30), int(60 / 70 * FS)), True)
    check("the beat model sees 70 bpm there: brady held", not any(f.family == "brady" for f in r[BC.CHECK].findings))
    r = BC.reports(w30, np.arange(150, len(w30), int(60 / 70 * FS)), False)
    check("a window the beat model did not cover whole: nothing held", r[BC.CHECK].kinds() == r[BC.OURS].kinds())
    x8, i8 = T.ecg(40.0, [1.2], seed=8)
    q0, q1 = int(16 * FS), int(24 * FS)
    x8[q0:q1] = np.random.default_rng(9).normal(0, 0.01, q1 - q0)
    lab8 = i8[~((i8 >= q0) & (i8 < q1))]
    r = BC.reports(x8, i8, True)
    check("an 8 s gap the beat model fills: kept as asystole, held only with asystole checked",
          "asystole" in r[BC.OURS].kinds() and "asystole" in r[BC.CHECK].kinds()
          and "asystole" not in r[BC.CHECK_ASYS].kinds())
    r = BC.reports(x8, lab8, True)
    check("the beat model sees the gap too: asystole kept by both", "asystole" in r[BC.CHECK_ASYS].kinds())

    print("\nSynthetic\n")
    syn = BC.synthetic(Sees())
    clean = ("clean ECG, 30 bpm", "clean ECG, 35 bpm", "clean ECG, a 4 s pause", "clean ECG, an 8 s gap",
             "sensor noise only")
    check("the clean cases: ours's right answer kept by the check",
          all(syn[k][BC.OURS] and syn[k][BC.CHECK] == syn[k][BC.OURS] for k in clean),
          str({k: (syn[k][BC.OURS], syn[k][BC.CHECK]) for k in clean}))
    check("every case covered whole, no error", all(r["whole"] and not r["errors"] for r in syn.values()))
    print(f"  (the stand-in model, on the pulses and P waves: lost {BC.lost_synthetic(syn)}, asystole checked "
          f"{BC.lost_synthetic(syn, BC.CHECK_ASYS)})")
    fake = {"a": {BC.OURS: ["pause"], BC.CHECK: [], BC.CHECK_ASYS: []},
            "b": {BC.OURS: ["asystole"], BC.CHECK: ["asystole"], BC.CHECK_ASYS: []},
            "c": {BC.OURS: [], BC.CHECK: [], BC.CHECK_ASYS: []}}
    check("a dropped right answer is caught, for each candidate",
          BC.lost_synthetic(fake) == ["a"] and BC.lost_synthetic(fake, BC.CHECK_ASYS) == ["a", "b"])

    print("\nOne Holter record, end to end\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: Sees()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            sec = 600.0
            times = 0.6 + np.arange(int((sec - 1.2) * 70 / 60) + 1) * 60 / 70
            amps = [0.3 if (200 <= t < 300 and k % 2) else 1.2 for k, t in enumerate(times)]
            x, idx = T.ecg(sec, amps, seed=11)
            q0, q1 = int(400 * FS), int(408 * FS)
            x[q0:q1] = np.random.default_rng(12).normal(0, 0.01, q1 - q0)        # a real 8 s asystole
            lab = idx[~((idx >= q0) & (idx < q1))]
            T.write_icentia(raw, "p00001_s00", x, lab)
            tag, name, r, note = BC.holter_job(("sel", "icentia11k", "p00001_s00", raw, None, "x.pt"))
            check("a record runs, the beat model without an error", r is not None and not r["errors"], note)
            if r is not None:
                a, b, z = (r["cand"][c] for c in BC.CANDS)
                check("the real asystole is caught by all three", r["labelled"] >= 1
                      and a["caught"] == b["caught"] == z["caught"] == r["labelled"],
                      f"caught {a['caught']}, {b['caught']}, {z['caught']} of {r['labelled']}")
                check("every window covered whole (no gate, signal all through)", r["whole"] == r["windows"])
                print(f"  (the stand-in model there: false {a['false']} -> {b['false']}; it does not see the 0.3 mV "
                      f"beats next to 1.2 mV ones over its line, as ours does not)")
            keep_bm = BC.beat_model_beats
            BC.beat_model_beats = lambda x, p5=None, valid=None, model=None: (
                np.asarray(lab, np.int64), np.ones(len(x), bool), [])        # a beat model that has every beat
            try:
                tag, name, r, note = BC.holter_job(("sel", "icentia11k", "p00001_s00", raw, None, "x.pt"))
            finally:
                BC.beat_model_beats = keep_bm
            if r is not None:
                a, b, z = (r["cand"][c] for c in BC.CANDS)
                check("ours misses the 0.3 mV beats: false brady; a beat model with every beat: held",
                      a["false"].get("brady", 0) > 0 and b["false"].get("brady", 0) < a["false"]["brady"]
                      and r["held"].get(BC.CHECK, 0) > 0, f"false {a['false']} -> {b['false']}")
                check("and the real asystole is still caught by all three",
                      a["caught"] == b["caught"] == z["caught"] == r["labelled"],
                      f"caught {a['caught']}, {b['caught']}, {z['caught']} of {r['labelled']}")
            BC.segmenter = lambda ckpt: Sees(every=0.85)
            tag, name, r, note = BC.holter_job(("sel", "icentia11k", "p00001_s00", raw, None, "x.pt"))
            if r is not None:
                z = r["cand"][BC.CHECK_ASYS]
                check("a model that sees beats everywhere: the asystole is lost only with asystole checked "
                      "(the floor keeps it here: noise under 0.15 mV is no beat)",
                      r["cand"][BC.CHECK]["caught"] == r["labelled"] and z["caught"] == r["labelled"],
                      f"caught {r['cand'][BC.CHECK]['caught']}, {z['caught']} of {r['labelled']}")
    finally:
        BC.segmenter = keep_seg

    print("\nCinC 2015 alarms\n")
    BC.segmenter = lambda ckpt: Sees()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp)
            TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
            TD.write_cinc(cdir, "b200s", "Bradycardia", False)
            TD.write_cinc(cdir, "v300s", "Ventricular_Tachycardia", True)
            got = {}
            for path in D.cinc_records(cdir):
                tag, name, r, note = BC.cinc_job((str(path), None, "x.pt"))
                if name == "v300s":
                    check("a VT alarm is not ours: left out", r is None, note)
                    continue
                check(f"{name} runs", r is not None and not r["errors"], note)
                got[name] = r
            if all(got.values()) and set(got) == {"a100l", "b200s"}:
                check("the true asystole: raised by all three", all(got["a100l"]["raised"].values()))
                check("the false bradycardia on a normal rhythm: raised by none", not any(got["b200s"]["raised"].values()))
    finally:
        BC.segmenter = keep_seg

    print("\nWho the beat model learnt from\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        man = {f"icentia11k/p0000{k}_s00": {"dataset": "icentia11k", "record": f"p0000{k}_s00",
                                             "patient": f"icentia11k:0000{k}", "split": "train" if k < 2 else "val"}
               for k in range(4)}
        (tmp / "splits.json").write_text(json.dumps(man))
        pats, src = BC.learnt_patients(tmp / "splits.json", tmp)
        check("no training cache: every train-split patient", pats == {"icentia11k:00000", "icentia11k:00001"}
              and "train-split" in src, src)
        np.savez(tmp / "beat_train.npz", X=np.zeros((2, 3), np.float32),
                 patient=np.asarray(["icentia11k:00000", "icentia11k:00003"]))
        pats, src = BC.learnt_patients(tmp / "splits.json", tmp)
        check("with the cache: its patients, the val-split one included", pats == {"icentia11k:00000", "icentia11k:00003"}
              and "beat_train.npz" in src, src)
        names = [f"p0000{k}_s00" for k in range(4)] + ["p09999_s00"]
        check("records map to their patients; one not in the manifest is not learnt",
              BC.learnt_records(names, "icentia11k", pats, tmp / "splits.json") == {"p00000_s00", "p00003_s00"})

    print("\nThe verdict\n")
    lines, passed = BC.verdict(fake_per(), SYN_OK, True)
    check("fewer false alerts, no true alarm lost: PASS", passed is True, lines[-1])
    cases = {"a true alarm lost": fake_per(lose="a000s"),
             "run 2's patients not lower": fake_per(sel=(10, 10)),
             "run 3's patients not lower": fake_per(conf=(10, 11)),
             "NSRDB higher by more than 0.1": fake_per(nsrdb=(1, 2)),
             "a beat model error": fake_per(errors=1),
             "lower only on patients the beat model learnt from": fake_per(sel=(10, 10), learnt_sel=(10, 1))}
    for what, per in cases.items():
        check(f"{what}: FAIL", BC.verdict(per, SYN_OK, True)[1] is False)
    lost = {"x": {BC.OURS: ["pause"], BC.CHECK: [], BC.CHECK_ASYS: [], "errors": []}}
    check("a synthetic right answer lost: FAIL", BC.verdict(fake_per(), lost, True)[1] is False)
    syn_err = {"x": {**SYN_OK["x"], "errors": ["boom"]}}
    check("a synthetic error: FAIL", BC.verdict(fake_per(), syn_err, True)[1] is False)
    lost_a = {"x": {BC.OURS: ["asystole"], BC.CHECK: ["asystole"], BC.CHECK_ASYS: [], "errors": []}}
    check("lost only with asystole checked: reported, still PASS", BC.verdict(fake_per(), lost_a, True)[1] is True)
    lines, passed = BC.verdict(fake_per(learnt_sel=(10, 10)), SYN_OK, True)
    check("the patients the beat model learnt from: reported apart, not judged", passed is True
          and any("learnt from them" in ln for ln in lines))
    check("a quick look is not judged", BC.verdict(fake_per(), SYN_OK, False)[1] is None)
    check("no NSRDB: not judged", BC.verdict(fake_per(nsrdb=None), SYN_OK, True)[1] is None)
    check("no CinC 2015: not judged", BC.verdict(fake_per(cinc=False), SYN_OK, True)[1] is None)
    check("only learnt patients in run 2: not judged",
          BC.verdict(fake_per(sel=None, learnt_sel=(10, 1)), SYN_OK, True)[1] is None)

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out = tmp / "out"
        before = snapshot("checkpoints/beat_check")
        gate, beat, r2, r3 = tmp / "gate.pt", tmp / "beat.pt", tmp / "r2.json", tmp / "r3.json"
        check("no quality gate: refused", BC.main(["--gate-ckpt", str(tmp / "none.pt"), "--out", str(out)]) == 1)
        gate.write_text("{}")
        check("no beat model: refused", BC.main(["--gate-ckpt", str(gate), "--beat-ckpt", str(tmp / "none.pt"),
                                                 "--out", str(out)]) == 1)
        beat.write_text("{}")
        names = ["p00001_s00", "p00002_s00"]
        man = {f"icentia11k/{n}": {"dataset": "icentia11k", "record": n, "patient": "icentia11k:" + n[1:6],
                                   "split": "train" if n == names[0] else "val"} for n in names}
        (tmp / "splits.json").write_text(json.dumps(man))
        r2.write_text(json.dumps({"fresh": names[:1]}))
        r3.write_text(json.dumps({"new": names[1:]}))
        raw, cdir = tmp / "raw", tmp / "cinc"
        cdir.mkdir()
        for k, nme in enumerate(names):
            x, idx = T.ecg(300.0, [1.2], seed=20 + k)
            T.write_icentia(raw, nme, x, idx)
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        keep = S5.RUN2_JSON, D.RUN3_JSON, D.SEL_FROM, D.CONF_FROM, BC.RG.gate_blocks, BC.segmenter
        S5.RUN2_JSON, D.RUN3_JSON = r2, r3
        try:
            rc = BC.main(["--gate-ckpt", str(gate), "--beat-ckpt", str(beat), "--cinc", str(tmp / "nocinc"),
                          "--out", str(out)])
            check("no CinC 2015 data: refused, with the download", rc == 1)
            D.SEL_FROM, D.CONF_FROM = (r2, "fresh", 60), (r3, "new", 60)
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: Sees()
            rc = BC.main(["--gate-ckpt", str(gate), "--beat-ckpt", str(beat), "--cinc", str(cdir),
                          "--splits-file", str(tmp / "splits.json"), "--cache-dir", str(tmp), "--raw", str(raw),
                          "--workers", "1", "--out", str(out)])
        finally:
            S5.RUN2_JSON, D.RUN3_JSON, D.SEL_FROM, D.CONF_FROM, BC.RG.gate_blocks, BC.segmenter = keep
        res = json.loads((out / BC.OUT_FILE).read_text()) if (out / BC.OUT_FILE).exists() else {}
        recs = res.get("records", {})
        check("a small run: every record, not judged, written only to --out",
              rc == 0 and set(recs) == {"cinc/a100l", "sel/p00001_s00", "conf/p00002_s00"}
              and res.get("passed") is None and res.get("full") is False
              and snapshot("checkpoints/beat_check") == before,
              f"rc {rc}, {sorted(recs)}, notes {res.get('notes')}")
        check("the learnt flag: the train-split patient learnt, the val one not (no cache here)",
              recs.get("sel/p00001_s00", {}).get("learnt") is True
              and recs.get("conf/p00002_s00", {}).get("learnt") is False
              and "train-split" in res.get("learnt_source", ""), str(res.get("learnt")))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
