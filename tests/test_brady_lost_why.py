"""Why the alert-level beat check lost labelled brady alerts (experiments/brady_lost_why.py), on built windows, fake
records and a stand-in beat model.

    python tests/test_brady_lost_why.py
"""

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
import brady_lost_why as W  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ------------------------------------------------------------------ built signals
def ecg(sec, qrs, amps, t_amp=0.25, p_at=(), p_amp=0.25, seed=0):
    """Narrow beats at the samples qrs (mV, one size each), each with a T wave t_amp times its size 300 ms after it
    (t_amp one for all or one per beat), and P-like bumps (25 ms wide) at p_at."""
    n = int(sec * FS)
    tt = np.arange(n) / FS
    x = np.random.default_rng(seed).normal(0, 0.01, n)
    for b, a, ta in zip(qrs, amps, np.broadcast_to(np.asarray(t_amp, float), (len(qrs),))):
        t = b / FS
        x += a * (np.exp(-0.5 * ((tt - t) / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((tt - t - 0.03) / 0.012) ** 2)
                  + ta * np.exp(-0.5 * ((tt - t - 0.30) / 0.06) ** 2))
    for b in p_at:
        x += p_amp * np.exp(-0.5 * ((tt - b / FS) / 0.025) ** 2)
    return x


def train(t0, t1, bpm):
    return np.arange(int(t0 * FS), int(t1 * FS), int(round(FS * 60.0 / bpm)))


def missed_record(sec=420.0, seed=3):
    """70 bpm, all labelled; from 120 to 300 s, 64 bpm with every other beat a quarter the size and not labelled (ours
    misses it too). The beat model finds every beat. -> (x, labels, the beat model's beats)"""
    a, b, c = train(0.6, 120, 70), train(120, 300, 64), train(300, sec - 1, 70)
    small = np.arange(b.size) % 2 == 1
    beats = np.concatenate([a, b, c])
    amps = np.concatenate([np.full(a.size, 1.2), np.where(small, 0.3, 1.2), np.full(c.size, 1.2)])
    labels = np.concatenate([a, b[~small], c])
    return ecg(sec, beats, amps, seed=seed), labels, beats


def t_wave_record(sec=430.0, seed=4):
    """70 bpm; from 120 to 300 s a true brady at 35 bpm with T waves 0.7 of the QRS. Every beat labelled; the beat
    model also counts each T wave of the brady. -> (x, labels, the beat model's beats)"""
    a, b, c = train(0.6, 120, 70), train(120, 300, 35), train(300, sec - 1, 70)
    labels = np.concatenate([a, b, c])
    t_amp = np.concatenate([np.full(a.size, 0.25), np.full(b.size, 0.6), np.full(c.size, 0.25)])
    x = ecg(sec, labels, np.full(labels.size, 1.2), t_amp=t_amp, seed=seed)
    return x, labels, np.sort(np.concatenate([labels, b + int(0.30 * FS)]))


def window(sec=40.0, bpm=35.0):
    return train(0.6, sec - 0.6, bpm)


# ------------------------------------------------------------------ the checks
def pure() -> None:
    print("\nThe sorting\n")
    check("the longest normal QT: 0.46 s at 1 s, 0.537 at 1.5 s, 0.614 at 2 s (Framingham, QTc 460 ms)",
          abs(W.qt_max(1.0) - 0.46) < 1e-9 and abs(W.qt_max(1.5) - 0.537) < 1e-9 and abs(W.qt_max(2.0) - 0.614) < 1e-9)
    ann = np.array([250, 750])
    pos = W.t_wave_position([325, 500, 410, 100, 900], ann)
    check("T-wave position: 300 ms after a beat, not 1 s or 640 ms (interval 2 s), not before the first label; after "
          "the last, the median interval", list(pos) == [True, False, False, False, True], str(pos))
    check("no labels: no T-wave position", list(W.t_wave_position([10, 20], [])) == [False, False])
    check("the sorts: T wave first, then edge, beat, unlike",
          W.sort_extras([True, False, False, False], [0.99, float("nan"), 0.95, 0.5]) == ["T wave", "edge", "beat",
                                                                                          "unlike"])
    good, few = [0.95] * 6 + [float("nan")] * 3, [0.95] * 5
    cases = [((False, True, good, True, True), "other: not covered"),
             ((True, True, good, True, True), "other: the beat model gives it"),
             ((True, False, few, False, False), "other: no shared shape"),
             ((True, False, [0.5] * 10, False, False), "other: no shared shape"),
             ((True, False, good, False, False), W.MISSED),
             ((True, False, good, True, False), W.NON_BEATS),
             ((True, False, good, True, True), "other: the beat model missed beats")]
    got = [W.category(*a) for a, _ in cases]
    check("the alert's sort, in the docstring's order", got == [want for _, want in cases], str(got))
    other = "other: no shared shape"
    check("what follows: nothing lost; only label errors (one 'other' allowed); any non-beats; else undecided",
          W.verdict([]).startswith("nothing lost") and W.verdict([W.MISSED] * 3).startswith("only label errors")
          and W.verdict([W.MISSED, W.MISSED, other]).startswith("only label errors")
          and W.verdict([W.MISSED] * 9 + [W.NON_BEATS]).startswith("a real brady may be lost")
          and W.verdict([W.MISSED, other, other]).startswith("undecided"))
    now = {"windows": 10, "whole": np.int64(9), "held": {"ours": 0}, "labelled": {"brady": 1},
           "cand": {"ours": {"caught": {"brady": 1}}}, "hours": 1.0}
    stored = {"windows": 10, "whole": 9.0, "held": {"ours": 0}, "labelled": {"brady": 1},
              "cand": {"ours": {"caught": {"brady": 1}}}, "hours": 2.0}
    check("same counts: numbers as JSON stores them, hours not compared", W.same_counts(now, stored) == [])
    check("other counts are named", W.same_counts({**now, "cand": {"ours": {"caught": {}}}}, stored) == ["cand"])
    rec = {"cand": {W.OURS: {"caught": {"brady": 2}}, W.LEVEL: {"caught": {"brady": 1}}}}
    same = {"cand": {W.OURS: {"caught": {"brady": 1}}, W.LEVEL: {"caught": {"brady": 1}}}}
    lost_all = {"cand": {W.OURS: {"caught": {"brady": 1}}, W.LEVEL: {"caught": {}}}}
    check("the records that lost a labelled brady alert, never CinC",
          W.lost_records({"icentia_new/a": rec, "edb/b": same, "cinc/c": rec, "fantasia/d": lost_all})
          == ["fantasia/d", "icentia_new/a"])
    from munji_ai.data import splits as S

    test_pid = next(f"p{k:05d}" for k in range(11000) if S.assign(f"icentia11k:p{k:05d}") == "test")
    edb = TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1)[0]
    check("the split as the manifest assigns it", W.split_of(f"icentia_new/{test_pid}_s00") == "test"
          and W.split_of(f"edb/{edb}") != "test")


def windows() -> None:
    print("\nOne lost alert's window\n")
    big = window(bpm=64)
    small = np.arange(big.size) % 2 == 1
    x = ecg(40, big, np.where(small, 0.3, 1.2), seed=11)
    d = W.explain(x, big[~small], big, True)
    check("beats a quarter the size nobody labelled: labels missed beats (size left out of the shape)",
          d["category"] == W.MISSED and d["sorts"]["beat"] >= 15 and d["sorts"]["T wave"] == 0
          and d["slow_labels"] < 40 and d["slow_bm"] >= 60 and d["slow_with_beats"] >= 60 and d["ours_alerting"],
          f"{d['category']}, {d['sorts']}, {d['slow_labels']:.0f} {d['slow_bm']:.0f} {d['slow_with_beats']:.0f}")
    qrs = window(bpm=35)
    x = ecg(40, qrs, np.full(qrs.size, 1.2), t_amp=0.6, seed=12)
    d = W.explain(x, qrs, np.sort(np.concatenate([qrs, qrs + int(0.30 * FS)])), True)
    check("a true brady, the beat model counting its T waves: non-beats counted",
          d["category"] == W.NON_BEATS and d["sorts"]["T wave"] >= 15 and d["sorts"]["beat"] == 0
          and d["slow_labels"] < 40 <= d["slow_bm"], f"{d['category']}, {d['sorts']}")
    p_at = qrs[:-1] + int(round(FS * 60.0 / 70))
    x = ecg(40, qrs, np.full(qrs.size, 1.2), p_at=p_at, seed=13)
    d = W.explain(x, qrs, np.sort(np.concatenate([qrs, p_at])), True)
    check("a true brady with P waves between the beats (AV block), the beat model counting them: unlike, non-beats",
          d["category"] == W.NON_BEATS and d["sorts"]["unlike"] >= 15 and d["sorts"]["beat"] == 0,
          f"{d['category']}, {d['sorts']}")
    check("each extra beat keeps its place, sort, shape, size and distance from the label before it",
          all({"at", "sort", "shape", "mv", "after_label_ms"} <= set(e) for e in d["extra"])
          and all(800 <= e["after_label_ms"] <= 900 for e in d["extra"]))
    d = W.explain(x, qrs, np.sort(np.concatenate([qrs, p_at])), False)
    check("a window the beat model did not cover whole: other", d["category"] == "other: not covered")
    d = W.explain(x, qrs, qrs, True)
    check("the beat model giving the brady itself: other", d["category"] == "other: the beat model gives it")
    noise = np.random.default_rng(14).normal(0, 0.05, 40 * FS)
    d = W.explain(noise, qrs, np.sort(np.concatenate([qrs, p_at])), True)
    check("labels on noise, no shape they share: other", d["category"] == "other: no shared shape",
          f"{d['category']}, median {d['labelled_shape']:.2f}")


def fake_bm(truth):
    def beats(x, p5=None, valid=None, model=None):
        return np.asarray(truth[len(x)], np.int64), np.ones(len(x), bool), []
    return beats


def records() -> None:
    print("\nRecords, end to end (a stand-in beat model, no gate)\n")
    keep = BC.beat_model_beats, BC.segmenter, BC.RG.gate_blocks
    xa, la, ba = missed_record()
    xb, lb, bb = t_wave_record()
    BC.beat_model_beats = fake_bm({len(xa): ba, len(xb): bb})
    BC.segmenter = lambda ckpt: None
    BC.RG.gate_blocks = lambda ckpt, sig: None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw, extra, out = tmp / "raw", tmp / "extra", tmp / "out"
            gate, beat, results = tmp / "gate.pt", tmp / "beat.pt", tmp / "beat_check_level.json"
            pid = BM.candidates()[0]
            TM.write(extra / "icentia11k" / Path(BM.rel(pid)).parent, f"{pid}_s00", xa, la)
            edb = TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1)[0]
            TM.write(raw / "edb", edb, xb, lb, sig_name=("V5",))
            ka, kb = f"icentia_new/{pid}_s00", f"edb/{edb}"
            _, _, ra, note_a = W.record_job(("icentia_new", "icentia11k", f"{pid}_s00", extra, None, "x.pt",
                                             str(tmp / "pics")))
            _, _, rb, note_b = W.record_job(("edb", "edb", edb, raw, None, "x.pt", None))
            lost_a, lost_b = (ra or {}).get("lost", []), (rb or {}).get("lost", [])
            check("labels missing the small beats: a lost alert, labels missed beats, ours and labels slow",
                  ra is not None and len(lost_a) >= 1 and all(it["category"] == W.MISSED for it in lost_a)
                  and all(120 <= it["t"] <= 330 and it["slow_labels"] < 40 and it["slow_ours"] < 40 for it in lost_a),
                  note_a or str([(it["t"], it["category"]) for it in lost_a]))
            check("its counts as beat_check_level stores them: ours caught it, the check did not",
                  ra is not None and ra["counts"]["cand"][W.OURS]["caught"].get("brady", 0) >= 1
                  and ra["counts"]["cand"][W.LEVEL]["caught"].get("brady", 0) == 0
                  and set(W.SAME_KEYS) <= set(ra["counts"]))
            check("near it ours sent and the check dropped every one",
                  all(it["near"]["ours"] >= 1 and it["near"]["dropped"] == it["near"]["ours"] for it in lost_a),
                  str([it["near"] for it in lost_a]))
            check("one picture per lost alert, where asked", all(Path(it.get("picture", "")).exists()
                                                                 for it in lost_a) and lost_a)
            check("a true brady with T waves counted: a lost alert, non-beats counted, no picture when not asked",
                  rb is not None and len(lost_b) >= 1 and all(it["category"] == W.NON_BEATS for it in lost_b)
                  and all("picture" not in it for it in lost_b), note_b or str([(it["t"], it["category"])
                                                                                for it in lost_b]))
            check("is_real reported for each", all(isinstance(it["real"], bool) and it["real_why"]
                                                   for it in lost_a + lost_b))

            print("\nThe script\n")
            nothing = json.loads(json.dumps(ra["counts"], default=float))
            nothing["cand"][W.LEVEL]["caught"] = dict(nothing["cand"][W.OURS]["caught"])
            stored = {ka: ra["counts"], kb: rb["counts"], "edb/e0999": nothing, "cinc/zz": {"kind": "x"}}
            results.write_text(json.dumps({"records": stored}, default=float))
            args = ["--raw", str(raw), "--extra", str(extra), "--results", str(results), "--gate-ckpt", str(gate),
                    "--beat-ckpt", str(beat), "--workers", "1", "--out", str(out)]
            check("no quality gate: refused", W.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            check("no results file: refused", W.main([*args[:4], "--results", str(tmp / "none.json"), *args[6:]]) == 1)
            before = TB.snapshot("checkpoints/beat_check")
            rc = W.main(args)
            got = json.loads((out / W.OUT_FILE).read_text()) if (out / W.OUT_FILE).exists() else {}
            check("only the records that lost one; reproduced; judged",
                  rc == 0 and got.get("chosen") == sorted([ka, kb]) and got.get("reproduced") is True
                  and got.get("judged") is True, f"rc {rc}, {got.get('chosen')}")
            check("a real brady may be lost: the check stays rejected", got.get("verdict", "").startswith(
                "a real brady may be lost") and got["lines"][-1].startswith("-> a real brady"), got.get("verdict"))
            pics = got.get("pictures", [])
            check("pictures only in --out, nothing else written", len(pics) == len(lost_a) + len(lost_b)
                  and all(Path(p).exists() and str(out) in p for p in pics)
                  and TB.snapshot("checkpoints/beat_check") == before, str(pics))
            per = {k: {**v, "counts": json.loads(json.dumps(v["counts"], default=float))}
                   for k, v in got.get("records", {}).items()}
            changed = json.loads(json.dumps(stored, default=float))
            changed[ka]["cand"][W.OURS]["eng"] += 1
            lines, rep, _ = W.summary(per, changed, sorted([ka, kb]), [], True)
            check("counts that differ from the stored ones: not reproduced, named, not judged",
                  rep is False and ka in lines[0] and "not judged" in lines[-1], lines[0])
            rc = W.main([*args, "--records", f"{pid}_s00", "--no-pictures"])
            got = json.loads((out / W.OUT_FILE).read_text())
            check("a quick look at one record: not judged", rc == 0 and got["chosen"] == [ka]
                  and got["judged"] is False and "not judged" in got["lines"][-1], got["lines"][-1])
            check("a name that lost nothing: refused", W.main([*args, "--records", "e0999"]) == 1)
            from munji_ai.data import splits as S

            test_pid = next(f"p{k:05d}" for k in range(11000) if S.assign(f"icentia11k:p{k:05d}") == "test")
            results.write_text(json.dumps({"records": {**stored, f"icentia_new/{test_pid}_s00": ra["counts"]}},
                                          default=float))
            check("a record in the test split: refused before anything is read", W.main(args) == 1)
    finally:
        BC.beat_model_beats, BC.segmenter, BC.RG.gate_blocks = keep


def main() -> int:
    pure()
    windows()
    records()
    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
