"""EC13's must-count size in the size rule, its evaluation (experiments/must_count_eval.py), on built records, a fake
PhysioNet and a stand-in beat model: what it switches and puts back, the L and M streams and their bars, and the script.

    python tests/test_must_count_eval.py
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import gap_search_eval as GSE  # noqa: E402
import ltstdb_eval as LE  # noqa: E402
import must_count_eval as M  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_carry_recheck_eval as TC  # noqa: E402
import test_detector_compare as TD  # noqa: E402

from munji_ai.rules import gap_search as GS  # noqa: E402
from munji_ai.rules import qrs_detect as Q  # noqa: E402

AS_IMPORTED = (TG.set_version, TG.restore, CF.reports, G.VERSIONS, G.STEPS, G.MARKS, G.PAUSES_PER_RECORD,
               G.pause_case, G.SOURCES, GSE.RUN, GSE.STEPS, GSE.GAP, GSE.set_version, GSE.restore, GSE.reports,
               Q.MUST_COUNT, GS.GAP_SEARCH, Q.P_WAVE_CHECK)
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def unchanged() -> bool:
    return (TG.set_version, TG.restore, CF.reports, G.VERSIONS, G.STEPS, G.MARKS, G.PAUSES_PER_RECORD, G.pause_case,
            G.SOURCES, GSE.RUN, GSE.STEPS, GSE.GAP, GSE.set_version, GSE.restore, GSE.reports, Q.MUST_COUNT,
            GS.GAP_SEARCH, Q.P_WAVE_CHECK) == AS_IMPORTED


def main() -> int:
    print("The two versions\n")
    seen = {}
    with M.versions():
        for v in M.RUN:
            TG.set_version(v)
            seen[v] = (Q.MUST_COUNT, GS.GAP_SEARCH, Q.P_WAVE_CHECK, Q.MEMORY_CARRY, Q.SHAPE_CHECK)
        inside = (G.VERSIONS, G.MARKS, G.PAUSES_PER_RECORD, GSE.GAP, TG.REPORTED, G.SOURCES[-1][0])
    check("now_p: the app today (P-wave check on, the search and every memory switch off); must_p: MUST_COUNT on "
          "too; inside, carry_recheck_eval runs the two, eight built pauses, must_p in gap_p's place, LTSTDB a source; "
          "all put back after, MUST_COUNT off",
          seen == {"now_p": (False, False, True, False, False), "must_p": (True, False, True, False, False)}
          and inside == (("now_p", "must_p"), ("judge_local", "now_p", "must_p"), 8, "must_p", "must_p", "ltstdb")
          and unchanged() and Q.MUST_COUNT is False, f"{seen}; {inside}")
    try:
        with M.versions():
            TG.set_version("must_p")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    check("an error inside: all put back, MUST_COUNT off", unchanged())

    print("\nL and M\n")
    need, guard = M.need_streams(), M.guard_streams()
    check("L: 3 sizes of patient, 3 small beats, 2 pauses, 5 places of the windows: 90 streams; M: 3 P-wave sizes and "
          "a tall T wave, 3 sizes, 2 pauses, 2 seeds: 48 streams; every one longer than the sinus stretch",
          len(need) == 90 and len(guard) == 48 and len({c[0] for c in need + guard}) == 138
          and all(len(c[2]) > (M.SINUS_SEC + 60.0) * 250 for c in need + guard))
    five = [c for c in need if c[0].startswith("QRS 2.5 mV, a beat of 0.7 mV, then a true pause of 3.5 s")]
    some = [c for c in guard if c[0].startswith(("P waves of 0.3 mV inside, QRS 3.0 mV", "a tall T wave, QRS 3.0 mV"))]
    t0 = time.time()
    with M.versions():
        rows_l, err_l = GSE.streamed_each(five, False)
        rows_m, err_m = GSE.streamed_each(some, False)
    got = {v: sum(M.caught_after(r, v) for r in rows_l.values()) for v in M.RUN}
    check("s30771's case at five places of the windows (QRS 2.5 mV, a beat of 0.7 mV, a 3.5 s pause): must_p alerts "
          "in all five, now_p misses where no window starts between the beat before and the small one",
          not err_l and got["must_p"] == 5 and got["now_p"] <= 3, f"{got}; {time.time() - t0:.0f} s")
    g = {"need": rows_l, "guard": rows_m, "errors": []}
    with M.versions():
        ll, lok = M.need_bar(g)
        ml, mok = M.guard_bar(g)
    check("bar L ok and naming both counts; bar M (P waves of 0.3 mV inside, and a tall T wave) ok, must_p named in "
          "gap_p's place", lok and mok and not err_m and ll[0].endswith("must_p 5   ok") and "now_p" in ll[0]
          and "must_p sends too" in ml[0] and "gap_p" not in " ".join(ml), "\n".join(ll + ml))
    bad = {n: dict(r, alerts={"now_p": r["alerts"]["now_p"], "must_p": []}) for n, r in rows_l.items()}
    with M.versions():
        bl, bok = M.need_bar({"need": bad, "guard": {}, "errors": []})
    check("must_p missing one: bar L names it", not bok and "MISSED" in bl[0])

    print("\nThe script\n")
    order = CF.pool()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/must_count", "checkpoints/gap_search",
                                              "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = TC.long_record(sec=900.0, seed=3)
        for nme in TM.names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1):
            TM.write(raw / "edb", nme, x, idx, sig_name=("V5",))
        for nme in TM.names_not_test("fantasia", [f"f{g_}{a_}{k:02d}" for g_ in (1, 2) for a_ in "oy"
                                                  for k in range(1, 11)], 1):
            TM.write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)
        (extra / "icentia11k").mkdir(parents=True)
        for k, name in enumerate(GSE.AFTER):
            (extra / "icentia11k" / name).write_text(json.dumps({"accepted": order[k:k + 1], "skipped": {}}))
        TM.write(extra / "ltstdb", "s20021", x, idx, sig_name=("ML2", "V5"), other=np.zeros(len(x)))
        TM.write(extra / "ltstdb", "s20011", x[:15000], idx[idx < 15000], sig_name=("ML2", "MV2"),
                 other=np.zeros(15000))
        for ext in ("hea", "dat", "atr"):
            (extra / "ltstdb" / f"s20161.{ext}").write_text("never to be read\n")

        def fetch(p, ex):
            TM.write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        with M.versions():
            syn = TG.synthetic(TB.Sees(thr=1e9))
        small = {"slow": GSE.slow_streams()[:1], "noise": GSE.noise_streams()[:1], "need": five[1:3],
                 "guard": some[:1]}
        keep = (BM.fetch, GSE.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, GSE.MIN_PAUSE_ALERTED,
                LE.RECORDS, GSE.slow_streams, GSE.noise_streams, M.need_streams, M.guard_streams)
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        t0 = time.time()
        try:
            BM.fetch, GSE.N_ICENTIA, GSE.MIN_PAUSE_ALERTED = fetch, 2, 1
            TG.synthetic = lambda model: syn
            GSE.slow_streams, GSE.noise_streams = (lambda: small["slow"]), (lambda: small["noise"])
            M.need_streams, M.guard_streams = (lambda: small["need"]), (lambda: small["guard"])
            LE.RECORDS = ("s20011", "s20021", "s20031", "s20161")
            refused_gate = M.main(args)                          # no gate yet; s20031 not on disk either
            gate.write_text("{}")
            beat.write_text("{}")
            refused_lt = M.main(args)                            # s20031: LTSTDB not on disk whole
            LE.RECORDS = ("s20011", "s20021", "s20161")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=4.0)
            rc = M.main(args)
            res = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
            folder = out / M.KEPT_DIR
            kept_names = sorted(f.name for f in folder.iterdir()) if folder.exists() else []
            edb_key = next((k for k in res.get("records", {}) if k.startswith("edb/")), "edb/none")
            M.kept_file(folder, edb_key).unlink()
            (out / M.OUT_FILE).unlink()
            calls = {"record_job": [], "cinc_job": [], "synthetic": 0}
            real_record, real_cinc, real_syn = M.record_job, M.cinc_job, M.synthetic

            def counted_record(job):
                calls["record_job"].append(M.key_of("record_job", job))
                return real_record(job)

            def counted_cinc(job):
                calls["cinc_job"].append(M.key_of("cinc_job", job))
                return real_cinc(job)

            def counted_syn(model):
                calls["synthetic"] += 1
                return real_syn(model)

            M.record_job, M.cinc_job, M.synthetic = counted_record, counted_cinc, counted_syn
            try:
                again = M.main(args)
                (folder / "edb__cut.pkl.part").write_bytes(b"cut short")       # a stop while writing
                (folder / "fantasia__broken.pkl").write_bytes(b"not a result")
                again_twice = M.main(args)
            finally:
                M.record_job, M.cinc_job, M.synthetic = real_record, real_cinc, real_syn
            res2 = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
            other = tmp / "other.pt"
            other.write_text('{"another": "beat model"}')
            refused_sig = M.main([str(other) if a_ == str(beat) else a_ for a_ in args])
            fresh = M.main(args + ["--fresh", "--icentia", "1", "--edb", "0", "--fantasia", "0", "--ltstdb", "0"])
            fresh_names = sorted(f.name for f in folder.iterdir())
        finally:
            (BM.fetch, GSE.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter, TG.synthetic, GSE.MIN_PAUSE_ALERTED,
             LE.RECORDS, GSE.slow_streams, GSE.noise_streams, M.need_streams, M.guard_streams) = keep
        recs = res.get("records", {})
        lines = res.get("lines", [])
        text = "\n".join(lines)
        check("refused without LTSTDB on disk whole (with what to run), or without the checkpoints",
              refused_gate == 1 and refused_lt == 1)
        check("a judged run on fake data: CinC, 2 new patients, EDB, Fantasia and LTSTDB's record with V5 run in both "
              "versions (ML2 and MV2 only left out, the test record never read); bars A to M named; the verdict and "
              "the expected answer last; s30771 reported as not run; written only to --out; all as it was",
              rc == 0 and res.get("judged") is True and "cinc/a100l" in recs and "ltstdb/s20021" in recs
              and sum(k.startswith("icentia_new/") for k in recs) == 2
              and sum(k.startswith(("edb/", "fantasia/")) for k in recs) == 2 and len(recs) == 6
              and all("must_p" in r and "now_p" in r for r in recs.values())
              and res.get("ltstdb") == ["s20021"]
              and res.get("ltstdb_left_out") == {"s20011": "no lead near CM5 (ML2, MV2)"}
              and all(f"  {b}." in text for b in "BCDEFIJKLM") and "  A. errors" in text
              and "LTSTDB, a lead near CM5: 1 records" in text and "s30771's true pause" in text
              and "the record was not run" in text and lines[-1] == M.EXPECTED
              and lines[-2] in ("-> must_p passes: MUST_COUNT can go on once the team agrees",
                                "-> it does not pass: MUST_COUNT stays off")
              and isinstance(res.get("passed"), bool) and "gap_p" not in text and unchanged()
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, notes {res.get('notes')}, {time.time() - t0:.0f} s\n" + text)
        check("each job kept as it ended, with the synthetic streams and the settings",
              len([n for n in kept_names if n.endswith(".pkl")]) == 7 and M.SYNTHETIC_FILE in kept_names
              and M.SIGNATURE_FILE in kept_names, str(kept_names))
        check("stopped with one record not kept: the same command goes on, running only that record (no CinC job, "
              "no synthetic streams again), and the result is the same; run once more, nothing is run again (a "
              "half-written or broken file is passed over)",
              again == 0 and again_twice == 0 and calls["record_job"] == [edb_key] and calls["cinc_job"] == []
              and calls["synthetic"] == 0 and list(res2.get("records", {})) == list(res.get("records", {}))
              and res2.get("lines") == res.get("lines"), f"{again}, {again_twice}, {calls}")
        check("kept with another beat model: refused, saying how to start again", refused_sig == 1)
        check("--fresh: what was kept is dropped; a quick look keeps only its own jobs (CinC and 1 patient)",
              fresh == 0 and len([n for n in fresh_names if n.endswith(".pkl") and n != M.SYNTHETIC_FILE]) == 2
              and not any(n.startswith(("ltstdb__", "edb__", "fantasia__")) for n in fresh_names), str(fresh_names))
        names = {f.name for f in M.code_files()}
        check("the code a kept result depends on: munji_ai's files and the experiments this one imports, inside "
              "functions too (ltstdb_eval, carry_recheck_eval, qrs_detect; not this test)",
              {"must_count_eval.py", "gap_search_eval.py", "carry_recheck_eval.py", "ltstdb_eval.py",
               "qrs_detect.py", "config.py"} <= names and "test_must_count_eval.py" not in names, str(len(names)))
        jb = ("edb", "edb", "e0105", "/raw", "g.pt", "b.pt", 3, True)
        with tempfile.TemporaryDirectory() as kd:
            M.keep(Path(kd), "edb/e0105", jb, {"x": 1})
            got = M.kept(Path(kd))
        check("a kept result carries its job: the same record at another turn is not the same job",
              got == {"edb/e0105": {"job": M.job_id(jb), "result": {"x": 1}}}
              and M.job_id(jb[:6] + (4, True)) != got["edb/e0105"]["job"]
              and M.key_of("cinc_job", ("/c/a100l.hea", "g", "b")) == "cinc/a100l"
              and M.key_of("record_job", jb) == "edb/e0105")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
