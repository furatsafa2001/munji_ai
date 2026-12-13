"""LTSTDB: the app today on a lead near CM5 (experiments/ltstdb_eval.py), on fake records and a stand-in beat model.

    python tests/test_ltstdb_eval.py
"""

import io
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
import carry_recheck_eval as G  # noqa: E402
import ltstdb_eval as M  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_carry_recheck_eval as TC  # noqa: E402

from munji_ai.data import registry as REG  # noqa: E402

ok = True
AS_IMPORTED = (G.VERSIONS, G.STEPS, G.MARKS, G.PAUSES_PER_RECORD, G.pause_case)


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def unchanged() -> bool:
    return (G.VERSIONS, G.STEPS, G.MARKS, G.PAUSES_PER_RECORD, G.pause_case) == AS_IMPORTED


def rec(hours, size, false, lead="V5", labelled=(), hits=(), pauses=(), ours=None):
    """A record's result as record_job gives it, the fields the counts read."""
    return {"hours": hours, "size_mv": size, "lead": lead, "template": size is not None, "p_wave": {"found": True},
            "labelled": list(labelled), "pauses": list(pauses), "errors": [],
            M.BASE: {"hr_ok": 9, "hr_n": 10, M.CHECK: {"false": dict(false), "hits": list(hits)},
                     M.OURS: {"false": dict(ours if ours is not None else false)}}}


def pause(kind, clean=True, built=True):
    return {"built": built, "clean": clean, "versions": {M.BASE: {"kind": kind}}}


class Answer(io.BytesIO):
    """An HTTP answer: status, headers, the body read in chunks."""

    def __init__(self, status: int, headers: dict, body: bytes):
        super().__init__(body)
        self.status, self.headers = status, headers


class Server:
    """urlopen over a folder: Range honoured (206), or not (ranges=False: 200, the whole file); each answer cut after
    `cut` bytes (a dropped connection: the read ends early); after `down_after` answers every call fails; 404 for what
    the folder lacks; 416 for a range past the end. calls: (url, Range asked)."""

    def __init__(self, folder: Path, cut=None, ranges=True, down_after=None):
        self.folder, self.cut, self.ranges, self.down_after, self.calls = Path(folder), cut, ranges, down_after, []

    def __call__(self, req, timeout=None):
        from urllib.error import HTTPError, URLError

        url, rng = req.full_url, req.get_header("Range")
        self.calls.append((url, rng))
        if self.down_after is not None and len(self.calls) > self.down_after:
            raise URLError("PhysioNet down")
        f = self.folder / url.rsplit("/", 1)[1]
        if not f.exists():
            raise HTTPError(url, 404, "Not Found", {}, None)
        data = f.read_bytes()
        start = int(rng.split("=")[1].split("-")[0]) if rng and self.ranges else 0
        if start >= len(data) > 0:
            raise HTTPError(url, 416, "Range Not Satisfiable", {}, None)
        headers = {"Content-Length": str(len(data) - start)}
        if rng and self.ranges:
            headers["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
        body = data[start:] if self.cut is None else data[start:start + self.cut]
        return Answer(206 if rng and self.ranges else 200, headers, body)


def write(folder: Path, name: str, qrs=1.0, leads=("ML2", "V5"), seed=3, sec=600.0):
    """A two-lead record, the ECG second (the first lead flat): long, test_carry_recheck_eval.long_record (an artifact
    and a real pause in it); short (under 300 s), plain beats."""
    x, idx = TC.long_record(sec=sec, qrs=qrs, seed=seed) if sec >= 300 else TC.T.ecg(sec, [qrs], seed=seed)
    TM.write(folder, name, x, idx, sig_name=leads, other=np.zeros(len(x)))


def main() -> int:
    print("The data\n")
    splits = {n: M.split_of(n) for n in M.RECORDS}
    test = sorted(n for n, s in splits.items() if s == "test")
    check("PhysioNet's 86 records, 80 subjects (the name less its last digit); the hashed split puts 8 records of 8 "
          "subjects in test, 64 in train and 14 in val",
          len(M.RECORDS) == len(set(M.RECORDS)) == 86 and len({M.subject_of(n) for n in M.RECORDS}) == 80
          and len(test) == 8 and sum(s == "train" for s in splits.values()) == 64
          and sum(s == "val" for s in splits.values()) == 14, ", ".join(test))
    try:
        M.subject_of("e0103")
        bad = False
    except ValueError:
        bad = True
    check("one subject's records go together: s20271 to s20274, s30731 and s30732; another name refused",
          {M.subject_of(f"s2027{k}") for k in range(1, 5)} == {"s2027"} and M.subject_of("s30732") == "s3073"
          and len({splits[f"s2027{k}"] for k in range(1, 5)}) == 1 and bad)
    src = (Path(__file__).resolve().parents[1] / "munji_ai" / "data" / "registry.py").read_text()
    check("registered in this process only, with no model stage and LEADS as its lead order; the repo's registry "
          "file does not name it",
          REG.get("ltstdb").stages == () and REG.get("ltstdb").channel_names == M.LEADS and "ltstdb" not in src)
    check("the lead: CM5's positive site first, then A-S, then V4 and V6, any case; none of them gives none",
          M.lead_of(["ML2", "MV2"]) is None and M.lead_of(["MLIII", "V5"]) == "V5" and M.lead_of(["V4", "V5"]) == "V5"
          and M.lead_of(["E-S", "A-S", "A-I"]) == "A-S" and M.lead_of(["V2", "V4"]) == "V4"
          and M.lead_of(["v5", "MLIII"]) == "v5" and M.lead_of(["V6", "A-S"]) == "A-S")

    print("\nOn disk\n")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "ltstdb"
        write(d, "s20011", sec=60.0)
        whole = M.complete(d / "s20011")
        dat = d / "s20011.dat"
        data = dat.read_bytes()
        dat.write_bytes(data[:len(data) // 2])
        cut = M.complete(d / "s20011")
        dat.write_bytes(data)
        (d / "s20011.atr").rename(d / "s20011.atr.keep")
        no_atr = M.complete(d / "s20011")
        (d / "s20011.atr.keep").rename(d / "s20011.atr")
        (d / "s20021.hea").write_text("not a header\n")
        check("whole: the header, the signal at the size its header gives, the expert labels; half a signal file, no "
              ".atr or a broken header is not",
              whole and not cut and not no_atr and M.complete(d / "s20011") and not M.complete(d / "s20021"))

    print("\nThe download\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = bytes(range(256)) * 4000                           # 1,024,000 bytes
        (tmp / "pn").mkdir()
        (tmp / "pn" / "s20021.dat").write_bytes(src)
        cut = Server(tmp / "pn", cut=150_000)
        ok_cut = M.download(f"{M.PN}/s20021.dat", tmp / "a.dat", opener=cut, wait=0.0)
        ranges = [r for _, r in cut.calls]
        check("a connection cut every 150,000 bytes: each try asks only for the bytes still missing, the file comes "
              "whole, the .part gone",
              ok_cut and (tmp / "a.dat").read_bytes() == src and not (tmp / "a.dat.part").exists()
              and ranges[0] is None and ranges[1] == "bytes=150000-" and len(ranges) == 7, str(ranges))
        down = Server(tmp / "pn", cut=150_000, down_after=2)
        try:
            M.download(f"{M.PN}/s20021.dat", tmp / "b.dat", opener=down, wait=0.0, stall=3)
            raised = ""
        except M.BM.Transient as e:
            raised = str(e)
        kept = (tmp / "b.dat.part").stat().st_size if (tmp / "b.dat.part").exists() else -1
        again = Server(tmp / "pn")
        ok_again = M.download(f"{M.PN}/s20021.dat", tmp / "b.dat", opener=again, wait=0.0)
        check("PhysioNet out of reach after 300,000 bytes: 3 tries in a row with no new byte, then out of reach, the "
              "300,000 bytes kept; the next run asks for the rest only and the file comes whole",
              "300000 bytes kept for the next run" in raised and kept == 300_000 and ok_again
              and again.calls == [(f"{M.PN}/s20021.dat", "bytes=300000-")] and (tmp / "b.dat").read_bytes() == src,
              f"{raised}; {kept}; {again.calls}")
        (tmp / "c.dat.part").write_bytes(src[:5000])
        deaf = Server(tmp / "pn", ranges=False)
        ok_deaf = M.download(f"{M.PN}/s20021.dat", tmp / "c.dat", opener=deaf, wait=0.0)
        missing = M.download(f"{M.PN}/s20029.dat", tmp / "d.dat", opener=deaf, wait=0.0)
        (tmp / "e.dat.part").write_bytes(src)
        ok_full = M.download(f"{M.PN}/s20021.dat", tmp / "e.dat", opener=Server(tmp / "pn"), wait=0.0)
        (tmp / "f.dat").write_bytes(b"x")
        kept_f = M.download(f"{M.PN}/s20021.dat", tmp / "f.dat", opener=down, wait=0.0)
        check("a server that sends the whole file again: read from the start, not added to the .part; 404: False, "
              "nothing written; every byte already in the .part (416): whole; a file already there: kept, nothing "
              "asked",
              ok_deaf and (tmp / "c.dat").read_bytes() == src and missing is False and not (tmp / "d.dat").exists()
              and not (tmp / "d.dat.part").exists() and ok_full and (tmp / "e.dat").read_bytes() == src
              and kept_f and (tmp / "f.dat").read_bytes() == b"x")
        lines = []
        (tmp / "big.dat").write_bytes(bytes(25 << 20))
        M.download(f"{M.PN}/big.dat", tmp / "g.dat", opener=Server(tmp), wait=0.0, log=lines.append)
        check("a progress line each 10 MB", lines == ["      g.dat: 10 of 26 MB", "      g.dat: 21 of 26 MB"],
              str(lines))

    with tempfile.TemporaryDirectory() as tmp:
        extra, pn = Path(tmp) / "extra", Path(tmp) / "physionet"
        write(extra / "ltstdb", "s20011", sec=60.0)
        for n in ("s20011", "s20021", "s20031", "s20051", "s20061"):
            write(pn, n, sec=60.0)
        write(pn, "s20041", leads=("ML2", "MV2"), sec=60.0)
        (pn / "s20031.atr").unlink()
        asked, fetched = [], []

        def get(url, dest):
            """download over a folder: kept if there, False for what PhysioNet lacks; s20051 out of reach."""
            asked.append(url)
            name = url.rsplit("/", 1)[1]
            if name.startswith("s20051"):
                raise M.BM.Transient(f"{url}: OSError: PhysioNet down")
            if not (pn / name).exists():
                return False
            if not (dest.exists() and dest.stat().st_size > 0):
                dest.write_bytes((pn / name).read_bytes())
                fetched.append(name)
            return True

        logged = []
        got = M.fetch(extra, ["s20061", "s20051", "s20041", "s20031", "s20021", "s20011"], get=get, log=logged.append,
                      parallel=3)
        check("fetch, from LTSTDB 1.0.0, 3 records at once, each record's header first: one on disk whole kept, "
              "nothing fetched; with a lead near CM5 fetched (its header, .atr, then the signal file its header "
              "names); with no lead near CM5 left at its header; one with no .atr named; one PhysioNet does not "
              "answer named, the others go on",
              got["present"] == ["s20011"] and got["fetched"] == ["s20021", "s20061"]
              and got["no_lead"] == {"s20041": "ML2, MV2"} and set(got["failed"]) == {"s20031", "s20051"}
              and got["failed"]["s20031"] == "PhysioNet has no s20031.atr"
              and "PhysioNet out of reach" in got["failed"]["s20051"] and "PhysioNet down" in got["failed"]["s20051"]
              and not any(n.startswith("s20011") for n in fetched)
              and [u for u in asked if "s20021" in u] == [f"{M.PN}/s20021.{e}" for e in ("hea", "atr", "dat")]
              and [u for u in asked if "s20041" in u] == [f"{M.PN}/s20041.hea"]
              and M.PN == "https://physionet.org/files/ltstdb/1.0.0" and M.complete(extra / "ltstdb" / "s20021")
              and len(logged) == 6 and any(ln.endswith("s20021  ok (V5): 0 MB in 0.0 min") for ln in logged)
              and any("s20051  failed: PhysioNet out of reach" in ln for ln in logged), f"{got}; {logged}")

    with tempfile.TemporaryDirectory() as tmp:
        extra = Path(tmp)
        write(extra / "ltstdb", "s20011", sec=60.0)
        write(extra / "ltstdb", "s20021", leads=("ML2", "MV2"), sec=60.0)
        write(extra / "ltstdb", "s20051", leads=("E-S", "A-S"), sec=60.0)
        write(extra / "ltstdb", "s20081", sec=60.0)
        write(extra / "ltstdb", "s20091", leads=("ECG", "ECGB"), sec=60.0)
        hea = extra / "ltstdb" / "s20091.hea"                   # "ECG" twice, as s20041's header has it
        hea.write_text(hea.read_text().replace(" ECGB\n", " ECG\n"))
        for n in ("s20081", "s20091"):                          # their headers only
            (extra / "ltstdb" / f"{n}.dat").unlink()
            (extra / "ltstdb" / f"{n}.atr").unlink()
        for ext in ("hea", "dat", "atr"):
            (extra / "ltstdb" / f"s20161.{ext}").write_text("never to be read\n")
        names = ("s20011", "s20021", "s20031", "s20051", "s20081", "s20091", "s20161", "s20271")
        runs, left, n_test = M.plan(extra, names)
        check("the plan: a record with V5 runs on V5, one with A-S on A-S; by the header, no lead near CM5 (ML2 and "
              "MV2, or \"ECG\" twice, on disk or not): left out and named; no header, or a lead near CM5 and no "
              "signal: not on disk whole; the test record counted, never read",
              runs == [("s20011", "V5"), ("s20051", "A-S")] and n_test == 1 and "s20161" not in left
              and left == {"s20021": "no lead near CM5 (ML2, MV2)", "s20031": "not on disk whole",
                           "s20081": "not on disk whole", "s20091": "no lead near CM5 (ECG, ECG)",
                           "s20271": "not on disk whole"}, f"{runs}, {left}")
        runs, left, _ = M.plan(extra, names, seen={"ltstdb:s2027"})
        check("a subject in a beat cache: left out, on disk or not", left.get("s20271") == "in a beat cache", str(left))

    print("\nThe counts and the reading\n")
    recs = {"s20011": rec(24.0, 1.2, {"absence": 2, "brady": 1, "tachy": 5}),
            "s20021": rec(24.0, 0.6, {"absence": 1}, lead="A-S"),
            "s20271": rec(12.0, 0.4, {"brady": 3}),
            "s20272": rec(12.0, 0.45, {}),
            "s20031": rec(10.0, None, {})}
    ri = M.rate_interval(recs)
    again = M.rate_interval(recs)
    check("false bradycardia and pause alerts a day with the check (tachy left out): 7 in 82 h; the interval resamples "
          "the 4 subjects, the same each run, and holds the rate",
          abs(ri["per_day"] - 24 * 7 / 82) < 1e-9 and ri["subjects"] == 4 and ri == again
          and ri["low"] <= ri["per_day"] <= ri["high"], str(ri))
    lo0, hi0 = M.wilson(0, 60)
    lo1, hi1 = M.wilson(15, 60)
    check("Wilson: 0 of 60, top under 22.3%; 15 of 60, top over it", lo0 == 0.0 and hi0 < 0.223 and hi1 > 0.223,
          f"{hi0:.3f}, {hi1:.3f}")
    check("the bands: 0.49 under 0.5 mV, 0.5 in 0.5 to 0.75, 0.75 in 0.75 to 1, 1.0 in 1 mV or more, none no "
          "template",
          [M.band_of(s) for s in (0.49, 0.5, 0.75, 1.0, None)] == ["under 0.5 mV", "0.5 to 0.75 mV", "0.75 to 1 mV",
                                                                   "1 mV or more", "no template"])
    quiet = {f"s20{k:02d}1": rec(24.0, 1.0, {}) for k in range(1, 40)}
    lines, res = M.reading(quiet, True)
    check("A fewer than Icentia11k (0 of 39 under 0.5 mV); B at the aim (none in 39 days)",
          res["A"]["fewer"] and res["B"]["verdict"] == "at the aim" and "fewer than Icentia11k" in lines[0]
          and not any("not judged" in ln for ln in lines), "\n".join(lines))
    loud = {f"s20{k:02d}1": rec(24.0, 0.3, {"absence": 20}) for k in range(1, 40)}
    lines, res = M.reading(loud, True)
    check("A not shown fewer (39 of 39 under 0.5 mV); B above the aim (20 a day in every subject)",
          not res["A"]["fewer"] and res["B"]["verdict"] == "above the aim" and "not shown fewer" in lines[0])
    mixed = {f"s20{k:02d}1": rec(24.0, 1.0, {"absence": 12} if k <= 3 else {}) for k in range(1, 13)}
    lines, res = M.reading(mixed, False)
    check("B not decided when the interval holds the aim (3 of 12 subjects with 12 a day); a quick look marked",
          res["B"]["verdict"].startswith("not decided") and lines[-1] == "-> a quick look: not judged",
          f"{res['B']}")
    lab = [{"family": "absence", "real_new": True, "unsure": False, "t": 100.0},
           {"family": "brady", "real_new": True, "unsure": False, "t": 500.0},
           {"family": "absence", "real_new": False, "unsure": True, "t": 900.0}]
    built = [pause("pause"), pause(None), pause("asystole", clean=False), pause(None, built=False)]
    safety = {"s20011": rec(24.0, 1.0, {}, labelled=lab, hits=[True, False, False], pauses=built)}
    lines, res = M.reading(safety, True)
    check("C: the REAL labelled alert now_p does not catch is named (the UNSURE one is not counted); the clean built "
          "pauses now_p alerts on, of those built",
          res["C"]["missed"] == [("s20011", "brady", 500.0)] and res["C"]["real"] == 2
          and res["C"]["built"] == {"built": 3, "alerted": 2, "clean": 2, "clean_alerted": 1}
          and "1 of 2 (s20011 brady at 500 s)" in lines[2] and "1 of 2 (3 built" in lines[2], lines[2])
    rl = M.report_lines(recs, {"s20041": "no lead near CM5 (ML2, MV2)"}, 8, ["s20051: ValueError: x"])
    text = "\n".join(rl)
    check("the report: records, subjects, hours and leads; ours alone and with the check by family; the bands and "
          "the leads; the worst records; the left out and not run; the expected answer",
          rl[0].startswith("LTSTDB 1.0.0: 5 records of 4 subjects, 82 h") and "the test split (8 records) not read"
          in rl[0] and "s20041 no lead near CM5" in rl[0] and "tachy 1.46" in text and "  under 0.5 mV" in text
          and "  1 mV or more" in text and "  no template" in text and "  A-S " in text and "  V5 " in text
          and "s20271 3 in 12.0 h (V5, QRS 0.40 mV)" in text and "records not run: s20051" in text
          and rl[-1] == M.EXPECTED, text)

    print("\nOne record\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, gate, beat = tmp / "extra", tmp / "gate.pt", tmp / "beat.pt"
        gate.write_text("{}")
        beat.write_text("{}")
        write(extra / "ltstdb", "s20011", qrs=1.0)
        keep = BC.RG.gate_blocks, BC.segmenter
        t0 = time.time()
        try:
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=4.0)
            tag, name, out, note = M.record_job(("V5", (M.TAG, M.DS, "s20011", extra, gate, beat, 0, True)))
        finally:
            BC.RG.gate_blocks, BC.segmenter = keep
        built = [p for p in (out or {}).get("pauses", []) if p.get("built")]
        check("carry_recheck_eval.record_job on the V5 lead, now_p alone: its false alerts and labelled alerts, the "
              "patch-on QRS near the 1 mV built, true pauses built and measured clean or not, no picture data, the "
              "lead kept; carry_recheck_eval as it was after",
              out is not None and note == "" and out["lead"] == "V5" and "strips" not in out and M.BASE in out
              and not any(v in out for v in G.VERSIONS if v != M.BASE) and built and all("clean" in p for p in built)
              and out["size_mv"] is not None and 0.7 < out["size_mv"] < 1.5 and unchanged(),
              f"{note}; size {None if out is None else out['size_mv']}; {len(built)} built; {time.time() - t0:.0f} s")

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, out, cdir, gate, beat = tmp / "extra", tmp / "out", tmp / "caches", tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        gate.write_text("{}")
        beat.write_text("{}")
        write(extra / "ltstdb", "s20011", qrs=1.0, seed=3)
        write(extra / "ltstdb", "s20021", leads=("ML2", "MV2"), sec=60.0)
        for ext in ("hea", "dat", "atr"):
            (extra / "ltstdb" / f"s20161.{ext}").write_text("never to be read\n")
        before = {p: TB.snapshot(p) for p in ("checkpoints/ltstdb_eval", "data/beat_check_extra")}
        args = ["--extra", str(extra), "--cache-dir", str(cdir), "--gate-ckpt", str(gate), "--beat-ckpt", str(beat),
                "--workers", "1", "--out", str(out)]
        asked = []

        def fake_fetch(ex, names, **kw):
            asked.extend(names)
            return {"fetched": list(names), "present": [], "no_lead": {}, "failed": {}}

        keep = M.RECORDS, M.fetch, BC.RG.gate_blocks, BC.segmenter
        t0 = time.time()
        try:
            M.RECORDS = ("s20011", "s20021", "s20041", "s20161")
            M.fetch = fake_fetch
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=4.0)
            got = M.main(args + ["--download-only"])
            refused = M.main(args)                              # s20041 is not on disk yet
            write(extra / "ltstdb", "s20041", qrs=0.3, seed=5)
            rc = M.main(args)
            res = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
            quick = M.main(args + ["--records", "1"])
            res_q = json.loads((out / M.OUT_FILE).read_text())
        finally:
            M.RECORDS, M.fetch, BC.RG.gate_blocks, BC.segmenter = keep
        lines = res.get("lines", [])
        check("--download-only asks for the train and val records only, never the test one",
              got == 0 and asked == ["s20011", "s20021", "s20041"], str(asked))
        check("a judged run with a train or val record not on disk is refused; with all on disk: the records with a "
              "lead near CM5 run on it, ML2 and MV2 only left out, the test record counted and never read; the three "
              "reading lines; written only to --out",
              refused == 1 and rc == 0 and res.get("judged") is True
              and set(res.get("records", {})) == {"s20011", "s20041"}
              and all(r["lead"] == "V5" for r in res["records"].values())
              and res["left_out"] == {"s20021": "no lead near CM5 (ML2, MV2)"} and res["test_records"] == 1
              and lines[-3].startswith("A. small signal: 1 of 2 records under 0.5 mV")
              and lines[-2].startswith("B. false bradycardia and pause alerts a day") and lines[-1].startswith("C.")
              and all(TB.snapshot(p) == v for p, v in before.items()) and unchanged(),
              f"{time.time() - t0:.0f} s\n" + "\n".join(lines))
        check("a quick look (--records 1): one record, marked not judged",
              quick == 0 and res_q["judged"] is False and len(res_q["records"]) == 1
              and res_q["lines"][-1] == "-> a quick look: not judged")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
