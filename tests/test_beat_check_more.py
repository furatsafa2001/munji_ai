"""More data for the beat model check (experiments/beat_check_more.py), on fake records, a fake PhysioNet and a
stand-in beat model.

    python tests/test_beat_check_more.py
"""

import io
import json
import sys
import tempfile
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import detector_compare as D  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_detector_compare as TD  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data import splits as S  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def write(folder: Path, name: str, x, beats, sig_name=("ECG",), ann="atr", symbols=None, other=None):
    """A WFDB record: the ECG (and, with other, a second channel first), and its annotations."""
    import wfdb

    folder.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, float)
    sig = x[:, None] if other is None else np.c_[other, x]
    wfdb.wrsamp(name, fs=FS, units=["mV"] * sig.shape[1], sig_name=list(sig_name), p_signal=sig,
                fmt=["16"] * sig.shape[1], write_dir=str(folder))
    sym = symbols or ["N"] * len(beats)
    wfdb.wrann(name, ann, sample=np.asarray(beats, np.int64), symbol=sym, write_dir=str(folder))


def names_not_test(ds: str, pool: list, k: int) -> list:
    from munji_ai.data.loader import _patient_id
    from munji_ai.data.registry import get

    return [n for n in pool if S.assign(_patient_id(get(ds), n)) != "test"][:k]


class FakePhysioNet:
    """urlopen over a folder laid out as PhysioNet's Icentia11k; 404 for what it lacks; down: every call fails."""

    def __init__(self, root: Path, down=False):
        self.root, self.down, self.calls = root, down, 0

    def __call__(self, req, timeout=None):
        self.calls += 1
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if self.down:
            raise URLError("no route")
        p = self.root / url.split("/1.0/", 1)[1]
        if not p.exists():
            raise HTTPError(url, 404, "Not Found", {}, None)
        return io.BytesIO(p.read_bytes())


def rec(hours=1.0, ours=None, chk=None, caught=None, caught_chk=None, labelled=None, errors=0):
    ours, chk = ours or {}, chk if chk is not None else (ours or {})
    caught = caught if caught is not None else {"brady": 1, "absence": 1}
    caught_chk = caught_chk if caught_chk is not None else caught
    cand = {BC.OURS: {"false": ours, "caught": caught, "eng": 5},
            BC.CHECK: {"false": chk, "caught": caught_chk, "eng": 5},
            BC.CHECK_ASYS: {"false": chk, "caught": caught_chk, "eng": 5}}
    return {"hours": hours, "windows": int(hours * 1440), "whole": int(hours * 1400), "errors": ["x"] * errors,
            "held": {BC.CHECK: 3, BC.CHECK_ASYS: 4}, "labelled": labelled or {"brady": 1, "absence": 1},
            "cand": cand}


def fake_per(icentia=None, edb=None, fantasia=None, cinc_lose=None):
    per = {}
    for kind in D.CINC_KINDS:
        for k in range(2):
            name = f"{kind[0]}{k:03d}s"
            per[f"cinc/{name}"] = TB.cinc_rec(kind, True, True, name != cinc_lose)
        per[f"cinc/{kind[0]}900s"] = TB.cinc_rec(kind, False, True, False)
    icentia = icentia if icentia is not None else [rec(ours={"brady": 2}, chk={"brady": 1}) for _ in range(40)]
    edb = edb if edb is not None else [rec(hours=2.0, ours={"absence": 1}) for _ in range(5)]
    fantasia = fantasia if fantasia is not None else [rec(hours=2.0) for _ in range(5)]
    for tag, recs in (("icentia_new", icentia), ("edb", edb), ("fantasia", fantasia)):
        for i, r in enumerate(recs):
            per[f"{tag}/r{i:03d}"] = r
    return per


def main() -> int:
    print("\nThe new patients\n")
    cands = BM.candidates()
    nums = [int(p[1:]) for p in cands]
    check("numbered p02000 or above, none past p10999", min(nums) >= 2000 and max(nums) <= 10999)
    check("all in the val split, none in test",
          all(S.assign(f"icentia11k:{p}") == "val" for p in cands), f"{len(cands)} candidates")
    check("about 15% of 9,000 patients", 1200 <= len(cands) <= 1500, str(len(cands)))
    check("the same order every time, not numeric", cands == BM.candidates() and cands != sorted(cands))
    check("the pipeline's download range comes from config", BM.FIRST_NEW == C.SAMPLE_PATIENTS["icentia11k"])
    check("PhysioNet's layout", BM.rel("p02345") == "p02/p02345/p02345_s00"
          and BM.rel("p10999") == "p10/p10999/p10999_s00")

    print("\nFetching, from a fake PhysioNet\n")
    keep_open = urllib.request.urlopen
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        server, extra = tmp / "server", tmp / "extra"
        a, b, c = cands[:3]
        x, idx = T.ecg(120.0, [1.2], seed=1)
        for p in (a, b, c):
            write(server / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
        (server / f"{BM.rel(b)}.atr").unlink()
        write(server / Path(BM.rel(c)).parent, f"{c}_s00", x, [100], symbols=["+"])
        fake = FakePhysioNet(server)
        urllib.request.urlopen = fake
        try:
            check("a whole patient: fetched", BM.fetch(a, extra, wait=0) == ""
                  and (extra / "icentia11k" / f"{BM.rel(a)}.dat").exists())
            calls = fake.calls
            check("fetched again: nothing asked of PhysioNet", BM.fetch(a, extra, wait=0) == ""
                  and fake.calls == calls)
            check("no annotation file: skipped", BM.fetch(b, extra, wait=0) == "PhysioNet has no .atr")
            check("annotations without a beat: skipped", BM.fetch(c, extra, wait=0) == "no beat annotated")
            urllib.request.urlopen = FakePhysioNet(server, down=True)
            try:
                BM.fetch(cands[5], extra, tries=2, wait=0)
                down = False
            except BM.Transient:
                down = True
            check("PhysioNet down: stops (nothing marked), after its tries", down)
            check("no half-written file left", not list(extra.rglob("*.part")))
        finally:
            urllib.request.urlopen = keep_open

    print("\nChoosing the new patients\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extra, raw = tmp / "extra", tmp / "raw"
        (raw / "icentia11k" / Path(BM.rel(cands[1])).parent).mkdir(parents=True)
        seen = {f"icentia11k:{cands[2]}"}
        bad = {cands[0], cands[4]}
        asked = []

        def stub(p, ex):
            asked.append(p)
            return "PhysioNet has no .atr" if p in bad else ""

        sel = BM.select_icentia(extra, 3, raw, seen, log=lambda m: None, fetcher=stub)
        check("the first 3 in the order that are fine", sel["accepted"] == [cands[3], cands[5], cands[6]],
              str(sel["accepted"]))
        check("each skip named: not on PhysioNet, under data/raw, in a beat cache",
              sel["skipped"].get(cands[0]) == "PhysioNet has no .atr"
              and sel["skipped"].get(cands[1]) == "already under data/raw"
              and sel["skipped"].get(cands[2]) == "in a beat cache"
              and sel["skipped"].get(cands[4]) == "PhysioNet has no .atr")
        check("never asked for one under data/raw or in a cache", cands[1] not in asked and cands[2] not in asked)

        def boom(p, ex):
            raise AssertionError("fetched again")

        again = BM.select_icentia(extra, 3, raw, seen, log=lambda m: None, fetcher=boom)
        check("a second run takes the same ones and fetches nothing", again["accepted"] == sel["accepted"])
        fewer = BM.select_icentia(extra, 2, raw, seen, log=lambda m: None, fetcher=boom)
        check("a quick look takes the first of them", fewer["accepted"] == sel["accepted"][:2])

        def down(p, ex):
            raise BM.Transient("down")

        try:
            BM.select_icentia(extra, 5, raw, seen, log=lambda m: None, fetcher=down)
            stopped = False
        except BM.Transient:
            stopped = True
        kept = json.loads((extra / "icentia11k" / BM.SELECTION_FILE).read_text())
        check("PhysioNet down mid-way: stops, and what was chosen is kept", stopped
              and kept["accepted"] == sel["accepted"])

    print("\nThe interval of the cut\n")
    spread = BM.cut_interval([(1.0, 2, 1)] * 30)
    check("a cut spread over 30 patients: above zero", spread["low"] > 0 and abs(spread["cut_24h"] - 24.0) < 1e-9,
          str(spread))
    one = BM.cut_interval([(1.0, 0, 0)] * 299 + [(1.0, 10, 0)])
    check("the whole cut in one patient of 300: the interval reaches zero", one["cut_24h"] > 0 and one["low"] <= 0,
          str(one))
    none = BM.cut_interval([(1.0, 0, 0)] * 50)
    check("no false alert at all: no cut", none["cut_24h"] == 0 and none["low"] == 0)
    check("how many carry it", spread["with_false"] == 30 and spread["with_cut"] == 30
          and one["with_cut"] == 1 and abs(one["top5_share"] - 1.0) < 1e-9)

    print("\nThe verdict\n")
    lines, passed = BM.verdict(fake_per(), TB.SYN_OK, True)
    check("fewer false alerts on many patients, no true alert lost: PASS", passed is True, lines[-1])
    cases = {
        "a true alert lost in EDB": fake_per(edb=[rec(hours=2.0, caught={"absence": 1}, caught_chk={"absence": 0})]
                                         + [rec(hours=2.0)] * 4),
        "a true alert lost in the new patients": fake_per(icentia=[rec(ours={"brady": 2}, chk={"brady": 1},
                                                                       caught={"brady": 1}, caught_chk={})]
                                                          + [rec(ours={"brady": 2}, chk={"brady": 1})] * 39),
        "EDB higher by more than 0.1": fake_per(edb=[rec(hours=2.0, ours={}, chk={"brady": 1})] * 5),
        "Fantasia higher by more than 0.1": fake_per(fantasia=[rec(hours=2.0, ours={}, chk={"absence": 1})] * 5),
        "the new patients not lower": fake_per(icentia=[rec(ours={"brady": 1})] * 40),
        "the cut is one patient's": fake_per(icentia=[rec(ours={"brady": 1})] * 299
                                             + [rec(ours={"brady": 9}, chk={})]),
        "a true CinC alarm lost": fake_per(cinc_lose="a000s"),
        "a beat model error": fake_per(edb=[rec(hours=2.0, errors=1)] * 5),
    }
    for what, per in cases.items():
        lines, passed = BM.verdict(per, TB.SYN_OK, True)
        check(f"{what}: FAIL", passed is False, lines[-1])
    lines, _ = BM.verdict(cases["a true alert lost in EDB"], TB.SYN_OK, True)
    check("the lost alert is named", any("TRUE ALERTS LOST: r000 (absence)" in ln for ln in lines))
    lost = {"x": {BC.OURS: ["pause"], BC.CHECK: [], BC.CHECK_ASYS: [], "errors": []}}
    check("a synthetic right answer lost: FAIL", BM.verdict(fake_per(), lost, True)[1] is False)
    check("a quick look is not judged", BM.verdict(fake_per(), TB.SYN_OK, False)[1] is None)
    check("no Fantasia: not judged", BM.verdict(fake_per(fantasia=[]), TB.SYN_OK, True)[1] is None)

    print("\nOne record of each source, end to end (a stand-in beat model, no gate)\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            x, idx = T.ecg(300.0, [1.2], seed=31)
            k0, k1 = int(150 * FS), int(158 * FS)
            x[k0:k1] = np.random.default_rng(4).normal(0, 0.01, k1 - k0)    # an 8 s pause, labelled
            idx = idx[(idx < k0) | (idx >= k1)]
            resp = np.sin(np.arange(len(x)) / FS)
            edb = names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 1)[0]
            fan = names_not_test("fantasia", [f"f{g}{a}{k:02d}" for g in (1, 2) for a in "oy" for k in range(1, 11)],
                                 1)[0]
            write(tmp / "raw" / "edb", edb, x, idx, sig_name=("MLIII", "V5"), other=resp)
            write(tmp / "raw" / "fantasia", fan, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=resp)
            new = cands[0]
            write(tmp / "extra" / "icentia11k" / Path(BM.rel(new)).parent, f"{new}_s00", x, idx)
            for tag, ds, name, root in (("edb", "edb", edb, tmp / "raw"), ("fantasia", "fantasia", fan, tmp / "raw"),
                                        ("icentia_new", "icentia11k", f"{new}_s00", tmp / "extra")):
                t, n, r, note = BM.holter_job((tag, ds, name, root, None, "x.pt"))
                good = (r is not None and r["hours"] > 0 and r["labelled"].get("absence", 0) >= 1
                        and r["cand"][BC.CHECK]["caught"].get("absence", 0)
                        == r["cand"][BC.OURS]["caught"].get("absence", 0) >= 1)
                check(f"{ds}: read (its lead, its annotations), the real pause matched with the check too", good,
                      note or (str(r["labelled"]) + " " + str({c: r["cand"][c]["caught"] for c in BC.CANDS})))
    finally:
        BC.segmenter = keep_seg

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/beat_check", "data/beat_check_extra")}
        raw, extra, out, cdir = tmp / "raw", tmp / "extra", tmp / "out", tmp / "cinc"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        cdir.mkdir()
        x, idx = T.ecg(300.0, [1.2], seed=41)
        edbs = names_not_test("edb", [f"e0{k:03d}" for k in range(103, 200)], 2)
        fans = names_not_test("fantasia", [f"f{g}{a}{k:02d}" for g in (1, 2) for a in "oy" for k in range(1, 11)], 2)
        for nme in edbs:
            write(raw / "edb", nme, x, idx, sig_name=("V5",))
        TD.write_cinc(cdir, "a100l", "Asystole", True, stop_at=288.0)

        def stub(p, ex):
            write(Path(ex) / "icentia11k" / Path(BM.rel(p)).parent, f"{p}_s00", x, idx)
            return ""

        keep = BM.fetch, BM.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter
        BM.fetch, BM.N_ICENTIA = stub, 2
        args = ["--raw", str(raw), "--extra", str(extra), "--cinc", str(cdir), "--gate-ckpt", str(gate),
                "--beat-ckpt", str(beat), "--cache-dir", str(tmp), "--workers", "1", "--out", str(out)]
        try:
            check("download only: fetched, then stops", BM.main(args + ["--download-only"]) == 0
                  and len(json.loads((extra / "icentia11k" / BM.SELECTION_FILE).read_text())["accepted"]) == 2)
            check("no quality gate: refused", BM.main(args) == 1)
            gate.write_text("{}")
            beat.write_text("{}")
            check("no Fantasia on disk: refused, with the download", BM.main(args) == 1)
            for nme in fans:
                write(raw / "fantasia", nme, x, idx, sig_name=("RESP", "ECG"), ann="ecg", other=np.zeros(len(x)))
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees()
            rc = BM.main(args)
        finally:
            BM.fetch, BM.N_ICENTIA, BC.RG.gate_blocks, BC.segmenter = keep
        res = json.loads((out / BM.OUT_FILE).read_text()) if (out / BM.OUT_FILE).exists() else {}
        recs = set(res.get("records", {}))
        want = ({"cinc/a100l"} | {f"icentia_new/{p}_s00" for p in res.get("icentia_new", [])}
                | {f"edb/{n}" for n in edbs} | {f"fantasia/{n}" for n in fans})
        check("a judged run on fake data: every record, the verdict given, written only to --out",
              rc == 0 and recs == want and len(res.get("icentia_new", [])) == 2 and res.get("judged") is True
              and res.get("passed") is False
              and all(TB.snapshot(d) == v for d, v in before.items()),
              f"rc {rc}, {sorted(recs)}, notes {res.get('notes')}")
        check("no false alert in clean ECG, so no cut: E fails, as it must",
              any("NOT LOWER" in ln for ln in res.get("lines", [])))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
