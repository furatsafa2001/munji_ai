"""SHDB-AF's tachycardia evaluation (experiments/shdb_tachy_eval.py), on built recordings, a fake PhysioNet and a
stand-in beat model: the recordings fetched and left out, the experts' labels and the run they are held against, step
1's labelled alerts against carry_recheck_eval.version_run's, the stretches, a stretch's job, bars A and T, the pictures
and the script.

    python tests/test_shdb_tachy_eval.py
"""

import io
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_fix_eval as CF  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import patient_size_eval as PS  # noqa: E402
import rate_vote_eval as V  # noqa: E402
import shdb_tachy_eval as SD  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_beat_check_more as TM  # noqa: E402
import test_rate_vote_eval as TV  # noqa: E402
import test_tachy_rules_eval as TT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data import splits as S  # noqa: E402
from munji_ai.eval import eval_rules_holter as H  # noqa: E402

FS = C.TARGET_FS
CHECK, OURS = BC.CHECK, BC.OURS
REC_FS = 200                                               # SHDB-AF's stored rate
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def unchanged() -> bool:
    return TV.unchanged()


def subjects_by_split(k: int = 4) -> dict:
    """{split: [subject ids]}: subjects splits.assign puts in each split under shdbaf."""
    out = {"train": [], "val": [], "test": []}
    for i in range(1, 400):
        sp = S.assign(f"{SD.DATASET}:{i}")
        if len(out[sp]) < k:
            out[sp].append(str(i))
    return out


def at_rec_fs(x, beats):
    """A signal at TARGET_FS and its beats, at SHDB-AF's 200 Hz."""
    from scipy.signal import resample_poly

    return resample_poly(np.asarray(x, float), 4, 5), np.round(np.asarray(beats) * REC_FS / FS).astype(np.int64)


def write_shdb(folder: Path, name: str, x, beats, rhythm, units="mV"):
    """A recording as SHDB-AF lays one out, at 200 Hz: ECG2 then ECG1 (x), its beats in .qrs, its rhythm labels
    [(second, label)] in .atr (none for None)."""
    import wfdb

    folder.mkdir(parents=True, exist_ok=True)
    k = 1000.0 if units == "uV" else 1.0
    wfdb.wrsamp(name, fs=REC_FS, units=[units, units], sig_name=["ECG2", "ECG1"],
                p_signal=np.c_[0.3 * np.asarray(x) * k, np.asarray(x) * k], fmt=["16", "16"], write_dir=str(folder))
    wfdb.wrann(name, "qrs", sample=np.asarray(beats, np.int64), symbol=["N"] * len(beats), write_dir=str(folder))
    if rhythm is not None:
        wfdb.wrann(name, "atr", sample=np.asarray([int(s * REC_FS) for s, _ in rhythm], np.int64),
                   symbol=["+"] * len(rhythm), aux_note=[f"({lab}" for _, lab in rhythm], write_dir=str(folder))


def fast_recording(label="AFIB"):
    """tachy_record (300 s at 70 bpm, 60 s at 190, 120 s at 70) at 200 Hz, the fast minute labelled label."""
    x, b = at_rec_fs(*TT.tachy_record())
    return x, b, [(0.0, "N"), (300.0, label), (360.0, "N")]


def row(split="val", real=20, caught=20, subject="1", late=0, slow=0, hours=1.0, paced=False, record="001") -> dict:
    """A stretch's result as stretch_job gives it."""
    def one(k, **kw):
        a = {"t": 1000.0 + 100 * k, "real": True, "why": "labelled", OURS: k < caught, CHECK: k < caught,
             "fast": True, "fast_sec": 20.0, "part_sec": 20.0, "label": "AFIB", "late": False, "ref_bpm": 190.0,
             "app_bpm": 190.0}
        a.update(kw)
        return a
    lab = ([one(k) for k in range(real)] + [one(real + k, late=True, **{CHECK: False}) for k in range(late)]
           + [one(real + late + k, fast=False, fast_sec=2.0, label="N", **{CHECK: False}) for k in range(slow)])
    return {"record": record, "subject": subject, "split": split, "paced": paced, "hours": hours, "size_mv": 1.0,
            "errors": [], "labelled": lab, "false": {OURS: [], CHECK: []}}


class FakePhysioNet:
    """urlopen over a folder laid out as PhysioNet's shdb-af 1.0.1; 404 for what it lacks; down: every call fails."""

    def __init__(self, root: Path, down=False):
        self.root, self.down, self.urls = root, down, []

    def __call__(self, req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        self.urls.append(url)
        if self.down:
            raise URLError("no route")
        p = self.root / url.split(f"/{SD.PN_DIR}/", 1)[1]
        if not p.exists():
            raise HTTPError(url, 404, "Not Found", {}, None)
        return io.BytesIO(p.read_bytes())


def local_reader(server: Path, calls: list):
    """wfdb.rdrecord over the fake PhysioNet's folder, as fetch_stretch calls it."""
    import wfdb

    def read(name, pn_dir, sampfrom, sampto, channels):
        calls.append((name, pn_dir, sampfrom, sampto, tuple(channels)))
        return wfdb.rdrecord(str(server / name), sampfrom=sampfrom, sampto=sampto, channels=channels)
    return read


def main() -> int:
    print("What it runs\n")
    check("the app today (now_p) on SHDB-AF 1.0.1; 016 and 030 left out; fast labels AFIB, AFL, AT, PAT, NOD, half "
          "the run's fast part; lead ECG1; 600 s before, 120 s after; bar T 90% judged from 20 REAL, as "
          "tachy_rules_eval.py's",
          SD.BASE == "now_p" and SD.FAMILY == "tachy" and SD.PN_DIR == "shdb-af/1.0.1"
          and SD.URL == "https://physionet.org/files/shdb-af/1.0.1/" and SD.DUPLICATES == ("016", "030")
          and SD.FAST == ("AFIB", "AFL", "AT", "PAT", "NOD") and SD.FAST_SHARE == 0.5 and SD.LEAD == "ECG1"
          and SD.PRE_SEC == 600.0 and SD.POST_SEC == 120.0 and SD.MIN_CAUGHT == 0.90 and SD.MIN_REAL == 20
          and SD.DATASET == "shdbaf" and SD.READER is None and unchanged())

    print("\nThe recordings\n")
    by = subjects_by_split()
    tv = by["train"][:2] + by["val"][:2]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        csv_text = ("Subject_ID,Data_ID,Annotated,PPM_on_Holter,Comments\n"
                    f"{tv[0]},1,1,0,\u5fc3\u623f\u7d30\u52d5\n{by['test'][0]},2,1,0,\n{tv[1]}.0,3,0,0,\n"
                    f"{tv[2]},16,1,1,\n{tv[3]},5,TRUE,1,x\n")
        (tmp / "a.csv").write_bytes(csv_text.encode("cp932"))
        meta = SD.subjects(tmp / "a.csv")
        (tmp / "b.csv").write_text("Study ID,UID,Annotated\n7,12,Yes\n")
        readme = SD.subjects(tmp / "b.csv")
        (tmp / "c.csv").write_text("Patient,Record\n1,2\n")
        try:
            SD.subjects(tmp / "c.csv")
            refused = False
        except ValueError:
            refused = True
    check("AdditionalData.csv (cp932, Japanese comments): each Data_ID as its record (001), each Subject_ID as text "
          "('7.0' as '7'), Annotated as written, PPM_on_Holter as paced; the README's Study ID and UID read too; no "
          "such columns: refused",
          meta == {"001": {"subject": tv[0], "annotated": "1", "paced": False},
                   "002": {"subject": by["test"][0], "annotated": "1", "paced": False},
                   "003": {"subject": tv[1], "annotated": "0", "paced": False},
                   "016": {"subject": tv[2], "annotated": "1", "paced": True},
                   "005": {"subject": tv[3], "annotated": "TRUE", "paced": True}}
          and readme == {"012": {"subject": "7", "annotated": "Yes", "paced": False}} and refused, f"{meta}")
    keep, left = SD.plan(["001", "002", "003", "004", "005", "016"], meta)
    check("to fetch: the train and val patients' recordings; left out, never fetched: the test patient's, the one "
          "not annotated, the one not in the CSV, the duplicate",
          keep == {"001": {"subject": tv[0], "split": S.assign(f"shdbaf:{tv[0]}"), "paced": False},
                   "005": {"subject": tv[3], "split": S.assign(f"shdbaf:{tv[3]}"), "paced": True}}
          and left == {"test split": 1, "not annotated": 1, "not in AdditionalData.csv": 1, "duplicate (016, 030)": 1}
          and SD.plan(["001", "002", "005"], meta, limit=1)[0].keys() == {"001"}, f"{keep} {left}")
    with tempfile.TemporaryDirectory() as tmp:
        server, folder = Path(tmp) / "server", Path(tmp) / "cache"
        x, b, rh = fast_recording()
        write_shdb(server, "001", x, b, rh)
        write_shdb(server, "004", x, b, None)
        folder.mkdir()
        fake = FakePhysioNet(server)
        import urllib.request as UR

        keep_open = UR.urlopen
        UR.urlopen = fake
        try:
            got = {n: SD.fetch_annotations(n, folder) for n in ("001", "004", "009")}
            asked = list(fake.urls)
            again = SD.fetch_annotations("001", folder)
            fake.down = True
            keep_sleep = time.sleep
            time.sleep = lambda s: None                            # BM._get's waits between tries
            try:
                SD.fetch_annotations("006", folder)
                transient = False
            except BM.Transient:
                transient = True
            finally:
                time.sleep = keep_sleep
        finally:
            UR.urlopen = keep_open
    check("the header, rhythm labels and beats fetched; no .atr: 'no rhythm labels', its beats not fetched; no "
          "header: left out; kept files not fetched again; PhysioNet down: Transient",
          got == {"001": "", "004": "no rhythm labels (.atr)", "009": "no header"} and again == ""
          and len(asked) == 6 and not any(u.endswith("004.qrs") for u in asked) and transient
          and len(fake.urls) == 6 + BM.FETCH_TRIES, f"{got} {asked}")

    print("\nThe experts' labels, and the run they are held against\n")
    ann = SimpleNamespace(sample=np.array([500, 0, 200, 300, 900, 700]),
                          aux_note=["(AFL", "(N", "(AFIB\x00", "x", None, "AT"], symbol=["+", "+", "+", "N", "N", "+"])
    starts, labels = SD.rhythm(ann)
    cov = SD.label_seconds([100, 300], ["N", "AFIB"], 1000, 100.0, 0.0, 10.0)
    cov2 = SD.label_seconds([], [], 1000, 100.0, 2.0, 4.0)
    check("the rhythm labels in order, the aux notes' '(' and NUL dropped, a known label without '(' kept, other notes "
          "left out; their seconds, 'none' before the first", list(starts) == [0, 200, 500, 700]
          and labels == ["N", "AFIB", "AFL", "AT"] and cov == {"none": 1.0, "N": 2.0, "AFIB": 7.0}
          and cov2 == {"none": 2.0}, f"{starts} {labels} {cov} {cov2}")
    from munji_ai.rules import rate_engine as R

    rng = np.random.default_rng(5)
    same = []
    for k in range(20):
        rr = np.concatenate([rng.uniform(0.5, 1.0, 40), rng.uniform(0.28, 0.34, rng.integers(0, 150)),
                             rng.uniform(0.5, 1.2, 30)])
        bb = np.round(np.concatenate([[1.0], 1.0 + np.cumsum(rr)]) * FS).astype(np.int64)
        run = SD.held_run(bb, 0, int(bb[-1]) + 1)
        sel = np.diff(run) / FS
        fast = R.held_rates_for(np.diff(bb) / FS, C.NOTIFY_SUSTAIN_SEC)[1]
        got_r = 60.0 / R._trimmed_mean(np.sort(sel), C.RATE_RUN_TRIM)
        same.append(abs(got_r - fast) < 1e-9 and sel.sum() >= C.NOTIFY_SUSTAIN_SEC)
    xb, bb = TT.tachy_record()
    run = SD.held_run(bb, 0, len(xb))
    one = SD.held_run(bb, 0, 2 * FS)
    check("the run: the one rate_engine.held_rates_for holds fastest, 20 random rhythms; on a fast minute, in it; "
          "none 30 s long: every beat", all(same) and 299.0 <= run[0] / FS and run[-1] / FS <= 361.0
          and run[-1] - run[0] >= 30 * FS and np.array_equal(one, bb[bb < 2 * FS]), f"{same} {run[0] / FS}")
    # 10 s at 60 bpm, then 20 s at 200 bpm: the run's fast part is the 20 s
    run = np.concatenate([np.arange(280.0, 290.0, 1.0), 290.0 + np.arange(0, 20.0, 0.3)])
    r1 = SD.rhythm_of([0, 290 * 200], ["N", "AFIB"], 480 * 200, 200.0, run)
    r2 = SD.rhythm_of([0, 300 * 200], ["N", "AFIB"], 480 * 200, 200.0, run)
    r3 = SD.rhythm_of([0], ["N"], 480 * 200, 200.0, np.arange(0, 30.0, 1.0))
    check("FAST: half the run's fast part (180 bpm or faster) or more in a fast label, its slow start aside: all "
          "19.8 s of it is, 9.8 of 19.8 is not, nor is a run with no fast part",
          r1["fast"] and r1["label"] == "AFIB" and abs(r1["part_sec"] - 19.8) < 0.01
          and r1["fast_sec"] == r1["part_sec"] and not r2["fast"] and r2["label"] == "N"
          and abs(r2["fast_sec"] - 9.8) < 0.05 and abs(r2["part_sec"] - 19.8) < 0.01
          and r3 == {"part_sec": 0.0, "fast_sec": 0.0, "label": "none", "fast": False}, f"{r1} {r2} {r3}")

    print("\nStep 1's labelled alerts\n")
    win = int(C.RULES_WINDOW_SEC * FS)
    agree = []
    for k in range(10):
        n = int(600 * FS)
        bb = np.sort(rng.choice(n, 500, replace=False)).astype(np.int64)
        bb = bb[(bb < 100 * FS) | (bb > 130 * FS)]                       # a 30 s gap nobody labelled
        lo, hi = SD.spans(bb, n)
        st = np.arange(0, n - win + 1, int(C.RULES_STRIDE_SEC * FS))
        mask = H.outside_annotation(bb, n) | H.unannotated_mask(bb, n, PS.UNANNOTATED_SEC)
        cum = np.concatenate([[0], np.cumsum(mask)])
        agree.append(np.array_equal(SD.skipped(lo, hi, st, win), (cum[st + win] - cum[st]) > 0))
    check("the windows left out, from spans: those rate_alert_why.load's masks leave out (10 random recordings)",
          all(agree) and SD.spans(np.array([], np.int64), 100)[0].tolist() == [0], f"{agree}")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    try:
        from munji_ai.data import template_pairs as TP

        res = []
        for x, bb in (TT.tachy_record(), TT.tachy_record(fast_bpm=150.0)):
            bb = np.sort(bb[(bb < 100 * FS) | (bb > 120 * FS)])           # and a 20 s gap nobody labelled
            skip = H.outside_annotation(bb, len(x)) | H.unannotated_mask(bb, len(x), PS.UNANNOTATED_SEC)
            tpl, wide, pw = CF.learnt(x, TP.TEMPLATE_SEARCH_SEC)
            bm, covered, _ = BC.beat_model_beats(x, None, np.ones(len(x), bool), BC.segmenter("x"))
            V.set_version(SD.BASE)
            try:
                run = G.version_run(x, bb, skip, None, bm, covered, pw, tpl)
                mine = SD.labelled_alerts(bb, len(x))
            finally:
                V.restore()
            res.append(([t for t, f, _ in run["ref"] if f == "tachy"], run["used"], mine))
    finally:
        BC.segmenter = keep_seg
    check("the labelled tachycardia alerts and windows read: version_run's, on a fast minute at 190 bpm (one) and "
          "at 150 (none), each with a gap nobody labelled",
          res[0][0] == res[0][2][0] and len(res[0][0]) == 1 and res[0][1] == res[0][2][1]
          and res[1][0] == res[1][2][0] == [] and res[1][1] == res[1][2][1] and unchanged(), f"{res}")

    print("\nThe stretches\n")
    rec = {"fs": 200.0, "sig_len": 200 * 3600, "alerts": [
        {"t": 100.0, "fast": True}, {"t": 500.0, "fast": True}, {"t": 1500.0, "fast": False},
        {"t": 2500.0, "fast": True}, {"t": 3590.0, "fast": True}]}
    got = SD.stretches(rec)
    check("around each FAST alert, 600 s before its window to 120 s after, clipped to the recording, overlapping ones "
          "merged; the alert not FAST not fetched",
          got == [(0, 620 * 200), (1860 * 200, 2620 * 200), (2950 * 200, 3600 * 200)], f"{got}")
    check("units to mV", SD._mv("mV") == 1.0 and SD._mv("uV") == 1e-3 and SD._mv("\u00b5V") == 1e-3
          and SD._mv("V") == 1e3 and SD._mv("") == 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        x, b = TT.tachy_record()
        xr = np.array(x[: 60 * FS])
        xr[1000:1100] = np.nan
        xr[5000:5400] = xr[5000]
        TM.write(raw / "ltafdb", "00", xr, b[b < 60 * FS])
        import wfdb

        back = wfdb.rdrecord(str(raw / "ltafdb" / "00")).p_signal[:, 0]
        n_out = int(len(back) * 1.25)
        mine = SD.missing(back, FS, n_out)
        theirs = H.missing_mask("ltafdb", "00", raw, n_out)
    check("the missing samples (NaN, a frozen value) as eval_rules_holter.missing_mask finds them",
          np.array_equal(mine, theirs) and mine.sum() > 400, f"{mine.sum()} {theirs.sum()}")
    with tempfile.TemporaryDirectory() as tmp:
        server, folder = Path(tmp) / "server", Path(tmp) / "cache"
        x, b, rh = fast_recording()
        write_shdb(server, "007", x, b, rh, units="uV")
        calls = []
        SD.READER = local_reader(server, calls)
        try:
            p = SD.fetch_stretch("007", 2000, 6000, 1, folder)
            p2 = SD.fetch_stretch("007", 2000, 6000, 1, folder)
            z = np.load(p)

            def broken(*a, **k):
                raise ConnectionError("reset")

            SD.READER = broken
            try:
                SD.fetch_stretch("007", 0, 10, 1, folder, tries=2, wait=0.0)
                transient = False
            except BM.Transient:
                transient = True
        finally:
            SD.READER = None
    check("a stretch read by byte range once, lead ECG1, in mV (written in uV), kept; a reader that fails: Transient",
          p == p2 and len(calls) == 1 and calls[0] == ("007", SD.PN_DIR, 2000, 6000, (1,))
          and np.allclose(z["raw"], x[2000:6000], atol=2e-3) and float(z["fs"]) == 200.0 and transient,
          f"{calls}")

    print("\nA stretch's job\n")
    keep_seg = BC.segmenter
    BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            x, b, rh = fast_recording()
            write_shdb(folder, "001", x, b, rh)
            x5, b5, _ = fast_recording()
            write_shdb(folder, "005", x5, b5, [(0.0, "N")])            # the fast minute labelled N
            info = {"subject": "9", "split": "val", "paced": False}
            c1 = SD.count_job(("001", folder, info))
            c5 = SD.count_job(("005", folder, info))
            todo = SD.stretches(c1[1])
            calls = []
            SD.READER = local_reader(folder, calls)
            try:
                for s, e in todo:
                    SD.fetch_stretch("001", s, e, c1[1]["lead"], folder)
            finally:
                SD.READER = None
            info1 = dict(info, sig_len=c1[1]["sig_len"])
            done = [SD.stretch_job(("001", s, e, folder, None, "x.pt", info1)) for s, e in todo]
            keep_learnt = CF.learnt
            CF.learnt = TV.boom
            try:
                broken = SD.stretch_job(("001", todo[0][0], todo[0][1], folder, None, "x.pt", info1))
            finally:
                CF.learnt = keep_learnt
    finally:
        BC.segmenter = keep_seg
    r1, r5 = c1[1], c5[1]
    check("step 1 on a recording: its rate, length, lead ECG1 (second), hours; one labelled alert, in the fast "
          "minute, FAST in AFIB; the same minute labelled N: not FAST; the switches put back",
          c1[2] == "" and r1["fs"] == 200.0 and r1["sig_len"] == len(x) and r1["lead"] == 1
          and r1["lead_name"] == "ECG1" and len(r1["alerts"]) == 1 and 300 < r1["alerts"][0]["t"] < 362
          and r1["alerts"][0]["fast"] and r1["alerts"][0]["label"] == "AFIB" and len(SD.candidates(r1)) == 1
          and r1["alerts"][0]["fast_sec"] == r1["alerts"][0]["part_sec"] > 15
          and len(r5["alerts"]) == 1 and not r5["alerts"][0]["fast"] and SD.candidates(r5) == []
          and r1["label_hours"]["AFIB"] > 0 and unchanged(), f"{r1['alerts']} {r5['alerts']}")
    key, out, pics, note = done[0]
    lab = out["labelled"] if out else []
    check("its stretch: one, from the recording's start (600 s before) to 120 s after the alert", len(todo) == 1
          and todo[0][0] == 0 and abs(todo[0][1] / 200 - (r1["alerts"][0]["t"] + 120)) < 0.01 and len(calls) == 1)
    check("the stretch run: the labelled alert REAL and FAST in AFIB, matched with the check and without, held about "
          "190 bpm on both beats; no false alert; its picture kept; no error; the switches put back",
          note == "" and len(lab) == 1 and SD.is_real(lab[0]) and lab[0][CHECK] and lab[0][OURS]
          and lab[0]["label"] == "AFIB" and not lab[0]["late"] and abs(lab[0]["t"] - r1["alerts"][0]["t"]) < 2.6
          and 180 < lab[0]["ref_bpm"] < 200 and 180 < lab[0]["app_bpm"] < 200 and out["false"] == {OURS: [], CHECK: []}
          and len(pics) == 1 and out["errors"] == [] and unchanged(),
          f"{note} {lab}; {time.time() - t0:.0f} s")
    check("a stretch that does not run: named, the switches put back",
          broken[1] is None and broken[3] == "RuntimeError: boom" and unchanged(), broken[3])

    print("\nBars A and T\n")
    per = {"001/0": row("val", real=12, caught=12, subject="1"),
           "002/0": row("train", real=8, caught=7, subject="2", late=2, slow=3, record="002")}
    lines, passed = SD.verdict(per, True, [])
    t_line = next(ln for ln in lines if ln.startswith("T. "))
    check("19 of 20 REAL matched: T passes; the alerts near a stretch's end and the ones not FAST left out of T, "
          "reported; the miss listed; by label and split",
          passed == {"T": True} and t_line.endswith("19 of 20 (95%, 95% low 76%); at least 90%   ok")
          and "FAST and REAL 20" in lines[0] and "not FAST {'N': 3}" in lines[0] and "left out: 2" in lines[0]
          and sum(ln.startswith("  MISSED 002") for ln in lines) == 1
          and any(ln.startswith("  label AFIB: REAL matched 19 of 20") for ln in lines)
          and any(ln.startswith("  split train: REAL matched 7 of 8") for ln in lines)
          and any("every one matched in 1 of them" in ln for ln in lines) and lines[-1] == "-> T passes",
          "\n".join(lines))
    bad = dict(per, **{"002/0": row("train", real=8, caught=5, subject="2", record="002")})
    lines, passed = SD.verdict(bad, True, [])
    check("17 of 20: MISSED, T fails, the misses kept and drawn", passed == {"T": False}
          and next(ln for ln in lines if ln.startswith("T. ")).endswith("MISSED")
          and lines[-1].startswith("-> T fails") and sum(ln.startswith("  MISSED") for ln in lines) == 3)
    few = dict(per, **{"002/0": row("train", real=7, caught=7, subject="2", record="002")})
    check("19 REAL: not judged", SD.verdict(few, True, [])[1] == {"T": None}
          and next(ln for ln in SD.verdict(few, True, [])[0] if ln.startswith("T. ")).endswith(
              "not judged (fewer than 20 REAL)"))
    lines, passed = SD.verdict(per, True, ["001/5: RuntimeError: boom"])
    check("a stretch that did not run: A fails, T not judged; a quick look not judged",
          passed == {"T": None} and any(ln.startswith("A. ") and "FAILED" in ln for ln in lines)
          and SD.verdict(per, False, [])[1] == {"T": None})

    print("\nThe pictures\n")
    with tempfile.TemporaryDirectory() as tmp:
        x = np.sin(np.arange(40 * FS) / 20.0)
        base = {"x": x, "ann": np.arange(0, 40 * FS, 80), "app": np.arange(10, 40 * FS, 80), "start": 1000.0}
        r = row(real=3, caught=1)["labelled"]
        pics = [dict(base, row=dict(r[k], record="001")) for k in range(3)]
        pics.append(dict(base, row=dict(r[0], record="001", real=False, why="unlabelled", t=50.0)))
        order = [p["row"]["t"] for p in SD.chosen(pics)]
        files = SD.draw(pics, Path(tmp))
        drawn = all(Path(f).exists() and Path(f).stat().st_size > 10000 for f in files)
    check("the misses first, then the matched, then FAST ones not REAL; drawn to a file",
          order == [1100.0, 1200.0, 1000.0, 50.0] and len(files) == 1 and drawn, f"{order} {files}")

    print("\nThe script\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        before = {d: TB.snapshot(d) for d in ("checkpoints/shdb_tachy", "data/beat_check_extra")}
        server, extra, out = tmp / "server", tmp / "extra", tmp / "out"
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        x, b, rh = fast_recording()
        write_shdb(server, "001", x, b, rh)                             # train or val, fast in AFIB
        write_shdb(server, "002", x, b, rh)                             # test split
        write_shdb(server, "003", x, b, rh)                             # not annotated, by the CSV
        write_shdb(server, "004", x, b, None)                           # no .atr
        write_shdb(server, "005", x, b, [(0.0, "N")])                   # fast, labelled N
        write_shdb(server, "016", x, b, rh)                             # a duplicate
        (server / "RECORDS").write_text("001\n002\n003\n004\n005\n016\n")
        (server / "AdditionalData.csv").write_text(
            f"Subject_ID,Data_ID,Annotated\n{tv[0]},1,1\n{by['test'][0]},2,1\n{tv[1]},3,0\n{tv[2]},4,1\n"
            f"{tv[3]},5,1\n{by['train'][2]},16,1\n")
        fake, calls = FakePhysioNet(server), []
        import urllib.request as UR

        keep = UR.urlopen, BC.RG.gate_blocks, BC.segmenter, SD.MIN_REAL, SD.READER
        UR.urlopen, SD.MIN_REAL, SD.READER = fake, 1, local_reader(server, calls)
        args = ["--extra", str(extra), "--gate-ckpt", str(gate), "--beat-ckpt", str(beat), "--workers", "1",
                "--out", str(out)]
        t0 = time.time()
        try:
            rc0 = SD.main(args + ["--count-only"])
            count = json.loads((out / SD.COUNT_FILE).read_text())
            asked, n_calls0 = list(fake.urls), len(calls)
            rc1 = SD.main(args)
            gate.write_text("{}")
            beat.write_text("{}")
            BC.RG.gate_blocks = lambda ckpt, sig: None
            BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
            rc2 = SD.main(args)
            n_urls, n_calls = len(fake.urls), len(calls)
            rc3 = SD.main(args)
            again = [u.rsplit("/", 1)[1] for u in fake.urls[n_urls:]] + calls[n_calls:]
        finally:
            UR.urlopen, BC.RG.gate_blocks, BC.segmenter, SD.MIN_REAL, SD.READER = keep
        res = json.loads((out / SD.OUT_FILE).read_text()) if (out / SD.OUT_FILE).exists() else {}
        lines = res.get("lines", [])
        names = {u.rsplit("/", 1)[1] for u in asked}
    check("step 1 only: the CSV and RECORDS, then the header, labels and beats of the train and val recordings; the "
          "test, not annotated and duplicate ones never asked for, nor 004's beats; one candidate, 005's apart",
          rc0 == 0 and count["candidates"] == 1 and set(count["records"]) == {"001", "005"}
          and count["not_fetched"] == {"004": "no rhythm labels (.atr)"}
          and count["left"] == {"test split": 1, "not annotated": 1, "duplicate (016, 030)": 1}
          and {"AdditionalData.csv", "RECORDS", "001.hea", "001.atr", "001.qrs", "004.hea", "004.atr",
               "005.hea", "005.atr", "005.qrs"} == names and n_calls0 == 0, f"{names} {count.get('lines')}")
    check("no quality gate: refused", rc1 == 1)
    check("a judged run (T judged from 1 here): 001's stretch read once, its alert matched, T passes, its picture "
          "drawn; run again, nothing fetched again but the .atr PhysioNet lacks; written only to --out and --extra; "
          "the rest as it was",
          rc2 == 0 and rc3 == 0 and res.get("judged") is True and res.get("passed") == {"T": True}
          and len(res.get("stretches", {})) == 1 and len(res.get("pictures", [])) == 1 and len(calls) == 1
          and calls[0][0] == "001" and again == ["004.atr"] and lines[-1] == "-> T passes" and unchanged()
          and all(TB.snapshot(d) == v for d, v in before.items()),
          f"rc {rc0} {rc1} {rc2} {rc3}, notes {res.get('notes')}, {time.time() - t0:.0f} s\n" + "\n".join(lines))

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
