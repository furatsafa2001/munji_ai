"""Why the app today raises few of CinC 2015's true asystole alarms (experiments/cinc_asystole_why.py), on built CinC
records and a stand-in beat model: each reason, a pause sent, past the alarm, the other leads, the records left out
as the evaluations leave them out, the same answer as template_guard_eval.cinc_job, the report, the pictures and the
script.

    python tests/test_cinc_asystole_why.py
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
import cinc_asystole_why as M  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_rate_alert_why as T  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def stopped(sec: float, stop_at: float | None, seed=0) -> np.ndarray:
    """test_rate_alert_why.ecg's 1.2 mV beats at 70 bpm, nothing but 0.01 mV noise from stop_at on (as
    test_detector_compare.write_cinc builds an asystole)."""
    x, _ = T.ecg(sec, [1.2], seed=seed)
    if stop_at is not None:
        k = int(stop_at * FS)
        x[k:] = np.random.default_rng(3).normal(0, 0.01, len(x) - k)
    return x


def add_beats(x: np.ndarray, times, mv=1.2) -> np.ndarray:
    """test_rate_alert_why.ecg's beat added at each time."""
    k = np.arange(-int(0.1 * FS), int(0.6 * FS))
    d = k / FS
    wave = mv * (np.exp(-0.5 * (d / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((d - 0.03) / 0.012) ** 2)
                 + 0.25 * np.exp(-0.5 * ((d - 0.28) / 0.06) ** 2))
    for t in times:
        i = int(round(t * FS)) + k
        m = (i >= 0) & (i < len(x))
        x[i[m]] += wave[m]
    return x


def write(folder: Path, name: str, v: np.ndarray, ii=None, true=True, alarm="Asystole"):
    """A CinC 2015 record: leads II and V (V is the one read), the alarm and its label in the header."""
    import wfdb

    ii = v if ii is None else ii
    wfdb.wrsamp(name, fs=FS, units=["mV", "mV"], sig_name=["II", "V"], p_signal=np.c_[ii, v], fmt=["16", "16"],
                comments=[alarm, "True alarm" if true else "False alarm"], write_dir=str(folder))


def build(folder: Path) -> None:
    write(folder, "a100l", stopped(330.0, 288.0))                    # 12 s by the alarm: raised
    write(folder, "a101l", stopped(330.0, 295.0))                    # 5.4 s by the alarm, growing after it
    write(folder, "a102s", stopped(300.0, 296.5))                    # 3.7 s by the alarm
    loud = stopped(300.0, 290.0)
    t = np.arange(int(290.5 * FS), int(300.0 * FS))
    loud[t] += 0.4 * np.sin(2 * np.pi * t / FS)                      # a slow 0.8 mV wave in the gap, no QRS
    write(folder, "a103s", loud)
    write(folder, "a104s", add_beats(stopped(300.0, 290.0), [291.0, 292.3, 293.4, 294.8, 296.0, 297.1, 298.5, 299.4]))
    write(folder, "a105s", stopped(300.0, None), ii=stopped(300.0, 285.0))   # beats on V, the asystole on II
    write(folder, "a106s", stopped(300.0, 288.0), true=False)       # a false alarm: not looked at
    holed = stopped(300.0, 288.0)
    holed[int(270 * FS):int(272 * FS)] = np.nan                     # a sample missing in the 50 s: left out
    write(folder, "a107s", holed)
    write(folder, "b100s", stopped(300.0, 288.0), alarm="Bradycardia")


def main() -> int:
    print("The reasons, in order\n")
    r = M.reason_of
    check("over 6 s quiet: a fault (it would be raised); 4 to 6 s, both ends in: by design; over 3 s to under 4 s: a "
          "pause; no quiet gap over 3 s but one not quiet: unreadable; else beats counted inside",
          r(6.01, 0) == M.REASONS[0] and r(6.0, 0) == r(4.0, 9.0) == M.REASONS[1] and r(3.99, 0) == M.REASONS[2]
          and r(3.0, 3.01) == M.REASONS[3] and r(0.0, 3.0) == r(2.0, 0.0) == M.REASONS[4]
          and M.CHALLENGE_SEC == 4.0 and C.ASYSTOLE_CRITICAL_SEC == 6.0 and C.PAUSE_WARNING_SEC == 3.0)

    print("\nBuilt CinC records, the script\n")
    keep = BC.RG.gate_blocks, BC.segmenter
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cdir, out = tmp / "cinc" / "training", tmp / "out"
        cdir.mkdir(parents=True)
        build(cdir)
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        args = ["--cinc", str(tmp / "cinc"), "--gate-ckpt", str(gate), "--beat-ckpt", str(beat), "--out", str(out)]
        before = TB.snapshot("checkpoints/cinc_asystole_why")
        check("no CinC records, or no quality gate: refused",
              M.main(["--cinc", str(tmp / "none")] + args[2:]) == 1 and M.main(args) == 1)
        gate.write_text("{}")
        beat.write_text("{}")
        BC.RG.gate_blocks = lambda ckpt, sig: None
        BC.segmenter = lambda ckpt: TB.Sees(thr=1e9)
        try:
            rc = M.main(args)
            same = {}
            for n in ("a100l", "a101l", "a105s"):
                got = TG.cinc_job((str(cdir / f"{n}.hea"), None, "x.pt"))[2]
                same[n] = got[TG.BASE]["raised"][BC.CHECK]
        finally:
            BC.RG.gate_blocks, BC.segmenter = keep
        res = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
        rec = res.get("records", {})
        lines = res.get("lines", [])
        check("run: the six true asystoles with signal; the false one and the bradycardia not looked at; the one "
              "missing a sample left out, named, as the evaluations leave it out",
              rc == 0 and sorted(rec) == ["a100l", "a101l", "a102s", "a103s", "a104s", "a105s"]
              and res["notes"] == ["a107s: no signal in the 50 s before the alarm"]
              and res["asystole_records"] == {"run": 6, "not a true asystole alarm": 1,
                                              "no signal in the 50 s before the alarm": 1},
              f"rc {rc}, {res.get('notes')}")
        if rc != 0 or len(rec) != 6:
            print("\n" + "\n".join(lines))
            print("\nSOME CHECKS FAILED")
            return 1
        a, b, c, d, e, f = (rec[n] for n in sorted(rec))
        check("12 s quiet by the alarm: raised, no reason; raised as template_guard_eval.cinc_job raises it",
              a["raised"] and a["reason"] is None and a["quiet_gap"] > 6.0 and same["a100l"] is True,
              f"{a['quiet_gap']:.2f} s")
        check("5.4 s quiet, still open at the alarm: a quiet gap of 4 to 6 s, a pause sent; past the alarm (a long "
              "record) an asystole 2.5 s on; not raised, as cinc_job",
              not b["raised"] and b["reason"] == M.REASONS[1] and 5.2 < b["quiet_gap"] < 5.6 and b["open_at_end"]
              and b["pause_sent"] and b["after_run"] and b["after"] == 302.5 and same["a101l"] is False
              and b["others"]["II"]["asystole"] is False and b["others"]["II"]["pause"] is True,
              f"{b['quiet_gap']:.2f} s, after {b['after']}, {b['others']}")
        check("3.7 s quiet: a quiet gap of 3 to 4 s, a pause sent; a short record, not run past the alarm",
              c["reason"] == M.REASONS[2] and 3.5 < c["quiet_gap"] < 3.9 and c["pause_sent"] and not c["after_run"]
              and c["after"] is None, f"{c['quiet_gap']:.2f} s")
        check("a slow 0.8 mV wave in a 10 s gap: a gap over 3 s, not quiet; no pause sent",
              d["reason"] == M.REASONS[3] and d["quiet_gap"] == 0.0 and d["not_quiet"] > 9.5 and not d["pause_sent"]
              and d["not_quiet_at_sec"] is not None, f"not quiet {d['not_quiet']:.2f} s")
        check("waves the engine counts as beats where the label says none: beats counted inside",
              e["reason"] == M.REASONS[4] and e["quiet_gap"] == 0.0 and e["not_quiet"] <= 3.0,
              f"quiet {e['quiet_gap']}, not quiet {e['not_quiet']}")
        check("beats on the lead read, the asystole on II: beats counted inside, an asystole on another lead; as "
              "cinc_job, not raised",
              f["reason"] == M.REASONS[4] and f["others"]["II"]["asystole"] and same["a105s"] is False
              and f["template"],
              f"{f['others']}")
        want = ["CinC 2015 true asystole alarms run on: 6; now_p raises 1 (the evaluations: 6 of 21)",
                "  left out, as the evaluations leave them out: 1 (a107s: no signal in the 50 s before the alarm)",
                "Not raised: 5, by reason (the first that holds, fixed before looking):",
                "  a quiet gap over 6 s, not raised: 0", "  a quiet gap of 4 to 6 s: 1 (a101l)",
                "  a quiet gap of 3 to 4 s: 1 (a102s)", "  a gap over 3 s, not quiet: 1 (a103s)",
                "  beats counted inside: 2 (a104s, a105s)", "  a pause sent on 2 of the 5; on 1 of the 1 of reason 1",
                "  a line of 4 s would raise 1 of the 5 (their longest quiet gap 4 s or more); what it would cost in "
                "false alarms is not counted here",
                "  long records run past the alarm: 1; an asystole found in 1, 2.5 to 2.5 s past it",
                "  an asystole on another ECG lead: 1 (a105s)"]
        check("the report: the counts by reason, the pauses sent, a line of 4 s, past the alarm, the other leads; each "
              "alarm not raised on a line of its own, the raised ones last",
              lines[:len(want)] == want and len(lines) == len(want) + 1 + 5 + 1
              and lines[len(want) + 1].startswith("  a101l (V): a quiet gap of 4 to 6 s; quiet 5.")
              and "pause sent; asystole at 2.5 s past it; other leads II pause" in lines[len(want) + 1]
              and lines[-1].startswith("Raised: a100l (V, quiet "), "\n".join(lines))
        pics = res.get("pictures", [])
        check("drawn: the five not raised on one page; written only to --out; the app's switches as imported",
              len(pics) == 1 and Path(pics[0]).stat().st_size > 10000 and TB.snapshot("checkpoints/cinc_asystole_why")
              == before and TGT.switches() == TG.DEFAULTS and GS.GAP_SEARCH is False, f"{pics}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
