"""CinC 2015's rate alarms by the app's rules beside the Challenge's (experiments/cinc_by_our_rules.py), on built pulse
waves and built CinC records with a stand-in quality gate and beat model: the pulse finder, the delay, the Challenge's
event, the app's rules on the reference, each outcome, the script, the report and the pictures.

    python tests/test_cinc_by_our_rules.py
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
import cinc_by_our_rules as M  # noqa: E402
import template_guard_eval as TG  # noqa: E402
import test_beat_check_eval as TB  # noqa: E402
import test_template_guard_eval as TGT  # noqa: E402

from munji_ai import config as C  # noqa: E402
from munji_ai.data.preprocess import model_path  # noqa: E402
from munji_ai.eval.eval_rules_holter import reference_report  # noqa: E402
from munji_ai.rules import gap_search as GS  # noqa: E402

FS = C.TARGET_FS
DELAY = 0.22                                                   # the built pulse's delay after its QRS
K = np.arange(-int(0.1 * FS), int(0.6 * FS))
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ------------------------------------------------------------------ built signals
def grid(a, b, bpm, start=0.6):
    """Beat times (s) every 60/bpm from start, those from a to under b."""
    t = np.arange(start, b, 60.0 / bpm)
    return t[t >= a]


def ecg_at(times, sec, t_at=0.28, t_mv=0.3, seed=0):
    """test_rate_alert_why.ecg's 1.2 mV narrow beat at each time (its T wave at t_at, t_mv), 0.01 mV noise."""
    n = int(round(sec * FS))
    x = np.random.default_rng(seed).normal(0, 0.01, n)
    d = K / FS
    wave = (1.2 * (np.exp(-0.5 * (d / 0.012) ** 2) - 0.25 * np.exp(-0.5 * ((d - 0.03) / 0.012) ** 2))
            + t_mv * np.exp(-0.5 * ((d - t_at) / 0.06) ** 2))
    for t in times:
        i = int(round(t * FS)) + K
        m = (i >= 0) & (i < n)
        x[i[m]] += wave[m]
    return x


def pulse_at(times, sec, delay=DELAY, amp=40.0, rise=0.03, decay=0.3, base=80.0, noise=0.3, notch=0.15, seed=1):
    """An arterial pressure (mmHg): a pulse delay after each beat time, a fast rise, a slow fall, a dicrotic wave."""
    n = int(round(sec * FS))
    y = base + np.random.default_rng(seed).normal(0, noise, n)
    u = np.arange(int(2.0 * FS)) / FS
    shape = amp * (1 - np.exp(-u / rise)) * np.exp(-u / decay) + notch * amp * np.exp(-0.5 * ((u - 0.32) / 0.03) ** 2)
    for r in times:
        a = int(round((r + delay) * FS))
        m = min(len(u), n - a)
        if m > 0:
            y[a:a + m] += shape[:m]
    return y


def pleth_at(times, sec, delay=0.3, noise=0.01, seed=2):
    """A photoplethysmogram (no units): a slower, rounder pulse, no dicrotic wave."""
    return pulse_at(times, sec, delay=delay, amp=1.0, rise=0.08, decay=0.4, base=0.0, noise=noise, notch=0.0,
                    seed=seed)


def found(y, start=200.0):
    """zong as reference() runs it: read from start, the base from the 2 s blocks up to the first window."""
    return start + M.zong(y[int(start * FS):], FS, int((M.FIRST - start) * FS))


def write(folder, name, v, abp=None, pleth=None, true=True, alarm="Asystole", label=True):
    """A CinC 2015 record: leads II and V (V is read), the pulse waves given, the alarm and its label."""
    import wfdb

    cols, names, units = [v, v], ["II", "V"], ["mV", "mV"]
    for y, nm, un in ((abp, "ABP", "mmHg"), (pleth, "PLETH", "NU")):
        if y is not None:
            cols.append(y)
            names.append(nm)
            units.append(un)
    comments = [alarm] + (["True alarm" if true else "False alarm"] if label else [])
    wfdb.wrsamp(name, fs=FS, units=units, sig_name=names, p_signal=np.column_stack(cols), fmt=["16"] * len(cols),
                comments=comments, write_dir=str(folder))


R70 = grid(0, 330, 70)


def build(folder: Path) -> None:
    R = R70
    r = R[R < 288]
    write(folder, "a300l", ecg_at(r, 330), abp=pulse_at(r, 330))                       # an asystole due and sent
    r = R[R < 295.5]
    write(folder, "a301s", ecg_at(r, 300), abp=pulse_at(r, 300))                       # 4.5 s at the alarm: a pause
    write(folder, "a302s", ecg_at(R[R < 300], 300), abp=pulse_at(R[R < 289], 300))     # QRS on, no pulse: not sent
    write(folder, "a303s", ecg_at(R[R < 288], 300), abp=pulse_at(R[R < 300], 300))     # pulses on: not shown
    r = R[(R < 292.5) | (R > 295.0)]
    r = r[r < 300]
    write(folder, "a304s", ecg_at(r, 300), abp=pulse_at(r, 300), true=False)          # 3.4 s on both: sent and due
    write(folder, "a305s", ecg_at(R[R < 300], 300), abp=pulse_at(R[R < 300], 300), true=False)    # neither
    r = R[R < 300]
    write(folder, "a306s", ecg_at(r[(r < 290) | (r > 297)], 300), abp=pulse_at(r, 300), true=False)  # lead off
    write(folder, "a307s", ecg_at(R[R < 288], 300))                                    # no pulse wave
    abp = pulse_at(R[R < 288], 300)
    abp[int(260 * FS):int(262 * FS)] = np.nan
    write(folder, "a308s", ecg_at(R[R < 288], 300), abp=abp, pleth=pleth_at(R[R < 288], 300))   # read on PLETH
    write(folder, "a309s", ecg_at(R[R < 300], 300), abp=pulse_at(R[R < 289], 300), true=False)  # shown on a false
    write(folder, "a310s", ecg_at(r, 300), abp=pulse_at(r[(r < 292.5) | (r > 295.0)], 300), true=False)  # pulse only
    write(folder, "a311s", ecg_at(np.r_[R[R < 289], 294.5], 300), abp=pulse_at(R[R < 289], 300))  # one artifact
    r = np.r_[R[R < 268], np.arange(268, 330, 2.1)]
    write(folder, "b300l", ecg_at(r, 330), abp=pulse_at(r, 330), alarm="Bradycardia")   # 28.6 bpm: profound
    r = np.r_[R[R < 288], np.arange(288.2, 300, 1.7)]
    write(folder, "b301s", ecg_at(r, 300), abp=pulse_at(r, 300), alarm="Bradycardia")   # 35 bpm for 12 s
    write(folder, "b302s", ecg_at(R[R < 300], 300), abp=pulse_at(R[R < 300], 300), alarm="Bradycardia",
          label=False)                                                                  # no label: left out
    r = np.r_[R[R < 270], grid(270, 300, 150, start=270.0)]
    write(folder, "t300s", ecg_at(r, 300, t_at=0.2, t_mv=0.1), abp=pulse_at(r, 300), alarm="Tachycardia")
    r = np.r_[R[R < 275], grid(275, 330, 185, start=275.0)]
    write(folder, "t301l", ecg_at(r, 330, t_at=0.18, t_mv=0.1), abp=pulse_at(r, 330), alarm="Tachycardia")
    x = ecg_at(R[R < 300], 300)
    x[int(270 * FS):int(271 * FS)] = np.nan
    write(folder, "t302s", x, abp=pulse_at(R[R < 300], 300), alarm="Tachycardia")       # a sample missing: left out
    (folder / "a312s.hea").write_text("a312s 2 250 not a header\n")                    # unreadable: failed, named


WANT = {"a300l": M.TRUE_OUT[2], "a301s": M.TRUE_OUT[2], "a302s": M.TRUE_OUT[4], "a303s": M.TRUE_OUT[1],
        "a304s": M.FALSE_OUT[2], "a305s": M.FALSE_OUT[5], "a306s": M.FALSE_OUT[3], "a307s": M.TRUE_OUT[0],
        "a308s": M.TRUE_OUT[2], "a309s": M.FALSE_OUT[1], "a310s": M.FALSE_OUT[4], "a311s": M.TRUE_OUT[3],
        "b300l": M.TRUE_OUT[2], "b301s": M.TRUE_OUT[6], "t300s": M.TRUE_OUT[6], "t301l": M.TRUE_OUT[2]}


# ------------------------------------------------------------------ the parts
def pulses_case() -> None:
    print("The pulse wave (Zong 2003)\n")
    R = R70
    on = found(pulse_at(R[R < 288], 300))
    truth = R[(R >= 199.8) & (R < 288)] + DELAY
    lag = on - truth if len(on) == len(truth) else np.array([np.nan])
    check("70 bpm on the arterial pressure, stopping at 288 s: each pulse found once, 5 to 25 ms after its foot "
          "(its steepest rise), none after", len(on) == len(truth) and np.all((lag > 0.005) & (lag < 0.025)),
          f"{len(on)} of {len(truth)}, {np.nanmin(lag) * 1000:.0f} to {np.nanmax(lag) * 1000:.0f} ms")
    t1, t2 = R[R < 285], R[(R > 292) & (R < 299.5)]                 # the last pulse whole before the record ends
    y = pulse_at(t1, 300)
    y[int(288.5 * FS):] = pulse_at(t2, 300, amp=12.0)[int(288.5 * FS):]
    on = found(y)
    check("pulses a third the size after a 7 s gap: all found (the base halves after each 2.5 s with none)",
          len(on) == np.sum(np.r_[t1, t2] >= 199.8) and np.sum(on > 292) == len(t2), f"{np.sum(on > 292)} of {len(t2)}")
    y = pulse_at(np.r_[R[R < 280], R[(R > 300) & (R < 330)]], 330)
    y += 4.0 * np.sin(2 * np.pi * 0.25 * np.arange(len(y)) / FS)
    on = found(y)
    check("an 8 mmHg breathing swing through a 20 s gap: nothing found in it",
          not np.any((on > 280.5) & (on < 300.2)) and np.any(on > 301), f"{on[(on > 279) & (on < 302)]}")
    r = grid(0, 300, 190)
    on = found(pulse_at(r, 300))
    inner = on[(on > 201) & (on < 299)]
    check("190 bpm: each pulse found once (from 201 to 299 s, clear of the read's ends)",
          len(inner) == np.sum((r + DELAY > 201) & (r + DELAY < 299))
          and np.all(np.abs(np.diff(inner) - 60 / 190) < 0.02), f"{len(inner)}")
    r = grid(0, 300, 80)
    on = found(pleth_at(r, 300, noise=0.05))
    gaps = np.diff(on)
    check("the photoplethysmogram, noise a twentieth of its pulse: each found once, every interval within 60 ms of "
          "0.75 s", len(on) == np.sum((r >= 199.7) & (r + 0.3 < 300)) and np.all(np.abs(gaps - 0.75) < 0.06),
          f"{len(on)}, {gaps.min():.3f} to {gaps.max():.3f} s")
    r = grid(0, 300, 50)
    on = found(pulse_at(r, 300, notch=0.45))
    check("a flat channel: none; a dicrotic wave 45% of the pulse: none counted twice",
          found(np.full(int(300 * FS), 80.0)).size == 0 and len(on) == np.sum(r >= 199.8)
          and np.diff(on).min() > 1.1, f"{len(on)}")
    try:
        M.zong(np.zeros(1000), 500, 500)
        refused = False
    except ValueError:
        refused = True
    check("a pulse wave not at 250 Hz: refused, by name", refused)


def delay_case() -> None:
    print("\nThe delay\n")
    R = R70[R70 < 300]
    x = model_path(ecg_at(R, 300), FS)
    on = found(pulse_at(R, 300))
    d, near, used = M.pulse_delay(x, on)
    check("beats on the ECG, their pulses 0.22 s on: the delay 0.20 to 0.24 s, all but a few near it",
          d is not None and 0.20 <= d <= 0.24 and near >= used - 2 and used >= 55, f"{d}, {near} of {used}")
    noise = model_path(np.random.default_rng(5).normal(0, 0.05, int(300 * FS)), FS)
    d2, near2, used2 = M.pulse_delay(noise, on)
    check("an ECG of noise only: under half the pulses near the median, no delay", d2 is None and used2 >= 55
          and 2 * near2 < used2, f"{near2} of {used2}")
    d3, _, used3 = M.pulse_delay(x, on[on < M.FIRST + 6.0])
    check("fewer than DELAY_MIN pulses in the 50 s before the alarm: no delay", d3 is None and used3 < M.DELAY_MIN,
          f"{used3}")


def event_case() -> None:
    print("\nThe Challenge's event, crossing the 10 s before the alarm\n")
    e = M.cinc_event
    g = R70[R70 < 290.1]
    check("asystole: a 5.1 s gap crossing it; not 3.9 s; not a 6.4 s gap that ends at 289 s; a gap still open at "
          "the record's end, 4.5 s; not 70 bpm",
          e(np.r_[g, 294.6, np.arange(295.4, 300, 0.857)], "asystole", 300.0)
          and not e(np.r_[g, np.arange(g[-1] + 3.9, 300, 0.857)], "asystole", 300.0)
          and not e(np.r_[R70[R70 < 283.0], np.arange(289.0, 300, 0.857)], "asystole", 300.0)
          and e(np.r_[R70[R70 < 295.8]], "asystole", 300.0) and not e(R70[R70 < 300], "asystole", 300.0))
    check("bradycardia: beats every 1.6 s, not every 1.4 s; four 1.6 s apart and then nothing to the end (the gap "
          "counts as the next beat); not 70 bpm",
          e(np.r_[R70[R70 < 280], np.arange(280.5, 300, 1.6)], "bradycardia", 300.0)
          and not e(np.r_[R70[R70 < 280], np.arange(280.5, 300, 1.4)], "bradycardia", 300.0)
          and e(np.r_[R70[R70 < 288], [289.2, 290.8, 292.4, 294.0]], "bradycardia", 300.0)
          and not e(R70[R70 < 300], "bradycardia", 300.0))
    check("tachycardia: 17 beats 0.42 s apart (143 bpm); not 0.43 s (140 bpm); not 16 beats 0.40 s apart",
          e(np.r_[R70[R70 < 290], np.arange(290.5, 300, 0.42)], "tachycardia", 300.0)
          and not e(np.r_[R70[R70 < 290], np.arange(290.5, 300, 0.43)], "tachycardia", 300.0)
          and not e(np.r_[R70[R70 < 290], 290.5 + 0.40 * np.arange(16), np.arange(297.5, 300, 0.857)],
                    "tachycardia", 300.0))


def rules_case() -> None:
    print("\nThe app's rules on the reference\n")
    cases = {"a 7 s gap": (np.r_[R70[R70 < 292], 299.5], {"asystole"}),
             "a 4 s gap": (np.r_[R70[R70 < 292], np.arange(296.0, 300, 0.857)], {"pause"}),
             "35 bpm": (np.arange(255.0, 300, 60 / 35), {"sustained_bradycardia", "extreme_bradycardia"}),
             "28 bpm": (np.arange(255.0, 300, 60 / 28), {"profound_bradycardia", "extreme_bradycardia"}),
             "185 bpm": (np.arange(255.0, 300, 60 / 185), {"sustained_tachycardia", "extreme_tachycardia"})}
    for name, (b, want) in cases.items():
        kinds, gap, _, _ = M.ours(b, 300.0)
        rep = reference_report(np.round(b * FS).astype(np.int64), int(260 * FS), int(300 * FS))
        check(f"{name}: {', '.join(sorted(want))}; as eval_rules_holter.reference_report gives it",
              want <= kinds and kinds == rep.kinds() and gap == rep.longest_gap_sec, f"{sorted(kinds)}, {gap:.2f} s")


def outcomes_case() -> None:
    print("\nEach outcome, the first that holds\n")

    def o(kind="asystole", true=True, pulse="ABP", event=True, due=(), sent=(), long=False):
        return M.outcome({"kind": kind, "true": true, "pulse": pulse, "event": event, "due": list(due),
                          "sent": list(sent), "long": long})

    T, F = M.TRUE_OUT, M.FALSE_OUT
    got = [o(pulse=None), o(event=False, sent=["pause"]), o(due=["pause"], sent=["asystole", "pause"]),
           o(due=["asystole", "pause"], sent=["pause"]), o(due=["pause"]), o(sent=["pause"]), o(), o(long=True)]
    check("true: no reference; not shown; due and sent at the level due (or more urgent); sent below it; not sent; "
          "not due but sent; not due, a short record; not due, a long one", got == list(T), f"{got}")
    got = [o(true=False, pulse=None), o(true=False, sent=["asystole"]),
           o(true=False, event=False, due=["pause"], sent=["pause"]), o(true=False, event=False, sent=["pause"]),
           o(true=False, event=False, due=["pause"]), o(true=False, event=False)]
    check("false: no reference; shown; sent and due; sent and not due; due and not sent; neither", got == list(F),
          f"{got}")
    check("only the alarm's own kinds count: a pause due and sent on a bradycardia alarm is not due by it; "
          "profound sent where sustained is due is at the level due",
          o("bradycardia", due=["pause"], sent=["pause"], long=True) == T[7]
          and o("bradycardia", due=["sustained_bradycardia"], sent=["profound_bradycardia"]) == T[2]
          and o("bradycardia", due=["profound_bradycardia"], sent=["sustained_bradycardia"]) == T[3])


# ------------------------------------------------------------------ the script
def script_case() -> None:
    print("\nBuilt CinC records, the script\n")
    keep = BC.RG.gate_blocks, BC.segmenter
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cdir, out = tmp / "cinc" / "training", tmp / "out"
        cdir.mkdir(parents=True)
        build(cdir)
        gate, beat = tmp / "gate.pt", tmp / "beat.pt"
        args = ["--cinc", str(tmp / "cinc"), "--gate-ckpt", str(gate), "--beat-ckpt", str(beat), "--out", str(out),
                "--workers", "1"]
        before = TB.snapshot("checkpoints/cinc_by_our_rules")
        check("no CinC records, or no quality gate: refused",
              M.main(["--cinc", str(tmp / "none")] + args[2:]) == 1 and M.main(args) == 1)
        gate.write_text("{}")
        beat.write_text("{}")
        BC.RG.gate_blocks = lambda ckpt, sig: None
        BC.segmenter = lambda ckpt: TB.Sees()
        try:
            rc = M.main(args)
            same = {n: TG.cinc_job((str(cdir / f"{n}.hea"), None, "x.pt"))[2][TG.BASE]["raised"][BC.CHECK]
                    for n in ("a300l", "a301s", "b300l", "t300s")}
        finally:
            BC.RG.gate_blocks, BC.segmenter = keep
        res = json.loads((out / M.OUT_FILE).read_text()) if (out / M.OUT_FILE).exists() else {}
        rec = res.get("records", {})
        lines = res.get("lines", [])
        notes = res.get("notes", [])
        check("run: the 16 rate alarms with a label and their 50 s; the one with no label and the one missing a sample"
              " left out, named, as the evaluations leave them out; the unreadable one failed, named, the others run",
              rc == 0 and sorted(rec) == sorted(WANT) and len(notes) == 3 and notes[0].startswith("a312s: ")
              and notes[1:] == ["b302s: no true or false label for a rate alarm",
                                "t302s: no signal in the 50 s before the alarm"], f"rc {rc}, {sorted(rec)}, {notes}")
        if rc != 0 or sorted(rec) != sorted(WANT):
            print("\n".join(lines))
            return
        got = {n: r["outcome"] for n, r in rec.items()}
        check("each alarm's outcome as built", got == WANT, f"{dict((n, v) for n, v in got.items() if WANT[n] != v)}")
        a = rec["a300l"]
        check("a300l: 12 s with no pulse, 30 s past the alarm read on both; an asystole due and sent, raised as "
              "template_guard_eval.cinc_job raises it",
              a["long"] and a["end"] == 330.0 and a["due"] == ["asystole", "pause"] and a["sent"] == a["due"]
              and a["raised"] is True and same["a300l"] is True and len(a["windows"]) == 17
              and sum(w["after"] for w in a["windows"]) == 12, f"{a['due']}, {a['sent']}, {len(a['windows'])}")
        b = rec["a301s"]
        check("a301s: the reference's gap still open at the alarm 4.4 to 4.7 s (the app's QRS 4.5 s before it): a "
              "pause due and sent; not raised by their definition, as cinc_job",
              4.4 < b["ref_gap"] < 4.7 and b["due"] == ["pause"] and b["raised"] is False and same["a301s"] is False,
              f"{b['ref_gap']}")
        delays = {n: r["delay"] for n, r in rec.items() if r["pulse"]}
        check("the delay measured on every record read: 0.20 to 0.24 s on the arterial pressure (built 0.22 s), 0.28 "
              "to 0.32 s on a308s's photoplethysmogram (built 0.30 s); the median of them used on none",
              all(d is not None for d in delays.values()) and 0.28 <= delays["a308s"] <= 0.32
              and all(0.20 <= d <= 0.24 for n, d in delays.items() if n != "a308s")
              and 0.20 <= res["default_delay"] <= 0.24
              and all(r["delay_used"] == r["delay"] for r in rec.values() if r["pulse"]), f"{delays}")
        check("a308s: the arterial pressure missing samples, the photoplethysmogram read, the reason kept; a307s, no "
              "pulse wave: no reference",
              rec["a308s"]["pulse"] == "PLETH" and rec["a308s"]["tried"] == ["ABP: samples missing from 250 s on"]
              and rec["a307s"]["pulse"] is None and rec["a307s"]["tried"] == ["no pulse wave"]
              and rec["a307s"]["event"] is None)
        c, t = rec["b300l"], rec["t301l"]
        check("b300l: 28.6 bpm held 30 s on both, profound due and sent, raised as cinc_job; t301l: 185 bpm held "
              "30 s, sustained due and sent; t300s: 150 bpm for 30 s, raised by their definition, nothing due by "
              "ours, a short record",
              c["due"] == c["sent"] == ["profound_bradycardia", "sustained_bradycardia"] and c["raised"]
              and same["b300l"] is True and c["ref_slow30"] < 30.0 and t["due"] == t["sent"]
              == ["sustained_tachycardia"] and t["ref_fast30"] > 180 and rec["t300s"]["raised"]
              and same["t300s"] is True and rec["t300s"]["due"] == [] and rec["t300s"]["event"],
              f"{c['ref_slow30']}, {t['ref_fast30']}")
        want = ["Alarms run on: 16 (asystole 12, bradycardia 2, tachycardia 2)",
                "  left out, as the evaluations leave them out: 2 (b302s: no true or false label for a rate alarm; "
                "t302s: no signal in the 50 s before the alarm)"]
        asy = lines.index("ASYSTOLE (the Challenge: no QRS for 4 s or more; the app sends: a pause over 3 s, an "
                          "asystole over 6 s)") if "ASYSTOLE (the Challenge: no QRS for 4 s or more; the app sends: " \
                                                   "a pause over 3 s, an asystole over 6 s)" in lines else -1
        part = lines[asy:asy + 9] if asy >= 0 else []
        check("the report: the alarms, the ones left out, the one failed, the pulse wave read and its delay; per type "
              "the true and the false by both definitions, the groups to look at named, whether the reference judges "
              "the type",
              lines[:2] == want and lines[2].startswith("  FAILED, named, the others went on: 1 (a312s: ")
              and lines[3].startswith("The pulse wave read on 15 (ABP 14, PLETH 1), on none of 1; its delay after the "
                                      "QRS measured on 15 (")
              and lines[3].endswith("that median used on 0") and len(part) == 9
              and part[1] == "  true: 7; raised by their definition, as the evaluations count it: 4; no reference: 1"
              and part[2].startswith("    the reference shows the event on 5 of the 6 read (83%; the pass bar 80% or "
                                     "more); the reference does not show it 1 (a303s)")
              and "due, sent below it 1 (a311s); due, not sent 1 (a302s)" in part[3]
              and part[4] == "    the most urgent kind due: asystole 4, pause 1"
              and part[5] == "  false: 5; the app sent on 2; no reference: 0"
              and "the reference shows it 1 (a309s)" in part[6]
              and "sent and due 1 (a304s); sent and not due 1; due and not sent 1 (a310s); neither 1" in part[7]
              and part[8].startswith("  the reference judges this type: yes")
              and lines[-7].startswith("Each alarm to look at (")
              and [ln.split()[0] for ln in lines[-6:]] == ["a302s", "a303s", "a304s", "a309s", "a310s", "a311s"],
              "\n".join(lines))
        pics = res.get("pictures", [])
        check("drawn: the two due and not sent on one page, the two the reference disagrees on on another; written "
              "only to --out; the app's switches as imported",
              [Path(p).name for p in pics] == ["due_not_sent_page_1.png", "not_agreeing_page_1.png"]
              and all(Path(p).stat().st_size > 10000 for p in pics)
              and TB.snapshot("checkpoints/cinc_by_our_rules") == before and TGT.switches() == TG.DEFAULTS
              and GS.GAP_SEARCH is False, f"{pics}")


def main() -> int:
    pulses_case()
    delay_case()
    event_case()
    rules_case()
    outcomes_case()
    script_case()
    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
