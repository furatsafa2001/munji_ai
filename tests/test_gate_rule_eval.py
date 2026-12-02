"""The gate's rule for a rate window (experiments/gate_rule_eval.py), on fake records.

    python tests/test_gate_rule_eval.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gate_rule_eval as E  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
BLK = C.window_samples("quality")
WIN = int(C.RULES_WINDOW_SEC * FS)
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def with_artifacts(sec=600.0, every=60.0, seed=4):
    """Beats of 1.2 mV with a 2 s burst of 8 mV every minute; P(usable) 0.1 in the burst's 5 s block."""
    x, idx = T.ecg(sec, [1.2], seed=seed)
    rng = np.random.default_rng(seed)
    p5 = np.ones(len(x) // BLK)
    for t0 in np.arange(30.0, sec - 10.0, every):
        a = int(t0 * FS)
        x[a:a + 2 * FS] += 8.0 * np.sin(2 * np.pi * 6.0 * np.arange(2 * FS) / FS) + rng.normal(0, 1.0, 2 * FS)
        p5[a // BLK] = 0.1
    return x, idx, p5


def poisoned_engine():
    """The engine, made to read 35 bpm in any window holding a burst, as the detector does on Icentia11k when an
    artifact sets its thresholds (rate_alert_why's pictures). The rule is what is tested here, not the detector."""
    from munji_ai.rules import rate_engine as R

    real = R.analyse
    slow, _ = T.ecg(C.RULES_WINDOW_SEC, [1.2], bpm=35.0, seed=9)

    def fake(x, fs=FS, ref_amp_mv=None):
        return real(slow if np.max(np.abs(x)) > 5.0 else x, fs, ref_amp_mv)

    return R, real, fake


def main() -> int:
    print("The two rules\n")
    p5 = np.ones(16)
    p5[3] = 0.1
    u = E.usable(p5, 0, WIN)
    check("one bad block of eight: the mean passes it, every-block does not", u == {"mean": True, "every": False}, str(u))
    check("all clean: both pass", E.usable(np.ones(16), 0, WIN) == {"mean": True, "every": True})
    p5[:8] = 0.3
    check("mostly bad: neither passes", E.usable(p5, 0, WIN) == {"mean": False, "every": False})
    check("no blocks: neither passes", E.usable(np.ones(2), 10 * WIN, WIN) == {"mean": False, "every": False})
    p5 = np.ones(16)
    p5[8] = 0.1
    half = BLK // 2
    check("a bad block the window only half covers, at its end: every-block sees it",
          E.usable(p5, half, WIN) == {"mean": True, "every": False}, str(E.usable(p5, half, WIN)))

    print("\nA record with bursts of artifact\n")
    x, idx, p5 = with_artifacts()
    skip = np.zeros(len(x), bool)
    R, real, fake = poisoned_engine()
    R.analyse = fake
    try:
        rr = E.run_rules(x, idx, skip, p5)
    finally:
        R.analyse = real
    s = E.score(rr, x, idx, 1.2)
    fm, fe = sum(s["mean"]["false"].values()), sum(s["every"]["false"].values())
    check("the mean rule lets the bursts make false rate alerts", fm > 0, str(s["mean"]["false"]))
    check("every-block holds them back", fe < fm and not s["every"]["false"].get("brady") and not
          s["every"]["false"].get("tachy"), str(s["every"]["false"]))
    check("the mean rule's false rate alerts all had a bad block in their window",
          sum(v for k, v in s["mean"]["false_bad"].items() if k != "absence")
          == sum(v for k, v in s["mean"]["false"].items() if k != "absence"), str(s["mean"]["false_bad"]))
    check("windows held back: none by the mean, some by every-block", s["mean"]["held"] == 0 < s["every"]["held"]
          < s["windows"], f"{s['every']['held']} of {s['windows']}")
    check("no labelled alert on clean labels", s["ref"] == 0)

    print("\nA real pause stays an alert under both rules\n")
    x2, idx2 = T.ecg(300.0, [1.2], seed=5)
    a, b = int(150 * FS), int(158 * FS)
    x2[a:b] = np.random.default_rng(6).normal(0, 0.01, b - a)
    lab = idx2[~((idx2 >= a) & (idx2 < b))]
    p5b = np.ones(len(x2) // BLK)
    p5b[a // BLK:b // BLK] = 0.2                           # the gate may call a flat stretch unusable
    rr2 = E.run_rules(x2, lab, np.zeros(len(x2), bool), p5b)
    s2 = E.score(rr2, x2, lab, 1.2)
    check("a quiet labelled gap counts as real", s2["real"] >= 1 and s2["ref"] >= 1, f"{s2['real']} of {s2['ref']}")
    check("caught under both rules (pause and asystole go by the electrodes)",
          s2["mean"]["caught_real"] == s2["every"]["caught_real"] == s2["real"],
          f"{s2['mean']['caught_real']}, {s2['every']['caught_real']} of {s2['real']}")

    print("\nThe report and the run\n")
    per = {"icentia11k/p00001_s00": {"size_mv": 1.2, **s}, "nsrdb/16265": {"size_mv": 1.4, **s2}}
    lines = E.report(per)
    check("a block per dataset, false alerts per 24 h before and after",
          lines[0].startswith("icentia11k: 1 records") and any("nsrdb: 1 records" in ln for ln in lines)
          and "->" in lines[1], "\n".join(lines))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        check("no gate: refused", E.main(["--gate-ckpt", str(tmp / "none.pt")]) == 1)
        (tmp / "gate.pt").write_text("x")
        check("no results of run 2: refused", E.main(["--gate-ckpt", str(tmp / "gate.pt"),
                                                       "--results", str(tmp / "none.json")]) == 1)
        try:
            import torch
        except ImportError:
            torch = None
            print("  SKIP  one record behind a gate model (no torch)")
        if torch is not None:
            from munji_ai.models.quality_gate import build

            T.write_icentia(tmp / "raw", "p00002_s00", x, idx)
            torch.save({"state_dict": build().state_dict()}, tmp / "gate.pt")
            ds, name, r, note = E.record_job(("icentia11k", "p00002_s00", tmp / "raw", tmp / "gate.pt"))
            check("one record end to end, behind a gate model", r is not None and {"mean", "every"} <= set(r), note)
            (tmp / "res.json").write_text(json.dumps({"fresh": ["p00002_s00"]}))
            rc = E.main(["--raw", str(tmp / "raw"), "--gate-ckpt", str(tmp / "gate.pt"), "--results",
                         str(tmp / "res.json"), "--nsrdb", "0", "--workers", "1", "--out", str(tmp / "out")])
            check("the whole run on one record, results where asked", rc == 0
                  and (tmp / "out" / "gate_rule_eval.json").exists())

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
