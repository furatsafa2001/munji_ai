"""Run 3 of the patient's QRS size (experiments/size05_real_eval.py), on fake records.

    python tests/test_size05_real_eval.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rate_gate_eval as RG  # noqa: E402
import size05_real_eval as E  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def pooled_fake(hr=0.95, real=5, caught=20, false=10, hours=60.0, fam=None):
    return {"hr_ok": int(hr * 1000), "hr_n": 1000, "false": fam or {"brady": false}, "caught": caught,
            "caught_real": real, "eng": 30}


def fake_per(now=None, s05=None, nsrdb_s05=None):
    per = {}
    for k in range(3):
        lab = [{"t": 10.0, "family": "absence", "real": True, "why": "quiet"},
               {"t": 50.0, "family": "absence", "real": False, "why": "noise"}]
        per[f"icentia11k/p{k:05d}_s00"] = {"size_mv": 1.0, "hours": 20.0, "labelled": lab,
                                           "now": now or pooled_fake(), "size05": s05 or pooled_fake(false=6)}
    per["nsrdb/16265"] = {"size_mv": 1.4, "hours": 24.0, "labelled": [], "now": pooled_fake(real=0, false=1),
                          "size05": nsrdb_s05 or pooled_fake(real=0, false=1)}
    return per


def syn(stand=None, pulses_new=None):
    s = {"pulses": {f"{v}|{pm}": [] for v in ("now", "size05") for pm in (1.0, 0.4)},
         "standstill": {f"{v}|{pm}": [] for v in ("now", "size05") for pm in (1.0, 0.4)}}
    if stand:
        s["standstill"]["size05|1.0"] = stand
    if pulses_new:
        s["pulses"]["size05|1.0"] = pulses_new
    return s


def main() -> int:
    print("Which patients\n")
    first = [f"p{i:05d}_s00" for i in range(400)]
    with tempfile.TemporaryDirectory() as tmp:
        run2 = Path(tmp) / "run2.json"
        run2.write_text(json.dumps({"fresh": first[100:160]}))
        E.RUN2_JSON, keep = run2, E.RUN2_JSON
        old = E.used_before(first)
        E.RUN2_JSON = keep
    check("runs 1 and 2 are left out", RG.run1_draw(first) <= old and set(first[100:160]) <= old, f"{len(old)} left out")
    new = RG.fresh_names(first, old, 60, E.NEW_SEED)
    check("60 new patients, none used before", len(new) == 60 and not set(new) & old)

    print("\nReal or not\n")
    x, idx = T.ecg(40.0, [1.2], seed=7)
    a, b = idx[20] - 40, idx[26] + 40
    xq = x.copy()
    xq[a:b] = np.random.default_rng(8).normal(0, 0.01, b - a)
    lab = np.r_[idx[:20], idx[27:]]
    real, why = E.is_real("absence", xq, lab, 1.2)
    check("a quiet gap between visible beats: real", real and why == "quiet", why)
    lost = np.random.default_rng(9).normal(0, 0.03, len(x))                # no beat visible anywhere
    real, why = E.is_real("absence", lost, lab, 1.2)
    check("a quiet gap where the signal shows no beat at all: not real", not real and why == "quiet, beats not visible", why)
    real, why = E.is_real("absence", x, lab, 1.2)
    check("a gap with beats nobody labelled: not real", not real and why == "unlabelled", why)
    xs, idxs = T.ecg(40.0, [1.2], bpm=35.0, seed=10)
    real, why = E.is_real("brady", xs, idxs, 1.2)
    check("a slow rate the labels and the signal support: real", real and why == "labelled", why)
    real, why = E.is_real("brady", xs, idxs[::2], 1.2)
    check("a slow rate from labels that skip visible beats: not real", not real and why == "unlabelled", why)

    print("\nOne record, end to end\n")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        x, idx = T.ecg(600.0, [1.2], seed=11)
        q0, q1 = int(300 * FS), int(308 * FS)
        x[q0:q1] = np.random.default_rng(12).normal(0, 0.01, q1 - q0)       # a real 8 s asystole
        lab = idx[~((idx >= q0) & (idx < q1))]
        lab = lab[~((lab > 450 * FS) & (lab < 456 * FS))]                    # 6 s of beats nobody labelled
        T.write_icentia(raw, "p00001_s00", x, lab)
        ds, name, r, note = E.record_job(("icentia11k", "p00001_s00", raw, None))
        check("a record runs", r is not None, note)
        if r is not None:
            reals = [a for a in r["labelled"] if a["real"]]
            check("the asystole is real, the unlabelled stretch is not",
                  reals and all(290 < a["t"] < 350 for a in reals)
                  and any(not a["real"] and a["why"] == "unlabelled" for a in r["labelled"]),
                  str([(round(a["t"]), a["family"], a["why"]) for a in r["labelled"]]))
            check("both versions catch the real asystole", r["now"]["caught_real"] == r["size05"]["caught_real"]
                  == len(reals), f"{r['now']['caught_real']}, {r['size05']['caught_real']} of {len(reals)}")
            check("no false alert on clean beats", not r["now"]["false"] and not r["size05"]["false"],
                  f"{r['now']['false']}, {r['size05']['false']}")
        try:
            import torch
        except ImportError:
            torch = None
            print("  SKIP  behind a gate model (no torch)")
        if torch is not None:
            from munji_ai.models.quality_gate import build

            torch.save({"state_dict": build().state_dict()}, raw / "gate.pt")
            ds, name, r2, note = E.record_job(("icentia11k", "p00001_s00", raw, raw / "gate.pt"))
            check("behind a gate model, the real asystole still caught (it goes by the electrodes)",
                  r2 is not None and r2["now"]["caught_real"] == len([a for a in r2["labelled"] if a["real"]]) > 0, note)

    print("\nBar S5b\n")
    lines, passed = E.judge(fake_per(), syn(), True)
    check("no harm, fewer false alerts: PASS", passed is True, lines[-1])
    lines, passed = E.judge(fake_per(s05=pooled_fake(real=4, false=6)), syn(), True)
    check("one real alert lost: FAIL", passed is False)
    lines, passed = E.judge(fake_per(s05=pooled_fake(real=5, caught=10, false=6)), syn(), True)
    check("labelled alerts that are not real may be lost: still PASS", passed is True)
    lines, passed = E.judge(fake_per(s05=pooled_fake(false=10)), syn(), True)
    check("no fewer false alerts: FAIL", passed is False)
    lines, passed = E.judge(fake_per(nsrdb_s05=pooled_fake(real=0, false=2)), syn(), True)
    check("NSRDB 0.4 more false alerts per 24 h: FAIL", passed is False)
    lines, passed = E.judge(fake_per(s05=pooled_fake(hr=0.94, false=6)), syn(), True)
    check("rate within EC13 down 1 point: FAIL", passed is False)
    lines, passed = E.judge(fake_per(), syn(stand=[0.3]), True)
    check("standstill read as a rate: FAIL", passed is False)
    lines, passed = E.judge(fake_per(), syn(), False)
    check("a quick look is not judged", passed is None and "not judged" in lines[-1])
    with tempfile.TemporaryDirectory() as tmp:
        check("no gate: refused", E.main(["--gate-ckpt", str(Path(tmp) / "none.pt"), "--out", tmp]) == 1)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
