"""How often the poor-signal notice comes (experiments/poor_signal_eval.py), on fake records.

    python tests/test_poor_signal_eval.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import detector_compare as D  # noqa: E402
import poor_signal_eval as P  # noqa: E402
import size05_real_eval as S5  # noqa: E402
import test_rate_alert_why as T  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
BLK = C.window_samples("quality")
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def snapshot(folder) -> dict:
    """What a real output folder holds: each file and when it last changed (empty when there is none).
    A run of the script in a test must leave it as it was, whatever real runs left there."""
    p = Path(folder)
    return {str(f): f.stat().st_mtime_ns for f in p.rglob("*")} if p.exists() else {}


def blocks(sec, bad=None):
    """The gate's P(usable) per block: 1 everywhere, 0 between bad = (start s, end s)."""
    p = np.ones(int(sec * FS) // BLK)
    if bad:
        p[int(bad[0] * FS) // BLK:int(bad[1] * FS) // BLK] = 0.0
    return p


def main() -> int:
    print("\nOne record\n")
    n = int(600 * FS)
    none = np.zeros(n, bool)
    r = P.notice_run(none, blocks(600), n)
    check("the gate accepts everything: no notice", not r["episodes"] and r["rejected"] == 0 and r["windows"] > 200)
    r = P.notice_run(none, None, n)
    check("no gate: nothing rejected, no notice", not r["episodes"] and r["rejected"] == 0)
    r = P.notice_run(none, blocks(600, (200, 300)), n)
    ep = r["episodes"]
    check("100 s of noise: one episode", len(ep) == 1, str(ep))
    if ep:
        first = min(s + C.RULES_WINDOW_SEC for s in np.arange(0, 560.1, C.RULES_STRIDE_SEC)
                    if np.mean(blocks(600, (200, 300))[int(s * FS) // BLK:int((s + 40) * FS) // BLK]) < 0.6)
        last = max(s + C.RULES_WINDOW_SEC for s in np.arange(0, 560.1, C.RULES_STRIDE_SEC)
                   if np.mean(blocks(600, (200, 300))[int(s * FS) // BLK:int((s + 40) * FS) // BLK]) < 0.6)
        check("it starts at the 9th rejected window and ends 30 s after the last",
              abs(ep[0][0] - (first + 8 * C.RULES_STRIDE_SEC)) < 1e-6 and abs(ep[0][1] - (last + 30.0)) < 1e-6,
              f"{ep[0]}, first rejected {first}, last {last}")
    skip = none.copy()
    skip[int(200 * FS):int(300 * FS)] = True
    r = P.notice_run(skip, blocks(600, (200, 300)), n)
    check("missing samples: not counted as poor signal", not r["episodes"] and r["rejected"] == 0)
    r = P.notice_run(none, blocks(600, (520, 600)), n)
    check("an episode still open at the end is closed there", len(r["episodes"]) == 1
          and r["episodes"][0][1] == 600.0, str(r["episodes"]))

    print("\nEnd to end, pooled\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = tmp / "raw"
        names = ["p00001_s00", "p00002_s00"]
        for k, nme in enumerate(names):
            x, idx = T.ecg(600.0, [1.2], seed=30 + k)
            T.write_icentia(raw, nme, x, idx[(idx < 200 * FS) | (idx >= 300 * FS)])   # 100 s nobody labelled
        keep = P.RG.gate_blocks
        P.RG.gate_blocks = lambda ckpt, sig: blocks(len(sig) / FS, (200, 300))
        try:
            tag, name, r, note = P.record_job(("sel", "icentia11k", names[0], raw, None))
            check("a record runs, and a stretch with no labels counts (the notice does not use labels)",
                  r is not None and len(r["episodes"]) == 1 and r["windows"] > 220, note or str(r and r["windows"]))
            per = {"sel/a": r, "sel/b": {**r, "episodes": []}}
            p = P.pooled(per, "sel")
            check("pooled: notices per 24 h over every hour", p["notices"] == 1 and p["patients_with_notice"] == 1
                  and abs(p["per_24h"] - 24.0 / p["hours"]) < 1e-9, str(p))
            lines = P.lines_of(per)
            check("the lines name the set and the episode lengths",
                  lines[0].startswith("Icentia11k, run 2's patients") and "median" in lines[-1], str(lines))

            print("\nThe script\n")
            out = tmp / "out"
            before = snapshot("checkpoints/poor_signal_eval")
            check("no quality gate: refused", P.main(["--gate-ckpt", str(tmp / "none.pt"), "--out", str(out)]) == 1)
            gate, r2, r3 = tmp / "gate.pt", tmp / "r2.json", tmp / "r3.json"
            gate.write_text("{}")
            man = {f"icentia11k/{m}": {"dataset": "icentia11k", "record": m, "patient": m[:6], "split": "train"}
                   for m in names}
            (tmp / "splits.json").write_text(json.dumps(man))
            r2.write_text(json.dumps({"fresh": names[:1]}))
            r3.write_text(json.dumps({"new": names[1:]}))
            kept = S5.RUN2_JSON, D.RUN3_JSON, D.SEL_FROM, D.CONF_FROM
            S5.RUN2_JSON, D.RUN3_JSON = r2, r3
            D.SEL_FROM, D.CONF_FROM = (r2, "fresh", 60), (r3, "new", 60)
            try:
                rc = P.main(["--gate-ckpt", str(gate), "--splits-file", str(tmp / "splits.json"), "--raw", str(raw),
                             "--workers", "1", "--out", str(out)])
            finally:
                S5.RUN2_JSON, D.RUN3_JSON, D.SEL_FROM, D.CONF_FROM = kept
            res = json.loads((out / P.OUT_FILE).read_text()) if (out / P.OUT_FILE).exists() else {}
            check("a small run: both records, written only to --out",
                  rc == 0 and set(res.get("records", {})) == {"sel/p00001_s00", "conf/p00002_s00"}
                  and snapshot("checkpoints/poor_signal_eval") == before, f"rc {rc}, notes {res.get('notes')}")
        finally:
            P.RG.gate_blocks = keep

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
