"""munji_ai/export/app_golden_v2.py: the cases' Bluetooth, the answers through PhoneRun with the stand-in models of
tests/test_app_reference.py, the decision layer's calls replayed, the checkers, and main end to end.

    python tests/test_app_golden_v2.py

Expected (written 16 December 2026, before the first run)
    bluetooth   no gap: one run of arrivals, every packet, the sequence from 63661 one more each packet, a status
                every 2 s; event_list gives the packets back in order at (k + 1) x 8 / 250 s. One packet lost: two
                runs, one packet fewer, the sequence still counting it. A lead off 100 to 135 s: no packet in it, the
                sequence after it the last + 1, the status 0 in it, the lead off at 100 s and on at 105 s, the timer
                in it. A restart: the sequence from 0 after it.
    answers     the six gap cases as module docstring V4 says, with the stand-ins; every case's calls replayed give
                every alert back (V5); a case compared with itself: same
    compare     the gaps changed: DIFFERS; a check_patch's cause changed: look; check_v2 on itself: ok;
                check_decision on itself: ok, one call's alerts changed: not ok
    no gap      synthetic/svt as events: version 1's run (alerts with t and `at`, calls)
    main        on stand-ins, gap/link_down and synthetic/clean: both files written, strict JSON; --check of its own
                answers 0; --check-decision of its own 0; no absolute path in the module
Result (16 December 2026, Linux): as expected, 23 of 23 checks. Sizes with the stand-ins: the 13 synthetic and 6
gap cases 6.2 MB, their decision layer's calls 1.1 MB (ours); the 7 real cases add about 2.4 MB (ours, from 0.34 MB
a 300 s case).
"""

import base64
import contextlib
import copy
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai.export import app_golden_v2 as V  # noqa: E402
from munji_ai.inference import app_reference as AR  # noqa: E402
from munji_ai.inference import ble_packets as BLE  # noqa: E402

spec = importlib.util.spec_from_file_location("test_app_reference", ROOT / "tests" / "test_app_reference.py")
T = importlib.util.module_from_spec(spec)
sys.modules["test_app_reference"] = T
spec.loader.exec_module(T)

FS = AR.FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def seqs(bt) -> np.ndarray:
    return BLE.unpack(bt["packets"])[0]


def main() -> int:
    cases, _ = V.cases_v2(Path("none"), Path("none"), {"synthetic", "gap"})
    by = {c["name"]: c for c in cases}
    clean = by["synthetic/clean"]["raw"]
    n = clean.size // BLE.SAMPLES

    print("bluetooth")
    bt = V.bluetooth(clean)
    s = seqs(bt)
    check("no gap: one run, every packet, the sequence one more each", bt["arrivals"] == [[0, n, BLE.SAMPLES / FS]]
          and s.size == n and s[0] == 63661 and np.all(np.diff(s) % BLE.SEQUENCE_MOD == 1), str(bt["arrivals"][:2]))
    check("a status every 2 s", sum(e[1] == "status" for e in bt["events"]) == 1 + int(n * BLE.SAMPLES / FS / 2))
    ev = V.event_list(bt["packets"], bt["arrivals"], bt["events"])
    pk = [e for e in ev if e[1] == "packet"]
    check("event_list: the packets in order at (k + 1) x 8 / 250 s", len(pk) == n and all(
        abs(t - (k + 1) * BLE.SAMPLES / FS) < 1e-9 for k, (t, _, _) in enumerate(pk))
        and pk[5][2] == bt["packets"][5 * 18:6 * 18])
    bt = V.bluetooth(clean, V.GAPS["packet_lost"])
    s = seqs(bt)
    check("one packet lost: two runs, one fewer, the sequence counting it", len(bt["arrivals"]) == 2
          and s.size == n - 1 and int(np.max(np.diff(s) % BLE.SEQUENCE_MOD)) == 2, str(bt["arrivals"]))
    bt = V.bluetooth(clean, V.GAPS["lead_off"])
    ev = V.event_list(bt["packets"], bt["arrivals"], bt["events"])
    pk = [(t, int(BLE.unpack(v)[0][0])) for t, k, v in ev if k == "packet"]
    inside = [t for t, _ in pk if 100.0 < t <= 135.0]
    after = next(i for i, (t, _) in enumerate(pk) if t > 135.0)
    status = [v for t, k, v in ev if k == "status" and 100.0 < t <= 135.0]
    leads = [(t, v) for t, k, v in ev if k == "lead"]
    clocks = [t for t, k, _ in ev if k == "clock"]
    check("a lead off: no packet in it, then the last number + 1", not inside
          and (pk[after][1] - pk[after - 1][1]) % BLE.SEQUENCE_MOD == 1, str(pk[after - 1:after + 1]))
    check("the status 0 in it; the lead off at 100 s, on at 105 s; the timer in it", status and set(status) == {0}
          and leads == [(0.0, 0), (100.0, V.LEAD_OFF), (105.0, 0)] and any(100 < t < 135 for t in clocks),
          f"{set(status)}, {leads}")
    bt = V.bluetooth(clean, V.GAPS["restart"])
    s = seqs(bt)
    k = int(np.argmax(np.diff(s.astype(np.int64)) < 0)) + 1
    check("a restart: the sequence from 0 after it", s[k] == 0, str(s[k - 1:k + 2]))

    print("answers")
    got = {}
    for name in ["synthetic/clean", "synthetic/svt", "synthetic/lead_off"] + [f"gap/{g}" for g in V.GAPS]:
        c = by[name]
        exp, calls, _ = V.answers_v2(c, T.oracle(c["case"]))
        got[name] = (json.loads(json.dumps(V.G.plain(exp), allow_nan=False)), calls)
    clean_kinds = {r[1] for r in got["synthetic/clean"][0]["alerts"]}
    for g, (causes, meas) in V.EXPECT_GAPS.items():
        e = got[f"gap/{g}"][0]
        cp = [a[8] for a in e["alerts"] if a[1] == "check_patch"]
        new = {a[1] for a in e["alerts"] if a[3] != "device"} - clean_kinds
        check(f"gap/{g}: check_patch {causes if causes is not None else 'any'}, {meas} measurement(s), "
              "no new cardiac alert", (causes is None or cp == causes) and len(e["decoded"]["measurements"]) == meas
              and not new, f"{cp}, {e['decoded']['measurements']}, {sorted(new)}")
    bad = {k: len(V.replay(calls)) for k, (_, calls) in got.items()}
    check("every case's calls replayed give every alert back", not any(bad.values()), str(bad))
    e = got["gap/link_down"][0]
    check("a case compared with itself: same", V.compare_v2(e, copy.deepcopy(e))["verdict"] == "same")

    print("compare")
    g = copy.deepcopy(e)
    g["decoded"]["gaps"][0][1] += 8
    check("the gaps changed: DIFFERS", V.compare_v2(e, g)["verdict"] == "DIFFERS")
    g = copy.deepcopy(e)
    k = next(i for i, a in enumerate(g["alerts"]) if a[1] == "check_patch")
    g["alerts"][k][8] = "patch"
    r = V.compare_v2(e, g)
    check("a check_patch's cause changed: look", r["verdict"] == "look", str(r["decisions"]))
    golden = {"cases": [{"name": k, "expected": v[0]} for k, v in got.items()]}
    lines, good = V.check_v2(golden, {"cases": {k: v[0] for k, v in got.items()}})
    check("check_v2 on itself: ok", good, "; ".join(lines[:3]))
    gdl = {"cases": [{"name": k, "calls": v[1]} for k, v in got.items()]}
    port = {"cases": {k: [c[3] for c in v[1]] for k, v in got.items()}}
    lines, good = V.check_decision(gdl, port)
    check("check_decision on itself: ok", good, "; ".join(lines[:3]))
    port2 = copy.deepcopy(port)
    i = next(j for j, rows in enumerate(port2["cases"]["gap/link_down"]) if rows)
    port2["cases"]["gap/link_down"][i] = []
    lines, good = V.check_decision(gdl, port2)
    check("one call's alerts changed: not ok", not good and any("DIFFERS" in x for x in lines))

    print("no gap")
    c = by["synthetic/svt"]
    counts, _ = BLE.to_counts(c["raw"])
    m = counts.size // BLE.SAMPLES * BLE.SAMPLES
    r1 = AR.run(BLE.to_mv(counts[:m]), T.oracle(c["case"]), lead_off=False, chunk=V.G.CHUNK)
    e = got["synthetic/svt"][0]
    same = [(round(a.t, 6), a.kind, round(a.at, 6)) for a in r1.alerts] == [
        (round(a[0], 6), a[1], round(a[4], 6)) for a in e["alerts"]] and [list(x) for x in r1.calls] == [
        x[:2] for x in e["calls"]]
    check("synthetic/svt as events: version 1's run", same)

    print("main")
    tmp = Path(tempfile.mkdtemp())
    stand_in = T.oracle(by["synthetic/clean"]["case"])
    real_load = AR.load_models
    AR.load_models = lambda *a, **k: stand_in
    try:
        out, out_dl = tmp / "v2.json", tmp / "dl.json"
        with contextlib.redirect_stdout(io.StringIO()):
            code = V.main(["--only", "gap/link_down", "synthetic/clean", "--out", str(out), "--out-dl", str(out_dl)])
        strict = []
        doc = json.loads(out.read_text(), parse_constant=lambda x: strict.append(x))
        dl = json.loads(out_dl.read_text(), parse_constant=lambda x: strict.append(x))
    finally:
        AR.load_models = real_load
    check("both files written, strict JSON", code == 0 and not strict and len(doc["cases"]) == 2
          and len(dl["cases"]) == 2, f"exit {code}")
    data = base64.b64decode(doc["cases"][0]["input"]["packets_b64"])
    check("its packets read back", len(data) % 18 == 0 and len(data) // 18 == sum(
        a[1] for a in doc["cases"][0]["input"]["arrivals"]))
    port = tmp / "port.json"
    port.write_text(json.dumps({"cases": {x["name"]: x["expected"] for x in doc["cases"]}}))
    port_dl = tmp / "port_dl.json"
    port_dl.write_text(json.dumps({"cases": {x["name"]: [c[3] for c in x["calls"]] for x in dl["cases"]}}))
    with contextlib.redirect_stdout(io.StringIO()):
        c1 = V.main(["--check", str(port), "--golden", str(out)])
        c2 = V.main(["--check-decision", str(port_dl), "--golden-dl", str(out_dl)])
    check("--check and --check-decision of its own answers: 0, 0", (c1, c2) == (0, 0), f"{c1}, {c2}")
    text = (ROOT / "munji_ai" / "export" / "app_golden_v2.py").read_text()
    check("no absolute path in the module", not any(p in text for p in ("/Users/", "/home/", "/tmp/", "C:\\")))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
