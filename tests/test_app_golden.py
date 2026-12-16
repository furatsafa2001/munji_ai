"""munji_ai/export/app_golden.py and munji_ai/inference/ble_packets.py: the patch's packets made and read back, a
case as packets (whole packets, the sequence wrapping, the lead status per packet), two synthetic cases through
the stand-in models of tests/test_app_reference.py, the chunk check, the checker on a copy and on a planted
difference at each kind of stage with its exemptions, the choice of the real CinC cases on made-up records, main
end to end on stand-in models, and main's refusals (no data, no trained models).

    python tests/test_app_golden.py

Expected (written 15 December 2026, before the first run; the packet parts added the same day, before their run)
    packets     18 bytes a packet; counts and sequence numbers come back from the bytes exactly, the sequence
                wrapping from 65535 to 0; the first packet's bytes little-endian; mV to counts within half a count;
                +-60 mV counted as clipped and held at the limits; counts that are not whole packets refused
    case        lead_off (off 120 to 150 s): off from packet 3750 to 4688 (the packet holding 150 s is off too);
                the sequence starts at 63661 and wraps after 60 s; a case with no lead status: leads on; svt (330 s):
                4 samples left out
    lead runs   come back to the same flags; none stays none
    answers     the synthetic small and asystole cases through the stand-ins: every stage there, the decoded
                stage with every sample; small_signal at 40 s and an asystole alert; pushed 37 at a time: "same"
    compare     a copy: same; a decoded sample off by one count, one sample fewer, a filter sample off by 2e-6 mV or
                a gate block by 2e-4: DIFFERS; a stage missing: DIFFERS; a beat window's beats, an alert's time or a
                call changed: look; a usable flipped where the window's mean is within 1e-3 of its line, or beats
                changed where the margin is under 1e-3: same within the tolerances
    check       every case of the port the same: ok; a case missing from the port: not ok
    stages      (added 15 December 2026, before its run) a port with the decoded stage only: --stages decoded ok,
                the first line PARTIAL, 1 of 14, the other 13 not checked; without --stages not ok (missing);
                a decoded sample off by one count with --stages decoded: DIFFERS; a later stage changed and not
                named: same; every stage named: as without --stages; an unknown or no stage refused; main with
                --stages decoded on that port: 0 and PARTIAL in its output, without it: 1; argparse refuses a name
                not among the stages
    NaN         (added after the first run) plain() writes a NaN as None; a report holding a NaN compares as the
                same with itself and with null, a number in its place differs; main's file is strict JSON
    not known   (added 16 December 2026, before the fix was run) the case as the file holds it (strict JSON, read
                back): null or NaN in the port where it has a number, at one decoded sample (null, NaN), every
                decoded sample (NaN), a filter sample (null, NaN), a gate block (null, NaN), a rate window's t,
                an alert's t (null, NaN) and `at`: DIFFERS each, none crashing; a number in the port where it
                has null (a filter sample): DIFFERS; null on both sides (a filter sample, a gate block): same;
                --check on a port with a null filter sample: 1
    cinc_case   among made-up records: the first true asystole in name order with no sample missing (one with a
                missing sample passed over), a false asystole as false, none for a kind with no record
    main        on stand-in models, synthetic/small: the file holds the input's description and the case's packets,
                which read back to its decoded samples; --check of its own answers: 0; no checkpoints: 1; --check
                with no files: 1; neither module holds an absolute path
"""

import base64
import contextlib
import copy
import io
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.export import app_golden as G  # noqa: E402
from munji_ai.inference import app_reference as AR  # noqa: E402
from munji_ai.inference import ble_packets as BLE  # noqa: E402

spec = importlib.util.spec_from_file_location("test_app_reference", ROOT / "tests" / "test_app_reference.py")
T = importlib.util.module_from_spec(spec)
sys.modules["test_app_reference"] = T
spec.loader.exec_module(T)

FS = C.TARGET_FS
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def cinc_record(folder: Path, name: str, kind: str, label: str, nan: bool = False) -> None:
    import wfdb

    t = np.arange(G.REAL_SEC * FS) / FS
    x = (0.5 * np.sin(2 * np.pi * 1.2 * t))[:, None]
    if nan:
        x[1000:1010, 0] = np.nan
    wfdb.wrsamp(name, fs=FS, units=["mV"], sig_name=["II"], p_signal=x, fmt=["16"], comments=[kind, label],
                write_dir=str(folder))


def refused(f) -> bool:
    try:
        f()
    except ValueError:
        return True
    return False


def main() -> int:
    rng = np.random.default_rng(0)

    print("packets")
    counts = rng.integers(-32768, 32768, BLE.SAMPLES * 300).astype(np.int16)
    data = BLE.pack(counts, 65530)
    seq, back = BLE.unpack(data)
    check("18 bytes a packet", BLE.PACKET.itemsize == 18 and len(data) == 18 * 300)
    check("counts come back exactly", np.array_equal(back, counts))
    check("the sequence wraps from 65535 to 0", seq[:8].tolist() == [65530, 65531, 65532, 65533, 65534, 65535, 0, 1],
          str(seq[:8].tolist()))
    first = (65530).to_bytes(2, "little") + b"".join(int(v).to_bytes(2, "little", signed=True) for v in counts[:8])
    check("the first packet's bytes little-endian", data[:18] == first)
    mv = rng.normal(0, 2, 5000)
    c, clipped = BLE.to_counts(mv)
    err = np.max(np.abs(BLE.to_mv(c) - mv))
    check("mV to counts within half a count", clipped == 0 and err <= BLE.MV_PER_COUNT / 2 * (1 + 1e-9), f"{err:.2e}")
    c2, clipped2 = BLE.to_counts([60.0, -60.0, 1.0])
    check("+-60 mV counted as clipped, held at the limits", clipped2 == 2 and c2[:2].tolist() == [32767, -32768])
    check("not whole packets: refused", refused(lambda: BLE.pack(np.zeros(9, np.int16)))
          and refused(lambda: BLE.unpack(b"\0" * 17)))

    print("case")
    syn = {c["name"]: c for c in G.synthetic_cases()}
    pk = G.packets(syn["synthetic/lead_off"])
    runs = G.lead_runs(pk["lead_packets"])["off"]
    check("lead_off: off from packet 3750 to 4688", runs == [[3750, 4688]], str(runs))
    check("per sample, the packet's status", np.array_equal(pk["lead"], np.repeat(pk["lead_packets"], BLE.SAMPLES)))
    seq, cnt = BLE.unpack(pk["bytes"])
    wrap = int(np.flatnonzero(np.diff(seq) < 0)[0]) + 1
    check("the sequence starts at 63661 and wraps after 60 s", seq[0] == G.SEQUENCE_START == 63661
          and wrap * BLE.SAMPLES == 60 * FS, f"{seq[0]}, {wrap} packets")
    check("the samples are the packets' samples", np.array_equal(pk["mv"], BLE.to_mv(cnt)))
    svt = G.packets({**syn["synthetic/svt"], "lead_off": None})
    check("no lead status: leads on", svt["lead_packets"].size and not svt["lead_packets"].any())
    check("svt: 4 samples left out", svt["left_out"] == 4 and svt["mv"].size == 330 * FS - 4, str(svt["left_out"]))

    print("lead runs")
    flags = np.zeros(500, bool)
    flags[10:20] = flags[300:450] = True
    lr = G.lead_runs(flags)
    same = np.array_equal(G.lead_flags(lr, 500), flags)
    check("lead runs round trip", lr == {"off": [[10, 20], [300, 450]]} and same, str(lr))
    check("none stays none", G.lead_runs(None) is None and G.lead_flags(None, 10) is None)

    print("answers")
    cases = [c for c in G.synthetic_cases() if c["name"] in ("synthetic/small", "synthetic/asystole")]
    body, lines = G.make(cases, lambda c: T.oracle(c["case"]))
    print("\n".join(lines))
    exp = {c["name"]: c["expected"] for c in body["cases"]}
    check("every stage there", all(set(G.STAGES) <= set(e) for e in exp.values()))
    check("the decoded stage with every sample", all(
        x["expected"]["decoded"]["samples"] == x["packets"] * BLE.SAMPLES == round(x["seconds"] * FS)
        for x in body["cases"]))
    small = [a[1] for a in exp["synthetic/small"]["alerts"]]
    check("small: small_signal at 40 s", any(a[1] == "small_signal" and abs(a[0] - 40.0) < 1e-6
                                             for a in exp["synthetic/small"]["alerts"]), str(small))
    check("asystole: an asystole alert", any(a[1] == "asystole" for a in exp["synthetic/asystole"]["alerts"]),
          str([a[1] for a in exp["synthetic/asystole"]["alerts"]]))
    check("pushed 37 at a time: same", body["checks"]["chunks_37"] == {c["name"]: "same" for c in cases},
          str(body["checks"]["chunks_37"]))
    passed = G.judged_synthetic(cases, body)
    check("step 2's judge passes both", passed == {"synthetic/small": True, "synthetic/asystole": True}, str(passed))

    print("compare")
    e = exp["synthetic/asystole"]
    check("a copy: same", G.compare(e, copy.deepcopy(e))["verdict"] == "same")

    def planted(change) -> dict:
        g = copy.deepcopy(e)
        change(g)
        return G.compare(e, g)

    r = planted(lambda g: g["decoded"]["mv"].__setitem__(10, g["decoded"]["mv"][10] + BLE.MV_PER_COUNT))
    check("a decoded sample off by one count: DIFFERS", r["verdict"] == "DIFFERS", str(r["values"]))
    r = planted(lambda g: g["decoded"].__setitem__("samples", g["decoded"]["samples"] - 1))
    check("one sample fewer: DIFFERS", r["verdict"] == "DIFFERS", str(r["values"]))
    r = planted(lambda g: g["filter"].__setitem__(10, g["filter"][10] + 2e-6))
    check("a filter sample off by 2e-6 mV: DIFFERS", r["verdict"] == "DIFFERS", str(r["values"]))
    r = planted(lambda g: g["gate"][3].__setitem__(1, g["gate"][3][1] + 2e-4))
    check("a gate block off by 2e-4: DIFFERS", r["verdict"] == "DIFFERS", str(r["values"]))
    r = planted(lambda g: g.pop("report"))
    check("a stage missing: DIFFERS", r["verdict"] == "DIFFERS", str(r["values"]))
    k = next(i for i, w in enumerate(e["beat"]) if w["usable"] and w["beats"])
    r = planted(lambda g: g["beat"][k].__setitem__("beats", g["beat"][k]["beats"][1:]))
    check("a beat window's beats changed: look", r["verdict"] == "look", str(r["decisions"]))
    r = planted(lambda g: g["alerts"][0].__setitem__(0, g["alerts"][0][0] + 2.5))
    check("an alert's time changed: look", r["verdict"] == "look", str(r["decisions"]))
    r = planted(lambda g: g["calls"].pop(5))
    check("a call missing: look", r["verdict"] == "look", str(r["decisions"]))
    near = copy.deepcopy(e)
    near["beat"][k]["mean"] = G.LINES["beat"] + 5e-4
    g = copy.deepcopy(near)
    g["beat"][k]["usable"] = not g["beat"][k]["usable"]
    r = G.compare(near, g)
    check("usable flipped near the line: same within the tolerances", r["verdict"] == "same within the tolerances"
          and r["exempt"]["near the line"] == 1, str(r))
    tie = copy.deepcopy(e)
    tie["beat"][k]["margin"] = 5e-4
    g = copy.deepcopy(tie)
    g["beat"][k]["beats"] = g["beat"][k]["beats"][1:]
    r = G.compare(tie, g)
    check("beats changed near a tie: same within the tolerances", r["verdict"] == "same within the tolerances"
          and r["exempt"]["near a tie"] == 1, str(r))

    print("check")
    golden = {"cases": body["cases"]}
    lines, good = G.check(golden, {"cases": copy.deepcopy(exp)})
    check("every case the same: ok", good, "; ".join(lines))
    lines, good = G.check(golden, {"cases": {"synthetic/small": exp["synthetic/small"]}})
    check("a case missing from the port: not ok", not good and any("not in the port" in x for x in lines))

    print("stages")
    only_decoded = {n: {"decoded": copy.deepcopy(x["decoded"])} for n, x in exp.items()}
    lines, good = G.check(golden, {"cases": only_decoded}, ["decoded"])
    check("decoded only, --stages decoded: ok, PARTIAL 1 of 14, 13 not checked",
          good and lines[0].startswith(f"PARTIAL: 1 of {len(G.STAGES)} stages checked (decoded)")
          and len(G.STAGES) == 14 and all(s in lines[0] for s in G.STAGES[1:]), lines[0])
    lines, good = G.check(golden, {"cases": only_decoded})
    check("decoded only, without --stages: not ok (missing)", not good and any("missing" in x for x in lines))
    r = G.compare(e, {"decoded": copy.deepcopy(e["decoded"])}, ["decoded"])
    check("compare: decoded only, same; 13 not checked", r["verdict"] == "same" and len(r["not_checked"]) == 13,
          str(r))
    bad = copy.deepcopy(e["decoded"])
    bad["mv"][10] += BLE.MV_PER_COUNT
    r = G.compare(e, {"decoded": bad}, ["decoded"])
    check("a decoded sample off by one count, --stages decoded: DIFFERS", r["verdict"] == "DIFFERS", str(r["values"]))
    later = copy.deepcopy(e)
    later["alerts"][0][0] += 2.5
    later["gate"][3][1] += 2e-4
    r = G.compare(e, later, ["decoded", "filter"])
    check("a later stage changed and not named: same", r["verdict"] == "same", str(r))
    r_all, r_none = G.compare(e, later, G.STAGES), G.compare(e, later)
    check("every stage named: as without --stages", r_all == r_none and r_all["verdict"] == "DIFFERS"
          and r_all["not_checked"] == [], str(r_all["verdict"]))
    check("an unknown stage refused", refused(lambda: G.check(golden, {"cases": only_decoded}, ["decode"])))
    check("no stage refused", refused(lambda: G.check(golden, {"cases": only_decoded}, [])))

    print("NaN")
    written = G.plain({"x": [float("nan"), np.float32("nan"), 1.5]})
    check("plain() writes a NaN as None", written == {"x": [None, None, 1.5]}, str(written))
    with_nan = copy.deepcopy(e)
    with_nan["report"]["probe"] = {"rate_before": float("nan")}
    r1 = G.compare(with_nan, copy.deepcopy(with_nan))["verdict"]
    as_null = copy.deepcopy(with_nan)
    as_null["report"]["probe"]["rate_before"] = None
    r2 = G.compare(with_nan, as_null)["verdict"]
    as_number = copy.deepcopy(with_nan)
    as_number["report"]["probe"]["rate_before"] = 150.0
    r3 = G.compare(with_nan, as_number)["verdict"]
    check("a NaN in the report: same with itself and with null, look with a number", (r1, r2, r3) == (
        "same", "same", "look"), str((r1, r2, r3)))

    print("not known")
    ef = json.loads(json.dumps(G.plain(e), allow_nan=False))      # the case as the file holds it
    nan = float("nan")
    plants = {
        "a decoded sample null": lambda g: g["decoded"]["mv"].__setitem__(10, None),
        "a decoded sample NaN": lambda g: g["decoded"]["mv"].__setitem__(10, nan),
        "every decoded sample NaN": lambda g: g["decoded"].__setitem__("mv", [nan] * len(g["decoded"]["mv"])),
        "a filter sample null": lambda g: g["filter"].__setitem__(10, None),
        "a filter sample NaN": lambda g: g["filter"].__setitem__(10, nan),
        "a gate block null": lambda g: g["gate"][3].__setitem__(1, None),
        "a gate block NaN": lambda g: g["gate"][3].__setitem__(1, nan),
        "a rate window's t NaN": lambda g: g["rate"][2].__setitem__("t", nan),
        "an alert's t null": lambda g: g["alerts"][0].__setitem__(0, None),
        "an alert's t NaN": lambda g: g["alerts"][0].__setitem__(0, nan),
        "an alert's at NaN": lambda g: g["alerts"][0].__setitem__(4, nan),
    }
    got = {}
    for name, change in plants.items():
        g = copy.deepcopy(ef)
        change(g)
        try:
            got[name] = G.compare(ef, g)["verdict"]
        except Exception as x:                                     # a crash is a finding here
            got[name] = f"crash: {type(x).__name__}"
    check("null or NaN where the reference has a number: DIFFERS each, none crashing",
          all(v == "DIFFERS" for v in got.values()), "; ".join(f"{k}: {v}" for k, v in got.items() if v != "DIFFERS"))
    eg = copy.deepcopy(ef)
    eg["filter"][10] = None
    eg["gate"][3][1] = None
    r_num = G.compare(eg, copy.deepcopy(ef))
    r_null = G.compare(eg, copy.deepcopy(eg))
    check("a number where the reference has null: DIFFERS", r_num["verdict"] == "DIFFERS", str(r_num["values"]))
    check("null on both sides (a filter sample, a gate block): same", r_null["verdict"] == "same", str(r_null))
    holed_f = copy.deepcopy(ef)
    holed_f["filter"][10] = None
    said = G.compare(ef, holed_f)["values"]
    named = any("filter: null at sample 500, expected" in v for v in said)
    check("the line names what came and what was expected", named, str(said))

    print("cinc_case")
    tmp = Path(tempfile.mkdtemp())
    (tmp / "training").mkdir()
    cinc_record(tmp / "training", "a100s", "Asystole", "True alarm", nan=True)
    cinc_record(tmp / "training", "a101l", "Asystole", "True alarm")
    cinc_record(tmp / "training", "a102s", "Asystole", "False alarm")
    t1 = G.cinc_case(tmp, "asystole", True)
    f1 = G.cinc_case(tmp, "asystole", False)
    check("the first true asystole with no sample missing: a101l", t1 is not None and t1["name"] == "cinc/a101l"
          and t1["raw"].size == G.REAL_SEC * FS, None if t1 is None else t1["name"])
    check("a false asystole found as false: a102s", f1 is not None and f1["name"] == "cinc/a102s")
    check("no bradycardia record: none", G.cinc_case(tmp, "bradycardia", True) is None)

    print("main")
    stand_in = T.oracle(syn["synthetic/small"]["case"])
    real_load = AR.load_models
    AR.load_models = lambda *a, **k: stand_in
    strict = []
    try:
        out = tmp / "golden.json"
        code = G.main(["--only", "synthetic/small", "--tflite", "--out", str(out)])
        doc = json.loads(out.read_text(), parse_constant=lambda c: strict.append(c))
    finally:
        AR.load_models = real_load
    case = doc["cases"][0]
    seq, cnt = BLE.unpack(base64.b64decode(case["packets_b64"]))
    dec = BLE.to_mv(cnt)
    check("the file: made, with the input described", code == 0 and doc["input"]["packet_bytes"] == 18
          and doc["input"]["first_sequence"] == G.SEQUENCE_START and "decoded" in doc["port_format"])
    check("the file is strict JSON (no NaN)", not strict, str(strict[:3]))
    check("its packets read back to the decoded samples", seq.size == case["packets"]
          and dec.size == case["expected"]["decoded"]["samples"]
          and np.array_equal(dec[::G.FILTER_EVERY], np.asarray(case["expected"]["decoded"]["mv"])))
    port = tmp / "port.json"
    port.write_text(json.dumps({"cases": {x["name"]: x["expected"] for x in doc["cases"]}}))
    check("--check of its own answers: 0", G.main(["--check", str(port), "--golden", str(out)]) == 0)
    holed = {x["name"]: copy.deepcopy(x["expected"]) for x in doc["cases"]}
    for x in holed.values():
        x["filter"][10] = None
    port_null = tmp / "port_null.json"
    port_null.write_text(json.dumps({"cases": holed}))
    with contextlib.redirect_stdout(io.StringIO()):
        code_null = G.main(["--check", str(port_null), "--golden", str(out)])
    check("--check on a port with a null filter sample: 1", code_null == 1, f"exit {code_null}")
    check("no checkpoints: 1", G.main(["--checkpoints", str(tmp / "none"), "--only", "synthetic/small"]) == 1)
    check("--check with no files: 1", G.main(["--check", str(tmp / "p.json"), "--golden", str(tmp / "g.json")]) == 1)
    part = tmp / "port_decoded.json"
    part.write_text(json.dumps({"cases": {x["name"]: {"decoded": x["expected"]["decoded"]} for x in doc["cases"]}}))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        c1 = G.main(["--check", str(part), "--golden", str(out), "--stages", "decoded"])
        c2 = G.main(["--check", str(part), "--golden", str(out)])
    said = buf.getvalue()
    check("--stages decoded on a decoded-only port: 0, PARTIAL said; without it: 1",
          c1 == 0 and c2 == 1 and "PARTIAL: 1 of 14" in said and "stages checked only (PARTIAL)" in said, f"exit {c1}, {c2}")
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            G.main(["--check", str(part), "--golden", str(out), "--stages", "decode"])
        check("argparse refuses a stage not among them", False)
    except SystemExit as x:
        check("argparse refuses a stage not among them", x.code == 2, str(x.code))
    paths = ("/Users/", "/home/", "/tmp/", "/mnt/", "C:\\")
    texts = [(ROOT / "munji_ai" / "export" / "app_golden.py").read_text(),
             (ROOT / "munji_ai" / "inference" / "ble_packets.py").read_text()]
    check("no absolute path in either module", not any(s in t for t in texts for s in paths))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
