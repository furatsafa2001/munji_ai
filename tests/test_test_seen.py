"""munji_ai/data/test_seen.json: the test records read before the guard (no data: every split is worked out from the
names, as splits.build works them out).

    python tests/test_test_seen.py

Expected (written 15 December 2026, before the first run)
    the file      every entry has its kind, dataset, what read it, the evidence and what it gave; kinds are known
    in test       every record listed as read or possible is in MUNJI's test split (a QTDB excerpt: its source record)
    complete      the scripts that read a whole dataset read all of its test part, so the list holds all of it:
                  STDB's test records of 300 to 327, INCART's test records of I01 to I75 (patients 5, 13, 15, 28),
                  QTDB's excerpts whose source is a registered dataset and in test (QTDB table 2, 105 records);
                  the beat test cache of 29 October 2026: every MITDB test record (DS2, 21) and SVDB's (of 78);
                  the possible CUDB and VFDB records are every test record of those two
    loader        seen_before() gives the read records as (dataset, record), QTDB by its sources, nothing that is not
                  test; an unknown kind is refused

Changed 16 December 2026 (expected written before the run): the 'possible' entries (CUDB, VFDB, the Holter
evaluation) are gone, because the command histories show those scripts never read the test split
(docs/test_split.md, Checked: not read). So: no 'possible' entry is left, asking seen_before() for 'possible' too gives
the same 52 records, and every other check above is unchanged.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import splits as S  # noqa: E402
from munji_ai.data import test_guard as G  # noqa: E402
from munji_ai.data.loader import _patient_id  # noqa: E402
from munji_ai.data.registry import get  # noqa: E402

ok = True

# QTDB's records by source database (physionet.org/files/qtdb/1.0.0/doc/node4.html, table 2: 105 records). Only
# those from a registered dataset can be in MUNJI's test split; the sudden death (sel30 to sel52, sel17152) and
# MIT-BIH Long-Term (sel14046, sel14157, sel14172, sel15814) excerpts come from databases MUNJI does not register.
QTDB = {
    "mitdb": "100 102 103 104 114 116 117 123 213 221 223 230 231 232 233",
    "stdb": "301 302 306 307 308 310",
    "svdb": "803 808 811 820 821 840 847 853 871 872 873 883 891",
    "nsrdb": "16265 16272 16273 16420 16483 16539 16773 16786 16795 17453",
    "edb": "e0104 e0106 e0107 e0110 e0111 e0112 e0114 e0116 e0121 e0122 e0124 e0126 e0129 e0133 e0136 e0166 e0170 "
           "e0203 e0210 e0211 e0303 e0405 e0406 e0409 e0411 e0509 e0603 e0604 e0606 e0607 e0609 e0612 e0704",
}
QTDB_OTHERS = 24 + 4
SVDB = [str(n) for n in [*range(800, 813), *range(820, 830), *range(840, 895)]]       # its 78 records


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def test_of(ds, names) -> list:
    return [n for n in names if S.split_of(ds, n) == "test"]


def entry(entries, kind, dataset) -> dict:
    hits = [e for e in entries if e["kind"] == kind and e["dataset"] == dataset]
    return hits[0] if len(hits) == 1 else {}


def main() -> int:
    entries = json.loads(G.SEEN_FILE.read_text(encoding="utf-8"))["entries"]

    print("\nThe file")
    need = ("kind", "dataset", "by", "evidence", "gave")
    check("every entry has kind, dataset, by, evidence and gave",
          all(all(e.get(k) for k in need) for e in entries), [e.get("dataset") for e in entries
                                                              if not all(e.get(k) for k in need)])
    check("every entry names its records or its split", all(e.get("records") or e.get("split") for e in entries))
    check("the kinds are known", {e["kind"] for e in entries} <= set(G.SEEN_KINDS), {e["kind"] for e in entries})

    print("\nIn the test split")
    off = []
    for e in entries:
        if e["kind"] not in ("read", "possible"):
            continue
        for ds, names in (e.get("sources") or {e["dataset"]: e.get("records", [])}).items():
            off += [f"{ds}/{n}" for n in names if S.split_of(ds, n) != "test"]
    check("every record read or possibly read is a test record", not off, off[:5])

    print("\nComplete where a whole dataset was read")
    stdb = [str(n) for n in range(300, 328)]
    check("STDB: the 7 read are all of STDB's test records (28 records)",
          entry(entries, "read", "stdb").get("records") == test_of("stdb", stdb) and len(test_of("stdb", stdb)) == 7)
    inc = [f"I{n:02d}" for n in range(1, 76)]
    e = entry(entries, "read", "incartdb")
    pats = sorted({_patient_id(get("incartdb"), n) for n in test_of("incartdb", inc)})
    check("INCART: the 10 read are all of INCART's test records, patients 5, 13, 15, 28",
          e.get("records") == test_of("incartdb", inc) and e.get("patients") == pats
          and pats == ["incartdb:05", "incartdb:13", "incartdb:15", "incartdb:28"], pats)
    qt = {ds: s.split() for ds, s in QTDB.items()}
    check("QTDB's table: 105 records", sum(map(len, qt.values())) + QTDB_OTHERS == 105)
    want = {ds: test_of(ds, names) for ds, names in qt.items() if test_of(ds, names)}
    e = entry(entries, "read", "qtdb")
    check("QTDB: the 15 excerpts are all those from test records", e.get("sources") == want
          and sum(map(len, want.values())) == 15, want)
    names = ["sel" + n for ns in want.values() for n in ns]
    check("QTDB: the excerpt names match their sources", sorted(e.get("records", [])) == sorted(names))
    check("QTDB: 9 of them from MITDB DS2", len(want.get("mitdb", [])) == 9
          and set(want["mitdb"]) <= set(C.MITDB_DS2))
    e = entry(entries, "read", "beat")
    mit = sorted(set(C.MITDB_DS1) | set(C.MITDB_DS2) | set(C.MITDB_PACED))
    check("the beat test cache of 29 October: every MITDB test record (DS2, 21) and every SVDB one (of 78)",
          e.get("sources", {}).get("mitdb") == test_of("mitdb", mit) and len(test_of("mitdb", mit)) == 21
          and len(SVDB) == 78 and e.get("sources", {}).get("svdb") == test_of("svdb", SVDB),
          f"MITDB {len(test_of('mitdb', mit))}, SVDB {test_of('svdb', SVDB)}")
    possible = [e["dataset"] for e in entries if e["kind"] == "possible"]
    check("no 'possible' entry left (closed 16 December 2026)", not possible, possible)

    print("\nseen_before()")
    seen = G.seen_before()
    check("the read records, QTDB by its sources", ("mitdb", "100") in seen and ("stdb", "309") in seen
          and ("incartdb", "I27") in seen and ("cudb", "cu01") in seen and not any(d == "qtdb" for d, _ in seen))
    check("52 records: STDB 7, INCART 10, MITDB 21, SVDB 10, EDB 3, CUDB 1 (QTDB's sources among them)",
          len(seen) == 7 + 10 + 21 + 10 + 3 + 1, len(seen))
    check("every one of them a test record", all(S.split_of(d, n) == "test" for d, n in seen))
    check("asking for 'possible' too gives the same records", G.seen_before(("read", "possible")) == seen)
    try:
        G.seen_before(("tested",))
        check("an unknown kind refused", False)
    except ValueError:
        check("an unknown kind refused", True)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
