"""munji_ai/data/test_guard.py: the one guard on the held-out test split (no data: the splits are worked out from the
names, as splits.build works them out).

    python tests/test_test_guard.py

Expected (written 15 December 2026, before the first run)
    split_of      the same split as splits.build gives (MITDB by DS1/DS2, AFDB whole in test, the rest by hash), for
                  every MITDB record, INCART's 75 and a few hundred hashed names
    closed        a test record refused by check_record and by loader.load_record (before any file is opened); a
                  train or val record let through; records_in and load_cache refuse the test split; keep_off_test
                  leaves the test ones out and keeps the order; the noise library is not guarded
    fails closed  an unknown dataset, or a name its pattern does not read, is refused (not let through)
    open          allow(reason) opens all of it, sets MUNJI_ALLOW_TEST for workers; an empty reason is refused
    callers       eval_rules_holter --splits test without --allow-test refuses; eval_quality's default is val
"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import splits as S  # noqa: E402
from munji_ai.data import test_guard as G  # noqa: E402
from munji_ai.data.loader import _patient_id  # noqa: E402
from munji_ai.data.registry import INCART_PATIENT, get  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def closed() -> None:
    os.environ.pop(G.ENV, None)


def refused(fn) -> bool:
    try:
        fn()
    except G.TestSplitRefused:
        return True
    return False


def names() -> list:
    """(dataset, record) pairs of every kind: all MITDB, INCART's 75, and hashed names."""
    out = [("mitdb", r) for r in sorted(set(C.MITDB_DS1) | set(C.MITDB_DS2) | set(C.MITDB_MOVED_TO_DS1))]
    out += [("incartdb", r) for recs in INCART_PATIENT.values() for r in recs]
    out += [("icentia11k", f"p{k:05d}_s00") for k in range(0, 600)]
    out += [("edb", f"e0{k:03d}") for k in range(100, 200)] + [("stdb", str(k)) for k in range(300, 328)]
    out += [("afdb", r) for r in ("04015", "04043", "08455")] + [("fantasia", "f1o02"), ("vfdb", "418")]
    return out


def split_of_tests() -> None:
    print("split_of: the split splits.build gives\n")
    same, n, tests = True, 0, 0
    for ds, r in names():
        d = get(ds)
        if ds == "mitdb":
            want = S._mitdb_split(r)[0]
        else:
            want = "test" if d.role == "val" else S.assign(_patient_id(d, r))
        got = S.split_of(ds, r)
        same &= got == want
        n += 1
        tests += got == "test"
    check("every name: split_of is build's split", same, f"{n} names, {tests} in test")
    ds2 = set(C.MITDB_DS2) - set(C.MITDB_MOVED_TO_DS1)
    check("MITDB DS2 is test (202 moved beside 201 aside), DS1 is not",
          all(S.split_of("mitdb", r) == "test" for r in ds2)
          and not any(S.split_of("mitdb", r) == "test" for r in set(C.MITDB_DS1) | set(C.MITDB_MOVED_TO_DS1)),
          f"{len(ds2)} DS2 records")
    check("AFDB (a benchmark, role val) is test whole", S.split_of("afdb", "04015") == "test")
    p = [k for k, recs in INCART_PATIENT.items() if S.split_of("incartdb", recs[0]) == "test"]
    share = all(len({S.split_of("incartdb", r) for r in recs}) == 1 for recs in INCART_PATIENT.values())
    check("INCART: a patient's records share its split", share, f"test patients {p}")


def closed_tests() -> None:
    print("\nClosed\n")
    closed()
    test_rec = next((ds, r) for ds, r in names() if ds == "icentia11k" and S.split_of(ds, r) == "test")
    val_rec = next((ds, r) for ds, r in names() if ds == "icentia11k" and S.split_of(ds, r) == "val")
    check("a test record refused", refused(lambda: G.check_record(*test_rec)), f"{test_rec}")
    check("a val record let through", not refused(lambda: G.check_record(*val_rec)), f"{val_rec}")
    from munji_ai.data import loader
    with tempfile.TemporaryDirectory() as d:
        try:
            loader.load_record(test_rec[0], test_rec[1], Path(d))
            res = "read"
        except G.TestSplitRefused:
            res = "refused"
        except FileNotFoundError:
            res = "looked for the file"
        check("loader.load_record refuses it before opening any file", res == "refused", res)
        try:
            loader.load_record(val_rec[0], val_rec[1], Path(d))
            res = "read"
        except G.TestSplitRefused:
            res = "refused"
        except FileNotFoundError:
            res = "looked for the file"
        check("... and goes on to the file for a val record", res == "looked for the file", res)
    man = {f"{ds}/{r}": {"dataset": ds, "record": r, "patient": _patient_id(get(ds), r), "split": S.split_of(ds, r)}
           for ds, r in names()}
    check("records_in(test) refused", refused(lambda: S.records_in(man, "test")))
    check("records_in(val) as before", S.records_in(man, "val", "icentia11k")
          == sorted(r for ds, r in names() if ds == "icentia11k" and S.split_of(ds, r) == "val"))
    from munji_ai.data import windows
    with tempfile.TemporaryDirectory() as d:
        check("load_cache(..., 'test') refused before looking for the file",
              refused(lambda: windows.load_cache("beat", "test", Path(d))))
    recs = [r for ds, r in names() if ds == "stdb"]
    kept = G.keep_off_test("stdb", recs)
    want = [r for r in recs if S.split_of("stdb", r) != "test"]
    check("keep_off_test: the test records out, the order kept", kept == want and len(kept) < len(recs),
          f"{len(recs) - len(kept)} of {len(recs)} left out")
    check("the noise library is not guarded", not refused(lambda: G.check_record("nstdb", "em")))


def fails_closed_tests() -> None:
    print("\nFails closed\n")
    closed()
    check("an unknown dataset refused", refused(lambda: G.check_record("qtdb", "sel100")))
    check("a name its pattern does not read refused", refused(lambda: G.check_record("icentia11k", "nonsense")))
    check("keep_off_test with such a name refuses (not let through)",
          refused(lambda: G.keep_off_test("icentia11k", ["p00001_s00", "nonsense"])))


def open_tests() -> None:
    print("\nOpen\n")
    closed()
    check("an empty reason refused (ValueError), nothing opened", _raises(lambda: G.allow(""))
          and _raises(lambda: G.allow(" ")) and not G.allowed())
    G.allow("tests/test_test_guard.py")
    test_rec = next((ds, r) for ds, r in names() if S.split_of(ds, r) == "test")
    check("allow: the test record read", not refused(lambda: G.check_record(*test_rec)))
    check("... MUNJI_ALLOW_TEST set for workers", os.environ.get(G.ENV) == "tests/test_test_guard.py")
    recs = [r for ds, r in names() if ds == "stdb"]
    check("... keep_off_test keeps all", G.keep_off_test("stdb", recs) == recs)
    closed()
    check("closed again: refused", refused(lambda: G.check_record(*test_rec)))


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def callers_tests() -> None:
    print("\nCallers\n")
    closed()
    from munji_ai.eval import eval_rules_holter as H
    argv = sys.argv
    try:
        sys.argv = ["eval_rules_holter", "--splits", "test"]
        rc = H.main()
    finally:
        sys.argv = argv
    check("eval_rules_holter --splits test without --allow-test: refused", rc == 1 and not G.allowed())
    from munji_ai.eval import eval_quality as Q
    src = Path(Q.__file__).read_text(encoding="utf-8")
    check("eval_quality: the default split is val", 'default="val", choices=("val", "test")' in src
          and "--allow-test" in src)
    check("the guard's module names no local path", "/Users/" not in Path(G.__file__).read_text(encoding="utf-8"))


def main() -> int:
    saved = os.environ.get(G.ENV)
    try:
        split_of_tests()
        closed_tests()
        fails_closed_tests()
        open_tests()
        callers_tests()
    finally:
        if saved is None:
            os.environ.pop(G.ENV, None)
        else:
            os.environ[G.ENV] = saved
    print("\n" + ("ALL PASS" if ok else "SOME FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
