"""The one guard on the held-out test split.

    from munji_ai.data import test_guard
    test_guard.check_record("incartdb", "I27")          # raises TestSplitRefused: a test patient
    names = test_guard.keep_off_test("stdb", names)     # the test records left out, the rest kept
    test_guard.allow("the final end-to-end test")       # opens it for this process and its workers

Why
---
The test split is opened once, for the final end-to-end test. Until 15 December 2026 each script kept it out on its
own: three had a real guard, others read it by default, and some guards let everything through when they failed
(docs/test_split.md, the pipeline review's items 22 to 29). So the guard lives where every script reads data:
loader.load_record (one record's signal), splits.records_in (a split's records) and windows.load_cache (a split's
windows), and windows.build_stage builds no test cache. A record is in test as splits.build puts it there
(splits.split_of): MITDB by the de Chazal division (DS2), a dataset registered as a benchmark (role "val") whole,
every other one by its patient's hash (SPLIT_SEED). The noise library (role "noise") is not patient data and is not
guarded.

Fails closed: a record whose split cannot be worked out (an unknown dataset, a name its pattern does not read) is
refused, not let through.

Opening it: allow(reason), from a script's own --allow-test, or MUNJI_ALLOW_TEST set to the reason in the
environment, for a script that has no such option. Either way the reason is printed once, and allow() sets the
variable so worker processes inherit it. Nothing else opens it.

Read before the guard: test_seen.json lists the test records scripts read before 15 December 2026, and seen_before()
gives them as (dataset, record), for the final test to report with and without them (docs/test_split.md).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ENV = "MUNJI_ALLOW_TEST"
_said = False


class TestSplitRefused(PermissionError):
    """A read of the held-out test split without allow()."""


def allow(reason: str) -> None:
    """Open the test split for this process and the processes it starts, for the reason given."""
    reason = str(reason).strip()
    if not reason:
        raise ValueError("allow() needs a reason: what the test split is opened for")
    os.environ[ENV] = reason
    _say()


def allowed() -> bool:
    """The test split is open (allow(), or MUNJI_ALLOW_TEST set to a reason)."""
    ok = bool(os.environ.get(ENV, "").strip())
    if ok:
        _say()
    return ok


def _say() -> None:
    global _said
    if not _said:
        print(f"[test split OPEN: {os.environ.get(ENV, '').strip()}]")
        _said = True


def refuse(what: str) -> None:
    """Raise TestSplitRefused for this read unless the test split is open."""
    if not allowed():
        raise TestSplitRefused(
            f"{what}: the held-out test split is opened once, for the final end-to-end test. Pass the script's "
            f"--allow-test, or set {ENV} to the reason, only for that (munji_ai/data/test_guard.py)")


def check_split(split: str, what: str) -> None:
    """A read of a whole split: refused when it is the test split, unless open."""
    if split == "test":
        refuse(f"{what} ({split})")


def is_test(dataset: str, record: str) -> bool:
    """The record is in the test split (splits.split_of); an error says so (fails closed)."""
    from .splits import split_of

    try:
        return split_of(dataset, record) == "test"
    except Exception as e:                                   # noqa: BLE001 - every failure refuses
        raise TestSplitRefused(f"{dataset}/{record}: its split cannot be worked out ({e}), so it is refused") from e


def guarded(dataset: str) -> bool:
    """Patient data the splits hold (every registered dataset but the noise library)."""
    from .registry import get

    return get(dataset).role != "noise"


def check_record(dataset: str, record: str) -> None:
    """Refuse one record of the test split, unless open."""
    if allowed():
        return
    try:
        if not guarded(dataset):
            return
    except Exception as e:                                   # noqa: BLE001
        raise TestSplitRefused(f"{dataset}/{record}: not a registered dataset ({e}), so it is refused") from e
    if is_test(dataset, record):
        refuse(f"{dataset}/{record}")


def keep_off_test(dataset: str, records, what: str = "") -> list:
    """These records without the test split's (all of them when open), in their order. Says how many it left out."""
    records = list(records)
    if allowed():
        return records
    if not guarded(dataset):
        return records
    kept = [r for r in records if not is_test(dataset, r)]
    if len(kept) < len(records):
        print(f"  {what or dataset}: {len(records) - len(kept)} test-split record(s) left out (test_guard)")
    return kept


SEEN_FILE = Path(__file__).with_name("test_seen.json")
SEEN_KINDS = ("read", "possible", "labels", "experiment")


def seen_before(kinds=("read",), path: Path = SEEN_FILE) -> set:
    """{(dataset, record)}: the test records of these kinds in test_seen.json. A QTDB excerpt counts as its source
    record (("mitdb", "100") for sel100). An entry that names a split rather than records (VTaC's test split) is not in
    the set: the file says what it covers. Opens no data."""
    bad = set(kinds) - set(SEEN_KINDS)
    if bad:
        raise ValueError(f"unknown kind(s) {sorted(bad)}: {SEEN_KINDS}")
    out = set()
    for e in json.loads(Path(path).read_text(encoding="utf-8"))["entries"]:
        if e["kind"] not in kinds:
            continue
        for ds, names in (e.get("sources") or {e["dataset"]: e.get("records", [])}).items():
            out.update((ds, str(n)) for n in names)
    return out
