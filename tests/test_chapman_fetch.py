"""Checks for munji_ai.data.chapman_fetch (no network).

    python tests/test_chapman_fetch.py

  split     only val patients' signals are asked for; never test
  fetch     files land whole (a failed one leaves no half file), files already
            there are skipped, a run again fetches only what is missing
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai.data import chapman_fetch as F  # noqa: E402
from munji_ai.data.splits import assign  # noqa: E402

FAILS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def make_headers(root: Path, n: int = 400) -> list:
    names = []
    for k in range(n):
        name = f"JS{k:05d}"
        d = root / "WFDBRecords" / f"{k // 1000:02d}" / f"{k // 100:03d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.hea").write_text(f"{name} 12 500 5000\n#Dx: 426783006\n")
        names.append(name)
    return names


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = make_headers(root)
        print("split")
        want = F.wanted(root, "val")
        splits = {n: assign(F.patient_id(n)) for n in names}
        check("asks only for val patients, all of them", sorted(w.stem for w in want)
              == sorted(n for n, s in splits.items() if s == "val") and len(want) > 0)
        check("no test patient is ever asked for", not any(splits[w.stem] == "test" for w in want))
        check("about 15% are val", 0.08 < len(want) / len(names) < 0.22, f"{len(want)} of {len(names)}")

        print("fetch")
        asked = []

        def fetch(url):
            asked.append(url)
            if "JS00003" in url or url.endswith(want[0].as_posix()):
                raise OSError("connection reset")
            return b"signal" + url.encode()
        res = F.fetch_all(want, root, fetch=fetch, workers=4, log=lambda s: None)
        got = [w for w in want if (root / w).exists()]
        check("fetched files land whole, under their own path", len(got) == res["fetched"] > 0
              and all((root / w).read_bytes().startswith(b"signal") for w in got))
        check("a failed file leaves nothing behind and is reported", str(want[0]) in res["failed"]
              and not (root / want[0]).exists() and not list(root.rglob("*.part")))
        check("the URL is PhysioNet's open bucket path", all(u.startswith(F.URL + "WFDBRecords/") for u in asked))
        asked.clear()
        res2 = F.fetch_all(want, root, fetch=lambda u: (asked.append(u), b"signal")[1], workers=4, log=lambda s: None)
        check("a run again fetches only what is missing", res2["there"] == len(got) and len(asked) == len(res["failed"]))
        lst = root / "val.txt"
        check("--list writes the val files, one a line", F.main(["--root", str(root), "--list", str(lst)]) == 0
              and lst.read_text().split() == [w.as_posix() for w in want])
        check("no headers: says what to do first", F.main(["--root", str(root / "none")]) == 1)
    print("\nALL CHECKS PASSED" if not FAILS else f"\nSOME CHECKS FAILED: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
