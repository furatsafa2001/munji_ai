"""What the build left in every true pause built into the patients' own recordings (carry_recheck_eval.py), and the
app today's alerts on the pauses built clean.

    caffeinate -i python experiments/pause_leftovers.py
    python experiments/pause_leftovers.py --limit 20      # a quick look: the expected answer is not checked

Why. carry_recheck_eval.py (7 Dec 2026) built 1,304 true pauses into the recordings of 410 records (new Icentia11k
patients, EDB, Fantasia), the labelled beats in the gap taken out by average beat subtraction, and now_p, the app
today with the beat model check, sent an absence alert on 887 of them. pause_miss_why.py (8 Dec, second run) found why
it missed the other 417: the beat model check 246, unreadable 110, cut 45, the decision layer 16. In the 246, of the
760 beats the beat model counted inside the gaps, 593 lay within 60 ms of the R of a beat taken out, 581 of them over
twice the gap's noise; what the build left there was a median 0.25 mV, 18% of the beat taken out. In 92 of the 110
unreadable, the 0.5 mV lay only at the QRS or T places of the beats taken out. So the built pauses carry what the
build left of the beats taken out, which a true pause does not. This measures it in every built pause and counts the
app today's alerts on the pauses built clean: how often it alerts on a true pause with nothing left that a detector
could count. It changes nothing and judges nothing.

The expected answer, set before looking:
  C1. under half of the built pauses clean (every leftover under CLEAN_MV);
  C2. now_p sends an absence alert on more than 9 in 10 of the clean ones;
  C3. on the pauses not clean, its share of alerts lower than on the clean ones by 20 points or more.

What it does:
  1. From carry_recheck_eval.json: every built pause of the three sources, with each version's alert on it (now_p,
     carry_a, carry_g, with the beat model check) and judge_local's verdict.
  2. Each one built again as carry_recheck_eval.pause_case built it (build_pause; built differently: named and left
     out), and what the build left measured as pause_miss_why.leftovers measures it: at the R of each beat taken out,
     peak to valley within config.QRS_AMP_HALF_MS, as the EC13 floor measures a beat; the beat's own size before;
     the gap's noise.
  3. Clean: every leftover under CLEAN_MV, config.QRS_MIN_AMP_MV, the EC13 floor under which neither ours nor the
     beat model's beats (detector_compare.place_and_floor) count a beat. A block's P waves are no leftover: they go on
     by design.
  4. Counted: now_p's alerts (any absence alert, and one as strong as due: an asystole over
     config.ASYSTOLE_CRITICAL_SEC) on the clean pauses and the others, by kind and length, patch-on QRS group and
     judge_local's verdict; by the pause's largest leftover, in BANDS; and, reported, the fixes' bar I on the clean
     pauses (a pause now_p alerts on and a fix sends nothing on, or less).

Reads checkpoints/carry_recheck/carry_recheck_eval.json and the same records; writes
checkpoints/carry_recheck/pause_leftovers.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import carry_recheck_eval as G  # noqa: E402
import pause_miss_why as PM  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
BASE = G.BASE                                    # now_p, the app today
VERSIONS = G.VERSIONS                            # now_p, carry_a, carry_g
FIXES = tuple(v for v in VERSIONS if v != BASE)
RANK = G.RANK
CLEAN_MV = C.QRS_MIN_AMP_MV                      # every leftover under this: clean (the EC13 floor)
BANDS = (0.10, 0.15, 0.25, 0.50)                 # a pause's largest leftover, in bands (mV)
DS_OF = PM.DS_OF
OUT_FILE = "pause_leftovers.json"


# ------------------------------------------------------------------ the built pauses
def todo_of(js: dict) -> list:
    """Every built pause of the three sources, by record: [(record key, [row])]."""
    out = []
    for key in sorted(js["records"]):
        if key.split("/", 1)[0] not in DS_OF:
            continue
        rows = [p for p in js["records"][key].get("pauses", []) if p.get("built")]
        if rows:
            out.append((key, rows))
    return out


def due_of(p: dict) -> str:
    """The alert due on a built pause: an asystole over config.ASYSTOLE_CRITICAL_SEC, else a pause."""
    return "asystole" if p["gap_len_sec"] > C.ASYSTOLE_CRITICAL_SEC else "pause"


def band_of(mv: float) -> str:
    """The band (BANDS) a largest leftover falls in."""
    lo = 0.0
    for hi in BANDS:
        if mv < hi:
            return f"{lo:.2f} to {hi:.2f} mV"
        lo = hi
    return f"{BANDS[-1]:.2f} mV or more"


def pause_left(key: str, p: dict, sig, beats) -> dict:
    """One built pause built again and what the build left in it (pause_miss_why.leftovers, on the record): its
    largest leftover, that one's share of its beat, the median, the gap's noise, clean or not; each version's alert
    on it as the run had it; or, built differently, why."""
    c, kind, gap_sec = int(p["centre"]), p["kind"], p["gap_sec"]
    row = {"record": key, "start_sec": (c - int(C.RULES_WINDOW_SEC * FS) // 2) / FS, "kind": kind,
           "gap_sec": gap_sec, "gap_len_sec": p["gap_len_sec"], "gap": [int(v) for v in p["gap"]],
           "verdict": p["local"]["verdict"], "due": due_of(p),
           "versions": {v: p["versions"][v]["kind"] for v in VERSIONS if v in p["versions"]}}
    y, _, gap = G.build_pause(sig, beats, c, kind, gap_sec)
    if y is None or [int(gap[0]), int(gap[1])] != row["gap"]:
        row.update(built_again=False, why="built differently")
        return row
    taken = beats[(beats > gap[0]) & (beats < gap[1])]
    left = PM.leftovers(y, sig, gap, taken, [])
    sizes = [t["size_mv"] for t in left["taken"]]
    k = int(np.argmax(sizes)) if sizes else None
    biggest = left["taken"][k] if k is not None else None
    row.update(built_again=True, n_taken=len(sizes), noise_mv=left["noise_mv"],
               left_max_mv=None if biggest is None else biggest["size_mv"],
               left_max_share=None if biggest is None or biggest["beat_mv"] <= 0
               else biggest["size_mv"] / biggest["beat_mv"],
               left_median_mv=float(np.median(sizes)) if sizes else None,
               clean=bool(sizes) and max(sizes) < CLEAN_MV)
    return row


# ------------------------------------------------------------------ one record
def record_job(args: tuple) -> tuple:
    """One record's built pauses (pause_left), the record loaded as carry_recheck_eval.record_job loads it: (record
    key, rows, note)."""
    key, ds, name, raw, todo = args
    try:
        sig, beats, _ = BC.W.load(name, raw, ds)
        beats = np.sort(np.asarray(beats, np.int64))
        rows = []
        for p in todo:
            try:
                rows.append(pause_left(key, p, sig, beats))
            except Exception as err:                     # one pause: named, left out of the counts
                rows.append({"record": key, "kind": p["kind"], "gap_sec": p["gap_sec"], "built_again": False,
                             "start_sec": (int(p["centre"]) - int(C.RULES_WINDOW_SEC * FS) // 2) / FS,
                             "why": f"error: {type(err).__name__}: {err}"})
        return key, rows, ""
    except Exception as e:                                       # report, do not stop the run
        return key, [], f"{type(e).__name__}: {e}"


def run_jobs(jobs: list, workers: int, t0: float) -> tuple:
    """record_job over the jobs: (rows, notes)."""
    import pause_leftovers as M                              # by module name, so spawned workers find it

    rows, notes = [], []
    if workers <= 1:
        results = map(M.record_job, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(M.record_job, j) for j in jobs]))
    for i, (key, r, note) in enumerate(results):
        rows += r
        if note:
            notes.append(f"{key}: {note}")
        if (i + 1) % 25 == 0 or i + 1 == len(jobs) or note:
            print(f"  {i + 1}/{len(jobs)}  {key}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
                  flush=True)
    if workers > 1:
        ex.shutdown()
    return rows, notes


# ------------------------------------------------------------------ counted
def alerted(rs: list, v: str = BASE, strong: bool = False) -> int:
    """How many of the pauses rs version v sent an absence alert on (strong: as strong as due)."""
    return sum(RANK[r["versions"].get(v)] >= (RANK[r["due"]] if strong else 1) for r in rs)


def share(part: int, n: int) -> float | None:
    return part / n if n else None


def split(rs: list) -> dict:
    """The pauses rs, clean and not: how many, now_p's alerts on each (any, and as strong as due)."""
    out = {}
    for name, part in (("clean", [r for r in rs if r["clean"]]), ("not clean", [r for r in rs if not r["clean"]])):
        out[name] = {"pauses": len(part), "alerted": alerted(part), "strong": alerted(part, strong=True)}
    return out


def named(r: dict) -> str:
    """'p02329_s00 at 3640 s (asystole 8.6 s)'."""
    return f"{r['record'].split('/')[-1]} at {r['start_sec']:.0f} s ({r['kind']} {r['gap_len_sec']:.1f} s)"


def tally(rows: list) -> dict:
    """The built pauses built again: clean and not, now_p's alerts on each, all and by kind and length, patch-on QRS
    group and judge_local's verdict; by the largest leftover's band; the fixes' bar I on the clean ones; the
    leftovers' medians."""
    rs = [r for r in rows if r.get("built_again")]

    def by(f):
        d = {}
        for r in rs:
            d.setdefault(str(f(r)), []).append(r)
        return {k: split(v) for k, v in sorted(d.items())}

    bands = {}
    for r in rs:
        if r["left_max_mv"] is not None:
            bands.setdefault(band_of(r["left_max_mv"]), []).append(r)
    clean = [r for r in rs if r["clean"]]
    lost = {b: [r for r in clean if RANK[r["versions"].get(BASE)] and
                RANK[r["versions"].get(b)] < RANK[r["versions"].get(BASE)]] for b in FIXES}
    return {"built": len(rows), "built_again": len(rs), "all": split(rs),
            "by_case": by(lambda r: f"{r['kind']} {r['gap_sec']}"), "by_group": by(lambda r: r.get("group")),
            "by_verdict": by(lambda r: r.get("verdict")),
            "by_band": {k: {"pauses": len(v), "alerted": alerted(v)}
                        for k, v in sorted(bands.items(), key=lambda kv: float(kv[0].split()[0]))},
            "fixes_on_clean": {b: {"lost": len(v), "which": [named(r) for r in v]} for b, v in lost.items()},
            "left_max_median_mv": PM.med([r["left_max_mv"] for r in rs if r["left_max_mv"] is not None]),
            "left_share_median": PM.med([r["left_max_share"] for r in rs if r["left_max_share"] is not None]),
            "noise_median_mv": PM.med([r["noise_mv"] for r in rs if r["noise_mv"] is not None])}


def expected(t: dict) -> list:
    """The expected answer (docstring): [{name, what, value, n, as_expected}] (None with nothing to judge)."""
    a = t["all"]
    n_clean, n_dirty = a["clean"]["pauses"], a["not clean"]["pauses"]
    n_all = n_clean + n_dirty
    c_share, d_share = share(a["clean"]["alerted"], n_clean), share(a["not clean"]["alerted"], n_dirty)
    c1 = share(n_clean, n_all)
    gap = None if c_share is None or d_share is None else c_share - d_share
    return [{"name": "C1", "what": f"under half of the built pauses clean (every leftover under {CLEAN_MV} mV)",
             "value": c1, "n": n_all, "as_expected": None if c1 is None else c1 < 0.5},
            {"name": "C2", "what": "now_p alerts on more than 9 in 10 of the clean ones", "value": c_share,
             "n": n_clean, "as_expected": None if c_share is None else c_share > 0.9},
            {"name": "C3", "what": "on the pauses not clean, its share 20 points or more lower", "value": gap,
             "n": n_dirty, "as_expected": None if gap is None else gap >= 0.2}]


def pct(part: int, n: int) -> str:
    return f"{part} of {n} ({part / n:.0%})" if n else f"{part} of 0"


def report(rows: list, t: dict, exp: list, judged: bool) -> list:
    """The lines printed and kept."""
    groups = {"under": f"patch-on QRS under {C.SMALL_QRS_MV} mV", "over": f"{C.SMALL_QRS_MV} mV or more",
              "none": "no patch-on QRS"}

    def line(d: dict) -> str:
        return "; ".join(f"{k}: {d[k]['pauses']} pauses, now_p alerted on {pct(d[k]['alerted'], d[k]['pauses'])}, as "
                         f"strong as due on {d[k]['strong']}" for k in ("clean", "not clean"))

    lines = [f"  built pauses: {t['built']}, built again {t['built_again']}; the largest leftover, median "
             f"{PM.num(t['left_max_median_mv'], '.2f', ' mV')} ({PM.num(t['left_share_median'], '.0%')} of its beat); "
             f"the gaps' noise, median {PM.num(t['noise_median_mv'], '.3f', ' mV')}",
             f"  clean (every leftover under {CLEAN_MV} mV): " + line(t["all"])]
    for title, key, names in (("by case", "by_case", {}), ("by patch-on QRS", "by_group", groups),
                              ("by judge_local", "by_verdict", {})):
        lines.append(f"  {title}:")
        lines += [f"    {names.get(k, k)}: " + line(d) for k, d in t[key].items()]
    lines.append("  by the largest leftover: " + "; ".join(f"{k}: now_p alerted on {pct(d['alerted'], d['pauses'])}"
                                                           for k, d in t["by_band"].items()))
    for b, d in t["fixes_on_clean"].items():
        lines.append(f"  {b} on the clean pauses: misses or sends less than now_p on {d['lost']}"
                     + (f" ({', '.join(d['which'][:5])}" + (" and more)" if d["lost"] > 5 else ")") if d["lost"]
                        else ""))
    lost = [r for r in rows if not r.get("built_again")]
    if lost:
        lines.append("  not built again: " + "; ".join(f"{r['record']} at {r['start_sec']:.0f} s ({r['why']})"
                                                       for r in lost[:10])
                     + (f" and {len(lost) - 10} more" if len(lost) > 10 else ""))
    lines.append("  the expected answer, set before looking:")
    if not judged:
        lines.append("    not checked: a quick look")
    for e in exp:
        got = (f"{100 * e['value']:.0f} points lower" if e["name"] == "C3" else f"{e['value']:.0%} of {e['n']}"
               ) if e["value"] is not None else ""
        word = ("nothing to judge" if e["as_expected"] is None else
                f"{got} -> " + ("as expected" if e["as_expected"] else "NOT as expected"))
        lines.append(f"    {e['name']}. {e['what']}: {word}")
    return lines


# ------------------------------------------------------------------ running
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=G.OUT / G.OUT_FILE, help="carry_recheck_eval.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients were fetched")
    ap.add_argument("--limit", type=int, default=None, help="this many pauses only: a quick look, not checked")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=G.OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.results.exists():
        print(f"no {a.results}: run experiments/carry_recheck_eval.py first")
        return 1
    js = json.loads(a.results.read_text())
    todo = todo_of(js)
    n = sum(len(ps) for _, ps in todo)
    if a.limit is not None:
        left, cut = a.limit, []
        for key, ps in todo:
            if left > 0:
                cut.append((key, ps[:left]))
                left -= len(cut[-1][1])
        todo = cut
    print(f"from {a.results}: {n} built pauses in {len(todo)} records"
          + (f" (a quick look: {sum(len(ps) for _, ps in todo)} of them)" if a.limit is not None else ""), flush=True)
    jobs = []
    for key, ps in todo:
        tag, name = key.split("/", 1)
        jobs.append((key, DS_OF[tag], name, a.extra if tag.startswith("icentia") else a.raw, ps))
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    rows, notes = run_jobs(jobs, a.workers, t0)
    for r in rows:
        rec = js["records"].get(r["record"], {})
        r.update(group=rec.get("group"), size_mv=rec.get("size_mv"))
    rows.sort(key=lambda r: (r["record"], r["start_sec"]))
    judged = a.limit is None
    t = tally(rows)
    exp = expected(t) if judged else []
    lines = report(rows, t, exp, judged)
    print("\nWHAT THE BUILD LEFT IN THE BUILT PAUSES, AND THE APP TODAY ON THE CLEAN ONES (now_p, with the beat model "
          "check)\n" + "\n".join(lines))
    if notes:
        print("  not run: " + "; ".join(notes))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / OUT_FILE
    path.write_text(json.dumps({"lines": lines, "judged": judged, "expected": exp, "tally": t, "rows": rows,
                                "notes": notes, "results": str(a.results)}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
