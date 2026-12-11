"""MEMORY_CARRY's bar D counted again, a real pause judged by real_check (the patient's own beats looked for in it).

    python experiments/real_recount.py

Why. memory_carry_eval.py (5 Dec 2026) failed MEMORY_CARRY on bar D: real labelled absence alerts matched 21 -> 13
of 53 on the new Icentia11k patients. carry_lost_why.py then showed most of those lost pauses were no pauses: the
heart went on where the labels stop, in beats smaller than size05_real_eval's 0.5 mV quiet line, so it called the
gaps real. real_check.py looks for the patient's own beat inside such a gap. This counts bar D again with it.

The first run (5 Dec) took the patient's beat from the alert's own 40 s only: it judged 23 of the 53 pauses (12 no
pause, every one rightly by the pictures) and kept 30 for want of a template, among them every one carry lost: the
labelled beats around those gaps sit in noise. It also showed the eval matching a labelled pause (p06610_s00, 485 to
489 s) to an alert of now on another gap (472 to 485 s) that only touched it at the beat between them. So now:
  - real_check takes the patient's beat from the record's nearest clean 10 s stretch when the window gives none;
  - bar D is also counted with gaps that overlap by more than the beat match window (EC57's 150 ms, rate_alert_why.
    TOL): two gaps that share only the beat between them are not the same gap.

What it does:
  1. From memory_carry_eval.json: every record (new Icentia11k patients, EDB, Fantasia) with a labelled absence
     alert size05 called real.
  2. Each one read again, and each such alert judged by real_check.judge on memory_carry_eval.record_job's window
     (the 40 s before it), the whole record given. size05 is asked again first: any alert it no longer calls real is
     reported.
  3. Each one run again under both versions (memory_carry_eval.version_run, the gate and the beat model as there):
     which labelled alerts each matched, as the eval matches (memory_carry_eval.caught: absence on gaps that
     overlap at all) and with the gaps overlapping by more than 150 ms; the counts as the eval matched them, under
     size05's verdicts, checked against the eval's.
  4. Bar D again, by source, three ways: the eval's (size05, gaps overlapping at all), the judge's verdicts, and the
     judge's with gaps overlapping by more than 150 ms; the records where carry matched fewer.
  5. Pictures: every alert the judge took a pause away from with a template from the record (the 12 it took with the
     window's own were drawn on 5 Dec), every one now matched only by touching gaps, and every one still real that
     now matched and carry did not: the window and its labels, the labelled gap shaded, the part searched marked
     under it, now's alert gap over it, the beats found circled; and the patient's beat (100 ms before to 250 ms
     after R) against them.

It changes no verdict of memory_carry_eval.py: bar B (CinC b187l's true bradycardia, lost) is not touched, so
MEMORY_CARRY stays off whatever this finds. And real_check and the stricter matching were made after looking at
these patients: whatever rests on them is judged again on patients nobody has looked at.

Reads checkpoints/memory_carry/memory_carry_eval.json and the records; writes checkpoints/memory_carry/real_recount.json
and checkpoints/memory_carry/real_recount/real_N.png. Runs the gate and the beat model on those records.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as BM  # noqa: E402
import lost_alerts_why as LW  # noqa: E402
import memory_carry_eval as E  # noqa: E402
import missed_beats_why as MW  # noqa: E402
import real_check as RC  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
WIN = int(C.RULES_WINDOW_SEC * FS)
CHECK = E.CHECK
VERSIONS = E.VERSIONS
FAMILIES = E.FAMILIES
SOURCES = E.SOURCES
DS_OF = LW.DS_OF
OVERLAP = RC.W.TOL                    # two gaps are one when they overlap by more than this (EC57's 150 ms)
VARIANTS = (("eval", "real_old", "loose", "the eval (size05, gaps overlapping at all)"),
            ("judge", "real_new", "loose", "the judge's verdicts"),
            ("judge_150ms", "real_new", "strict", "the judge's, gaps overlapping by over 150 ms"))
OUT_FILE = "real_recount.json"
PIC_DIR = "real_recount"
PER_PAGE = 4
GAP_COLOUR, SEARCH_COLOUR, FOUND_COLOUR, NOW_GAP_COLOUR = "0.88", "0.45", MW.TURNED_COLOUR, "black"


def _med(v) -> float | None:
    v = [float(u) for u in v]
    return round(float(np.median(v)), 3) if v else None


# ------------------------------------------------------------------ which alerts (pure)
def to_judge(js: dict) -> list:
    """[(record key, its result in memory_carry_eval.json)]: the records, CinC's aside, with a labelled absence alert
    size05 called real."""
    return [(k, r) for k, r in sorted(js.get("records", {}).items()) if not k.startswith("cinc/")
            and any(a["family"] == "absence" and a["real"] for a in r.get("labelled", []))]


def window_of(sig: np.ndarray, beats: np.ndarray, t: float) -> tuple:
    """(start, end, the 40 s before t, the labels in it from its start): memory_carry_eval.record_job's window."""
    e = int(round(t * FS))
    s = max(0, e - WIN)
    return s, e, np.asarray(sig[s:e], float), beats[(beats >= s) & (beats < e)] - s


def judged(sig: np.ndarray, beats: np.ndarray, labelled: list, size) -> list:
    """The record's labelled alerts, each with real_old (the eval's), real_new and why_new: real_check.judge's for
    every absence alert size05 called real, the whole record given (with its window's start and end and what the
    search found; size05_differs when size05 no longer calls it real), the eval's for the rest."""
    beats = np.sort(np.asarray(beats, np.int64))
    record = None
    out = []
    for a in labelled:
        b = {**a, "real_old": bool(a["real"]), "real_new": bool(a["real"]), "why_new": a["why"]}
        if a["family"] == "absence" and a["real"]:
            if record is None:
                record = RC.record_of(sig, beats, 0)
            s, e, x, ann = window_of(sig, beats, a["t"])
            real, why, d = RC.judge("absence", x, ann, size, dict(record, start=s))
            b.update(real_new=bool(real), why_new=why, start=int(s), end=int(e), look=d, size05_differs=d is None)
        out.append(b)
    return out


def overlap(gap, g2) -> int:
    """How many samples two gaps share (0 when they do not)."""
    return max(0, min(int(gap[1]), int(g2[1])) - max(int(gap[0]), int(g2[0]))) if gap and g2 else 0


def caught_strict(t: float, fam: str, gap, eng: list) -> bool:
    """memory_carry_eval.caught with the gaps of an absence overlapping by more than OVERLAP."""
    from munji_ai.eval.eval_rules_holter import MATCH_SEC

    for t2, f2, g2 in eng:
        if f2 != fam or abs(t - t2) > MATCH_SEC:
            continue
        if fam != "absence" or overlap(gap, g2) > OVERLAP:
            return True
    return False


def matched(alerts: list, eng: dict, strict: bool = False) -> dict:
    """{version: [each alert matched by that version's alerts with the beat model check]}: as memory_carry_eval's
    bar D (its family within 30 s; absence on gaps that overlap at all), or strict (by more than OVERLAP)."""
    fn = caught_strict if strict else E.caught
    return {v: [bool(fn(a["t"], a["family"], a.get("gap"), eng[v])) for a in alerts] for v in VERSIONS}


def now_gap(a: dict, eng_now: list) -> list | None:
    """The gap (samples of the record) of now's alert that matches the labelled alert as the eval matches, the
    nearest in time; None without one."""
    hits = [(abs(a["t"] - t2), g2) for t2, f2, g2 in eng_now
            if g2 and E.caught(a["t"], a["family"], a.get("gap"), [(t2, f2, g2)])]
    return [int(v) for v in min(hits, key=lambda h: h[0])[1]] if hits else None


def counts(alerts: list, hit: dict, key: str) -> dict:
    """{version: {family: real labelled alerts it matched}}, real by alert[key]."""
    return {v: dict(Counter(a["family"] for a, h in zip(alerts, hit[v]) if h and a[key])) for v in VERSIONS}


def recount(js: dict, done: dict) -> dict:
    """Bar D by source, each of VARIANTS. done: {record key: {"alerts": judged's, "hit": {"loose": matched's,
    "strict": matched's with strict}}}. A record not in done keeps the eval's counts in every variant: it has no
    real labelled absence alert, so neither the judge nor the matching changes it."""
    out = {}
    for tag, label in SOURCES:
        recs = {k: r for k, r in js.get("records", {}).items() if k.startswith(tag + "/")}
        if not recs:
            continue
        res = {}
        for name, real_key, match, _ in VARIANTS:
            real, got, lost = Counter(), {v: Counter() for v in VERSIONS}, []
            for k, r in sorted(recs.items()):
                d = done.get(k)
                if d:
                    real += Counter(a["family"] for a in d["alerts"] if a[real_key])
                    per = {v: Counter(c) for v, c in counts(d["alerts"], d["hit"][match], real_key).items()}
                else:
                    real += Counter(a["family"] for a in r.get("labelled", []) if a["real"])
                    per = {v: Counter(r[v][CHECK]["caught_real"]) for v in VERSIONS}
                for v in VERSIONS:
                    got[v] += per[v]
                if any(per["carry"].get(f, 0) < per["now"].get(f, 0) for f in FAMILIES):
                    lost.append(k.split("/", 1)[1])
            res[name] = {"real": dict(real), "matched": {v: dict(c) for v, c in got.items()}, "lost": lost}
        out[tag] = {"label": label, "records": len(recs), "variants": res}
    return out


# ------------------------------------------------------------------ one record, read and run again
def load(ds: str, name: str, raw: Path) -> tuple:
    """(signal, labelled beats, skip, symbols or None), as memory_carry_eval.record_job reads the record."""
    sig, beats, skip = BC.W.load(name, raw, ds)
    pos, sym = MW.labels_with_symbols(ds, name, raw, len(sig))
    return sig, np.asarray(beats, np.int64), skip, (sym if np.array_equal(pos, np.sort(beats)) else None)


def run_again(ds: str, name: str, raw: Path, gate_ckpt: Path, beat_ckpt: Path, sig, beats, skip, alerts) -> tuple:
    """({version: its alerts with the beat model check, (t, family, gap)}, whether both versions' labelled alerts
    are the eval's): the record under both versions, as memory_carry_eval.record_job runs it."""
    from munji_ai.eval import eval_rules_holter as H

    valid = ~H.missing_mask(ds, name, raw, len(sig))
    p5 = BC.RG.gate_blocks(gate_ckpt, sig)
    bm, covered, _ = BC.beat_model_beats(sig, p5, valid, BC.segmenter(beat_ckpt))
    runs = {}
    try:
        for v in VERSIONS:
            E.set_version(v)
            runs[v] = E.version_run(sig, beats, skip, p5, bm, covered)
    finally:
        E.set_version("now")
    ref = [(round(float(a["t"]), 3), a["family"]) for a in alerts]
    same = all([(round(float(t), 3), f) for t, f, _ in runs[v]["ref"]] == ref for v in VERSIONS)
    return {v: runs[v]["eng"][CHECK] for v in VERSIONS}, same


# ------------------------------------------------------------------ what it found
def summary(per: dict, out: dict, notes: list) -> list:
    alerts = [a for d in per.values() for a in d["alerts"] if a["family"] == "absence" and a["real_old"]]
    judged_ = [a for a in alerts if a.get("look")]
    took = [a for a in judged_ if not a["real_new"]]
    by_record = [a for a in took if a["look"].get("template_from") not in (None, "window")]
    kept = [a for a in alerts if a["real_new"]]
    lines = [f"Labelled absence alerts size05 called real: {len(alerts)}, in {len(per)} records",
             f"  the judge: {len(took)} no pause (the patient's own beats inside; {len(by_record)} of them with the "
             f"patient's beat from the record's nearest clean stretch), {len(kept)} kept real ("
             f"{sum(a['why_new'] == RC.NO_TEMPLATE for a in kept)} of them with no template to judge by)"]
    differs = [a for a in alerts if a.get("size05_differs")]
    if differs:
        lines.append(f"  size05 asked again no longer calls {len(differs)} real: "
                     + ", ".join(f"{a['key']} at {a['t']:.0f} s" for a in differs))
    if took:
        lines.append("  beats found in the gaps called no pause: shape median "
                     f"{_med(e['shape'] for a in took for e in a['look']['beats'])}, wide span "
                     f"{_med(e['wide'] for a in took for e in a['look']['beats'])}, size "
                     f"{_med(e['size'] for a in took for e in a['look']['beats'])}; longest piece left median "
                     f"{_med(a['look']['longest_sec'] for a in took)} s")
    touching = [a for a in alerts if a.get("matched") and a["matched"]["loose"]["now"]
                and not a["matched"]["strict"]["now"]]
    lines.append(f"  matched by now only through gaps that touch (150 ms or less shared): {len(touching)}"
                 + (" (" + ", ".join(f"{a['key'].split('/', 1)[1]} at {a['t']:.0f} s" for a in touching) + ")"
                    if touching else ""))
    lines.append(f"Records run again: {len(per)}"
                 + ("" if all(d["same"] for d in per.values()) else "; THE LABELLED ALERTS DIFFER FROM THE EVAL'S"))
    lines.append("  their counts as the eval matched them, with size05's verdicts, as the eval's: "
                 + ("yes" if all(d["counts_as_eval"] for d in per.values()) else
                    "NO: " + ", ".join(k for k, d in per.items() if not d["counts_as_eval"])))
    for tag, p in out.items():
        lines.append(f"{p['label']}: {p['records']} records")
        for name, _, _, words in VARIANTS:
            v = p["variants"][name]
            m, real = v["matched"], v["real"]
            lines.append(f"  D, {words}: " + ", ".join(
                f"{f} {m['now'].get(f, 0)} -> {m['carry'].get(f, 0)} of {real.get(f, 0)}" for f in FAMILIES)
                + "   " + ("ok" if not v["lost"] else "REAL ALERTS LOST: " + ", ".join(v["lost"])))
    if notes:
        lines.append("  not run: " + "; ".join(notes))
    lines.append("Bar B (CinC b187l's true bradycardia, lost) is not touched: MEMORY_CARRY stays off.")
    return lines


def headline(a: dict) -> str:
    d = a.get("look") or {}
    word = "real -> no pause" if a["real_old"] and not a["real_new"] else "still real"
    head, more = f"{a['key']}, absence at {a['t']:.0f} s: {word} ({a['why_new']})", []
    if d:
        src = d.get("template_from")
        more.append(f"labelled gap {d['gap_sec']:.1f} s, {len(d['beats'])} found, longest piece left "
                    f"{d['longest_sec']:.1f} s" + (f", the patient's beat from {src[0]:.0f} to {src[1]:.0f} s"
                                                   if isinstance(src, (list, tuple)) else ""))
    m = a.get("matched")
    if m:
        def yn(w, v):
            return "yes" if m[w][v] else "no"

        more.append(f"matched by now {yn('loose', 'now')} ({yn('strict', 'now')} over 150 ms), by carry "
                    f"{yn('loose', 'carry')} ({yn('strict', 'carry')})")
    return head + ("\n" + "; ".join(more) if more else "")


def draw(ax, bx, x: np.ndarray, t0: float, ann, sym, a: dict, head: str) -> None:
    """One alert: its window (the labels under it, the labelled gap shaded, the part searched barred under it, now's
    alert gap barred over it, the beats found circled), and the patient's beat against them over the wide span."""
    x = np.asarray(x, float)
    d = a.get("look") or {}
    tt = t0 + np.arange(len(x)) / FS
    bot, top = (float(v) for v in np.percentile(x, [0.5, 99.5]))
    h = max(top - bot, 0.2)
    if d:
        ax.axvspan(t0 + d["gap"][0] / FS, t0 + d["gap"][1] / FS, color=GAP_COLOUR, lw=0)
        ax.hlines(bot - 0.2 * h, t0 + d["searched"][0] / FS, t0 + d["searched"][1] / FS, color=SEARCH_COLOUR, lw=3)
    g = a.get("now_gap")
    if g:
        s = a.get("start", 0)
        ax.hlines(top + 0.18 * h, t0 + (g[0] - s) / FS, t0 + (g[1] - s) / FS, color=NOW_GAP_COLOUR, lw=2.5)
    ax.plot(tt, x, lw=0.6, color="0.25")
    ann = np.zeros(0, np.int64) if ann is None else np.asarray(ann, np.int64)
    sym = np.asarray(["?"] * ann.size if sym is None else sym, dtype=object)
    for k in [*MW.LABEL_COLOURS, None]:
        m = np.isin(sym, list(MW.LABEL_COLOURS), invert=True) if k is None else sym == k
        if np.any(m):
            ax.vlines(t0 + ann[m] / FS, bot - 0.14 * h, bot - 0.04 * h, color=MW.LABEL_COLOURS.get(k, MW.OTHER_COLOUR),
                      lw=1.4)
    found = np.asarray([e["at"] for e in d.get("beats", [])], np.int64)
    if found.size:
        ax.vlines(t0 + found / FS, top + 0.04 * h, top + 0.14 * h, color=FOUND_COLOUR, lw=1.6)
        ax.plot(t0 + found / FS, x[found], ls="none", marker="o", mfc="none", mec=FOUND_COLOUR, ms=8, mew=1.3)
    ax.set_title(head, fontsize=8, loc="left")
    ax.set_xlim(t0, t0 + len(x) / FS)
    ax.set_ylim(bot - 0.26 * h, top + 0.26 * h)
    ax.set_ylabel("mV", fontsize=8)
    ax.tick_params(labelsize=8)
    tplw = d.get("template_wide")
    if tplw is None:
        say = ("no template of the patient's beat\n(none in the window, none in the record)" if d
               else "size05 no longer calls it real")
        bx.text(0.5, 0.5, say, ha="center", va="center", fontsize=8, transform=bx.transAxes)
        bx.set_axis_off()
        return
    pre = int(round(RC.BMT.PRE_SEC * FS))
    ms = (np.arange(len(tplw)) - pre) * 1000.0 / FS
    for e in d["beats"]:
        p = e["at"]
        if p - pre >= 0 and p - pre + len(tplw) <= len(x):
            bx.plot(ms, x[p - pre:p - pre + len(tplw)], color=FOUND_COLOUR, lw=0.7, alpha=0.6)
    bx.plot(ms, tplw, color="black", lw=2)
    bx.axvline(0, color="0.7", lw=0.6)
    bx.set_title("patient's beat (black); found (orange)", fontsize=8, loc="left")
    bx.set_xlabel("ms from R", fontsize=8)
    bx.tick_params(labelsize=8)


def pictures(strips: list, out: Path) -> list:
    """The strips, PER_PAGE to a file; each (x, t0, ann, sym, alert, head)."""
    if not strips:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = ([Line2D([], [], color=c, lw=2) for c in [*MW.LABEL_COLOURS.values(), MW.OTHER_COLOUR]]
               + [Patch(color=GAP_COLOUR), Line2D([], [], color=SEARCH_COLOUR, lw=3),
                  Line2D([], [], color=NOW_GAP_COLOUR, lw=2.5),
                  Line2D([], [], ls="none", marker="o", mfc="none", mec=FOUND_COLOUR, ms=8)])
    names = ([f"label {k}" for k in MW.LABEL_COLOURS] + ["other label", "labelled gap", "part searched",
                                                         "now's alert gap", "found: the patient's own beat"])
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("real_*.png"):              # pages of an earlier run are not mixed in
        old.unlink()
    files = []
    for page in range(0, len(strips), PER_PAGE):
        part = strips[page:page + PER_PAGE]
        tall = 2.7 * len(part) + 0.7
        fig, axes = plt.subplots(len(part), 2, figsize=(15, tall), squeeze=False, gridspec_kw={"width_ratios": [4, 1]})
        for row, (x, t0, ann, sym, a, head) in zip(axes, part):
            draw(row[0], row[1], x, t0, ann, sym, a, head)
        axes[-1][0].set_xlabel("s in the record", fontsize=8)
        fig.legend(handles, names, loc="upper center", ncol=9, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / tall))
        f = out / f"real_{page // PER_PAGE + 1}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f))
    return files


def to_draw(a: dict) -> bool:
    """A pause the judge took away with the record's template, one now matched only through touching gaps, or one
    still real that now matched and carry did not (gaps overlapping by over 150 ms)."""
    if a["family"] != "absence" or not a["real_old"]:
        return False
    m, d = a.get("matched") or {}, a.get("look") or {}
    by_record = not a["real_new"] and d.get("template_from") not in (None, "window")
    touching = bool(m) and m["loose"]["now"] and not m["strict"]["now"]
    lost = bool(m) and a["real_new"] and m["strict"]["now"] and not m["strict"]["carry"]
    return by_record or touching or lost


# ------------------------------------------------------------------ the run
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verdict", type=Path, default=E.OUT / E.OUT_FILE, help="memory_carry_eval.py's results")
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=BM.EXTRA, help="where the new Icentia11k patients were fetched")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--out", type=Path, default=E.OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.verdict.exists():
        print(f"no {a.verdict}: run experiments/memory_carry_eval.py first")
        return 1
    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    js = json.loads(a.verdict.read_text())
    todo = to_judge(js)
    print(f"from {a.verdict}: {len(todo)} records with a labelled absence alert size05 called real", flush=True)
    per, strips, notes = {}, [], []
    for key, r in todo:
        tag, name = key.split("/", 1)
        raw = a.extra if tag == "icentia_new" else a.raw
        try:
            sig, beats, skip, sym = load(DS_OF[tag], name, raw)
            alerts = [{**b, "key": key} for b in judged(sig, beats, r["labelled"], r.get("size_mv"))]
            eng, same = run_again(DS_OF[tag], name, raw, a.gate_ckpt, a.beat_ckpt, sig, beats, skip, alerts)
            hit = {"loose": matched(alerts, eng), "strict": matched(alerts, eng, strict=True)}
            old = counts(alerts, hit["loose"], "real_old")
            per[key] = {"alerts": alerts, "hit": hit, "same": same,
                        "counts_as_eval": all(old[v] == {f: n for f, n in r[v][CHECK]["caught_real"].items() if n}
                                              for v in VERSIONS)}
            for i, b in enumerate(alerts):
                if b["family"] != "absence" or not b["real_old"]:
                    continue
                b["matched"] = {w: {v: hit[w][v][i] for v in VERSIONS} for w in hit}
                b["now_gap"] = now_gap(b, eng["now"])
                if to_draw(b):
                    s, e = b["start"], b["end"]
                    sel = (beats >= s) & (beats < e)
                    strips.append((sig[s:e], s / FS, beats[sel] - s, None if sym is None else sym[sel], b,
                                   headline(b)))
            took = sum(not b["real_new"] for b in alerts if b["real_old"])
            print(f"  {key}: {took} no pause  {time.time() - t0:.0f} s", flush=True)
        except Exception as e:                                   # report, do not stop the run
            notes.append(f"{key}: {type(e).__name__}: {e}")
    out = recount(js, per)
    lines = summary(per, out, notes)
    print("\nMEMORY_CARRY'S BAR D AGAIN, A REAL PAUSE JUDGED BY THE PATIENT'S OWN BEATS LOOKED FOR IN IT\n"
          + "\n".join(lines))
    files = pictures(strips, a.out / PIC_DIR)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps({"lines": lines, "bar_d": out, "records": per, "pictures": files,
                                              "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}; pictures: {', '.join(files) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
