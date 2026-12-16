"""The strip of a CinC 2015 alarm, every channel of the record, with the beats the reference found on the lead it
read: to look at cinc/v131l's true ventricular tachycardia alarm, which got no alert (task 7d, 16 December 2026).

    python experiments/cinc_strip.py                       # cinc/v131l, 280 to 310 s -> v131l_strip.png
    python experiments/cinc_strip.py --record t106s --out t106s_strip.png

Why. experiments/cinc_alarm_definition.py found no ventricular run in our beats in the 16 s before v131l's alarm
(beat model: 1 PVC of 20 beats; comparator: no unlike beat; ShockableNet's highest P 1.4e-8). Before anything is
said, the signal has to be looked at: is a VT there, on which lead, and what did our beats make of it.

What is drawn. The record (data/challenge2015, as export/app_golden_v2.py reads it): every channel, from --start to
--end (280 to 310 s: the 20 s before the alarm at 300 s and 10 s after it; the reference read the first 300 s only),
one row each, its name and units as the header gives them; a line at the alarm. On the lead the reference read
(eval_rules_challenge2015's pick, marked in its row's name): the beat model's beats in usable windows, by class
(N, PAC, PVC), and the detector's beats the comparator judged (unlike: a cross). From
exports/app_reference_golden_v2.json; nothing is run again. A grid of 0.2 s and 0.5 mV on the ECG rows.

Expected (written 16 December 2026, before the first run; ours, the hypotheses to be read off the picture):
  S1. the expert label is a true VT, so a run of 5 or more fast, wide beats is in the 16 s before 300 s on at least
      one ECG lead;
  S2. on the lead we read, that run is where our beats are few or marked N, so the beats of the run were missed or
      taken as normal.
How it is read (written before the run): the run plain on the lead we read, our beats N or missing there: our
models missed it (one case, a limit to record and look into). The run only on another lead: the lead (the patch has
one lead, CM5). No run any of us can see: we cannot judge it (no doctor here); it stays unexplained.

Result (16 December 2026, run on a team Mac at 72d2c72; v131l_strip.png is not in the repo; read by eye, no doctor):
  Printed. On V, the lead we read: the beat model's beats from 280.7 to 295.9 s one every 0.8 s (75 per minute), all
  N; then N at 296.66, N at 297.39, PVC at 298.48, N at 298.81 and N at 299.66 s. The comparator's last judged beat
  is at 295.94 s, every one alike. The case in the golden file ends at 300 s.
  Seen. On II a run of fast beats, unlike the normal ones, from about 296 to 299 s; the arterial pressure falls with
  it and comes back at 300 s, so the beats are real and not noise. On V the run is hardly seen: small waves, no beat
  like the normal ones. From 300 to 310 s every lead is back to the normal rhythm.
  S1. As expected: a run of fast beats on an ECG lead (II) in the 16 s before the alarm. Its width is not measured
      here; the label VT is the Challenge's experts'.
  S2. In part: on V our beats there are few and N (one PVC), but the run itself is hardly seen on V.
  Read by the rule written before the run: the run only on another lead, so the lead. And even if seen, it lasts
  about 3 s and ends by itself before 300 s: that is our NSVT, report only, where the Challenge alarms at 5 beats
  (the definition, as for t106s). Not our models. An idea had after the run, that the case ends at 300 s before our
  rules could confirm anything, is dropped: the run had ended before 300 s. For the limits table: a true run can be
  hardly seen on the one lead read (this V is not the patch's CM5, so what CM5 would show is not known).

Fixed (16 December 2026, evening): the picture shows --start to --end only. Before, the alarm's line at 300 s
was drawn in any window and stretched the axis to it, so a window before 300 s came out squeezed (t106s, 55 to
75 s); the line is now drawn only when the window holds 300 s.

Reads the record and the golden file; writes the picture (--out). Seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
CINC_DIR = Path("data/challenge2015")
GOLDEN = Path("exports/app_reference_golden_v2.json")
ALARM_S = 300.0
CLASS_COLOR = {"N": "#5E5E5E", "PAC": "#185FA5", "PVC": "#A32D2D"}


def find_record(cinc_dir: Path, name: str) -> str | None:
    hit = sorted(Path(cinc_dir).rglob(f"{name}.hea"))
    return str(hit[0].with_suffix("")) if hit else None


def our_beats(golden: Path, case: str) -> tuple:
    """(beat model beats [(t, class)], comparator beats [(t, unlike)]) of a case in the golden file, deduplicated."""
    doc = json.loads(Path(golden).read_text())
    exp = next(c["expected"] for c in doc["cases"] if c["name"] == case)
    seen, model = -1e9, []
    for row in exp["beat"]:
        if row.get("usable"):
            for centre, cls in row["beats"]:
                t = centre / FS
                if t > seen + C.BEAT_DEDUP_SEC:
                    model.append((t, cls))
                    seen = t
    seen, comp = -1e9, []
    for row in exp["comparator"]:
        for b in row.get("beats", []):
            t = b[0] / FS
            if t > seen + C.BEAT_DEDUP_SEC:
                comp.append((t, bool(b[2]) and bool(b[3])))
                seen = t
    return sorted(model), sorted(comp)


def draw(stem: str, model: list, comp: list, start: float, end: float, out: Path, title: str) -> dict:
    """The picture (module docstring); returns what it drew, for the printout."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import wfdb

    from munji_ai.eval import eval_rules_challenge2015 as E

    head = wfdb.rdheader(stem)
    fs = float(head.fs)
    rec = wfdb.rdrecord(stem, sampfrom=int(start * fs), sampto=min(int(end * fs), int(head.sig_len)))
    sig, names, units = rec.p_signal, list(rec.sig_name), list(rec.units)
    read = E._pick_lead(names)
    t = start + np.arange(sig.shape[0]) / fs
    n = len(names)
    fig, axes = plt.subplots(n, 1, figsize=(13.0, 1.7 * n + 0.6), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for k, ax in enumerate(axes):
        y = sig[:, k]
        ax.plot(t, y, lw=0.7, color="#2C2C2C")
        is_ecg = names[k].upper() in E.ECG_NAMES
        label = f"{names[k]} ({units[k]})" + ("  <- the lead we read" if k == read else "")
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
        if start <= ALARM_S <= end:                       # the alarm only when the window holds it
            ax.axvline(ALARM_S, color="#A32D2D", lw=0.8)
        if is_ecg:
            ax.set_xticks(np.arange(np.ceil(start / 0.2) * 0.2, end, 0.2), minor=True)
            lo, hi = np.nanmin(y), np.nanmax(y)
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                ax.set_yticks(np.arange(np.floor(lo / 0.5) * 0.5, hi + 0.5, 0.5), minor=True)
            ax.grid(which="minor", color="#F7C1C1", lw=0.3)
            ax.grid(which="major", color="#F09595", lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if k == read:
            lo, hi = np.nanmin(y), np.nanmax(y)
            lo, hi = (lo, hi) if np.isfinite(lo) and np.isfinite(hi) and hi > lo else (-1.0, 1.0)
            pad = 0.12 * (hi - lo)
            ax.set_ylim(lo - 2 * pad, hi + 2 * pad)          # room for the marks, clear of the trace
            for bt, cls in model:
                if start <= bt <= end:
                    ax.text(bt, hi + pad, cls[0] if cls != "PAC" else "A", color=CLASS_COLOR.get(cls, "#000000"),
                            ha="center", va="center", fontsize=8)
            for bt, unlike in comp:
                if start <= bt <= end:
                    ax.plot(bt, lo - pad, marker="x" if unlike else "|", color="#A32D2D" if unlike else "#5E5E5E",
                            ms=6, mew=1.0)
    axes[0].set_xlim(start, end)                          # the axes share x: the window, whatever is drawn
    axes[-1].set_xlabel("seconds from the record's start"
                        + (" (the alarm at 300 s, the red line)" if start <= ALARM_S <= end else ""))
    axes[0].set_title(title + "\nOn the lead we read: our beat model's beats above it (N, A = PAC, P = PVC; usable "
                      "windows only);\nthe detector's beats the comparator judged below it (| alike, x unlike)",
                      fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return {"channels": names, "read": names[read] if read is not None else None, "fs": fs,
            "xlim": tuple(float(v) for v in axes[0].get_xlim()),
            "beat_model": [(round(b, 3), c) for b, c in model if start <= b <= end],
            "comparator": [(round(b, 3), u) for b, u in comp if start <= b <= end]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", default="v131l")
    ap.add_argument("--start", type=float, default=280.0)
    ap.add_argument("--end", type=float, default=310.0)
    ap.add_argument("--cinc-dir", type=Path, default=CINC_DIR)
    ap.add_argument("--golden", type=Path, default=GOLDEN)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    stem = find_record(a.cinc_dir, a.record)
    if stem is None or not a.golden.exists():
        print(f"no {'record ' + a.record if stem is None else a.golden}")
        return 1
    import wfdb

    comments = " ".join(wfdb.rdheader(stem).comments or [])
    model, comp = our_beats(a.golden, f"cinc/{a.record}")
    out = a.out or Path(f"{a.record}_strip.png")
    got = draw(stem, model, comp, a.start, a.end, out, f"cinc/{a.record}: {comments}")
    print(f"channels: {', '.join(got['channels'])}; the lead we read: {got['read']}; {got['fs']:.0f} Hz; "
          f"drawn {got['xlim'][0]:g} to {got['xlim'][1]:g} s")
    print("our beat model's beats (t, class):", got["beat_model"])
    print("the detector's beats the comparator judged (t, unlike):", got["comparator"])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
