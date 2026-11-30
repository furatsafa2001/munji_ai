"""Bar S2: a VF/VT alert held for tremor must go out when real VF/VT starts.

    python experiments/notch_release.py                  # all sustained CUDB/VFDB episodes, 3 levels
    python experiments/notch_release.py --plot 8         # with pictures of late or lost ones

Bar S (own_beat_safety.py) checks that the own-beat check never starts a hold
in real VF/VT. It cannot check what ends a hold: no episode there is held
first. Here every sustained VF/VT episode of bar S is joined after tremor
that the check holds, the way it would happen to a patient.

What runs (fixed 30 November, before running; docs/notch_sign.md)
-----------------------------------------------------------------
- A composite per sustained (30 s or more) VF/VT episode of the train and val
  records of CUDB and VFDB (the test split is never read): 90 s of a
  development patient's Icentia11k later record (the 20 patients of the
  development check, never bar E's; from 600 s in), then the episode (up to
  60 s), joined with a 0.25 s cross-fade. Both in mV, as recorded.
- Motion tremor from the tremor TRAIN subjects from 20 s on (a patient who
  starts to tremble while monitored: the check has seen the beats before,
  as in the app) to the end, VF/VT included, at 6, 0 and -6 dB against the
  Icentia part's typical level, 3 bands in turn.
- Template: that patient's patch-on template (first record), as the app.
- ShockableNet: the fold model of checkpoints/shock_cv_aha that held the VF
  record out (as bar S), every 2.5 s; threshold 0.56, 4 of 6.
- The decision layer with the check off, and on (notch beats, two stages).
- VF onset: the join. Caught: an alert open at a window ending after the onset;
  delay: from the onset to the first such window.

Bar S2: no episode caught with the check off is lost with it, and none is
alerted more than 5.5 s later (the own beats gone 3 s, then the next 2.5 s
window). Judged on all composites; reported apart, the ones where a hold was
on at the onset (the ones this bar is for). If none was held, not judged.

Reads only; writes checkpoints/own_beat/bar_s2.json (and, with --plot,
bar_s2_late.png).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
SNRS = (6.0, 0.0, -6.0)
PRE_S, POST_MAX_S, FROM_S, FADE_S = 90.0, 60.0, 600.0, 0.25
TREMOR_FROM_S = 20.0
MAX_ADDED_S = C.OWN_BEAT_MAX_GAP_SEC + C.WINDOW_STRIDE_SEC["shockable"]     # 5.5 s
OUT = Path("checkpoints/own_beat")


def join(a: np.ndarray, b: np.ndarray, fade: int) -> np.ndarray:
    """a then b, the last `fade` samples of a crossing into the first of b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if fade <= 0:
        return np.concatenate([a, b])
    w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))
    mid = a[-fade:] * (1 - w) + b[:fade] * w
    return np.concatenate([a[:-fade], mid, b[fade:]])


def ramp(n: int, start_s: float, fade_s: float) -> np.ndarray:
    """0 before start_s, then up to 1 over fade_s (raised cosine)."""
    t = np.arange(n) / FS
    r = np.clip((t - start_s) / fade_s, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * r)


def delay_after(on: np.ndarray, ends: np.ndarray, onset: float, until: float) -> float | None:
    """Seconds from onset to the first window ending after it (and by `until`)
    with an alert open; None if there is none."""
    m = (ends > onset) & (ends <= until + 1e-9)
    hit = np.flatnonzero(on & m)
    return float(ends[hit[0]] - onset) if hit.size else None


def judge(rows: list) -> tuple:
    """(lines, passed)."""
    lines, ok_all = [], True
    by = defaultdict(list)
    for r in rows:
        by[r["snr"]].append(r)
    lines.append(f"  {'SNR':>5}{'episodes':>10}{'held at onset':>15}{'caught off':>12}{'caught on':>11}"
                 f"{'lost':>6}{'largest added':>15}{'held: largest':>15}")
    for snr in sorted(by, reverse=True):
        rs = by[snr]
        both = [r for r in rs if r["d_off"] is not None and r["d_on"] is not None]
        lost = [r for r in rs if r["d_off"] is not None and r["d_on"] is None]
        add = [r["d_on"] - r["d_off"] for r in both]
        add_h = [r["d_on"] - r["d_off"] for r in both if r["held_at_onset"]]
        worst = max(add) if add else 0.0
        lines.append(f"  {snr:>5.0f}{len(rs):>10}{sum(r['held_at_onset'] for r in rs):>15}"
                     f"{sum(r['d_off'] is not None for r in rs):>12}{sum(r['d_on'] is not None for r in rs):>11}"
                     f"{len(lost):>6}{worst:>14.1f}s{(max(add_h) if add_h else float('nan')):>14.1f}s")
        ok_all &= not lost and worst <= MAX_ADDED_S + 1e-9
        for r in lost + [r for r in both if r["d_on"] - r["d_off"] > MAX_ADDED_S + 1e-9]:
            lines.append(f"    {'LOST' if r['d_on'] is None else 'LATE'}: {r['record']} episode at {r['start_s']:.0f} s, "
                         f"{r['band']}, {r['patient']}")
    held = sum(r["held_at_onset"] for r in rows)
    judged = held > 0
    lines.append(f"  need: none lost and none more than {MAX_ADDED_S:g} s later; {held} composites held at the onset"
                 f"  ->  {('PASS' if ok_all else 'FAIL') if judged else 'NOT JUDGED (nothing was held)'}")
    return lines, ok_all and judged


def plot_late(looks: list, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(len(looks), 1, figsize=(14, 2.0 * len(looks)), squeeze=False)
    for ax, lk in zip(axes[:, 0], looks):
        tt = lk["t0"] + np.arange(len(lk["y"])) / FS - lk["onset"]
        ax.plot(tt, lk["y"], color="k", lw=0.5)
        ax.axvline(0, color="C3", lw=1)
        top = float(np.max(lk["y"]))
        for bt, own in lk["beats"]:
            ax.plot([bt - lk["onset"]] * 2, [top * 1.05, top * 1.3], color="C2" if own else "C3", lw=1)
        ax.set_title(f"{lk['title']}  (red line: VF/VT starts; ticks: green own, red other)", fontsize=8, loc="left")
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("seconds from the VF/VT onset")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=Path("checkpoints/shock_cv_aha"))
    ap.add_argument("--datasets", nargs="+", default=["cudb", "vfdb"])
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--tremor", type=Path, default=C.RAW_DIR / "tremordb")
    ap.add_argument("--patients", type=int, default=20, help="development patients (the first with a template)")
    ap.add_argument("--snrs", nargs="+", type=float, default=list(SNRS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", type=int, default=0)
    a = ap.parse_args(argv)
    for p in (a.models / "shockable_oof.npz", a.tremor):
        if not p.exists():
            print(f"missing {p}")
            return 1

    import torch
    from own_beat_safety import SUSTAINED_WINDOWS, episodes, folds_from_oof, run_layer, window_times
    from tremor_stress import at_snr, unique_beats

    from munji_ai.data import template_pairs as TP
    from munji_ai.data.loader import list_records, load_record
    from munji_ai.data.shockable_labels import scoring_flags
    from munji_ai.data.tremor_bank import BANDS, artifact, load_tremor, subject_split, tremor_track, unit_tremor
    from munji_ai.eval.false_alarm_rate import load_fold_models, window_scores
    from munji_ai.rules import notch_sign as NS

    device = torch.device(a.device)
    use = subject_split(load_tremor(a.tremor), "train")
    pieces = {b: [unit_tremor(r["x"], f) for r in use] for b, f in BANDS.items()}
    bands = list(BANDS)

    pats = []                                                    # (pid, hf template, 90 s of a later record)
    for key, pid, names in TP.plan(("icentia11k",), a.raw).get("val", []):
        if len(pats) >= a.patients:
            break
        _, wide = TP.make_template(load_record(key, names[0], a.raw), FS)
        hf = NS.hf_template(wide, FS) if wide is not None else None
        if hf is None:
            continue
        x = np.asarray(load_record(key, TP.later_records(names, 1)[0], a.raw, with_annotations=False).signal, float)
        lo = int(FROM_S * FS) if len(x) >= int((FROM_S + PRE_S) * FS) else 0
        pats.append((pid, hf, x[lo:lo + int(PRE_S * FS)]))
    if not pats:
        print("no development patients with a template")
        return 1

    folds, _ = folds_from_oof(a.models / "shockable_oof.npz", a.datasets, lambda ds: list_records(ds, a.raw))
    models = load_fold_models(a.models, device)
    win, stride = C.window_samples("shockable"), C.stride_samples("shockable")
    print(f"{len(models)} fold models from {a.models}; {len(pats)} development patients; tremor train subjects "
          f"{sorted({r['subject'] for r in use})}; levels {a.snrs} dB; bar: none lost, none later by over "
          f"{MAX_ADDED_S:g} s")

    rows, looks, k, t0 = [], [], 0, time.time()
    for ds in a.datasets:
        for _, name in sorted(x for x in folds if x[0] == ds):
            f = folds[(ds, name)]
            if f not in models:
                continue
            rec = load_record(ds, name, a.raw)
            xv = np.asarray(rec.signal, float)
            n_w = (len(xv) - win) // stride + 1                  # bar S's windows
            truth, _ = scoring_flags(rec, n_w)
            for e0, e1 in episodes(truth):
                if e1 - e0 < SUSTAINED_WINDOWS:
                    continue
                pid, hf, pre = pats[k % len(pats)]
                band = bands[k % len(bands)]
                k += 1
                s0 = e0 * stride
                seg = xv[s0:min((e1 - 1) * stride + win, s0 + int(POST_MAX_S * FS))]
                comp = join(pre, seg, int(FADE_S * FS))
                onset = (len(pre) - int(FADE_S * FS) / 2) / FS
                for si, snr in enumerate(a.snrs):
                    rng = np.random.default_rng([a.seed, k, si])
                    art = at_snr(pre, artifact("motion", tremor_track(pieces[band], len(comp), rng), None, rng), snr)
                    y = comp + art * ramp(len(comp), TREMOR_FROM_S, FADE_S)
                    s = window_scores(models[f], y, device)
                    ends = window_times(len(s))
                    wb = NS.notch_windows(y, FS, hf, ends)
                    on0, _, _ = run_layer(s, None, check=False)
                    on1, _, _ = run_layer(s, None, check=True, wbeats=wb)
                    held_state = run_layer.held_state
                    i_on = np.flatnonzero(ends > onset)
                    held_at = bool(i_on.size and held_state[max(i_on[0] - 1, 0)])
                    until = len(y) / FS
                    r = {"record": f"{ds}:{name}", "start_s": s0 / FS, "patient": pid, "band": band, "snr": snr,
                         "held_at_onset": held_at, "d_off": delay_after(on0, ends, onset, until),
                         "d_on": delay_after(on1, ends, onset, until)}
                    rows.append(r)
                    late = r["d_off"] is not None and (r["d_on"] is None or r["d_on"] - r["d_off"] > MAX_ADDED_S)
                    if late and len(looks) < a.plot:
                        lo = max(0, int((onset - 25) * FS))
                        hi = min(len(y), int((onset + 20) * FS))
                        u = unique_beats(wb)
                        looks.append({"y": y[lo:hi], "t0": lo / FS, "onset": onset,
                                      "beats": [(b[0], not b[1]) for b in u if lo / FS <= b[0] <= hi / FS],
                                      "title": f"{ds}:{name} at {s0 / FS:.0f} s after {pid}, {band} {snr:+.0f} dB: "
                                               f"{'LOST' if r['d_on'] is None else 'late'}"})
            print(f"  {ds} {name}: {k} episodes so far, {time.time() - t0:.0f} s", flush=True)

    lines, ok = judge(rows)
    lines = [f"BAR S2, a held tremor episode then real VF/VT: {k} sustained episodes x {len(a.snrs)} levels"] + lines
    print("\n" + "\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    if looks and plot_late(looks, OUT / "bar_s2_late.png"):
        print(f"  picture: {OUT / 'bar_s2_late.png'} ({len(looks)} composites)")
    (OUT / "bar_s2.json").write_text(json.dumps({"passed": bool(ok), "lines": lines, "rows": rows}, indent=1,
                                                default=float))
    print(f"\n{time.time() - t0:.0f} s")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
