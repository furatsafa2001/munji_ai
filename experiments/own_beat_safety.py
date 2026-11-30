"""Bar S for the own-beat check: is any real VF/VT alert lost or late?

    python experiments/own_beat_safety.py                         # CUDB and VFDB, notch-sign beats
    python experiments/own_beat_safety.py --datasets cudb vfdb nsrdb stdb edb fantasia
                                                                  # also false alarms on whole days
    python experiments/own_beat_safety.py --source comparator     # run 1's source (failed)

The own-beat check (config.OWN_BEAT_CHECK, decision_layer.on_shockable) holds
a VF/VT alert while the patient's own beats keep coming. That must never hold
a real one. This runs the decision layer twice on every record, with and
without the check, on the same ShockableNet scores, and compares.

What runs
---------
- Records: the train and val records of the shockable stage (the test split
  is never read), each scored by the ShockableNet fold model that held its
  patient out (--models: shockable_fold*.pt and shockable_oof.npz; the
  record-to-fold map is read from the out-of-fold file itself), every 2.5 s.
- Template: the app's patch-on template (template_pairs.templates_from_signal),
  from the first qualifying 10 s of the record outside any shockable,
  intermediate, VT, VF or noise stretch (10 s margin): the patient's own
  beat, as it would have been recorded before the event. No template: the
  check cannot hold anything on that record (counted).
- Beats (--source): "notch" (default, config.OWN_BEAT_SOURCE): the sharp
  peaks of each 5 s window, alike or unlike the template in the 15-40 Hz band
  (rules/notch_sign.py), each window processed on its own as the app does.
  "comparator" (run 1): the app's detector over the record, each beat judged
  by the template comparator (threshold and size check from its checkpoint);
  each window carries the beats inside it.
- Truth: the per-window shockable labels used for ShockableNet's own scoring
  (data/shockable_labels.scoring_flags). An episode is a run of shockable
  windows; sustained when 30 s or more (eval/false_alarm_rate.py).
- Caught: a VF/VT alert is open (sent, episode not over) in some window of
  the episode; delay: from the episode's first window to that window.

Bar S (run 1, 29 November, comparator): every sustained VF/VT episode
caught without the check is caught with it. FAILED.

Bar S for the notch sign (fixed 30 November, before running;
docs/notch_sign.md): every VF/VT episode caught without the check, of any
length, is caught with it (none lost), and none is alerted more than 5.5 s
later (MAX_ADDED_DELAY_S: the own beats gone 3 s, then the next 2.5 s
window; the most a check that sees no own beats in VF can add). Reported:
the delays (median, largest), alerts outside shockable stretches with and
without it, and how many episodes were held.

Reads only; writes checkpoints/own_beat/bar_s_<source>.json.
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
WIN = C.window_samples("shockable")
STRIDE = C.stride_samples("shockable")
STEP_S = C.WINDOW_STRIDE_SEC["shockable"]
SUSTAINED_S = 30.0
SUSTAINED_WINDOWS = int(np.ceil((SUSTAINED_S - C.WINDOW_SEC["shockable"]) / STEP_S)) + 1
TEMPLATE_MARGIN_S = 10.0
MAX_ADDED_DELAY_S = C.OWN_BEAT_MAX_GAP_SEC + STEP_S      # 3 s + 2.5 s
OUT = Path("checkpoints/own_beat")


def folds_from_oof(oof_path: Path, datasets, names_of) -> tuple:
    """(dataset, record) -> fold, from the out-of-fold file alone: the fold
    models in the same folder were trained with exactly this assignment. The
    record's dataset is the requested one that lists it (names_of(ds)); a
    name two of them list is left out and counted."""
    with np.load(oof_path, allow_pickle=False) as d:
        rec, fold = d["record"].astype(str), d["fold"].astype(int)
        ds_arr = d["dataset"].astype(str) if "dataset" in d.files else None
    out, ambiguous = {}, 0
    if ds_arr is not None:
        for ds, r, f in zip(ds_arr, rec, fold):
            if ds in datasets:
                out.setdefault((ds, r), int(f))
        return out, 0
    names = {ds: set(names_of(ds)) for ds in datasets}
    for r, f in zip(rec, fold):
        hits = [ds for ds in datasets if r in names[ds]]
        if len(hits) == 1:
            out.setdefault((hits[0], r), int(f))
        elif len(hits) > 1:
            ambiguous += 1
    return out, ambiguous


def window_times(n: int) -> np.ndarray:
    """End time of each ShockableNet window, in seconds."""
    return (np.arange(n) * STRIDE + WIN) / FS


def blocked_spans(flags: np.ndarray, intervals: list, margin: float = TEMPLATE_MARGIN_S) -> list:
    """(start s, end s) the template may not come from: flagged windows and
    VT, VF or noise intervals, each widened by margin."""
    out = []
    for i in np.flatnonzero(flags):
        s0 = i * STRIDE / FS
        out.append((s0 - margin, s0 + C.WINDOW_SEC["shockable"] + margin))
    for lo, hi, lab in intervals:
        if lab.startswith("V") or lab in C.AMBIGUOUS_RHYTHMS:
            out.append((lo / FS - margin, hi / FS + margin))
    return out


def episodes(truth: np.ndarray) -> list:
    """[(first window, end window exclusive)] of each run of shockable windows."""
    t = np.concatenate([[False], np.asarray(truth, bool), [False]])
    starts = np.flatnonzero(~t[:-1] & t[1:])
    ends = np.flatnonzero(t[:-1] & ~t[1:])
    return list(zip(starts.tolist(), ends.tolist()))


def run_layer(scores: np.ndarray, beats: list | None, check: bool, wbeats: list | None = None) -> tuple:
    """The decision layer over one record. beats: [(t, unlike, plausible)] for
    the record, or None (no template); or wbeats: the beats sent with each
    window (the notch sign's own lists). Returns (alarm open per window,
    alert window indices, held count)."""
    from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer

    dl = DecisionLayer(DecisionConfig(own_beat_check=check))
    ts = window_times(len(scores))
    bt = np.array([b[0] for b in beats]) if beats else np.zeros(0)
    on = np.zeros(len(scores), bool)
    held_state = np.zeros(len(scores), bool)          # a hold on after this window
    alerts = []
    for i, (t, p) in enumerate(zip(ts, scores)):
        if wbeats is not None:
            b = wbeats[i]
        elif beats is None:
            b = None
        else:
            lo, hi = np.searchsorted(bt, t - C.WINDOW_SEC["shockable"], "right"), np.searchsorted(bt, t, "right")
            b = beats[lo:hi]
        a = dl.on_shockable(float(t), float(p), None, usable=True, lead_off=False, beats=b)
        if any(x.kind in ("VF/VT", "VF", "VT") for x in a):
            alerts.append(i)
        on[i] = dl._shock_alert_open()
        held_state[i] = dl._shock_held
    run_layer.held = list(dl.vfvt_held)
    run_layer.held_state = held_state
    return on, alerts, len(dl.vfvt_held)


def score(on: np.ndarray, alerts: list, truth: np.ndarray, inter: np.ndarray) -> dict:
    """Episodes caught and their delays; alerts outside shockable stretches."""
    m = C.CONFIRMATION["vf"][1]
    out = {"episodes": [], "false": 0}
    for a, b in episodes(truth):
        hit = np.flatnonzero(on[a:b])
        out["episodes"].append({"start": a, "windows": b - a, "sustained": (b - a) >= SUSTAINED_WINDOWS,
                                "caught": bool(hit.size), "delay_s": float(hit[0] * STEP_S) if hit.size else None})
    for i in alerts:
        lo = max(0, i - m + 1)
        if not truth[lo:i + 1].any() and not inter[lo:i + 1].any():
            out["false"] += 1
    return out


def compare(without: dict, with_: dict) -> dict:
    """What the check changed on one record."""
    lost, added = [], []
    for e0, e1 in zip(without["episodes"], with_["episodes"]):
        if e0["caught"] and not e1["caught"]:
            lost.append(e0)
        elif e0["caught"] and e1["caught"]:
            added.append(e1["delay_s"] - e0["delay_s"])
    return {"lost": lost, "added_delay": added}


def summarise(rows: list) -> tuple:
    """(lines, passed) from per-record results."""
    tot = defaultdict(int)
    added, lost_list = [], []
    for r in rows:
        for e0, e1 in zip(r["without"]["episodes"], r["with"]["episodes"]):
            k = "sus" if e0["sustained"] else "short"
            tot[f"{k}_episodes"] += 1
            tot[f"{k}_caught_without"] += int(e0["caught"])
            tot[f"{k}_caught_with"] += int(e1["caught"])
        tot["false_without"] += r["without"]["false"]
        tot["false_with"] += r["with"]["false"]
        tot["held"] += r["held"]
        tot["no_template"] += int(not r["template"])
        tot["hours"] += r["hours"]
        added += r["changes"]["added_delay"]
        lost_list += [(r["record"], e) for e in r["changes"]["lost"]]
    sus_lost = sum(1 for _, e in lost_list if e["sustained"])
    worst = max(added) if added else 0.0
    ok = not lost_list and worst <= MAX_ADDED_DELAY_S + 1e-9 and tot["sus_episodes"] > 0
    lines = [f"BAR S, the own-beat check on real VF/VT ({len(rows)} records, {tot['hours']:.1f} h; "
             f"{tot['no_template']} without a template)",
             f"  sustained episodes   {tot['sus_episodes']:>4}   caught without the check "
             f"{tot['sus_caught_without']:>4}   with it {tot['sus_caught_with']:>4}   lost {sus_lost}",
             f"  shorter episodes     {tot['short_episodes']:>4}   caught without the check "
             f"{tot['short_caught_without']:>4}   with it {tot['short_caught_with']:>4}"]
    if added:
        a = np.asarray(added)
        lines.append(f"  added delay, episodes caught both ways: median {np.median(a):.1f} s, "
                     f"largest {a.max():.1f} s, {int((a > 0).sum())} of {len(a)} later")
    lines.append(f"  alerts outside shockable stretches: {tot['false_without']} without the check, "
                 f"{tot['false_with']} with it; episodes held: {tot['held']}")
    for rec, e in lost_list:
        lines.append(f"  LOST: {rec} window {e['start']} ({e['start'] * STEP_S:.0f} s), "
                     f"{e['windows'] * STEP_S:.0f} s, {'sustained' if e['sustained'] else 'shorter'}")
    lines.append(f"  need: no episode lost ({len(lost_list)} lost, {sus_lost} of them sustained) and none later "
                 f"by more than {MAX_ADDED_DELAY_S:g} s (largest {worst:.1f} s)  ->  {'PASS' if ok else 'FAIL'}")
    return lines, ok


def look(x, scores, beats, record, e0, e1, at, ev) -> dict:
    """30 s of signal ending 5 s after `at` (the first hold), with the beats
    and ShockableNet's scores, and what the check counted in its 17.5 s."""
    lo, hi = at - 30.0, at + 5.0
    span = C.WINDOW_SEC["shockable"] + (C.CONFIRMATION["vf"][1] - 1) * STEP_S
    bl = [b for b in (beats or []) if lo <= b[0] <= hi]
    inside = [b for b in (beats or []) if at - span < b[0] <= at]
    own = [b for b in inside if not b[1] and b[2]]
    all_bpm = 60.0 * (len(inside) - 1) / (inside[-1][0] - inside[0][0]) if len(inside) > 1 else float("nan")
    ts = window_times(len(scores))
    m = (ts >= lo) & (ts <= hi)
    return {"record": record, "start_s": e0["start"] * STEP_S, "long_s": e0["windows"] * STEP_S,
            "delay_without": e0["delay_s"], "delay_with": e1["delay_s"] if e1["caught"] else None,
            "at": at, "own": len(own), "own_bpm": float(ev.get("own_bpm", float("nan"))),
            "all_bpm": all_bpm, "own_share": len(own) / len(inside) if inside else float("nan"),
            "y": np.asarray(x[max(0, int(lo * FS)):int(hi * FS)], np.float32), "t0": max(0.0, lo),
            "beats": [(b[0], (not b[1]) and b[2]) for b in bl], "st": ts[m], "sp": np.asarray(scores)[m]}


def plot_looks(looks: list, path: Path) -> bool:
    """One row per episode: the signal, own beats (green ticks) and others
    (red), the 17.5 s the check judged (shaded), ShockableNet's score below."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    span = C.WINDOW_SEC["shockable"] + (C.CONFIRMATION["vf"][1] - 1) * STEP_S
    fig, axes = plt.subplots(len(looks), 1, figsize=(14, 2.0 * len(looks)), squeeze=False)
    for ax, lk in zip(axes[:, 0], looks):
        tt = lk["t0"] + np.arange(len(lk["y"])) / FS - lk["at"]
        ax.plot(tt, lk["y"], color="k", lw=0.5)
        ax.axvspan(-span, 0, color="C2", alpha=0.08)
        top = float(np.max(lk["y"])) if len(lk["y"]) else 1.0
        for bt, own in lk["beats"]:
            ax.plot([bt - lk["at"]] * 2, [top * 1.05, top * 1.3], color="C2" if own else "C3", lw=1)
        bot = float(np.min(lk["y"])) if len(lk["y"]) else -1.0
        ax.plot(lk["st"] - lk["at"], bot + (lk["sp"] - 1.0) * abs(bot) * 0.5, color="C0", lw=1)
        d1 = "LOST" if lk["delay_with"] is None else f"{lk['delay_with']:.0f} s"
        ax.set_title(f"{lk['record']}  episode at {lk['start_s']:.0f} s, {lk['long_s']:.0f} s long; alert delay "
                     f"{lk['delay_without']:.0f} s without the check, {d1} with it; held: {lk['own']} own beats, "
                     f"own {lk['own_bpm']:.0f} bpm, all beats {lk['all_bpm']:.0f} bpm", fontsize=8, loc="left")
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("seconds from the first hold (green: own beat; red: other; blue: P(shockable))")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=Path("checkpoints/shock_cv_aha"),
                    help="folder with shockable_fold*.pt and shockable_oof.npz (the deployed model's folds)")
    ap.add_argument("--source", default=C.OWN_BEAT_SOURCE, choices=("notch", "comparator"),
                    help="where the own beats come from")
    ap.add_argument("--comp-ckpt", type=Path, default=Path("checkpoints/template_comparator/template_comparator.pt"))
    ap.add_argument("--datasets", nargs="+", default=["cudb", "vfdb"])
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--plot", type=int, default=12, help="pictures of up to N episodes the check lost or delayed")
    a = ap.parse_args(argv)
    for p in (a.models / "shockable_oof.npz",) + ((a.comp_ckpt,) if a.source == "comparator" else ()):
        if not p.exists():
            print(f"missing {p}")
            return 1

    import torch

    from tremor_stress import App, unique_beats

    from munji_ai.data import template_pairs as TP
    from munji_ai.data.loader import load_record
    from munji_ai.data.shockable_labels import scoring_flags
    from munji_ai.data.windows import rhythm_intervals
    from munji_ai.data.loader import list_records
    from munji_ai.eval.false_alarm_rate import load_fold_models, window_scores
    from munji_ai.rules import notch_sign as NS

    device = torch.device(a.device)
    folds, ambiguous = folds_from_oof(a.models / "shockable_oof.npz", a.datasets,
                                      lambda ds: list_records(ds, a.raw))
    if ambiguous:
        print(f"  {ambiguous} out-of-fold rows left out: their record name is in two of the datasets")
    models = load_fold_models(a.models, device)
    if a.source == "comparator":
        app = object.__new__(App)                   # only the comparator part of the tremor test's app
        from munji_ai.train import train_template_comparator as T
        app.torch, app.T, app.device = torch, T, device
        app.comp, ck = T.load_model(a.comp_ckpt, device)
        app.thr, app.limits = float(ck["threshold"]), ck.get("info", {}).get("size_limits")
        src = f"comparator, threshold {app.thr:.3f}"
    else:
        src = (f"notch sign, {C.NOTCH_BAND_HZ[0]:g}-{C.NOTCH_BAND_HZ[1]:g} Hz, match {C.NOTCH_MATCH:g}")
    print(f"{len(models)} fold models from {a.models}; beats: {src}; a hold needs no gap over "
          f"{C.OWN_BEAT_MAX_GAP_SEC:g} s, every interval over {60 / C.OWN_BEAT_MAX_BPM:g} s, own beats over "
          f"{C.OWN_BEAT_MIN_SHARE:.0%} of all; bar: none lost, none later by over {MAX_ADDED_DELAY_S:g} s")

    rows, looks, t0 = [], [], time.time()
    for ds in a.datasets:
        keys = sorted(k for k in folds if k[0] == ds)
        if not keys:
            print(f"  {ds}: no records in the out-of-fold file, skipped")
            continue
        for j, (_, name) in enumerate(keys, 1):
            f = folds[(ds, name)]
            if f not in models:
                continue
            rec = load_record(ds, name, a.raw)
            x = np.asarray(rec.signal, float)
            s = window_scores(models[f], x, device)
            truth, inter = scoring_flags(rec, len(s))
            _, wide = TP.templates_from_signal(x, FS, blocked_spans(truth | inter, rhythm_intervals(rec)), None)
            beats, wb = None, None
            if wide is not None and a.source == "comparator":
                bt, un, pl = app.beats(x, wide)
                beats = list(zip(bt.tolist(), un.tolist(), pl.tolist()))
            elif wide is not None:
                hf = NS.hf_template(wide, FS)
                if hf is not None:
                    wb = NS.notch_windows(x, FS, hf, window_times(len(s)))
                    beats = unique_beats(wb)
            on0, al0, _ = run_layer(s, beats, check=False, wbeats=wb)
            on1, al1, held = run_layer(s, beats, check=True, wbeats=wb)
            held_list = run_layer.held
            w0, w1 = score(on0, al0, truth, inter), score(on1, al1, truth, inter)
            rows.append({"record": f"{ds}:{name}", "hours": len(x) / FS / 3600.0, "template": beats is not None,
                         "without": w0, "with": w1, "held": held, "changes": compare(w0, w1)})
            for e0, e1 in zip(w0["episodes"], w1["episodes"]):
                late = e0["caught"] and (not e1["caught"] or e1["delay_s"] > e0["delay_s"])
                if late and len(looks) < a.plot:
                    lo_t = window_times(len(s))[e0["start"]] - C.WINDOW_SEC["shockable"]
                    hi_t = lo_t + (e0["windows"] - 1) * STEP_S + C.WINDOW_SEC["shockable"]
                    h = [(t, ev) for t, ev in held_list if lo_t - 30 <= t <= hi_t]
                    at = h[0][0] if h else lo_t + 20
                    looks.append(look(x, s, beats, f"{ds}:{name}", e0, e1, at, h[0][1] if h else {}))
            print(f"  {ds:<6}{j:>4}/{len(keys)}  {name:<10} episodes {len(w0['episodes']):>3}  held {held:>3}  "
                  f"{'' if beats is not None else 'no template  '}{time.time() - t0:.0f} s", flush=True)

    lines, ok = summarise(rows)
    if looks:
        lines += ["", "Episodes lost or later with the check: what it saw when it held",
                  f"  {'record':<12}{'start s':>8}{'long s':>7}{'delay':>13}{'own beats':>10}{'own bpm':>8}"
                  f"{'all beats bpm':>14}{'own share':>10}"]
        for lk in looks:
            d0, d1 = lk["delay_without"], lk["delay_with"]
            lines.append(f"  {lk['record']:<12}{lk['start_s']:>8.0f}{lk['long_s']:>7.0f}"
                         f"{d0:>6.0f} > {('lost' if d1 is None else f'{d1:.0f}'):>4}{lk['own']:>10}"
                         f"{lk['own_bpm']:>8.0f}{lk['all_bpm']:>14.0f}{lk['own_share']:>10.0%}")
    print("\n" + "\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    if looks and plot_looks(looks, OUT / f"bar_s_held_{a.source}.png"):
        print(f"  picture: {OUT / f'bar_s_held_{a.source}.png'} ({len(looks)} episodes)")
    (OUT / f"bar_s_{a.source}.json").write_text(json.dumps({"passed": bool(ok), "lines": lines, "records": rows,
                                                            "datasets": a.datasets, "source": a.source,
                                                            "models": str(a.models)}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
