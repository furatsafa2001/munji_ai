"""Development check for the notch sign. Development data only.

    python experiments/notch_dev.py                 # run 4: one stage against two (+K)
    python experiments/notch_dev.py --variants 0.90 0.90+T --plot 8    # run 3: the T-wave rule off and on
    python experiments/notch_dev.py --patients 3    # a quick look
    python experiments/notch_dev.py --variants 0.70 0.90      # runs 1 and 2: the two shape thresholds

Why (docs/notch_sign.md, bar E run 1): 700 of 805 tremor alerts were let go
because two "own" beats came 0.4 s or less apart. The picture showed extra
own beats where the recording has its own noise. Two causes are possible:
premature beats of the patient's own shape (real beats), or noise taken for
a beat (false). They need different fixes, so this counts which, against
Icentia11k's beat labels.

Two shape thresholds, both fixed before this run and not searched for:
  0.70  Medtronic Wavelet's nominal match (the first run's value)
  0.90  the project's own "alike" (rules/beat_match.py, ALIKE_C, chosen in
        experiments/template_wct.py on other data)
Only these two are compared, so nothing is tuned to this data.

Data: Icentia11k val patients already used in tremor runs 1 to 4 (the first
20 with a template; never --skip, so never the patients of bar E), their
first later record; motion tremor (the kind that raised the alerts) from the
tremor TRAIN subjects only, 3 bands, at 6, 0 and -6 dB, made as the tremor
test makes it. No model is run: ShockableNet is not needed to see the beats.

What is counted, per threshold and level:
- found: normal beats (label N) with an own beat within 0.15 s (the match
  window of WFDB's bxb, EC57's beat-by-beat comparison; run 1 used 75 ms,
  but our beat time is the sharpest point of the QRS, not the R peak the
  label marks, so it can sit further from it);
- false own beats per hour: own beats with no labelled beat within 0.15 s,
  split by when they come after the last labelled beat: 0.15 to 0.36 s
  (where a T wave is: Pan-Tompkins' 360 ms T-wave rule) or later;
- short intervals per hour (two own beats 0.4 s or less apart): "early beat"
  if both are labelled beats, else "false beat";
- hold-able: the share of 17.5 s spans where the decision layer's own-beat
  rule would hold (decision_layer._own_beat_hold, called as is), and why
  not when it would not.

Decision rule, fixed before running: 0.90 replaces 0.70 only if, pooled over
the tremor levels, it has fewer false own beats AND at least as many
hold-able spans. If the short intervals left are mostly early beats, the
interval rule is the next question, not the threshold. Either way bars S and
E are run again, bar E on patients never used (--skip 40).

Run 1 (30 November): 0.90 replaced 0.70 by the rule above. Its counts took
the same beat twice when two overlapping windows placed it a sample apart;
run 2 keeps beats as the decision layer does (notch_sign.sent_beats). The
hold-able shares came from the decision layer and were right.

Run 2: the false own beats per hour were the same with and without tremor
(Icentia11k does not label every beat, so that count is not reliable); the
pictures showed most false own beats about 0.35 s after a real beat, on its
T wave. In the 15-40 Hz band any short sharp event looks like the QRS, so
shape cannot tell them apart; slope can.

Run 3 (decision rule fixed before running): at 0.90, Pan-Tompkins' T-wave
rule (rules/notch_sign.py, config.NOTCH_T_WAVE) stays only if, pooled over
the tremor levels, it gives fewer short pairs with a false beat AND at least
as many hold-able spans. Also reported: the share of whole minutes in which
every span would hold, closer to what bar E asks (a held episode is checked
again every 2.5 s, and one failing span lets the alert go).

Run 3: the T-wave rule kept (short pairs with a false beat 192 -> 114 per
hour; hold-able spans 63% -> 67%). Whole minutes held stayed under half,
and 66% even without tremor: a hold judged afresh at every window ends at the
first false beat. Run 4 (reported, not a decision: a two-stage hold can only
hold more, so the safety bars decide, docs/notch_sign.md): +K, the hold
once started kept by the median interval.

Reads only; writes checkpoints/tremor/notch_dev.json (and, with --plot,
notch_dev_pairs.png).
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
VARIANTS = {"0.70": (0.70, False, False), "0.90": (0.90, False, False), "0.90+T": (0.90, True, False),
            "0.90+T+K": (0.90, True, True)}              # (shape threshold, T-wave rule, two-stage hold)
MINUTE = int(60.0 / C.WINDOW_STRIDE_SEC["shockable"])      # windows in a minute
SNRS = (6.0, 0.0, -6.0)
MATCH_S = 0.15
T_ZONE = (0.15, 0.36)                    # after a labelled beat: where its T wave is (Pan-Tompkins 360 ms)
SHORT_S = 60.0 / C.OWN_BEAT_MAX_BPM
OUT = Path("checkpoints/tremor")


def unique(per_window: list) -> list:
    """(time, unlike) of each beat as the decision layer keeps it."""
    from munji_ai.rules.notch_sign import sent_beats

    return [(t, un) for t, un, _ in sent_beats(per_window)]


def near(times: np.ndarray, ref: np.ndarray, tol: float = MATCH_S) -> np.ndarray:
    """For each time, the index of the nearest ref within tol, else -1."""
    times, ref = np.asarray(times, float), np.asarray(ref, float)
    out = np.full(len(times), -1, np.int64)
    if len(ref) == 0 or len(times) == 0:
        return out
    i = np.clip(np.searchsorted(ref, times), 1, max(len(ref) - 1, 1))
    left, right = ref[i - 1], ref[np.minimum(i, len(ref) - 1)]
    pick = np.where(np.abs(times - left) <= np.abs(right - times), i - 1, np.minimum(i, len(ref) - 1))
    ok = np.abs(ref[pick] - times) <= tol
    out[ok] = pick[ok]
    return out


def count(own: np.ndarray, lab_t: np.ndarray, lab_c: np.ndarray, sec: float, edge: float = 5.0) -> dict:
    """found / false / short-interval counts for one signal."""
    k = near(own, lab_t)
    inner = (lab_t > edge) & (lab_t < sec - edge)
    normal = inner & (lab_c == "N")
    got = np.zeros(len(lab_t), bool)
    got[k[k >= 0]] = True
    out = {"normal": int(normal.sum()), "found": int((got & normal).sum()), "false": int((k < 0).sum()),
           "pvc_own": int((got & inner & (lab_c == "V")).sum()), "early": 0, "false_pair": 0,
           "false_t": 0, "pair_t": 0}
    f = np.flatnonzero(k < 0)
    if len(f) and len(lab_t):
        prev = np.searchsorted(lab_t, own[f]) - 1
        since = np.where(prev >= 0, own[f] - lab_t[np.maximum(prev, 0)], np.inf)
        in_t = (since > T_ZONE[0]) & (since <= T_ZONE[1])
        out["false_t"] = int(in_t.sum())
        t_set = set(f[in_t].tolist())
    else:
        t_set = set()
    if len(own) > 1:
        close = np.flatnonzero(np.diff(own) <= SHORT_S)
        for j in close:
            a, b = k[j], k[j + 1]
            if a >= 0 and b >= 0 and a != b:
                out["early"] += 1
            else:
                out["false_pair"] += 1
                out["pair_t"] += int((j in t_set) or (j + 1 in t_set))
    return out


def holdable(per_window: list, ends: np.ndarray, keep: bool = False) -> dict:
    """The decision layer's own-beat rule at every window from 17.5 s on, as
    if ShockableNet were positive all the time. keep: the two stages (a hold
    once started is kept by the median rule, decision_layer._own_beat_hold
    with keep=True); without, every window is judged as a start."""
    from tremor_stress import why_not_held

    from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer

    dl = DecisionLayer(DecisionConfig(own_beat_check=True, own_beat_keep_median=keep))
    out = defaultdict(int)
    held = []
    state = False
    for te, b in zip(ends, per_window):
        dl.on_shockable(float(te), 0.0, None, usable=True, lead_off=False, beats=b)
        if te < ends[0] + dl._own_span():
            continue
        hold, ev = dl._own_beat_hold(float(te), keep=state)
        state = hold and keep
        held.append(hold)
        out["spans"] += 1
        out["held" if hold else "why:" + why_not_held(ev)] += 1
    h = np.asarray(held, bool)
    for i in range(0, len(h) - MINUTE + 1, MINUTE):            # whole minutes, every span held
        out["minutes"] += 1
        out["minutes_held"] += int(h[i:i + MINUTE].all())
    return out


def pair_shots(y, u, own, lab_t, lab_c, tpl, pid, n) -> list:
    """Up to n short pairs with a false beat: 4 s of signal around each, its
    notch band, the labels and the beats."""
    from munji_ai.rules import notch_sign as NS

    out = []
    k = near(own, lab_t)
    for j in np.flatnonzero(np.diff(own) <= SHORT_S) if len(own) > 1 else []:
        if k[j] >= 0 and k[j + 1] >= 0 and k[j] != k[j + 1]:
            continue
        c = 0.5 * (own[j] + own[j + 1])
        lo, hi = int((c - 2.0) * FS), int((c + 2.0) * FS)
        if lo < 0 or hi > len(y):
            continue
        seg = np.asarray(y[lo:hi], float)
        m = (lab_t >= c - 2) & (lab_t <= c + 2)
        out.append({"pid": pid, "c": c, "y": seg, "bp": NS.band(seg, FS), "spk": tpl.spk,
                    "labels": list(zip((lab_t[m] - c).tolist(), lab_c[m].tolist())),
                    "beats": [(t - c, un) for t, un in u if c - 2 <= t <= c + 2]})
        if len(out) >= n:
            break
    return out


def plot_shots(shots: list, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(len(shots), 1, figsize=(12, 2.0 * len(shots)), squeeze=False)
    for ax, sh in zip(axes[:, 0], shots):
        tt = np.arange(len(sh["y"])) / FS - 2.0
        ax.plot(tt, sh["y"], color="k", lw=0.6)
        sc = np.ptp(sh["y"]) / max(np.ptp(sh["bp"]), 1e-9) * 0.5
        ax.plot(tt, sh["bp"] * sc + np.min(sh["y"]) - 0.2 * np.ptp(sh["y"]), color="C0", lw=0.6)
        top = float(np.max(sh["y"]))
        for t, cls in sh["labels"]:
            ax.text(t, top * 1.02, cls, color="C4", fontsize=7, ha="center")
        for t, un in sh["beats"]:
            ax.plot([t, t], [top * 1.12, top * 1.3], color="C3" if un else "C2", lw=1.2)
        ax.set_title(f"{sh['pid']}  +6 dB tremor, t={sh['c']:.1f}s  (letters: labels; ticks: green own, red other; "
                     "blue: the 15-40 Hz band)", fontsize=8, loc="left")
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("seconds from the short pair")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--tremor", type=Path, default=C.RAW_DIR / "tremordb")
    ap.add_argument("--patients", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", nargs="+", default=["0.90+T", "0.90+T+K"], choices=list(VARIANTS),
                    help="compared in this order; the decision rule compares the first two")
    ap.add_argument("--plot", type=int, default=0, help="pictures of up to N short pairs (the last variant, +6 dB)")
    a = ap.parse_args(argv)

    from tremor_stress import WHY, at_snr

    from munji_ai.data import template_pairs as TP
    from munji_ai.data.loader import load_record
    from munji_ai.data.tremor_bank import BANDS, artifact, load_tremor, subject_split, tremor_track, unit_tremor
    from munji_ai.rules import notch_sign as NS

    if not a.tremor.exists():
        print(f"missing {a.tremor}")
        return 1
    use = subject_split(load_tremor(a.tremor), "train")
    if not use:
        print("no tremor recordings of the train subjects")
        return 1
    pieces = {b: [unit_tremor(r["x"], f) for r in use] for b, f in BANDS.items()}
    var = a.variants
    print(f"{len(use)} tremor recordings, train subjects {sorted({r['subject'] for r in use})}; "
          f"variants {var} (+T: Pan-Tompkins' T-wave rule; +K: the two-stage hold); motion tremor at {SNRS} dB")

    jobs = TP.plan(("icentia11k",), a.raw).get("val", [])
    tot = defaultdict(lambda: defaultdict(int))                     # (variant, level) -> counts
    hours = defaultdict(float)
    per_patient, shots = {}, []
    done, t0 = 0, time.time()
    for pi, (key, pid, names) in enumerate(jobs):
        if done >= a.patients:
            break
        first = load_record(key, names[0], a.raw)
        _, wide = TP.make_template(first, FS)
        tpl = NS.hf_template(wide, FS) if wide is not None else None
        if tpl is None:
            continue
        done += 1
        name = TP.later_records(names, 1)[0]
        rec = load_record(key, name, a.raw)
        clean = np.asarray(rec.signal, float)
        lab_t = np.asarray(rec.beat_samples, float) / FS
        lab_c = np.array([TP.cls_of(str(s)) or "?" for s in rec.beat_symbols])
        sec = len(clean) / FS
        ends = np.arange(C.WINDOW_SEC["shockable"], sec + 1e-9, C.WINDOW_STRIDE_SEC["shockable"])
        signals = [("clean", clean)]
        for bi, band in enumerate(BANDS):
            rng = np.random.default_rng([a.seed, pi, bi])
            art = artifact("motion", tremor_track(pieces[band], len(clean), rng), None, rng)
            for snr in SNRS:
                signals.append((f"{snr:+.0f} dB", clean + at_snr(clean, art, snr)))
        for level, y in signals:
            hours[level] += sec / 3600.0
            cache = {}
            for v in var:
                m, tw, kp = VARIANTS[v]
                key_ = (m, tw)
                if key_ not in cache:
                    cache[key_] = NS.notch_windows(y, FS, tpl, ends, match=m, t_wave=tw)
                wl = cache[key_]
                u = unique(wl)
                own = np.array([t for t, un in u if not un])
                c = count(own, lab_t, lab_c, sec)
                c.update(holdable(wl, ends, keep=kp))
                for k, n in c.items():
                    tot[(v, level)][k] += n
                if v == var[-1]:
                    pp = per_patient.setdefault(pid, defaultdict(float))
                    pp[level + " pairs"] += c["false_pair"]
                    pp[level + " spans"] += c["spans"]
                    pp[level + " held"] += c["held"]
                    if level == "+6 dB" and len(shots) < a.plot and not any(sh["pid"] == pid for sh in shots):
                        shots += pair_shots(y, u, own, lab_t, lab_c, tpl, pid, 1)
        print(f"  {done}/{a.patients} patients ({pid}), {time.time() - t0:.0f} s", flush=True)

    levels = ["clean"] + [f"{s:+.0f} dB" for s in SNRS]
    lines = [f"NOTCH SIGN, development data: {done} Icentia11k val patients (runs 1-4, never bar E's), "
             f"motion tremor of the train subjects, 3 bands pooled",
             f"  {'variant':>8}{'level':>9}{'hours':>7}{'found N':>9}{'PVC own':>9}{'short/h':>9}{'early':>7}"
             f"{'false':>7}{'T zone':>8}{'hold-able':>11}{'whole min':>11}"]
    for v in var:
        for lv in levels:
            s = tot[(v, lv)]
            h = max(hours[lv], 1e-9)
            sh = s["early"] + s["false_pair"]
            lines.append(f"  {v:>8}{lv:>9}{h:>7.1f}{s['found'] / max(s['normal'], 1):>9.1%}{s['pvc_own']:>9}"
                         f"{sh / h:>9.1f}{s['early']:>7}{s['false_pair']:>7}"
                         f"{s['pair_t'] / max(s['false_pair'], 1):>8.0%}{s['held'] / max(s['spans'], 1):>11.1%}"
                         f"{s['minutes_held'] / max(s['minutes'], 1):>11.1%}")
    lines.append(f"  short pairs: two own beats {SHORT_S:g} s or less apart; early: both labelled beats; false: "
                 f"not. T zone: share of those with the false beat {T_ZONE[0]:g} to {T_ZONE[1]:g} s after a "
                 "labelled beat. Whole min: minutes in which every 17.5 s span would hold.")
    lines += ["", "Why a span would not hold (tremor levels pooled)",
              f"  {'variant':>8}" + "".join(f"{w:>27}" for w in WHY)]
    pooled = {}
    for v in var:
        p = defaultdict(int)
        for lv in levels[1:]:
            for k, n in tot[(v, lv)].items():
                p[k] += n
        pooled[v] = p
        lines.append(f"  {v:>8}" + "".join(f"{p['why:' + w]:>27}" for w in WHY))
    if len(var) >= 2:
        lo, hi = pooled[var[0]], pooled[var[1]]
        th = sum(hours[lv] for lv in levels[1:])
        fewer = hi["false_pair"] < lo["false_pair"]
        more = hi["held"] / max(hi["spans"], 1) >= lo["held"] / max(lo["spans"], 1)
        same_beats = VARIANTS[var[0]][:2] == VARIANTS[var[1]][:2]
        head_ = ("Compared (reported only: the same beats, so the safety bars decide)" if same_beats
                 else "Decision rule (fixed before running)")
        lines += ["", f"{head_}, tremor levels pooled: {var[1]} against {var[0]}",
                  f"  short pairs with a false beat per hour: {lo['false_pair'] / th:.1f} and "
                  f"{hi['false_pair'] / th:.1f}  ->  fewer: {'yes' if fewer else 'no'}",
                  f"  hold-able spans: {lo['held'] / max(lo['spans'], 1):.1%} and {hi['held'] / max(hi['spans'], 1):.1%}"
                  f"  ->  at least as many: {'yes' if more else 'no'}",
                  f"  whole minutes held: {lo['minutes_held'] / max(lo['minutes'], 1):.1%} and "
                  f"{hi['minutes_held'] / max(hi['minutes'], 1):.1%} (reported)",
                  f"  -> {var[1] + ' kept' if fewer and more else var[0] + ' stays'}" if not same_beats else
                  f"  -> whole minutes held go from {lo['minutes_held'] / max(lo['minutes'], 1):.1%} to "
                  f"{hi['minutes_held'] / max(hi['minutes'], 1):.1%}"]
    lines += ["", f"Per patient, {var[-1]}: short pairs with a false beat, and hold-able spans",
              f"  {'patient':<22}{'clean pairs':>13}{'+6 dB pairs':>13}{'clean hold':>12}{'+6 dB hold':>12}"]
    for pid, v in sorted(per_patient.items(), key=lambda kv: -kv[1]["+6 dB pairs"]):
        lines.append(f"  {pid:<22}{v['clean pairs']:>13.0f}{v['+6 dB pairs']:>13.0f}"
                     f"{v['clean held'] / max(v['clean spans'], 1):>12.0%}{v['+6 dB held'] / max(v['+6 dB spans'], 1):>12.0%}")
    print("\n" + "\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    if shots and plot_shots(shots, OUT / "notch_dev_pairs.png"):
        print(f"  picture: {OUT / 'notch_dev_pairs.png'} ({len(shots)} short pairs, one per patient, {var[-1]})")
    (OUT / "notch_dev.json").write_text(json.dumps(
        {"lines": lines, "patients": done, "tremor_recordings": [r["name"] for r in use], "variants": var,
         "counts": {f"{v}|{lv}": dict(tot[(v, lv)]) for v in var for lv in levels}}, indent=1))
    print(f"\n{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
