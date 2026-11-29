"""Bar C for the template comparator: the VT alert rule, run as the app runs it.

    python experiments/comparator_alert.py                  # Icentia11k val
    python experiments/comparator_alert.py --patients 20    # a quick look

Why a rhythm-level bar (29 November)
------------------------------------
Bar A judges beat by beat and failed on supraventricular beats (9.2%, limit
5%): aberrant beats look like PVCs by shape, and timing did not separate them
either (experiments/comparator_timing.py). The AHA goals that bar A's limits
come from (Kerber et al. 1997, as AAMI DF80 applies them) are set on rhythms,
not beats: specificity over 99% on normal sinus rhythm and over 95% on other
rhythms. An alert needs 80% of beats unlike the template for 30 s, so scattered
errors cannot raise one. This bar asks the question at that level. Bar A's
fail stays written down; this is an added bar, fixed before it was run.

What runs
---------
Icentia11k val patients (never trained or tuned on; the test split is never
read). The template is made from the first record as the app makes it at
patch-on (data/template_pairs.make_template); the rule then runs over the later
records the pairs were drawn from, continuously:
- beats from the app's detector (data/template_pairs.detect_all);
- each beat scored by the comparator against the patient's template; over the
  checkpoint's threshold is "unlike";
- the quality gate on 20 s windows (its own rule, config.GATE_MIN_P); a beat
  in an unusable window breaks the 30 s, as in the decision layer;
- the rule, as decision_layer._vt_check counts it: over the last 30 s of
  beats, all usable, rate over 100 bpm (60 x (beats - 1) / span) and 80% or
  more unlike. An alert starts when it first holds and ends when it has not
  held for 30 s.

Truth: the experts' beat labels. A 30 s stretch is VT when 80% or more of its
labelled beats are ventricular (the same definition, from the labels).

Changed after the first run (29 November), the limits untouched: the first run
judged stretches with almost no labels (Icentia11k leaves signal it cannot
read unlabelled): its 46 "false" alerts were all in such signal, plainly noise
about 100 times the template's size, and its 2 "VT stretches" were sinus
rhythm with one labelled PVC. Now a stretch is judged only when the experts
labelled 80% or more as many beats as the detector found; alerts in the rest
are counted on their own line, never dropped. And the rule has the size check
(models.template_comparator.size_limits, set from training patients): a "beat"
far bigger or smaller than any real beat counts as not ventricular, and 30 s
with under 80% of beats of a possible size are not judged.

Bar C (fixed 29 November, before running)
------------------------------------------
On 30 s stretches (a fixed grid) with a detected rate over 100 bpm, usable
throughout, that are not VT, grouped by the experts' rhythm label:
- normal sinus rhythm: specificity 99% or more (an alert on at most 1%);
- atrial fibrillation or flutter, and any other rhythm: 95% or more.
Reported with them: alerts per 24 h and how many were false, the patients
with most, true VT stretches found, and what the gate held back.

Reads only; writes checkpoints/template_comparator/bar_c.json.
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

from munji_ai import config as C  # noqa: E402
from munji_ai.data import preprocess as pp  # noqa: E402
from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.models import template_comparator as M  # noqa: E402
from munji_ai.rules import beat_match as bm  # noqa: E402

FS = C.TARGET_FS
WIN = C.window_samples("beat")                 # 20 s, the gate's unit here
SUSTAIN = C.VT_SUSTAINED_SEC                   # 30 s
MIN_BPM = C.VT_MIN_BPM                         # over 100
SHARE = C.VT_SUSTAINED_PVC_FRACTION            # 80%
SPEC = {"sinus": 0.99, "af": 0.95, "other": 0.95}
COVER = 0.80                                   # labelled beats per detected beat for a stretch to be judged
OUT = Path("checkpoints/template_comparator")


# ------------------------------------------------------------------ the rule
def rule_on(t: np.ndarray, unlike: np.ndarray, usable: np.ndarray, plaus: np.ndarray | None = None) -> np.ndarray:
    """For each beat, does the rule hold over the 30 s ending at it? With
    plaus (the size check), a beat of impossible size never counts as unlike,
    and 30 s with under 80% of beats of a possible size are not judged."""
    t = np.asarray(t, float)
    n = len(t)
    if n == 0:
        return np.zeros(0, bool)
    pl = np.ones(n, bool) if plaus is None else np.asarray(plaus, bool)
    cp = np.r_[0, np.cumsum(pl.astype(int))]
    cu = np.r_[0, np.cumsum((np.asarray(unlike, bool) & pl).astype(int))]
    cb = np.r_[0, np.cumsum(~np.asarray(usable, bool))]
    j0 = np.searchsorted(t, t - SUSTAIN, side="left")
    k = np.arange(n)
    cnt = k - j0 + 1
    span = t - t[j0]
    full = span >= SUSTAIN - 60.0 / MIN_BPM
    bpm = np.where(span > 0, 60.0 * (cnt - 1) / np.maximum(span, 1e-9), 0.0)
    share = (cu[k + 1] - cu[j0]) / cnt
    clean = (cb[k + 1] - cb[j0]) == 0
    sized = (cp[k + 1] - cp[j0]) / cnt >= SHARE
    return full & clean & sized & (bpm > MIN_BPM) & (share >= SHARE)


def episodes(t: np.ndarray, on: np.ndarray) -> list:
    """[(start, end)] in seconds: an alert starts when the rule first holds and
    ends once it has not held for 30 s (one alert per event)."""
    out, start, last = [], None, None
    for ti, o in zip(np.asarray(t, float), np.asarray(on, bool)):
        if o:
            if start is None:
                start = ti
            last = ti
        elif start is not None and ti - last > SUSTAIN:
            out.append((start, last))
            start = None
    if start is not None:
        out.append((start, last))
    return out


def rhythm_group(label: str | None) -> str:
    if label == "NSR":
        return "sinus"
    if label in ("AF", "AFL"):
        return "af"
    return "other"


def labelled(lab_t, lab_cls, n_detected: int, lo: float, hi: float) -> tuple:
    """(judged, VT) for [lo, hi): judged when the experts labelled 80% or more
    as many beats as the detector found there (Icentia11k leaves signal it
    cannot read unlabelled); VT when 80% or more of the labelled beats are
    ventricular."""
    lm = (lab_t >= lo) & (lab_t < hi)
    n_lab = int(lm.sum())
    judged = n_detected > 0 and n_lab >= COVER * n_detected
    return judged, bool(judged and (lab_cls[lm] == "PVC").mean() >= SHARE)


def stretches(t, on, usable, lab_t, lab_cls, rhythm_at, dur: float) -> list:
    """Every 30 s of the grid: (start, rate, usable, labelled, VT by the
    labels, rhythm group, alert inside)."""
    t = np.asarray(t, float)
    out = []
    for s in np.arange(0.0, dur - SUSTAIN + 1e-9, SUSTAIN):
        m = (t >= s) & (t < s + SUSTAIN)
        n = int(m.sum())
        if n < 2:
            continue
        span = t[m][-1] - t[m][0]
        bpm = 60.0 * (n - 1) / span if span > 0 else 0.0
        judged, vt = labelled(lab_t, lab_cls, n, s, s + SUSTAIN)
        out.append({"start": float(s), "bpm": float(bpm), "usable": bool(np.asarray(usable)[m].all()),
                    "labelled": judged, "vt": vt, "group": rhythm_group(rhythm_at(s + SUSTAIN / 2)),
                    "alert": bool(np.asarray(on)[m].any())})
    return out


# ------------------------------------------------------------------ one record
def _wide(x: np.ndarray, peaks: np.ndarray) -> tuple:
    wpre, W, lag = TP.wide_sizes(FS)
    pos = np.asarray(peaks, np.int64)
    ok = (pos - wpre - lag >= 0) & (pos - wpre + W + lag <= len(x))
    idx = (pos[ok] - wpre - lag)[:, None] + np.arange(W + 2 * lag)[None, :]
    return x[idx] if ok.any() else np.zeros((0, W + 2 * lag)), ok


def _method(t, unlike, usable, lab_t, lab_cls, rhythm_at, dur, plaus=None) -> dict:
    on = rule_on(t, unlike, usable, plaus)
    ep = episodes(t, on)
    truth, judged = [], []
    for s, _ in ep:
        n_det = int(((t >= s - SUSTAIN) & (t <= s)).sum())
        j, vt = labelled(lab_t, lab_cls, n_det, s - SUSTAIN, s + 1e-9)
        truth.append(vt)
        judged.append(j)
    return {"episodes": ep, "true": truth, "judged": judged,
            "episodes_no_gate": len(episodes(t, rule_on(t, unlike, np.ones(len(t), bool), plaus))),
            "stretches": stretches(t, on, usable, lab_t, lab_cls, rhythm_at, dur),
            "unlike": float(np.mean(unlike)) if len(t) else float("nan")}


def record_rule(x, lab_t, lab_cls, rhythm_at, tpl_wide, score_fn, gate_fn, thr: float,
                rule_tpl=None, keep: bool = False, limits=None) -> dict:
    """The rule over one record: the alert episodes (and which were true), the
    30 s stretches, and the alerts the gate held back, for the comparator (at
    the top level) and, with rule_tpl (the narrow Template), for the current
    rule (under "rule"), on the same beats and the same gate. score_fn(beats,
    tpl_wide) -> scores; gate_fn(windows (n, WIN)) -> usable (n,). limits: the
    size check (models.template_comparator.size_limits), None for none. With
    keep, "events" holds 40 s around each false alert, each alert in
    unlabelled signal, and each VT stretch, to look at."""
    x = np.asarray(x, float)
    lab_t, lab_cls = np.asarray(lab_t, float), np.asarray(lab_cls)
    peaks = TP.detect_all(x, FS)
    pre, L, blag = bm.sizes(FS)
    _, ok = _wide(x, peaks)
    ok &= (peaks - pre - blag >= 0) & (peaks - pre + L + blag <= len(x))
    peaks = peaks[ok]
    w, _ = _wide(x, peaks)
    t = peaks / FS
    score = np.asarray(score_fn(w, tpl_wide), float) if len(w) else np.zeros(0)
    nwin = len(x) // WIN
    usable_w = np.asarray(gate_fn(np.stack([pp.normalize(x[i * WIN:(i + 1) * WIN]) for i in range(nwin)])
                                  .astype(np.float32)), bool) if nwin else np.zeros(0, bool)
    wi = np.minimum(peaks // WIN, max(nwin - 1, 0))
    usable = (usable_w[wi] if nwin else np.zeros(len(peaks), bool)) & (peaks < nwin * WIN)
    dur = len(x) / FS
    plaus = M.plausible(M.size_ratio(w, tpl_wide, FS), limits) if len(w) else np.zeros(0, bool)
    out = {"hours": dur / 3600.0, "beats": len(t), "implausible": int((~plaus).sum()),
           **_method(t, score > thr, usable, lab_t, lab_cls, rhythm_at, dur, plaus)}
    rule_unlike = None
    if rule_tpl is not None:
        _, ext = bm.beat_windows(x, peaks, FS)
        rule_unlike = bm.unlike(*bm.match(ext, rule_tpl, FS)) if len(ext) else np.zeros(0, bool)
        out["rule"] = _method(t, rule_unlike, usable, lab_t, lab_cls, rhythm_at, dur, plaus)
    if keep:
        ev = [("false alert" if jd else "alert, unlabelled signal", s)
              for (s, _), tr, jd in zip(out["episodes"], out["true"], out["judged"]) if not tr]
        ev += [("VT stretch", st["start"] + SUSTAIN) for st in out["stretches"] if st["vt"]]
        out["events"] = []
        for kind, at in ev:
            lo, hi = max(0.0, at - 35.0), min(dur, at + 5.0)
            m = (t >= lo) & (t < hi)
            lm = (lab_t >= lo) & (lab_t < hi)
            out["events"].append({
                "kind": kind, "at": float(at), "lo": float(lo), "x": x[int(lo * FS):int(hi * FS)].astype(np.float32),
                "t": t[m] - lo, "score": score[m], "usable": usable[m],
                "rule": None if rule_unlike is None else rule_unlike[m],
                "lab_t": lab_t[lm] - lo, "lab_cls": lab_cls[lm], "tpl": np.asarray(tpl_wide, np.float32),
                "beats": w[m] if m.any() else np.zeros((0, w.shape[1] if len(w) else 1))})
    return out


def plot_events(events: list, path: Path, thr: float, top: int = 12) -> bool:
    """One row per event: the signal with each beat marked (red: the
    comparator calls it ventricular), the experts' V labels above, the gate's
    unusable beats shaded; beside it, the template and the event's beats."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    events = events[:top]
    if not events:
        return False
    wpre, W, lag = TP.wide_sizes(FS)
    fig, axs = plt.subplots(len(events), 2, figsize=(15, 2.1 * len(events)), squeeze=False,
                            gridspec_kw={"width_ratios": [6, 1]})
    for (a1, a2), e in zip(axs, events):
        xx = e["x"]
        tt = np.arange(len(xx)) / FS
        a1.plot(tt, xx, color="0.25", lw=0.6)
        top_y = float(np.percentile(xx, 99.5)) if len(xx) else 1.0
        for bt, sc, us in zip(e["t"], e["score"], e["usable"]):
            a1.axvline(bt, color="C3" if sc > thr else "C0", alpha=0.35 if sc > thr else 0.15, lw=1)
            if not us:
                a1.axvspan(bt - 0.2, bt + 0.2, color="0.8", alpha=0.5, lw=0)
        for lt, lc in zip(e["lab_t"], e["lab_cls"]):
            if lc != "N":
                a1.text(lt, top_y, {"PVC": "V", "PAC": "S"}.get(str(lc), "?"), fontsize=6, ha="center",
                        color="C3" if lc == "PVC" else "C2")
        a1.axvline(e["at"] - e["lo"], color="k", ls="--", lw=0.8)
        share = float((np.asarray(e["score"]) > thr).mean()) if len(e["score"]) else float("nan")
        lab_v = float((np.asarray(e["lab_cls"]) == "PVC").mean()) if len(e["lab_cls"]) else float("nan")
        a1.set_title(f"{e['pid']} {e['record']}  {e['kind']} at {e['at']:.0f} s   "
                     f"comparator unlike {100 * share:.0f}%   labelled V {100 * lab_v:.0f}%", fontsize=8, loc="left")
        a1.tick_params(labelsize=6)
        tw = (np.arange(W) - wpre) * 1000.0 / FS
        b = e["beats"]
        if len(b):
            for row in b[:: max(1, len(b) // 15)]:
                a2.plot(tw, row[lag:lag + W], color="C3", lw=0.4, alpha=0.5)
        a2.plot(tw, e["tpl"], color="k", lw=1.2)
        a2.set_title("template (black), beats; ms", fontsize=7)
        a2.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return True


def summarise(per_patient: dict, key: str | None = None) -> tuple:
    """(lines, passed) from {patient: [record results]}; key "rule" reads the
    current rule's results instead of the comparator's. Only stretches the
    experts labelled are judged; alerts in signal they left unlabelled are
    counted on their own line (noise the gate let through, as seen on 29
    November), never dropped."""
    if key:
        per_patient = {p: [dict(r[key], hours=r["hours"], implausible=r.get("implausible", 0),
                                beats=r.get("beats", 0)) for r in recs] for p, recs in per_patient.items()}
    lines, ok = [], True
    groups = defaultdict(lambda: [0, 0])
    hours = alerts = false = unlab = nogate = vt_st = vt_found = 0
    unl_st = unl_alert = beats = implaus = 0
    worst = []
    for pid, recs in per_patient.items():
        pf = 0
        for r in recs:
            hours += r["hours"]
            beats += r.get("beats", 0)
            implaus += r.get("implausible", 0)
            alerts += len(r["episodes"])
            judged = r.get("judged", [True] * len(r["true"]))
            for tr, jd in zip(r["true"], judged):
                if not tr and jd:
                    false += 1
                    pf += 1
                elif not tr:
                    unlab += 1
            nogate += r["episodes_no_gate"]
            for s in r["stretches"]:
                if not s.get("labelled", True):
                    if s["bpm"] > MIN_BPM and s["usable"]:
                        unl_st += 1
                        unl_alert += s["alert"]
                    continue
                if s["vt"]:
                    vt_st += 1
                    vt_found += s["alert"]
                    continue
                if s["bpm"] > MIN_BPM and s["usable"]:
                    groups[s["group"]][0] += 1
                    groups[s["group"]][1] += s["alert"]
        worst.append((pf, pid))
    names = {"sinus": "normal sinus rhythm", "af": "atrial fibrillation or flutter", "other": "other rhythms"}
    lines.append(f"  {len(per_patient)} patients, {hours:.1f} h of recording")
    for g in ("sinus", "af", "other"):
        n, a = groups[g]
        spec = 1.0 - a / n if n else float("nan")
        good = (not n) or spec >= SPEC[g]
        ok &= good
        lines.append(f"  {names[g]:<32} 30 s stretches over 100 bpm, not VT: {n:>6}, alert in {a:>4}  "
                     f"specificity {100 * spec:6.2f}% (at least {100 * SPEC[g]:.0f}%)  ->  "
                     f"{'PASS' if good else 'FAIL'}" + ("  (none in the data)" if not n else ""))
    per = (lambda k: 24.0 * k / hours) if hours else (lambda k: float("nan"))
    lines.append(f"  alerts: {alerts} ({per(alerts):.2f} per 24 h): false {false} ({per(false):.2f} per 24 h), "
                 f"in signal the experts left unlabelled {unlab} ({per(unlab):.2f} per 24 h); without the gate {nogate}")
    lines.append(f"  unlabelled 30 s stretches over 100 bpm that the gate passed: {unl_st}, alert in {unl_alert} "
                 f"(not judged: no truth; most are noise)")
    if beats:
        lines.append(f"  beats of impossible size (the size check): {implaus} of {beats} "
                     f"({100 * implaus / beats:.2f}%)")
    lines.append(f"  VT stretches by the labels (80%+ ventricular for 30 s, labelled): {vt_st}, alert in {vt_found}")
    top = [f"{p} {n}" for n, p in sorted(worst, reverse=True)[:5] if n]
    lines.append("  patients with most false alerts: " + (", ".join(top) or "-"))
    return lines, ok


def main(argv=None) -> int:
    from munji_ai.data.loader import BEAT_MAP, load_record
    from munji_ai.data.windows import rhythm_intervals
    from munji_ai.eval.gated_beat import combine, gate_scores
    from munji_ai.train import train_template_comparator as T

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--cache", type=Path, default=C.CACHE_DIR)
    ap.add_argument("--no-size-check", action="store_true", help="run without the size check (to compare)")
    ap.add_argument("--ckpt", type=Path, default=OUT / "template_comparator.pt")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--patients", type=int, default=None, help="only the first N val patients (a quick look)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--look", action="store_true",
                    help="also run the current rule on the same beats, and save pictures of every false alert "
                         "and every VT stretch (bar_c_false_alerts.png, bar_c_vt_stretches.png)")
    a = ap.parse_args(argv)
    for p in (a.ckpt, a.gate_ckpt):
        if not p.exists():
            print(f"missing {p}")
            return 1
    device = T.pick_device(a.device)
    model, ck = T.load_model(a.ckpt, device)
    thr = float(ck["threshold"])
    print(f"comparator {a.ckpt} (epoch {ck['epoch']}, threshold {thr:.3f}); gate {a.gate_ckpt}; device {device}")
    limits = None
    if not a.no_size_check:
        limits = ck.get("info", {}).get("size_limits")
        if limits is None:
            limits = T.train_size_limits(a.cache / "template_pairs_train.npz")
        print(f"size check: a beat counts only between {limits[0]:.3f} and {limits[1]:.2f} times the template")

    def score_fn(beats, tpl):
        out = []
        for i in range(0, len(beats), 20000):
            out.append(T.predict(model, M.pair_inputs(beats[i:i + 20000], tpl, FS), device))
        return np.concatenate(out) if out else np.zeros(0)

    def gate_fn(X):
        return combine(gate_scores(X, a.gate_ckpt), C.GATE_COMBINER, C.GATE_MIN_P["morphology"])

    jobs = TP.plan(("icentia11k",), a.raw).get("val", [])
    if a.patients:
        jobs = jobs[:a.patients]
    per_patient, t0, no_tpl = {}, time.time(), 0
    for k, (key, pid, names) in enumerate(jobs):
        first = load_record(key, names[0], a.raw)
        tpl, wide = TP.make_template(first, FS)
        if wide is None:
            no_tpl += 1
            continue
        recs = []
        for name in TP.later_records(names):
            rec = load_record(key, name, a.raw)
            cls = np.array([BEAT_MAP.get(s, "?") for s in rec.beat_symbols])
            lab_t = np.asarray(rec.beat_samples) / FS
            iv = rhythm_intervals(rec)

            def rhythm_at(sec, iv=iv):
                s = int(sec * FS)
                for lo, hi, lab in iv:
                    if lo <= s < hi:
                        return lab
                return None
            r = record_rule(rec.signal, lab_t, cls, rhythm_at, wide, score_fn, gate_fn, thr,
                            rule_tpl=tpl if a.look else None, keep=a.look, limits=limits)
            for e in r.get("events", []):
                e.update(pid=pid, record=name)
            recs.append(r)
        per_patient[pid] = recs
        if (k + 1) % 20 == 0 or k + 1 == len(jobs):
            print(f"  {k + 1}/{len(jobs)} patients, {time.time() - t0:.0f} s", flush=True)
    lines, ok = summarise(per_patient)
    if no_tpl:
        lines.insert(1, f"  {no_tpl} patients left out: no template from the first record")
    print(f"\nBAR C, the alert rule on Icentia11k val (threshold {thr:.3f})")
    print("\n".join(lines))
    print(f"  BAR C  ->  {'PASS' if ok else 'FAIL'}")
    out = {"passed": bool(ok), "threshold": thr, "lines": lines}
    if a.look:
        rl, rok = summarise(per_patient, "rule")
        print("\nTHE CURRENT RULE on the same beats, the same gate (for comparison; not a bar)")
        print("\n".join(rl))
        print(f"  (would be {'PASS' if rok else 'FAIL'})")
        out["rule_lines"] = rl
        ev = [e for recs in per_patient.values() for r in recs for e in r.get("events", [])]
        fa = sorted((e for e in ev if e["kind"] != "VT stretch"), key=lambda e: (e["kind"], e["pid"], e["record"],
                                                                              e["at"]))
        by_p = defaultdict(list)
        for e in fa:
            by_p[e["pid"]].append(e)
        pick = [e for es in by_p.values() for e in es[:3]]           # at most 3 per patient, so all show
        for name, items in (("bar_c_false_alerts.png", pick), ("bar_c_vt_stretches.png",
                                                               [e for e in ev if e["kind"] == "VT stretch"])):
            if plot_events(items, a.ckpt.parent / name, thr, top=16):
                print(f"  picture: {a.ckpt.parent / name} ({min(len(items), 16)} of {len(items)})")
    (a.ckpt.parent / "bar_c.json").write_text(json.dumps(out, indent=1))
    print(f"\n{time.time() - t0:.0f} s")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
