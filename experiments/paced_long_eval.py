"""Long paced recordings through MUNJI: the four paced records of the MIT-BIH Arrhythmia Database.

    caffeinate -i python experiments/paced_long_eval.py
    python experiments/paced_long_eval.py --records 107          # one record

The why and what it decides: docs/pacemaker_test.md, "Long paced records (MITDB)".

MITDB 102, 104, 107 and 217 are the paced records AAMI leaves out (EC57). On main they are in no split
(config.MITDB_PACED: DS1 develops the beat model, DS2 is the test); no model trained, was tuned or was
tested on them. 30 min each at 360 Hz, read on channel 0 (V5 in 102 and 104, MLII in 107 and 217) through
the model path at 250 Hz, with the cardiologists' beat labels ('/' paced, 'f' fusion of paced and normal).
PTB-XL gave 85% of paced 10 s records right; here the detector runs as in the app, on 40 s windows of a
continuous recording.

Per record, measured (no bar: nothing here is adopted):
    rate     the rate engine against the same rules on the labelled beats, window by window (as
             eval_rules_holter): within EC13 (10% or 5 bpm), as the mean per minute that is paced (80% or
             more paced or fusion beats), mixed or unpaced (pacemaker_test.minute_tags); false rate alerts,
             without and with the quality gate. Versions now, size, size05 (rate_gate_eval.py).
    beats    the detector on consecutive 40 s windows, each learning on its own as in the app: labelled
             beats found within 150 ms (ANSI/AAMI EC57), by label; detections with no label; the QRS size of
             each label.
    alerts   the app's emergency path (gate, ShockableNet as deployed, the template comparator from the
             patch-on template): VF/VT or WCT alerts with no ventricular event within 60 s.
    width    the wide-baseline model on the patch-on template.

Reads only; writes checkpoints/pacemaker/paced_long_eval.json. The test split is never read.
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

import pacemaker_test as PT  # noqa: E402
import rate_gate_eval as RG  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = Path("checkpoints/pacemaker")
# The paced records AAMI leaves out (ANSI/AAMI EC57); on main, config.MITDB_PACED, "in neither half" of the
# DS1/DS2 division. Listed here too, since this branch has no MITDB_PACED.
RECORDS = ("102", "104", "107", "217")
EC57_S = 0.15                               # ANSI/AAMI EC57: a beat is found within 150 ms of its label
EVENT_MARKS = ("(VT", "(VF", "(VFL")        # rhythm marks that explain an emergency alert
LABELS = ("/", "f", "N", "V")               # reported one by one; the rest pooled as "other"
PTBXL_PACED, PTBXL_UNPACED = 0.852, 0.974   # docs/pacemaker_test.md, run 1 (10 s records)


def read_record(raw: Path, name: str) -> dict:
    """The model-path signal, the lead, the raw channel and the labels of one MITDB record."""
    import wfdb

    from munji_ai.data.loader import _pick_channel, dataset_dir, load_record
    from munji_ai.data.registry import get
    from munji_ai.eval.eval_rules_holter import BEAT_SYMBOLS

    ds = get("mitdb")
    hea = next(dataset_dir(ds, raw).rglob(f"{name}.hea"), None)
    if hea is None:
        raise FileNotFoundError(f"mitdb/{name} not under {dataset_dir(ds, raw)} "
                                "(python -m munji_ai.data.download mitdb)")
    stem = str(hea.with_suffix(""))
    rec = wfdb.rdrecord(stem)
    ch = _pick_channel(ds, rec)
    x = np.asarray(load_record("mitdb", name, raw, with_annotations=False).signal, float)
    fs_in = float(rec.fs)
    ann = wfdb.rdann(stem, "atr")
    sym = np.asarray(ann.symbol)
    keep = np.isin(sym, list(BEAT_SYMBOLS))
    aux = [str(s).strip("\x00").strip() for s in (ann.aux_note or [""] * len(sym))]
    marks = [ann.sample[i] / fs_in for i, s in enumerate(aux) if s in EVENT_MARKS]
    return {"x": x, "lead": str(rec.sig_name[ch]), "raw": np.asarray(rec.p_signal[:, ch], float),
            "fs_in": fs_in, "t": np.asarray(ann.sample)[keep] / fs_in, "sym": sym[keep], "marks": marks}


def near(a: np.ndarray, b: np.ndarray, tol: int) -> np.ndarray:
    """For every a, is there a b within tol samples."""
    a, b = np.asarray(a, np.int64), np.sort(np.asarray(b, np.int64))
    if b.size == 0:
        return np.zeros(a.size, bool)
    i = np.clip(np.searchsorted(b, a), 1, b.size)
    left = np.abs(a - b[i - 1])
    right = np.abs(np.where(i < b.size, b[np.minimum(i, b.size - 1)], b[i - 1]) - a)
    return np.minimum(left, right) <= tol


def beat_hits(x: np.ndarray, t_lab: np.ndarray, sym: np.ndarray, ref_amp) -> dict:
    """The detector on consecutive 40 s windows: labelled beats found by label,
    detections with no label, and each label's QRS size."""
    from munji_ai.rules.rate_engine import detect_beats, qrs_amplitudes_mv

    win = int(C.RULES_WINDOW_SEC * FS)
    end = (len(x) // win) * win
    det = [np.asarray(detect_beats(x[s:s + win], FS, ref_amp)[0], np.int64) + s for s in range(0, end, win)]
    det = np.concatenate(det) if det else np.zeros(0, np.int64)
    lab = np.round(np.asarray(t_lab, float) * FS).astype(np.int64)
    inside = lab < end
    lab, sym = lab[inside], np.asarray(sym)[inside]
    tol = int(round(EC57_S * FS))
    hit = near(lab, det, tol)
    group = np.array([s if s in LABELS else "other" for s in sym])
    out = {"labels": {}, "detections": int(det.size), "extra": int((~near(det, lab, tol)).sum()),
           "minutes": end / FS / 60.0}
    for g in LABELS + ("other",):
        sel = group == g
        if sel.any():
            amp = qrs_amplitudes_mv(x, lab[sel], FS)
            out["labels"][g] = {"n": int(sel.sum()), "found": int(hit[sel].sum()),
                                "qrs_mv": float(np.median(amp)) if len(amp) else float("nan")}
    return out


def rate_windows(x: np.ndarray, lab: np.ndarray, missing: np.ndarray, ref_amp, p5) -> dict:
    """The engine and the same rules on the labelled beats, window by window;
    the engine's alerts without the gate and, with p5 (P(usable) per 5 s
    block), behind it."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules.rate_engine import RateReport, analyse

    win, step, blk = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS), C.window_samples("quality")
    cum = np.concatenate([[0], np.cumsum(missing)])
    dls = {g: DecisionLayer() for g in RG.GATES if g == "off" or p5 is not None}
    dl_ref = DecisionLayer()
    T, E, R = [], [], []
    alerts = {g: [] for g in dls}
    ref_alerts, held = [], 0
    for s in range(0, len(x) - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            for dl in list(dls.values()) + [dl_ref]:
                dl.on_rate(t, RateReport(), usable=True, lead_off=None, complete=False)
            continue
        eng, ref = analyse(x[s:s + win], FS, ref_amp), reference_report(lab, s, s + win)
        T.append(t)
        E.append(eng.bpm)
        R.append(ref.bpm)
        for g, dl in dls.items():
            usable = True
            if g == "on":
                seg = p5[s // blk:(s + win) // blk]
                usable = bool(seg.size and seg.mean() >= C.GATE_MIN_P["rhythm"])
                held += int(not usable)
            alerts[g] += [(t, FAMILY_OF[a.kind], a.severity) for a in dl.on_rate(t, eng, usable=usable, lead_off=None)
                          if a.severity != "info"]
        ref_alerts += [(t, FAMILY_OF[a.kind], a.severity) for a in dl_ref.on_rate(t, ref, usable=True, lead_off=None)
                       if a.severity != "info"]
    return {"t": np.asarray(T), "eng": np.asarray(E, float), "ref": np.asarray(R, float), "alerts": alerts,
            "ref_alerts": ref_alerts, "held": held, "windows": len(T)}


def rate_part(x, lab, t_lab, sym, missing, size, p5) -> dict:
    """Every distinct size once (rate_gate_eval.ref_of): EC13 per minute tag, false alerts."""
    n_min = int(np.ceil(len(x) / FS / 60.0))
    tags = PT.minute_tags(t_lab, sym, n_min)
    out, done = {"minutes": {PT.TAG[k]: int((tags == k).sum()) for k in (2, 1, 0)}}, {}
    for v in RG.VERSIONS:
        ref = RG.ref_of(v, size)
        if ref not in done:
            rw = rate_windows(x, lab, missing, ref, p5)
            ok = np.array([PT.ec13_ok(e, r) for e, r in zip(rw["eng"], rw["ref"])])
            hours = rw["windows"] * C.RULES_STRIDE_SEC / 3600.0
            res = {"ec13": {PT.TAG[k]: PT.per_minute(rw["t"], ok, tags, k).tolist() for k in (2, 1, 0)},
                   "ec13_all": float(ok.mean()) if ok.size else float("nan"), "hours": hours,
                   "gate_held": rw["held"] / max(rw["windows"], 1)}
            for g, ea in rw["alerts"].items():
                false = PT.false_rate_alerts(ea, rw["ref_alerts"])
                res[f"false|{g}"] = [{"t": a[0], "family": a[1], "severity": a[2]} for a in false]
                res[f"false_24h|{g}"] = len(false) * 24.0 / hours if hours else float("nan")
            done[ref] = res
        out[v] = done[ref]
    return out


def alerts_part(app, x, wide, t_lab, sym, marks, tags_of) -> dict:
    """The app's emergency alerts, and those with no ventricular event within 60 s."""
    events = PT.ventricular_events(t_lab, sym, marks)
    em = PT.emergencies(app, x, wide)
    rows = [{"t": float(t), "kind": g, "tag": tags_of(t), "explained": PT.explained(t, events)} for t, g in em]
    return {"emergencies": rows, "unexplained": [r for r in rows if not r["explained"]],
            "shock_pos": getattr(PT.emergencies, "shock_pos", 0), "shock_n": getattr(PT.emergencies, "shock_n", 0)}


def one_record(name: str, raw: Path, app, wmodel, wthr: float) -> dict:
    from munji_ai.data import template_pairs as TP

    r = read_record(raw, name)
    x = r["x"]
    lab = np.round(r["t"] * FS).astype(np.int64)
    missing = PT.frozen_mask(r["raw"], r["fs_in"], len(x))
    tpl, wide = TP.templates_from_signal(x, FS, (), TP.TEMPLATE_SEARCH_SEC)
    size = TP.patient_qrs_mv(wide, FS)
    tags = PT.minute_tags(r["t"], r["sym"], int(np.ceil(len(x) / FS / 60.0)))

    def tag_at(t):
        k = int(t // 60)
        return PT.TAG[int(tags[k])] if 0 <= k < len(tags) else "left out"

    p5 = app.gate_p(x) if app is not None else None
    out = {"record": name, "lead": r["lead"], "minutes_total": len(x) / FS / 60.0,
           "labels": dict(Counter(r["sym"].tolist())), "size_mv": size,
           "template_at": None if tpl is None else [float(tpl.start), float(tpl.end)],
           "template_tag": None if tpl is None else tag_at(tpl.start),
           "p_wide": PT.wide_call(wmodel, wthr, wide), "wide_threshold": wthr,
           "rate": rate_part(x, lab, r["t"], r["sym"], missing, size, p5),
           "beats": {v: beat_hits(x, r["t"], r["sym"], RG.ref_of(v, size)) for v in RG.VERSIONS}}
    if app is not None:
        out["alerts"] = alerts_part(app, x, wide, r["t"], r["sym"], r["marks"], tag_at)
    return out


def pooled_paced(recs: list, version: str = "now") -> dict:
    """EC13 per paced minute, all records together."""
    vals = [m for r in recs if "error" not in r for m in r["rate"][version]["ec13"].get("paced", [])]
    return {"minutes": len(vals), "mean": float(np.mean(vals)) if vals else float("nan")}


def report(recs: list) -> list:
    lines = []
    for r in recs:
        if "error" in r:
            lines.append(f"MITDB {r['record']}: {r['error']}")
            continue
        m = r["rate"]["minutes"]
        pw = r["p_wide"]
        lines.append(f"MITDB {r['record']} ({r['lead']}): {r['minutes_total']:.0f} min; minutes paced {m['paced']}, "
                     f"mixed {m['mixed']}, unpaced {m['unpaced']}; labels {r['labels']}")
        lines.append(f"  patch-on template: {r['template_tag'] or 'none'}"
                     + ("" if r["size_mv"] is None else f", QRS {r['size_mv']:.2f} mV")
                     + ("" if pw is None else f", P(wide) {pw:.2f} (wide at {r['wide_threshold']:.2f})"))
        for v in RG.VERSIONS:
            rr = r["rate"][v]
            parts = []
            for tag in ("paced", "mixed", "unpaced"):
                vals = rr["ec13"].get(tag, [])
                if vals:
                    parts.append(f"{tag} {np.mean(vals):.1%} ({len(vals)} min)")
            gate = (f"; behind the gate {rr['false_24h|on']:.1f} (held back {rr['gate_held']:.0%} of windows)"
                    if "false_24h|on" in rr else "")
            lines.append(f"  rate within EC13, {v:<6}: " + (", ".join(parts) or "-")
                         + f"; false rate alerts per 24 h {rr['false_24h|off']:.1f}{gate}")
        b = r["beats"]["now"]
        found = ", ".join(f"'{g}' {d['found'] / d['n']:.1%} of {d['n']} (QRS {d['qrs_mv']:.2f} mV)"
                          for g, d in b["labels"].items())
        lines.append(f"  beats found ('now'): {found}; detections with no label "
                     f"{b['extra'] / max(b['minutes'], 1e-9):.2f} per min")
        al = r.get("alerts")
        if al is not None:
            un = [f"{e['kind']} at {e['t']:.0f} s ({e['tag']})" for e in al["unexplained"]]
            lines.append(f"  emergency alerts {len(al['emergencies'])}, with no ventricular event within 60 s: "
                         f"{len(un)}" + (f" ({', '.join(un)})" if un else "")
                         + f"; ShockableNet positive windows {al['shock_pos']} of {al['shock_n']}")
        else:
            lines.append("  emergency alerts: not run (models missing)")
    pp = pooled_paced(recs)
    if pp["minutes"]:
        lines.append(f"\nAll paced minutes ('now'): rate within EC13 {pp['mean']:.1%} ({pp['minutes']} min). For "
                     f"comparison, 10 s PTB-XL records: paced {PTBXL_PACED:.1%}, unpaced {PTBXL_UNPACED:.1%}.")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--records", nargs="+", default=list(RECORDS))
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--shock-ckpt", type=Path, default=Path("checkpoints/shockable_final_aha/shockable_net.pt"))
    ap.add_argument("--comp-ckpt", type=Path, default=Path("checkpoints/template_comparator/template_comparator.pt"))
    ap.add_argument("--wide-ckpt", type=Path, default=Path("checkpoints/wide_baseline/wide_baseline.pt"))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    bad = [r for r in a.records if r not in RECORDS]
    if bad:
        print(f"only the paced records {RECORDS}, not {bad}: every other MITDB record is in a split")
        return 1
    app, wmodel, wthr = None, None, float("nan")
    miss = [str(p) for p in (a.gate_ckpt, a.shock_ckpt, a.comp_ckpt) if not p.exists()]
    if miss:
        print("missing " + ", ".join(miss) + ": the gate and the emergency alerts are not run")
    else:
        from tremor_stress import App

        app = App(a.gate_ckpt, a.shock_ckpt, a.comp_ckpt, a.device)
    if a.wide_ckpt.exists() and app is not None:
        from munji_ai.train.train_wide_baseline import load_model

        wmodel, ck = load_model(a.wide_ckpt, app.device)
        wthr = float(ck["threshold"])

    recs, t0 = [], time.time()
    for name in a.records:
        try:
            recs.append(one_record(name, a.raw, app, wmodel, wthr))
        except FileNotFoundError as e:
            recs.append({"record": name, "error": str(e)})
        print(f"  mitdb {name}: {time.time() - t0:.0f} s", flush=True)
    lines = report(recs)
    print("\nLONG PACED RECORDS, MITDB (docs/pacemaker_test.md)\n" + "\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paced_long_eval.json").write_text(json.dumps({"lines": lines, "records": recs}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {OUT / 'paced_long_eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
