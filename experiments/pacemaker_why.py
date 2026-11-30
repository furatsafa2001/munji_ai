"""Why the heart rate fails on paced records, and what SDDB 32's pacing is. Reads only.

    python experiments/pacemaker_why.py

Needs checkpoints/pacemaker/pacemaker_test.json (experiments/pacemaker_test.py,
run 1: bar P1 failed on PTB-XL). The sorting below was set on 30 November,
before any single record was looked at (docs/pacemaker_test.md).

PTB-XL, every record the test judged. The rate is measured again from the
same V5 at 250 Hz (it must match the test's), and each record the test called
wrong is sorted, in this order:
  no rate        the engine gave no rate.
  extra beats    2 or more beats over 12SL's QRS count (QRS_Count_Global;
                 Uni-G's when 12SL has none).
  missed beats   2 or more beats under it; how many of these had beats under
                 EC13's 0.15 mV floor is shown.
  averaging      the count is right (within 1) and the engine's own beats give
                 the right rate when averaged as 12SL does (mean RR): the
                 median of an uneven rhythm is not its mean.
  other          the count is right but the rate is not, even averaged.
  (With no count at all: averaging if the mean-RR rate is right, else extra
  or missed beats by whether it is above or below 12SL's.)
Beside that, for every record: reference unsure when GE 12SL and Glasgow
Uni-G (HR_Ventr_Global, two independent programs) differ by more than EC13's
10% or 5 bpm; and atrial fibrillation or flutter (PTB-XL cardiologists'
statements AFIB, AFLT). The bar's verdict does not change: the shares without
the unsure records or without AF are shown to understand it, not to judge.

Picture: the 8 paced records furthest off: V5 as MUNJI sees it with the beats
it found (red), and the raw V5 at 500 Hz under it (grey: pacing spikes show
there).

SDDB 32 (PhysioNet clinical table: sinus with intermittent demand ventricular
pacing; CPR at the cardiac arrest; VF at 16:45:18): where its paced minutes
are against the arrest, and 10 s strips: one an hour before the arrest and
three from the paced stretch after it, each with the annotated beats and what
the rate engine and the same rules on the annotated beats report over the
40 s around it.

Writes checkpoints/pacemaker/pacemaker_why.json, pacemaker_why_ptbxl.png and
pacemaker_why_sddb32.png.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pacemaker_test as PT  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT = PT.OUT
AF_CODES = {"AFIB", "AFLT"}
COUNT_TOL = 1                                   # beats: a 10 s record's edges can add or lose one
VF_ONSET_32 = 16 * 3600 + 45 * 60 + 18          # s, PhysioNet SDDB clinical table
REASONS = ("no rate", "extra beats", "missed beats", "averaging", "other")
FEATURES = ("RR_Mean_Global", "HR_Ventr_Global", "QRS_Count_Global")


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def classify(med: float, mean: float, ref: float, n_ours: int, n_ref: float) -> str:
    """Why one record's rate is wrong, in the order set in the module docstring."""
    if not np.isfinite(med):
        return "no rate"
    if np.isfinite(n_ref):
        d = n_ours - n_ref
        if d > COUNT_TOL:
            return "extra beats"
        if d < -COUNT_TOL:
            return "missed beats"
        return "averaging" if PT.ec13_ok(mean, ref) else "other"
    if PT.ec13_ok(mean, ref):
        return "averaging"
    return "extra beats" if np.isfinite(mean) and mean > ref else "missed beats"


def unsure(a: float, b: float) -> bool:
    """Two references that differ by more than EC13's tolerance (both present)."""
    return bool(np.isfinite(a) and np.isfinite(b) and not PT.ec13_ok(a, b))


def features(raw: Path) -> tuple:
    """({"12sl": {ecg_id: {column: value}}, "unig": ...}, {source: columns found})."""
    data, cols = {}, {}
    for src in ("12sl", "unig"):
        f = raw / "ptbxl_plus" / "features" / f"{src}_features.csv"
        if not f.exists():
            continue
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            names = rd.fieldnames or []
            idc = "ecg_id" if "ecg_id" in names else names[0]
            have = [c for c in FEATURES if c in names]
            d = {}
            for r in rd:
                k = _num(r.get(idc))
                if np.isfinite(k):
                    d[int(k)] = {c: _num(r.get(c)) for c in have}
        data[src], cols[src] = d, have
    return data, cols


def database(raw: Path) -> dict:
    """{ecg_id: (statement codes, path of the 500 Hz record)}."""
    out = {}
    with open(raw / "ptbxl" / "ptbxl_database.csv", newline="") as f:
        for r in csv.DictReader(f):
            codes = ast.literal_eval(r["scp_codes"]) if r.get("scp_codes") else {}
            out[int(float(r["ecg_id"]))] = (set(codes), str(raw / "ptbxl" / r["filename_hr"]))
    return out


def measure(path: str) -> dict:
    """The engine's rate on one record, as the test measured it, plus the mean-RR rate and the beats."""
    from munji_ai.data import preprocess as pp
    from munji_ai.data.wide_templates import _read_v5
    from munji_ai.rules.rate_engine import analyse, detect_beats

    x, fs = _read_v5(path)
    y = pp.model_path(np.asarray(x, float), fs)
    rep = analyse(y)
    rr = np.asarray(rep.rr_sec, float)
    return {"med": float(rep.bpm), "mean": float(60.0 / rr.mean()) if rr.size else float("nan"),
            "n": int(rep.n_beats), "rejected": int(rep.n_rejected), "peaks": detect_beats(y, FS)[0] / FS,
            "x": np.asarray(x, float), "fs": int(fs), "y": y}


def one(row: dict, db: dict, feats: dict, keep: bool = False) -> dict:
    codes, path = db[row["ecg_id"]]
    m = measure(path)
    f12 = feats.get("12sl", {}).get(row["ecg_id"], {})
    fug = feats.get("unig", {}).get(row["ecg_id"], {})
    n_ref = f12.get("QRS_Count_Global", float("nan"))
    if not np.isfinite(n_ref):
        n_ref = fug.get("QRS_Count_Global", float("nan"))
    ref = row["ref_bpm"]
    out = {"ecg_id": row["ecg_id"], "fold": row["fold"], "ref": ref, "med": m["med"], "mean": m["mean"],
           "same_as_test": bool(np.isclose(m["med"], row["eng_bpm"], equal_nan=True)),
           "beats": m["n"], "ref_beats": n_ref, "rejected": m["rejected"], "wrong": not row["ok"],
           "hr_12sl": f12.get("HR_Ventr_Global", float("nan")), "hr_unig": fug.get("HR_Ventr_Global", float("nan")),
           "af": bool(codes & AF_CODES), "codes": sorted(codes)}
    out["unsure"] = unsure(out["hr_unig"], out["hr_12sl"])
    out["why"] = classify(m["med"], m["mean"], ref, m["n"], n_ref) if out["wrong"] else ""
    if keep:
        out["_m"] = m
    return out


def summary(rows: list, name: str) -> list:
    wrong = [r for r in rows if r["wrong"]]
    why = Counter(r["why"] for r in wrong)
    lines = [f"  {name}: rate wrong {len(wrong)} of {len(rows)}"]
    lines.append("    why: " + ", ".join(f"{k} {why[k]}" for k in REASONS if why[k])
                 + (f"  (missed beats with some under 0.15 mV: "
                    f"{sum(r['why'] == 'missed beats' and r['rejected'] > 0 for r in wrong)})"
                    if why["missed beats"] else ""))
    lines.append(f"    reference unsure (12SL and Uni-G differ): {sum(r['unsure'] for r in wrong)} of the wrong, "
                 f"{sum(r['unsure'] for r in rows)} of all; no Uni-G rate: "
                 f"{sum(not np.isfinite(r['hr_unig']) for r in rows)}")
    af = [r for r in rows if r["af"]]
    no = [r for r in rows if not r["af"]]
    right = (lambda v: f"{np.mean([not r['wrong'] for r in v]):.0%}" if v else "-")
    lines.append(f"    AF or flutter: {len(af)} of {len(rows)}; rate right with it {right(af)}, without {right(no)}")
    return lines


def ptbxl(raw: Path, test: dict, plot_n: int) -> tuple:
    part = next((p for p in test["parts"] if p.get("part") == "ptbxl"), None)
    if part is None:
        return ["PTB-XL: not in the test's results"], {}, []
    db = database(raw)
    feats, cols = features(raw)
    res, keep = {}, {}
    for g in ("paced", "unpaced"):
        res[g] = []
        for row in part["rows"][g]:
            if "error" in row:
                continue
            r = one(row, db, feats, keep=(g == "paced" and not row["ok"]))
            if "_m" in r:
                keep[r["ecg_id"]] = r.pop("_m")
            res[g].append(r)
    lines = [f"PTB-XL (features found: 12SL {cols.get('12sl', [])}, Uni-G {cols.get('unig', [])})"]
    off = sum(not r["same_as_test"] for g in res for r in res[g])
    if off:
        lines.append(f"  WARNING: {off} records measured differently from the test")
    for g in ("paced", "unpaced"):
        lines += summary(res[g], g)
    lines.append("  to understand only (the verdict stays FAIL):")
    for label, pick in (("both references agree", lambda r: not r["unsure"]), ("no AF or flutter", lambda r: not r["af"])):
        b = PT.p1_binary(np.array([not r["wrong"] for r in res["paced"] if pick(r)], bool),
                         np.array([not r["wrong"] for r in res["unpaced"] if pick(r)], bool))
        if b.get("passed") is not None:
            lines.append(f"    {label}: paced right {b['test']:.1%} (n {b['n']}), unpaced {b['ctrl']:.1%} "
                         f"(n {b['n_ctrl']}); the bar's rule would say {'PASS' if b['passed'] else 'FAIL'}")
    worst = sorted((r for r in res["paced"] if r["wrong"]),
                   key=lambda r: -abs(np.log(r["med"] / r["ref"])) if np.isfinite(r["med"]) else -np.inf)
    looks = [(r, keep[r["ecg_id"]]) for r in worst[:plot_n] if r["ecg_id"] in keep]
    return lines, res, looks


def plot_ptbxl(looks: list, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if not looks:
        return False
    fig, axes = plt.subplots(len(looks), 1, figsize=(14, 2.3 * len(looks)), squeeze=False)
    for ax, (r, m) in zip(axes[:, 0], looks):
        y = m["y"]
        ty = np.arange(len(y)) / FS
        x = m["x"] - np.median(m["x"])
        tx = np.arange(len(x)) / m["fs"]
        span = max(float(np.ptp(y)), 0.5)
        ax.plot(ty, y, color="k", lw=0.6)
        ax.plot(tx, x - 1.3 * span, color="0.55", lw=0.5)
        ax.vlines(m["peaks"], -1.3 * span - 0.5 * span, float(np.max(y)) + 0.1 * span, color="C3", lw=1.2,
                  alpha=0.55, zorder=0)
        ax.set_title(f"ecg {r['ecg_id']}: 12SL {r['ref']:.0f} bpm (Uni-G {r['hr_unig']:.0f}), MUNJI {r['med']:.0f} "
                     f"(mean RR {r['mean']:.0f}); beats {r['beats']} vs 12SL {r['ref_beats']:.0f}; {r['why']}"
                     f"{'; AF' if r['af'] else ''}{'; references differ' if r['unsure'] else ''}",
                     fontsize=8, loc="left")
        ax.set_yticks([])
        ax.set_xlim(0, 10)
    axes[-1, 0].set_xlabel("s   (black: V5 as MUNJI sees it, red: beats it found; grey: raw V5 at 500 Hz)")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


# ------------------------------------------------------------------ SDDB 32
def sddb32(raw: Path, onset: float = VF_ONSET_32) -> tuple:
    import wfdb
    from sddb_slow_vt_survey import read_beats, stem_of

    from munji_ai.data import preprocess as pp
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules.rate_engine import analyse

    stem = stem_of(raw, "sddb", "32")
    rec = wfdb.rdrecord(str(stem), channels=[0])
    x = pp.model_path(np.nan_to_num(np.asarray(rec.p_signal[:, 0], float)), int(round(float(rec.fs))))
    b = read_beats(stem, "32")
    t, sym = np.asarray(b["t"], float), np.asarray(b["sym"])
    tags = PT.minute_tags(t, sym, int(np.ceil(len(x) / FS / 60.0)))
    arrest = onset / 60.0
    paced, mixed = np.flatnonzero(tags == 2), np.flatnonzero(tags == 1)
    pb, pa = paced[paced < arrest], paced[paced >= arrest]
    is_p = np.isin(sym, list(PT.PACED))
    lines = [f"SDDB 32: VF at {onset / 3600:.2f} h (CPR given); tape {len(x) / FS / 3600:.1f} h",
             f"  paced minutes: {len(pb)} before the arrest, {len(pa)} after"
             + (f" (from {pa[0] / 60:.1f} h to {pa[-1] / 60:.1f} h)" if len(pa) else "")
             + f"; mixed: {int((mixed < arrest).sum())} before, {int((mixed >= arrest).sum())} after",
             f"  paced beats: {int(is_p[t < onset].sum())} before the arrest (of {int((t < onset).sum())} beats), "
             f"{int(is_p[t >= onset].sum())} after (of {int((t >= onset).sum())})"]
    unp = np.flatnonzero((tags == 0) & (np.arange(len(tags)) < arrest - 60))
    picks = ([("an hour before the arrest", int(unp[-1]))] if len(unp) else []) + \
            ([("first paced minute after", int(pa[0])), ("middle", int(pa[len(pa) // 2])),
              ("last", int(pa[-1]))] if len(pa) else [])
    ref = np.round(t * FS).astype(np.int64)
    strips = []
    for label, k in picks:
        c = int((k * 60 + 30) * FS)
        s, e = max(0, c - 20 * FS), min(len(x), c + 20 * FS)
        eng, rr = analyse(x[s:e]), reference_report(ref, s, e)
        lo, hi = max(0, c - 5 * FS), min(len(x), c + 5 * FS)
        sel = (t >= lo / FS) & (t <= hi / FS)
        st = {"label": label, "minute": k, "h": k / 60.0, "engine_bpm": float(eng.bpm),
              "engine_findings": [f"{f.kind} ({f.severity})" for f in eng.findings],
              "annotated_bpm": float(rr.bpm), "annotated_findings": [f"{f.kind} ({f.severity})" for f in rr.findings],
              "symbols": dict(Counter(sym[sel].tolist()))}
        strips.append({**st, "t0": lo / FS, "y": x[lo:hi], "beats": list(zip(t[sel], sym[sel]))})
        lines.append(f"  {label} ({k / 60:.2f} h): beats {st['symbols']}; engine {st['engine_bpm']:.0f} bpm "
                     f"{st['engine_findings'] or ''}; annotated beats {st['annotated_bpm']:.0f} bpm "
                     f"{st['annotated_findings'] or ''}")
    return lines, strips


def plot_strips(strips: list, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if not strips:
        return False
    fig, axes = plt.subplots(len(strips), 1, figsize=(14, 2.2 * len(strips)), squeeze=False)
    for ax, s in zip(axes[:, 0], strips):
        tt = s["t0"] + np.arange(len(s["y"])) / FS
        ax.plot(tt - s["t0"], s["y"], color="k", lw=0.6)
        top = float(np.max(s["y"])) if len(s["y"]) else 1.0
        for bt, sy in s["beats"]:
            ax.text(bt - s["t0"], top * 1.08, sy, fontsize=7, ha="center",
                    color="C2" if sy in PT.PACED else "C3" if sy in PT.VENTRICULAR else "C0")
        ax.set_title(f"SDDB 32, {s['label']}, {s['h']:.2f} h: engine {s['engine_bpm']:.0f} bpm, annotated "
                     f"{s['annotated_bpm']:.0f} bpm  (letters: annotated beats, '/' paced)", fontsize=8, loc="left")
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--results", type=Path, default=OUT / "pacemaker_test.json")
    ap.add_argument("--plot", type=int, default=8)
    ap.add_argument("--parts", nargs="+", default=["ptbxl", "sddb"], choices=("ptbxl", "sddb"))
    a = ap.parse_args(argv)
    if not a.results.exists():
        print(f"missing {a.results}: run experiments/pacemaker_test.py first")
        return 1
    test = json.loads(a.results.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    lines, keep = [], {}
    if "ptbxl" in a.parts:
        ln, res, looks = ptbxl(a.raw, test, a.plot)
        lines += ln
        keep["ptbxl"] = res
        if a.plot and plot_ptbxl(looks, OUT / "pacemaker_why_ptbxl.png"):
            lines.append(f"  picture: {OUT / 'pacemaker_why_ptbxl.png'} ({len(looks)} records)")
    if "sddb" in a.parts:
        ln, strips = sddb32(a.raw)
        lines += ln
        keep["sddb32"] = [{k: v for k, v in s.items() if k not in ("y", "beats")} for s in strips]
        if plot_strips(strips, OUT / "pacemaker_why_sddb32.png"):
            lines.append(f"  picture: {OUT / 'pacemaker_why_sddb32.png'}")
    print("\nWHY (sorting set before looking: experiments/pacemaker_why.py)\n" + "\n".join(lines))
    (OUT / "pacemaker_why.json").write_text(json.dumps({"lines": lines, **keep}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
