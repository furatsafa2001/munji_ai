"""Bar B for the template comparator: real VT it never saw, at 100 to 150 bpm.

    python experiments/template_comparator_vt.py                      # every source on disk
    python experiments/template_comparator_vt.py --sources vfdb cudb  # some of them

Bar B (docs/template_comparator.md, fixed 28 November before any training)
-------------------------------------------------------------------------
On runs of 10 or more beats at 100 to 150 bpm inside expert-marked VT, from
sources the model never trained on: the median share of the run's beats
called ventricular 80% or more, 3 runs in 4 reaching 80%, and better than the
current rule (rules/beat_match.unlike) on the same runs. 80% is the share the
alert rule will need (config.VT_SUSTAINED_PVC_FRACTION).

Sources, each read only when on disk
------------------------------------
vfdb, cudb  the records' VT rhythm marks. Template: the app's patch-on template
            (data/template_pairs.templates_from_signal) on the record, only
            inside ordinary rhythm (NSR, slow, AF, SVT marks; VT, VF, flutter,
            escape, paced, noise and the rest are blocked). Test-split
            patients skipped.
vtac        VTaC true alarms (ICU monitors, two experts each) of patients
            the model never trained on: the patients in the model's
            checkpoint (VTaC training patients, munji_ai.data.vtac_pairs) are
            skipped, and VTaC's test split is never read. The template from
            the patient's own baseline slice on the alarm's lead
            (munji_ai.data.vtac --baseline), as experiments/template_vtac.py.
            The run is looked for 15 s before to 5 s after the alarm, where
            VTaC puts the VT.
sddb        the Sudden Cardiac Death Holter tapes found to belong to training
            VFDB patients (experiments/sddb_slow_vt_survey.py's map); runs from
            the tape's own beat annotations (ventricular runs, the survey's
            episodes), the template from the tape's first 30 minutes, 1 s
            or more from any ventricular beat.

A run: consecutive beats found by the app's detector, every interval under
0.6 s (over 100 bpm), inside the marked VT; 10 beats or more (ours: long enough
to be a rhythm, not a salvo); median rate 150 or less. Each beat judged on its
own by the comparator and by the current rule.

Changed after the first run (29 November), the limits untouched:
- VTaC is reported but left out of the verdict. VTaC labels the alarm, not the
  beats, and the pictures of its lowest runs showed a short VT (under 10
  beats) followed by sinus tachycardia that the run finder took as the run;
  the comparator was right to call those beats normal. Beat-level truth comes
  only from sources whose experts marked the VT itself (VFDB, CUDB, SDDB).
- The size check (models.template_comparator.size_limits, from training
  patients) applies to both the comparator and the rule: a beat of impossible
  size is not called ventricular. It shows what the check would cost on real
  VT.

Reads only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from munji_ai import config as C  # noqa: E402
from munji_ai.data import template_pairs as TP  # noqa: E402
from munji_ai.models import template_comparator as M  # noqa: E402
from munji_ai.rules import beat_match as bm  # noqa: E402

RUN_MIN_BEATS = 10
RUN_MAX_RR = 60.0 / C.VT_MIN_BPM          # 0.6 s
RUN_MAX_BPM = C.VT_FAST_BPM               # 150
SHARE = C.VT_SUSTAINED_PVC_FRACTION        # 0.80
NEED_RUNS = 0.75                           # 3 runs in 4
ORDINARY = ("NSR", "BRADY", "AF", "SVT")    # rhythm classes a template may come from (loader.RHYTHM_MAP)
VTAC_ALARM_SEC, VTAC_SEARCH = 20.0, (-15.0, 5.0)
SOURCES = ("vfdb", "cudb", "vtac", "sddb")


def runs_in(t: np.ndarray, spans: list) -> list:
    """(i0, i1) of every run: consecutive beats inside one span, every RR
    under RUN_MAX_RR, RUN_MIN_BEATS or more, median rate RUN_MAX_BPM or less."""
    out = []
    for a, b in spans:
        idx = np.flatnonzero((t >= a) & (t < b))
        if len(idx) < RUN_MIN_BEATS:
            continue
        cut = np.flatnonzero(np.diff(t[idx]) >= RUN_MAX_RR) + 1
        for seg in np.split(idx, cut):
            if len(seg) >= RUN_MIN_BEATS and 60.0 / np.median(np.diff(t[seg])) <= RUN_MAX_BPM:
                out.append((int(seg[0]), int(seg[-1])))
    return out


KEEP = False                                     # set by --plot: keep each run's signal to draw it
LIMITS = None                                    # the size check, set by main from the checkpoint
UNVERIFIED = ("vtac",)                           # no beat-level truth: reported, not in the verdict


def judge(x: np.ndarray, fs: int, tpl, wide: np.ndarray, spans: list, model, thr: float, device) -> list:
    """Every run in spans: its rate, and the shares of its beats called
    ventricular by the comparator and by the current rule (with KEEP, also
    the run's signal, beats and scores under "_detail")."""
    from munji_ai.train.train_template_comparator import predict
    peaks = TP.detect_all(x, fs)
    wpre, W, lag = TP.wide_sizes(fs)
    pre, L, blag = bm.sizes(fs)
    ok = (peaks - wpre - lag >= 0) & (peaks - wpre + W + lag <= len(x)) & (peaks - pre - blag >= 0) & \
         (peaks - pre + L + blag <= len(x))
    peaks = peaks[ok]
    t = peaks / fs
    out = []
    for i0, i1 in runs_in(t, spans):
        pk = peaks[i0:i1 + 1]
        beats = x[(pk - wpre - lag)[:, None] + np.arange(W + 2 * lag)[None, :]]
        ext = x[(pk - pre - blag)[:, None] + np.arange(L + 2 * blag)[None, :]]
        p = predict(model, M.pair_inputs(beats, wide, fs), device)
        sh, sz = bm.match(ext, tpl, fs)
        pl = M.plausible(M.size_ratio(beats, wide, fs), LIMITS)
        out.append({"start": float(t[i0]), "beats": int(len(pk)), "bpm": float(60.0 / np.median(np.diff(t[i0:i1 + 1]))),
                    "model": float(((p > thr) & pl).mean()), "rule": float((bm.unlike(sh, sz) & pl).mean()),
                    "implausible": int((~pl).sum())})
        if KEEP:
            lo = max(0, int((t[i0] - 4.0) * fs))
            hi = min(len(x), int((t[i1] + 4.0) * fs))
            out[-1]["_detail"] = {"x": np.asarray(x[lo:hi], np.float32), "t": t[i0:i1 + 1] - lo / fs, "p": p,
                                  "rule": bm.unlike(sh, sz), "beats": beats[:, lag:lag + W], "tpl": np.asarray(wide)}
    return out


def plot_runs(rows: list, path: Path, thr: float) -> bool:
    """One row per run: the signal with each beat marked (red: called
    ventricular by the comparator), and beside it the template and the run's
    beats."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    rows = [r for r in rows if "_detail" in r]
    if not rows:
        return False
    fs = C.TARGET_FS
    wpre, W, _ = TP.wide_sizes(fs)
    fig, axs = plt.subplots(len(rows), 2, figsize=(15, 2.1 * len(rows)), squeeze=False,
                            gridspec_kw={"width_ratios": [6, 1]})
    for (a1, a2), r in zip(axs, rows):
        d = r["_detail"]
        a1.plot(np.arange(len(d["x"])) / fs, d["x"], color="0.25", lw=0.6)
        for bt, sc in zip(d["t"], d["p"]):
            a1.axvline(bt, color="C3" if sc > thr else "C0", alpha=0.35 if sc > thr else 0.2, lw=1)
        a1.set_title(f"{r['source']} {r['record']} at {r['start']:.0f} s: {r['beats']} beats, {r['bpm']:.0f} bpm;  "
                     f"comparator {100 * r['model']:.0f}%, rule {100 * r['rule']:.0f}%", fontsize=8, loc="left")
        a1.tick_params(labelsize=6)
        tw = (np.arange(W) - wpre) * 1000.0 / fs
        for row in d["beats"]:
            a2.plot(tw, row, color="C3", lw=0.4, alpha=0.5)
        a2.plot(tw, d["tpl"], color="k", lw=1.2)
        a2.set_title("template (black), run beats; ms", fontsize=7)
        a2.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return True


# ------------------------------------------------------------------ sources
def from_records(ds: str, raw: Path, model, thr, device) -> list:
    from munji_ai.data.loader import _patient_id, list_records, load_record
    from munji_ai.data.registry import get
    from munji_ai.data.splits import assign
    from munji_ai.data.windows import rhythm_intervals
    try:
        names = list_records(ds, raw)
    except Exception as e:                           # noqa: BLE001  not downloaded
        print(f"  {ds}: not on disk ({type(e).__name__})")
        return []
    rows = []
    for name in names:
        if assign(_patient_id(get(ds), name)) == "test":
            continue
        rec = load_record(ds, name, raw)
        fs = rec.fs
        ivs = rhythm_intervals(rec)
        vt = [(s / fs, e / fs) for s, e, lab in ivs if lab == "VT"]
        if not vt:
            continue
        blocked = [(s / fs, e / fs) for s, e, lab in ivs if lab not in ORDINARY]
        tpl, wide = TP.templates_from_signal(np.asarray(rec.signal, float), fs, blocked)
        if tpl is None:
            print(f"  {ds} {name}: no template")
            continue
        for r in judge(np.asarray(rec.signal, float), fs, tpl, wide, vt, model, thr, device):
            rows.append({"source": ds, "record": name, **r})
    return rows


def from_vtac(cache: Path, model, thr, device, trained_on=()) -> list:
    paths = [cache / "vtac_windows.npz", cache / "vtac_baseline.npz"]
    if not all(p.exists() for p in paths):
        print("  vtac: not on disk (python -m munji_ai.data.vtac --limit 700 --false 700, then with --baseline)")
        return []
    win, base = (dict(np.load(p, allow_pickle=False)) for p in paths)
    fs = C.TARGET_FS
    keys = [(str(r), str(e), str(ld)) for r, e, ld in zip(base["record"], base["event"], base["lead"])]
    same = {k: i for i, k in enumerate(keys)}
    patient = {(r, ld): i for i, (r, _, ld) in enumerate(keys)}
    tpls, rows = {}, []
    for i in range(len(win["record"])):
        if str(win["split"][i]) == "test" or not bool(win["decision"][i]) or str(win["record"][i]) in trained_on:
            continue
        key = (str(win["record"][i]), str(win["event"][i]), str(win["lead"][i]))
        b = same.get(key, patient.get((key[0], key[2])))
        if b is None:
            continue
        if b not in tpls:
            tpls[b] = TP.templates_from_signal(np.asarray(base["X"][b], float), fs)
        tpl, wide = tpls[b]
        if tpl is None:
            continue
        span = [(VTAC_ALARM_SEC + VTAC_SEARCH[0], VTAC_ALARM_SEC + VTAC_SEARCH[1])]
        for r in judge(np.asarray(win["X"][i], float), fs, tpl, wide, span, model, thr, device):
            rows.append({"source": "vtac", "record": f"{key[0]}/{key[1]}", **r})
    return rows


def from_sddb(raw: Path, model, thr, device) -> list:
    import sddb_slow_vt_survey as S
    if not S.MAP_FILE.exists():
        print(f"  sddb: no map ({S.MAP_FILE}); run experiments/sddb_slow_vt_survey.py first")
        return []
    mp = json.loads(S.MAP_FILE.read_text())
    tapes = sorted(n for n, d in mp.get("sddb", {}).items() if d.get("vfdb"))
    rows = []
    for name in tapes:
        stem = S.stem_of(raw, S.SLUG, name)
        if stem is None:
            continue
        b = S.read_beats(stem, name)
        if b is None:
            continue
        eps = [e for e in S.episodes(b["t"], b["sym"]) if e["vent"] >= RUN_MIN_BEATS
               and S.MIN_BPM < e["bpm"] <= RUN_MAX_BPM]
        if not eps:
            continue
        import wfdb
        from munji_ai.data.preprocess import model_path
        sig, fields = wfdb.rdsamp(str(stem), channels=[0])
        x = model_path(np.nan_to_num(sig[:, 0]), int(fields["fs"]))
        fs = C.TARGET_FS
        vt_t = b["t"][np.isin(b["sym"], list(S.VENTRICULAR))]
        blocked = [(v - 1.0, v + 1.0) for v in vt_t]
        tpl, wide = TP.templates_from_signal(x, fs, blocked, TP.TEMPLATE_SEARCH_SEC)
        if tpl is None:
            print(f"  sddb {name}: no template")
            continue
        for e in eps:
            lo = max(0, int((e["start"] - 45.0) * fs))
            hi = min(len(x), int((e["end"] + 45.0) * fs))
            for r in judge(x[lo:hi], fs, tpl, wide, [(e["start"] - lo / fs, e["end"] - lo / fs + 0.01)],
                           model, thr, device):
                r["start"] += lo / fs
                rows.append({"source": "sddb", "record": name, **r})
    return rows


# ------------------------------------------------------------------ verdict
def verdict(rows: list) -> tuple:
    """(lines, passed) of bar B over the runs with beat-level truth; VTaC's
    shown on their own line, not in the verdict."""
    lines = []
    side = [r for r in rows if r["source"] in UNVERIFIED]
    rows = [r for r in rows if r["source"] not in UNVERIFIED]
    for src in sorted({r["source"] for r in side}):
        sm = np.array([r["model"] for r in side if r["source"] == src])
        su = np.array([r["rule"] for r in side if r["source"] == src])
        lines.append(f"  ({src}, not in the verdict, no beat-level truth: {len(sm)} runs, median share model "
                     f"{100 * np.median(sm):.0f}%, rule {100 * np.median(su):.0f}%; runs at 80%+ model "
                     f"{100 * np.mean(sm >= SHARE):.0f}%, rule {100 * np.mean(su >= SHARE):.0f}%)")
    if not rows:
        return lines + ["  no VT run of 10+ beats at 100 to 150 with beat-level truth found on disk: "
                        "bar B cannot be judged"], False
    m = np.array([r["model"] for r in rows])
    u = np.array([r["rule"] for r in rows])
    lines.append(f"  {'source':<7}{'runs':>6}{'beats':>7}{'median share, model':>22}{'rule':>8}{'runs at 80%+, model':>22}{'rule':>8}")
    for src in sorted({r["source"] for r in rows}):
        sel = np.array([r["source"] == src for r in rows])
        lines.append(f"  {src:<7}{int(sel.sum()):>6}{sum(r['beats'] for r, s in zip(rows, sel) if s):>7}"
                     f"{100 * np.median(m[sel]):>21.0f}%{100 * np.median(u[sel]):>7.0f}%"
                     f"{100 * np.mean(m[sel] >= SHARE):>21.0f}%{100 * np.mean(u[sel] >= SHARE):>7.0f}%")
    med, reach = float(np.median(m)), float(np.mean(m >= SHARE))
    ok1, ok2 = med >= SHARE, reach >= NEED_RUNS
    ok3 = med > float(np.median(u)) and reach > float(np.mean(u >= SHARE))
    lines.append(f"  all {len(rows)} runs: median share {100 * med:.0f}% (80% or more)  ->  {'PASS' if ok1 else 'FAIL'}")
    lines.append(f"  runs reaching 80%: {100 * reach:.0f}% (3 in 4 or more)  ->  {'PASS' if ok2 else 'FAIL'}")
    lines.append(f"  better than the current rule (median {100 * np.median(u):.0f}%, {100 * np.mean(u >= SHARE):.0f}% "
                 f"of runs reaching 80%)  ->  {'PASS' if ok3 else 'FAIL'}")
    nb, ni = sum(r["beats"] for r in rows), sum(r.get("implausible", 0) for r in rows)
    lines.append(f"  VT beats the size check set aside: {ni} of {nb} ({100 * ni / max(nb, 1):.2f}%)")
    worst = sorted(rows, key=lambda r: r["model"])[:8]
    lines.append("  lowest runs: " + ", ".join(f"{r['source']} {r['record']} at {r['start']:.0f} s "
                                                 f"({r['beats']} beats, {r['bpm']:.0f} bpm): {100 * r['model']:.0f}%"
                                                 for r in worst))
    return lines, ok1 and ok2 and ok3


def main(argv=None) -> int:
    from munji_ai.train.train_template_comparator import OUT, load_model, pick_device
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=OUT / "template_comparator.pt")
    ap.add_argument("--sources", nargs="*", default=list(SOURCES), choices=SOURCES)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--cache", type=Path, default=C.CACHE_DIR)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--plot", type=int, default=0, metavar="N",
                    help="save a picture of the N runs the comparator caught least (bar_b_lowest.png)")
    a = ap.parse_args(argv)
    global KEEP
    KEEP = a.plot > 0
    if not a.model.exists():
        print(f"no model at {a.model}: train it with  python -m munji_ai.train.train_template_comparator")
        return 1
    device = pick_device(a.device)
    model, ck = load_model(a.model, device)
    thr = float(ck["threshold"])
    global LIMITS
    LIMITS = ck.get("info", {}).get("size_limits")
    if LIMITS is None and (a.cache / "template_pairs_train.npz").exists():
        from munji_ai.train.train_template_comparator import train_size_limits
        LIMITS = train_size_limits(a.cache / "template_pairs_train.npz")
    if LIMITS is not None:
        print(f"size check: a beat counts only between {LIMITS[0]:.3f} and {LIMITS[1]:.2f} times the template")
    print(f"model: {a.model} (threshold {thr:.3f}, set on tune patients)")
    rows = []
    for src in a.sources:
        got = (from_records(src, a.raw, model, thr, device) if src in ("vfdb", "cudb") else
               from_vtac(a.cache, model, thr, device, set(ck.get("info", {}).get("vtac_patients", [])))
               if src == "vtac" else from_sddb(a.raw, model, thr, device))
        print(f"  {src}: {len(got)} runs")
        rows += got
    lines, ok = verdict(rows)
    print("\nBAR B, real VT at 100 to 150 bpm, runs of 10+ beats")
    print("\n".join(lines))
    print(f"  BAR B  ->  {'PASS' if ok else 'FAIL'}")
    if a.plot:
        low = sorted(rows, key=lambda r: r["model"])[:a.plot]
        png = a.model.parent / "bar_b_lowest.png"
        if plot_runs(low, png, thr):
            print(f"  picture: {png}")
    for r in rows:
        r.pop("_detail", None)
    out = a.model.parent / "bar_b.json"
    out.write_text(json.dumps({"passed": bool(ok), "runs": rows, "lines": lines}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
