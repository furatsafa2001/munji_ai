"""The beat model check as the app runs it: does the decision layer give the alerts the evaluation measured?

    caffeinate -i python experiments/beat_check_app.py
    python experiments/beat_check_app.py --cinc 20 --icentia 2 --edb 1 --fantasia 1     # a quick look, not judged

Why. beat_check_eval.py and beat_check_more.py measured the rule offline: the beat model over the whole record
first, then every rate window checked, then the decision layer in window order. The app cannot see ahead: a beat
window comes every 10 s and a rate window every 2.5 s, so the decision layer now holds the brady and absence
findings of a rate window until the beat model's beats for it are final, and sends an asystole at once
(rules/beat_check.py, DecisionLayer.on_beat_check). This replays real records through that path and compares its
alerts with the rule's, alert by alert. Nothing is trained or tuned.

The two paths, on the same records, the same beat model output, the same reports and the same gate
    the rule   the beats and cover of beat_check_eval.beat_model_beats, each rate window checked
               (beat_check_eval.checked), the decision layer in window order (beat_check_eval.alert_run, its
               candidate beat_check)
    the app    every beat window in time order into rules.beat_check.BeatTrack and DecisionLayer.on_beat_check,
               every rate window into DecisionLayer.on_rate as it comes (the beat window first when both end at
               the same time), then BeatTrack.flush and DecisionLayer.flush at the end; the decision layer with
               the check on brady and pause only, as measured (brady_pause: the tachycardia check came later and has
               its own replay, tachy_check_app.py)
    The beat model runs once per record, in the batches beat_check_eval.beat_model_beats uses.

The data (fixed before running): no test split
    CinC 2015: every record with a labelled asystole, extreme bradycardia or extreme tachycardia alarm, its 300 s
        before the alarm (the preferred lead), as beat_check_eval.cinc_job: true asystoles and slow rhythms.
    Long recordings: the first N_ICENTIA of beat_check_more.py's new Icentia11k patients (its selection.json, in
        its order), the first N_EDB EDB and the first N_FANTASIA Fantasia train and val records (sorted names),
        as beat_check_more.holter_job: thousands of windows, with labelled beats to count false alerts.

Pass (fixed before running), all must hold:
    A. both paths ran on every record without an error (a record that cannot be read is named and left out);
    B. every alert the rule sends, the app sends, of the same kind at the same window time, except a pause just
       before an asystole the app had already sent (that asystole at most BEAT_CHECK_MAX_WAIT_SEC after it: the
       person was told the more urgent thing), and the app sends nothing else the rule does not, except an
       asystole told twice in one episode (the documented worst case; counted and listed);
    C. long recordings, each source: the app's false alerts per 24 h not more than the rule's, and, for brady and
       for absence, the labelled alerts its alerts match not fewer, so beat_check_more.py's result holds for it;
    D. every asystole the app sends goes out when its window comes (delay 0), and no alert waits longer than
       BEAT_CHECK_MAX_WAIT_SEC.
    Reported: how long brady and pause alerts waited (delay_s), per source.
    PASS: the decision layer runs the rule as measured; the Dart port matches tests/test_beat_check.py next.
    FAIL: the differences are listed by record, and the decision layer is fixed before anything else.

Reads only; writes checkpoints/beat_check/beat_check_app.json (--out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import beat_check_eval as BC  # noqa: E402
import beat_check_more as M  # noqa: E402
import detector_compare as D  # noqa: E402

from munji_ai import config as C  # noqa: E402

FS = C.TARGET_FS
OUT_FILE = "beat_check_app.json"
N_ICENTIA, N_EDB, N_FANTASIA = 20, 10, 10
SOURCES = (("icentia_new", "Icentia11k, new patients"), ("edb", "EDB"), ("fantasia", "Fantasia"))
FAMILIES = ("brady", "absence")


# ------------------------------------------------------------------ the beat model's output, once
def window_centres(x: np.ndarray, p5, valid, model) -> tuple:
    """(windows, errors): every beat window on the 10 s grid as (start, analysed, centres), the beat model read
    exactly as beat_check_eval.beat_model_beats reads it (its windows, batches, normalisation and mask reading).
    A batch that fails is reported and its windows count as not analysed."""
    import torch

    from munji_ai.data.preprocess import normalize
    from munji_ai.models.beat_segmenter import clean_mask
    from munji_ai.train.train_beat import mask_to_events

    x = np.asarray(x, float)
    n, blen = len(x), C.window_samples("beat")
    starts = BC.beat_windows(n, p5, valid)
    got, errors = {}, []
    for i in range(0, len(starts), BC.BATCH):
        chunk = starts[i:i + BC.BATCH]
        try:
            xb = np.stack([normalize(x[s:s + blen]) for s in chunk]).astype(np.float32)
            with torch.no_grad():
                masks = clean_mask(model(torch.from_numpy(xb)).argmax(dim=1).cpu().numpy())
        except Exception as e:                                   # report, do not stop the run
            errors.append(f"{chunk[0] / FS:.0f} s: {type(e).__name__}: {str(e)[:80]}")
            continue
        for s, m in zip(chunk, masks):
            got[s] = np.sort(np.asarray([s + int(pos) for pos, _ in mask_to_events(np.asarray(m))], np.int64))
    empty = np.array([], np.int64)
    windows = [(s, s in got, got.get(s, empty)) for s in range(0, n - blen + 1, C.stride_samples("beat"))]
    return windows, errors


def rule_beats(x: np.ndarray, windows: list) -> tuple:
    """(beats, covered) as beat_check_eval.beat_model_beats makes them from these windows."""
    found = sorted(int(v) for s, an, c in windows if an for v in c)
    kept, last = [], -np.inf
    for b in found:
        if b > last + C.BEAT_DEDUP_SEC * FS:
            kept.append(b)
            last = b
    covered = np.zeros(len(x), bool)
    for s, an, _ in windows:
        if an:
            covered[s:s + C.window_samples("beat")] = True
    return D.place_and_floor(x, np.asarray(kept, np.int64)), covered


def rate_reports(x: np.ndarray, skip) -> dict:
    """The rate engine's report on every rate window with no sample to skip, by start."""
    from munji_ai.rules import rate_engine as R

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    return {s: R.analyse(np.asarray(x[s:s + win], float), FS) for s in range(0, len(x) - win + 1, step)
            if not cum[s + win] - cum[s]}


# ------------------------------------------------------------------ the two paths
def _gate_ok(p5, s: int, win: int) -> bool:
    import gate_rule_eval as G

    return G.usable(p5, s, win)["mean"] if p5 is not None else True


def rule_alerts(n: int, p5, bm, covered, reps: dict) -> list:
    """The rule as measured (beat_check_eval.alert_run, candidate beat_check): [(t, kind)]."""
    from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer
    from munji_ai.eval.eval_rules_holter import reference_report
    from munji_ai.rules import rate_engine as R

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cov = np.concatenate([[0], np.cumsum(~np.asarray(covered, bool))])
    bm = np.sort(np.asarray(bm, np.int64))
    dl, out = DecisionLayer(DecisionConfig(beat_check=False)), []
    for s in range(0, n - win + 1, step):
        t = (s + win) / FS
        if s not in reps:
            dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            continue
        rep = reps[s]
        if cov[s + win] - cov[s] == 0:
            inside = bm[np.searchsorted(bm, s):np.searchsorted(bm, s + win)] - s
            rep = BC.checked(rep, reference_report(inside, 0, win), False)
        out += [(t, a.kind) for a in dl.on_rate(t, rep, usable=_gate_ok(p5, s, win), lead_off=False)
                if a.severity != "info"]
    return out


def app_alerts(x: np.ndarray, p5, windows: list, reps: dict, cfg=None) -> list:
    """The app's path, every input as it comes: [(t, kind, delay_s)]. cfg: the decision layer's DecisionConfig (None:
    the app's own, as config has it)."""
    from munji_ai.decision.decision_layer import DecisionLayer
    from munji_ai.rules import rate_engine as R
    from munji_ai.rules.beat_check import BeatTrack

    n = len(x)
    win, step, blen = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS), C.window_samples("beat")
    ev = ([((s + blen) / FS, 0, ("beat", s, an, c)) for s, an, c in windows]
          + [((s + win) / FS, 1, ("rate", s)) for s in range(0, n - win + 1, step)])
    dl, track, out = DecisionLayer(cfg), BeatTrack(), []
    for t, _, p in sorted(ev, key=lambda e: (e[0], e[1])):
        if p[0] == "beat":
            out += dl.on_beat_check(track.add_window(x[:p[1] + blen], p[1], p[2], p[3]))
        elif p[1] not in reps:
            out += dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
        else:
            out += dl.on_rate(t, reps[p[1]], usable=_gate_ok(p5, p[1], win), lead_off=False)
    out += dl.on_beat_check(track.flush(x)) + dl.flush()
    return [(a.t, a.kind, a.evidence.get("delay_s")) for a in out if a.severity != "info"]


def brady_pause():
    """The decision layer as beat_check_eval.py and beat_check_more.py measured the check: on brady and pause only
    (the tachycardia check, config.BEAT_CHECK_TACHY, has its own replay: tachy_check_app.py). The pause check is
    off in the app since 15 December 2026 (config.BEAT_CHECK_PAUSE); it is on here, as measured."""
    from munji_ai.decision.decision_layer import DecisionConfig

    return DecisionConfig(beat_check_tachy=False, beat_check_pause=True)


def labelled(beats, n: int, skip) -> list:
    """The labelled alerts, as beat_check_eval.alert_run makes them: [(t, family)]."""
    from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer
    from munji_ai.eval.eval_rules_holter import FAMILY_OF, reference_report
    from munji_ai.rules import rate_engine as R

    win, step = int(C.RULES_WINDOW_SEC * FS), int(C.RULES_STRIDE_SEC * FS)
    cum = np.concatenate([[0], np.cumsum(skip)])
    dl, ref = DecisionLayer(DecisionConfig(beat_check=False)), []
    for s in range(0, n - win + 1, step):
        t = (s + win) / FS
        if cum[s + win] - cum[s]:
            dl.on_rate(t, R.RateReport(), usable=True, lead_off=False, complete=False)
            continue
        ref += [(t, FAMILY_OF[a.kind]) for a in dl.on_rate(t, reference_report(beats, s, s + win), usable=True,
                                                             lead_off=False) if a.severity != "info"]
    return ref


# ------------------------------------------------------------------ the comparison
def compare(rule: list, app: list, max_wait: float = C.BEAT_CHECK_MAX_WAIT_SEC) -> dict:
    """rule: [(t, kind)]; app: [(t, kind, delay_s)]. What differs, sorted into the two documented differences and
    the rest, and how long the app's alerts waited."""
    r = Counter((round(t, 3), k) for t, k in rule)
    a = Counter((round(t, 3), k) for t, k, _ in app)
    asy = [t for t, k, _ in app if k == "asystole"]
    told, other_rule, twice, other_app = [], [], [], []
    for (t, k), m in sorted((r - a).items()):
        (told if k == "pause" and any(t <= ta <= t + max_wait for ta in asy) else other_rule).extend([(t, k)] * m)
    for (t, k), m in sorted((a - r).items()):
        (twice if k == "asystole" else other_app).extend([(t, k)] * m)
    waited = {}
    for t, k, d in app:
        waited.setdefault(k, []).append(d)
    return {"rule": len(rule), "app": len(app), "same": sum((r & a).values()), "pause_before_asystole": told,
            "asystole_twice": twice, "only_rule": other_rule, "only_app": other_app,
            "asystole_late": [(t, k) for t, k, d in app if k == "asystole" and d != 0.0],
            "longest_wait": max([d for _, _, d in app if d is not None] or [0.0]), "waited": waited}


# ------------------------------------------------------------------ one record
def holter_job(args: tuple) -> tuple:
    """One long recording: both paths, compared, and their false and matched alerts."""
    tag, ds, name, raw, gate_ckpt, beat_ckpt = args
    try:
        from munji_ai.eval import eval_rules_holter as H
        from munji_ai.eval.eval_rules_holter import FAMILY_OF

        sig, beats, skip = BC.W.load(name, raw, ds)
        valid = ~H.missing_mask(ds, name, raw, len(sig))
        p5 = BC.RG.gate_blocks(gate_ckpt, sig)
        windows, errors = window_centres(sig, p5, valid, BC.segmenter(beat_ckpt))
        reps = rate_reports(sig, skip)
        bm, covered = rule_beats(sig, windows)
        rule = rule_alerts(len(sig), p5, bm, covered, reps)
        app = app_alerts(sig, p5, windows, reps, brady_pause())
        ref = labelled(beats, len(sig), skip)
        out = {"hours": len(reps) * C.RULES_STRIDE_SEC / 3600.0, "errors": errors, "compare": compare(rule, app),
               "labelled": dict(Counter(f for _, f in ref)), "false": {}, "caught": {}}
        for path, alerts in (("rule", [(t, FAMILY_OF[k]) for t, k in rule]),
                             ("app", [(t, FAMILY_OF[k]) for t, k, _ in app])):
            out["false"][path] = dict(Counter(f for t, f in alerts if not BC.W.matched(t, f, ref)))
            out["caught"][path] = dict(Counter(f for t, f in ref if BC.W.matched(t, f, alerts)))
        return tag, name, out, ""
    except Exception as e:                                       # report, do not stop the run
        return tag, name, None, f"{type(e).__name__}: {e}"


def cinc_job(args: tuple) -> tuple:
    """One CinC 2015 record (its signal as beat_check_eval.cinc_job): both paths over its 300 s, compared."""
    path, gate_ckpt, beat_ckpt = args
    path = Path(path)
    try:
        import wfdb

        from munji_ai.data.preprocess import model_path
        from munji_ai.eval import eval_rules_challenge2015 as E

        rec = wfdb.rdrecord(str(path.with_suffix("")))
        kind, label = E._alarm(rec.comments or [])
        if kind is None or label is None:
            return "cinc", path.stem, None, "no true or false label for a rate alarm"
        ch = E._pick_lead(rec.sig_name)
        if ch is None:
            return "cinc", path.stem, None, "no ECG lead"
        fs = int(round(rec.fs))
        raw = np.asarray(rec.p_signal[:int(D.CINC_BEFORE_SEC * fs), ch], float)
        last = raw[int((D.CINC_BEFORE_SEC - E.LOOKBACK_SEC) * fs):]
        if raw.size < int(D.CINC_BEFORE_SEC * fs) or np.isnan(last).any():
            return "cinc", path.stem, None, "no signal in the 50 s before the alarm"
        x = model_path(np.nan_to_num(raw), fs)
        valid = ~np.isnan(raw)
        if len(x) != len(raw):                                   # resampled: the gaps scaled with it
            valid = valid[np.minimum((np.arange(len(x)) * len(raw) // len(x)), len(raw) - 1)]
        p5 = BC.RG.gate_blocks(gate_ckpt, x)
        windows, errors = window_centres(x, p5, valid, BC.segmenter(beat_ckpt))
        reps = rate_reports(x, ~valid)
        bm, covered = rule_beats(x, windows)
        cmp = compare(rule_alerts(len(x), p5, bm, covered, reps), app_alerts(x, p5, windows, reps, brady_pause()))
        return "cinc", path.stem, {"kind": kind, "true": bool(label), "errors": errors, "compare": cmp}, ""
    except Exception as e:                                       # report, do not stop the run
        return "cinc", path.stem, None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ pooled and judged
def pooled(per: dict, tag: str) -> dict:
    recs = {k.split("/", 1)[1]: r for k, r in per.items() if k.startswith(tag + "/")}
    hours = sum(r.get("hours", 0.0) for r in recs.values())
    out = {"records": len(recs), "hours": hours, "errors": sum(len(r["errors"]) for r in recs.values())}
    for key in ("rule", "app", "same"):
        out[key] = sum(r["compare"][key] for r in recs.values())
    for key in ("pause_before_asystole", "asystole_twice", "only_rule", "only_app", "asystole_late"):
        out[key] = [(n, *v) for n, r in recs.items() for v in r["compare"][key]]
    out["longest_wait"] = max([r["compare"]["longest_wait"] for r in recs.values()] or [0.0])
    waited = {}
    for r in recs.values():
        for k, ds in r["compare"]["waited"].items():
            waited.setdefault(k, []).extend(d for d in ds if d is not None)
    out["waited"] = {k: {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)}
                     for k, v in sorted(waited.items()) if v}
    if tag != "cinc":
        for path in ("rule", "app"):
            false = sum((Counter(r["false"][path]) for r in recs.values()), Counter())
            out[path + "_false_24h"] = sum(false.values()) * 24.0 / hours if hours else float("nan")
            out[path + "_caught"] = dict(sum((Counter(r["caught"][path]) for r in recs.values()), Counter()))
        out["labelled"] = dict(sum((Counter(r["labelled"]) for r in recs.values()), Counter()))
    return out


def verdict(per: dict, notes: list, judged: bool) -> tuple:
    """(lines, passed): the bars fixed before running. passed is None when not judged."""
    lines, checks = [], []
    pools = {tag: pooled(per, tag) for tag in ("cinc",) + tuple(t for t, _ in SOURCES)}
    errors = sum(p["errors"] for p in pools.values())
    checks.append(errors == 0)
    lines.append(f"A. beat model errors: {errors}" + ("   ok" if not errors else "   ERRORS"))
    for tag, label in (("cinc", "CinC 2015"),) + SOURCES:
        p = pools[tag]
        if not p["records"]:
            lines.append(f"{label}: no records")
            continue
        same_ok = not p["only_rule"] and not p["only_app"]
        late_ok = not p["asystole_late"] and p["longest_wait"] <= C.BEAT_CHECK_MAX_WAIT_SEC
        checks += [same_ok, late_ok]
        lines.append(f"{label}: {p['records']} records" + (f", {p['hours']:.1f} h" if p["hours"] else ""))
        lines.append(f"  B. alerts: the rule {p['rule']}, the app {p['app']}, the same {p['same']}; a pause just "
                     f"before an asystole already sent {len(p['pause_before_asystole'])}; asystole told twice "
                     f"{len(p['asystole_twice'])}" + ("   ok" if same_ok else
                                                       f"   DIFFERENT: rule only {p['only_rule'][:6]}, app only "
                                                       f"{p['only_app'][:6]}"))
        lines.append(f"  D. asystole sent late: {len(p['asystole_late'])}; longest wait {p['longest_wait']:.1f} s"
                     + ("   ok" if late_ok else "   NOT OK"))
        lines.append("     waited (s): " + "; ".join(f"{k} n={v['n']} {v['min']:.1f}-{v['max']:.1f}, median "
                                                      f"{v['median']:.1f}" for k, v in p["waited"].items()))
        if tag == "cinc":
            continue
        caught_ok = all(p["app_caught"].get(f, 0) >= p["rule_caught"].get(f, 0) for f in FAMILIES)
        false_ok = p["app_false_24h"] <= p["rule_false_24h"]
        checks += [caught_ok, false_ok]
        lines.append(f"  C. false per 24 h: the rule {p['rule_false_24h']:.2f}, the app {p['app_false_24h']:.2f}"
                     + ("   ok" if false_ok else "   HIGHER")
                     + f"; labelled alerts matched (of {p['labelled']}): the rule {p['rule_caught']}, the app "
                     f"{p['app_caught']}" + ("   ok" if caught_ok else "   FEWER"))
    if notes:
        lines.append("records not run: " + "; ".join(notes[:10]) + (" ..." if len(notes) > 10 else ""))
    if not judged:
        lines.append("-> not judged (a quick look)")
        return lines, None
    passed = bool(all(checks))
    lines.append("-> " + ("PASS: the decision layer runs the rule as measured" if passed
                          else "FAIL: the decision layer differs from the rule; see the records above"))
    return lines, passed


def run_jobs(fn_name: str, jobs: list, workers: int, per: dict, notes: list, t0: float) -> None:
    import beat_check_app as A                               # by module name, so spawned workers find it

    fn = getattr(A, fn_name)
    if workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing

        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(fn, j) for j in jobs]))
    for i, (tag, name, r, note) in enumerate(results):
        if r is None:
            notes.append(f"{tag}/{name}: {note}")
        else:
            per[f"{tag}/{name}"] = r
        print(f"  {i + 1}/{len(jobs)}  {tag}/{name}  {time.time() - t0:.0f} s" + (f"  ({note})" if note else ""),
              flush=True)
    if workers > 1:
        ex.shutdown()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--extra", type=Path, default=M.EXTRA, help="where beat_check_more.py fetched the new patients")
    ap.add_argument("--cache-dir", type=Path, default=None, help="where the beat caches are (default: config)")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--beat-ckpt", type=Path, default=BC.BEAT_CKPT)
    ap.add_argument("--cinc-dir", type=Path, default=D.CINC_DIR)
    ap.add_argument("--cinc", type=int, default=-1, help="CinC 2015 records (-1: all)")
    ap.add_argument("--icentia", type=int, default=N_ICENTIA)
    ap.add_argument("--edb", type=int, default=N_EDB)
    ap.add_argument("--fantasia", type=int, default=N_FANTASIA)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=BC.OUT)
    a = ap.parse_args(argv)

    for p, what in ((a.gate_ckpt, "quality gate"), (a.beat_ckpt, "beat model")):
        if not p.exists():
            print(f"no {what} at {p}")
            return 1
    sel_file = a.extra / "icentia11k" / M.SELECTION_FILE                 # where beat_check_more.select_icentia keeps it
    if not sel_file.exists():
        print(f"no {sel_file}: run experiments/beat_check_more.py --download-only first")
        return 1
    icentia = json.loads(sel_file.read_text())["accepted"][:a.icentia]
    seen, _ = M.cached_patients(a.cache_dir)
    src = {}
    for ds, lim in (("edb", a.edb), ("fantasia", a.fantasia)):
        try:
            names, _ = M.records(ds, a.raw, seen)
        except FileNotFoundError:
            print(f"no {ds} under {a.raw}. Once:\n  python -m munji_ai.data.download {ds}")
            return 1
        src[ds] = sorted(names)[:lim]
    cinc = D.cinc_records(a.cinc_dir)
    if not cinc:
        print(f"no CinC 2015 records in {a.cinc_dir}")
        return 1
    cinc = cinc[:a.cinc] if a.cinc >= 0 else cinc
    judged = (a.cinc == -1 and a.icentia == N_ICENTIA and a.edb == N_EDB and a.fantasia == N_FANTASIA
              and len(icentia) == N_ICENTIA and len(src["edb"]) == N_EDB and len(src["fantasia"]) == N_FANTASIA)
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"  CinC 2015 {len(cinc)}; Icentia11k new {len(icentia)}; EDB {len(src['edb'])}; Fantasia "
          f"{len(src['fantasia'])}; {a.workers} workers", flush=True)
    t0 = time.time()
    per, notes = {}, []
    run_jobs("cinc_job", [(str(p), a.gate_ckpt, a.beat_ckpt) for p in cinc], a.workers, per, notes, t0)
    jobs = ([("icentia_new", "icentia11k", f"{p}_s00", a.extra, a.gate_ckpt, a.beat_ckpt) for p in icentia]
            + [("edb", "edb", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["edb"]]
            + [("fantasia", "fantasia", n, a.raw, a.gate_ckpt, a.beat_ckpt) for n in src["fantasia"]])
    run_jobs("holter_job", jobs, a.workers, per, notes, t0)
    lines, passed = verdict(per, notes, judged)
    print("\nTHE BEAT MODEL CHECK AS THE APP RUNS IT\n" + "\n".join(lines))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / OUT_FILE).write_text(json.dumps(
        {"lines": lines, "passed": passed, "judged": judged, "beat_ckpt": str(a.beat_ckpt), "icentia_new": icentia,
         "edb": src["edb"], "fantasia": src["fantasia"], "records": per, "notes": notes}, indent=1, default=float))
    print(f"\n{time.time() - t0:.0f} s; results in {a.out / OUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
