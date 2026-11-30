"""Tremor stress test: does tremor artifact raise false emergency alerts?

    aws s3 sync --no-sign-request s3://physionet-open/tremordb/1.0.0/ data/raw/tremordb
    python experiments/tremor_stress.py --list            # check the tremor recordings first
    python experiments/tremor_stress.py --patients 2      # a quick look
    python experiments/tremor_stress.py --plot 12         # the run, with pictures
    python experiments/tremor_stress.py --own-beats notch --tremor-subjects test --skip 20 --plot 12
                                                          # bar E with the notch-sign check on

The method, the facts behind it and the pass bars are in
docs/tremor_stress.md; they were fixed before this script was first run.
In short: real Parkinsonian tremor (PhysioNet tremordb) and real muscle
artifact in tremor bursts (NSTDB "ma") are added to Icentia11k val records at
24 to -6 dB, at 4-6, 6-9 and 8-12 Hz; the app's path runs on the result
(quality gate, ShockableNet and the comparator into the decision layer), and
on the same record without tremor.

Bar G: the gate passes 95% of the windows tremor leaves usable (own SNR 3 dB
or more) and rejects 90% of those it makes unusable, for each kind and band.
Bar E: at most 0.29 emergency alerts (VF/VT or WCT) caused by tremor per 24 h
of tremor, at every SNR level.

Reads only; writes checkpoints/tremor/tremor_stress.json (and, with --plot,
tremor_alerts.png); with --own-beats notch, tremor_stress_notch.json and
tremor_alerts_notch.png. The test split is never read.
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
from munji_ai.data.tremor_bank import (BANDS, KINDS, TEST_SUBJECTS, artifact, load_tremor, rms,  # noqa: E402
                                       subject_split, tremor_track, unit_tremor)

FS = C.TARGET_FS
SNRS = (24.0, 18.0, 12.0, 6.0, 0.0, -6.0)      # the noise stress test levels (MIT-BIH NSTDB)
USABLE_DB = 3.0                                  # the gate's label: augment.QUALITY_BANDS["usable"]
GATE_P = 0.5                                     # the gate's own decision (two classes)
GATE_PASS, GATE_CATCH = 0.95, 0.90               # docs/model1_quality_gate.md targets
PER_DAY = 0.29                                   # Poole et al. 2022, wearable defibrillator goal
MATCH_SEC = 60.0                                 # same alert in the clean run: not caused by tremor
QWIN = C.window_samples("quality")               # 5 s
BWIN, BSTRIDE = C.window_samples("beat"), C.stride_samples("beat")   # 20 s, every 10 s
EMERGENCY = {"VF/VT": "VF/VT", "VF": "VF/VT", "VT": "VF/VT", "WCT": "WCT"}
OUT = Path("checkpoints/tremor")
AT_START_S = C.WINDOW_SEC["shockable"] + 5 * C.WINDOW_STRIDE_SEC["shockable"]   # the first 17.5 s of a record


def ecg_level(clean: np.ndarray, win: int = QWIN) -> float:
    """The record's typical ECG level: the median RMS of its whole 5 s windows.
    The gate's data set the SNR window by window; a stretch of large noise in
    the record must not raise the level the tremor is scaled against."""
    n = len(clean) // win
    if n == 0:
        return rms(clean)
    c = np.asarray(clean[:n * win], float).reshape(n, win)
    return float(np.median(np.sqrt(np.mean(c ** 2, axis=1)))) + 1e-12


def at_snr(clean: np.ndarray, art: np.ndarray, snr_db: float) -> np.ndarray:
    """art scaled so that the typical 5 s window's RMS(clean) / RMS(art) is
    snr_db (augment.mix's ratio, per window as in the gate's data)."""
    return art * (ecg_level(clean) / 10.0 ** (snr_db / 20.0)) / rms(art)


def window_snr(clean: np.ndarray, art: np.ndarray, win: int = QWIN) -> np.ndarray:
    """Each whole window's own SNR, in dB."""
    n = min(len(clean), len(art)) // win
    c = np.asarray(clean[:n * win], float).reshape(n, win)
    a = np.asarray(art[:n * win], float).reshape(n, win)
    rc = np.sqrt(np.mean(c ** 2, axis=1)) + 1e-12
    ra = np.sqrt(np.mean(a ** 2, axis=1)) + 1e-12
    return 20.0 * np.log10(rc / ra)


# -------------------------------------------------------- the app, on a signal
def normalize_rows(W: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """preprocess.normalize on every row."""
    q25, med, q75 = np.percentile(W, [25, 50, 75], axis=1)
    return (W - med[:, None]) / ((q75 - q25)[:, None] / 1.349 + eps)


def drive(shock_t, shock_p, beat_windows, dl=None, shock_beats=None, check: bool | None = None) -> list:
    """The decision layer, called in time order as the app calls it.
    beat_windows: [(te, [(t, unlike, plausible)], usable)]. shock_beats: for
    each ShockableNet window, the beats inside it (the own-beat check), or
    None. At the same time, ShockableNet comes first. Returns the emergency
    alerts [(t, group)]. check: the own-beat check on or off (None: as
    config.OWN_BEAT_CHECK)."""
    from munji_ai.decision.decision_layer import DecisionConfig, DecisionLayer

    dl = dl or DecisionLayer(DecisionConfig(own_beat_check=C.OWN_BEAT_CHECK if check is None else check))
    sb = shock_beats if shock_beats is not None else [None] * len(shock_t)
    ev = [(float(t), 0, (float(p), b)) for t, p, b in zip(shock_t, shock_p, sb)]
    ev += [(float(te), 1, (b, bool(u))) for te, b, u in beat_windows]
    for t, k, v in sorted(ev, key=lambda e: (e[0], e[1])):
        if k == 0:
            dl.on_shockable(t, v[0], None, usable=True, lead_off=False, beats=v[1])
        else:
            dl.on_template_beats(t, v[0], usable=v[1], lead_off=False)
    drive.held = len(dl.vfvt_held)
    drive.evidence = {round(float(a.t), 3): dict(a.evidence) for a in dl.alerts if a.kind in EMERGENCY}
    return [(float(a.t), EMERGENCY[a.kind]) for a in dl.alerts if a.kind in EMERGENCY]


WHY = ("no own beats", "gap over 3 s", "150 bpm or more", "beats not seen all through",
       "own beats half or fewer")


def why_not_held(ev: dict) -> str:
    """Why the own-beat check did not hold a VF/VT alert, from its evidence
    (decision_layer._own_beat_hold), checked in its order."""
    n = ev.get("own_beats", 0)
    if n < 2:
        return WHY[0]
    if ev.get("own_max_gap") is None:
        return WHY[3]
    if ev["own_max_gap"] > C.OWN_BEAT_MAX_GAP_SEC:
        return WHY[1]
    rr = ev.get("own_median_rr") if ev.get("stage") == "keep" else ev.get("own_min_rr")
    if (rr is not None and rr <= 60.0 / C.OWN_BEAT_MAX_BPM) or (rr is None and ev.get("own_bpm", 0.0) >= C.OWN_BEAT_MAX_BPM):
        return WHY[2]
    if ev.get("own_share", 1.0) <= C.OWN_BEAT_MIN_SHARE:
        return WHY[4]
    return WHY[3]


def unique_beats(per_window: list) -> list:
    """The beats sent with overlapping windows, each once, as the decision
    layer keeps them (notch_sign.sent_beats)."""
    from munji_ai.rules.notch_sign import sent_beats

    return sent_beats(per_window)


def window_beats(ends: np.ndarray, t: np.ndarray, unlike: np.ndarray, plaus: np.ndarray) -> list:
    """For each ShockableNet window ending at ends[i], the beats inside it."""
    win = C.WINDOW_SEC["shockable"]
    lo = np.searchsorted(t, np.asarray(ends) - win, "right")
    hi = np.searchsorted(t, np.asarray(ends), "right")
    return [list(zip(t[a:b].tolist(), unlike[a:b].tolist(), plaus[a:b].tolist())) for a, b in zip(lo, hi)]


def beat_windows(n: int, t: np.ndarray, unlike: np.ndarray, plaus: np.ndarray, p5: np.ndarray,
                 line: float = C.GATE_MIN_P["morphology"]) -> list:
    """20 s beat windows every 10 s: their beats, and the gate's verdict (the
    mean P(usable) of their four 5 s windows at the morphology line)."""
    out = []
    per = BWIN // QWIN
    for end in range(BWIN, n + 1, BSTRIDE):
        te = end / FS
        j1 = end // QWIN
        u = len(p5) >= j1 and float(np.mean(p5[j1 - per:j1])) >= line
        m = (t > te - BWIN / FS) & (t <= te)
        out.append((te, list(zip(t[m].tolist(), unlike[m].tolist(), plaus[m].tolist())), u))
    return out


def caused(tremor_alerts: list, clean_alerts: list, within: float = MATCH_SEC) -> list:
    """The alerts with no alert of the same group in the clean run nearby."""
    return [(t, g) for t, g in tremor_alerts
            if not any(g == g2 and abs(t - t2) <= within for t2, g2 in clean_alerts)]


class App:
    """The three models the test runs, loaded once."""

    def __init__(self, gate_ckpt: Path, shock_ckpt: Path, comp_ckpt: Path, device: str = "auto"):
        import torch

        from munji_ai.models.quality_gate import build as build_gate
        from munji_ai.models.shockable_net import build as build_shock
        from munji_ai.train import train_template_comparator as T

        self.torch, self.T = torch, T
        self.device = T.pick_device(device)
        g = torch.load(gate_ckpt, map_location="cpu", weights_only=False)
        self.gate = build_gate()
        self.gate.load_state_dict(g["state_dict"])
        self.gate = self.gate.to(self.device).eval()
        s = torch.load(shock_ckpt, map_location="cpu", weights_only=False)
        self.shock = build_shock()
        self.shock.load_state_dict(s["state_dict"] if "state_dict" in s else s)   # a fold file is the bare state
        self.shock = self.shock.to(self.device).eval()
        self.comp, ck = T.load_model(comp_ckpt, self.device)
        self.thr = float(ck["threshold"])
        self.limits = ck.get("info", {}).get("size_limits")
        if self.limits is None:
            raise SystemExit(f"{comp_ckpt} has no size_limits (run 4 or later is needed)")

    def gate_p(self, x: np.ndarray) -> np.ndarray:
        """P(usable) of every whole 5 s window, each normalised on its own."""
        n = len(x) // QWIN
        if n == 0:
            return np.zeros(0)
        W = normalize_rows(np.asarray(x[:n * QWIN], float).reshape(n, QWIN)).astype(np.float32)
        ui = C.QUALITY_CLASSES.index("usable")
        out = []
        with self.torch.no_grad():
            for i in range(0, n, 2048):
                xb = self.torch.from_numpy(W[i:i + 2048]).to(self.device)
                out.append(self.torch.softmax(self.gate(xb), dim=-1)[:, ui].float().cpu().numpy())
        return np.concatenate(out)

    def shock_p(self, x: np.ndarray) -> tuple:
        """(window end times, P(shockable)) every 2.5 s."""
        win, stride = C.window_samples("shockable"), C.stride_samples("shockable")
        if len(x) < win:
            return np.zeros(0), np.zeros(0)
        starts = np.arange(0, len(x) - win + 1, stride)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(starts), 2048):
                s = starts[i:i + 2048]
                W = normalize_rows(np.asarray(x, float)[s[:, None] + np.arange(win)[None, :]])
                xb = self.torch.from_numpy(W.astype(np.float32)).to(self.device)
                out.append(self.shock.predict_proba(xb).float().cpu().numpy())
        return (starts + win) / FS, np.concatenate(out)

    def beats(self, x: np.ndarray, tpl_wide: np.ndarray) -> tuple:
        """The detector's beats: (times, unlike, plausible), as bar C reads them."""
        from comparator_alert import _wide

        from munji_ai.data import template_pairs as TP
        from munji_ai.models import template_comparator as M
        from munji_ai.rules import beat_match as bm

        peaks = TP.detect_all(x, FS)
        pre, L, blag = bm.sizes(FS)
        _, ok = _wide(x, peaks)
        ok &= (peaks - pre - blag >= 0) & (peaks - pre + L + blag <= len(x))
        peaks = peaks[ok]
        if len(peaks) == 0:
            z = np.zeros(0)
            return z, z.astype(bool), z.astype(bool)
        w, _ = _wide(x, peaks)
        score = np.concatenate([self.T.predict(self.comp, M.pair_inputs(w[i:i + 20000], tpl_wide, FS), self.device)
                                for i in range(0, len(w), 20000)])
        plaus = M.plausible(M.size_ratio(w, tpl_wide, FS), self.limits)
        return peaks / FS, score > self.thr, np.asarray(plaus, bool)

    def run(self, x: np.ndarray, tpl_wide: np.ndarray, own_check: bool = C.OWN_BEAT_CHECK,
            source: str = "comparator") -> dict:
        """The app's path on x. With own_check, the beats sent with every
        ShockableNet window come from source: "comparator" (the detector's
        beats judged by the comparator) or "notch" (rules/notch_sign.py)."""
        p5 = self.gate_p(x)
        st, sp = self.shock_p(x)
        t, un, pl = self.beats(x, tpl_wide)
        sb, own, blist = None, int((~un & pl).sum()), (t, un, pl)
        if own_check and source == "notch":
            from munji_ai.rules import notch_sign as NS

            sb = NS.notch_windows(x, FS, NS.hf_template(tpl_wide, FS), st)
            u = unique_beats(sb)
            bt = np.array([b[0] for b in u])
            bu = np.array([b[1] for b in u], bool)
            blist, own = (bt, bu, np.ones(len(u), bool)), int((~bu).sum())
        elif own_check:
            sb = window_beats(st, t, un, pl)
        alerts = drive(st, sp, beat_windows(len(x), t, un, pl, p5), shock_beats=sb, check=own_check)
        return {"p5": p5, "alerts": alerts, "shock_pos": int((sp >= C.SHOCKABLE_THRESHOLD).sum()),
                "shock_n": len(sp), "beats": len(t), "own": own, "sec": len(x) / FS,
                "held": drive.held, "evidence": drive.evidence, "beat_list": blist}


# --------------------------------------------------------------- the summary
def empty_stats() -> dict:
    return {"sec": 0.0, "VF/VT": 0, "WCT": 0, "VF/VT_all": 0, "WCT_all": 0, "held": 0, "own": 0, "at_start": 0,
            **{"why:" + w: 0 for w in WHY}, "shock_pos": 0, "shock_n": 0,
            "beats": 0, "usable": 0, "pass50": 0, "pass60": 0, "pass90": 0, "unusable": 0, "reject50": 0,
            "not_judged": 0}


def add_run(s: dict, r: dict, clean_alerts: list, clean_p5: np.ndarray, snr5: np.ndarray) -> list:
    """Adds one tremor run to its condition's counts; returns the alerts it caused."""
    s["sec"] += r["sec"]
    s["held"] += r.get("held", 0)
    s["shock_pos"] += r["shock_pos"]
    s["shock_n"] += r["shock_n"]
    s["beats"] += r["beats"]
    s["own"] += r.get("own", 0)
    for _, g in r["alerts"]:
        s[g + "_all"] += 1
    mine = caused(r["alerts"], clean_alerts)
    for t, g in mine:
        s[g] += 1
        s["at_start"] += int(t <= AT_START_S)               # the record began in tremor: nothing could be held
        if g == "VF/VT":
            s["why:" + why_not_held(r.get("evidence", {}).get(round(t, 3), {}))] += 1
    n = min(len(r["p5"]), len(clean_p5), len(snr5))
    judged = clean_p5[:n] >= GATE_P                 # usable before the tremor came
    p, db = r["p5"][:n][judged], snr5[:n][judged]
    s["not_judged"] += int((~judged).sum())
    ok = db >= USABLE_DB
    s["usable"] += int(ok.sum())
    s["pass50"] += int((p[ok] >= GATE_P).sum())
    s["pass60"] += int((p[ok] >= C.GATE_MIN_P["rhythm"]).sum())
    s["pass90"] += int((p[ok] >= C.GATE_MIN_P["morphology"]).sum())
    s["unusable"] += int((~ok).sum())
    s["reject50"] += int((p[~ok] < GATE_P).sum())
    return mine


def _frac(a, b):
    return a / b if b else float("nan")


def bars(stats: dict, kinds, bands, snrs, why: bool = True) -> tuple:
    """(lines, bar G passed, bar E passed). stats keys: (kind, band, snr)."""
    lines, g_ok, e_ok = [], True, True
    lines.append("BAR G, the gate on tremor (windows usable before the tremor; label by own SNR, 3 dB)")
    lines.append(f"  {'kind':<8}{'band':<9}{'usable':>9}{'passed':>9}{'@0.60':>8}{'@0.90':>8}"
                 f"{'unusable':>10}{'rejected':>10}  result")
    for k in kinds:
        for b in bands:
            tot = empty_stats()
            for snr in snrs:
                for key, v in stats.get((k, b, snr), {}).items():
                    tot[key] += v
            ps, rj = _frac(tot["pass50"], tot["usable"]), _frac(tot["reject50"], tot["unusable"])
            judged = tot["usable"] > 0 and tot["unusable"] > 0      # both sides, or it is not judged
            ok = judged and ps >= GATE_PASS and rj >= GATE_CATCH
            g_ok &= ok
            lines.append(f"  {k:<8}{b:<9}{tot['usable']:>9,}{ps:>9.1%}{_frac(tot['pass60'], tot['usable']):>8.1%}"
                         f"{_frac(tot['pass90'], tot['usable']):>8.1%}{tot['unusable']:>10,}{rj:>10.1%}  "
                         f"{('PASS' if ok else 'FAIL') if judged else 'NOT JUDGED (needs both kinds of window)'}")
    lines.append(f"  need: passed {GATE_PASS:.0%} or more, rejected {GATE_CATCH:.0%} or more")
    lines.append("")
    lines.append("BAR E, emergency alerts caused by tremor (kinds and bands pooled)")
    lines.append(f"  {'SNR':>5}{'hours':>9}{'VF/VT':>7}{'WCT':>6}{'per 24 h':>10}  result   (in a record's first 17.5 s)")
    for snr in snrs:
        tot = empty_stats()
        for k in kinds:
            for b in bands:
                for key, v in stats.get((k, b, snr), {}).items():
                    tot[key] += v
        h = tot["sec"] / 3600.0
        rate = (tot["VF/VT"] + tot["WCT"]) / h * 24.0 if h else float("nan")
        ok = h > 0 and rate <= PER_DAY
        e_ok &= ok
        lines.append(f"  {snr:>5.0f}{h:>9.1f}{tot['VF/VT']:>7}{tot['WCT']:>6}{rate:>10.2f}  {'PASS' if ok else 'FAIL'}"
                     f"     {tot['at_start']:>4}")
    lines.append(f"  need: {PER_DAY} or fewer per 24 h of tremor at every level")
    lines.append("")
    lines.append("Each condition (reported, not judged)")
    lines.append(f"  {'kind':<8}{'band':<9}{'SNR':>5}{'hours':>7}{'VF/VT':>7}{'WCT':>5}"
                 f"{'(all)':>8}{'held':>6}{'shock>thr':>11}{'beats/min':>11}{'own':>7}")
    for k in kinds:
        for b in bands:
            for snr in snrs:
                s = stats.get((k, b, snr))
                if not s or not s["sec"]:
                    continue
                lines.append(f"  {k:<8}{b:<9}{snr:>5.0f}{s['sec'] / 3600:>7.1f}{s['VF/VT']:>7}{s['WCT']:>5}"
                             f"{s['VF/VT_all'] + s['WCT_all']:>8}{s['held']:>6}{_frac(s['shock_pos'], s['shock_n']):>11.2%}"
                             f"{s['beats'] / (s['sec'] / 60):>11.0f}{_frac(s['own'], s['beats']):>7.0%}")
    rows = [(k, b, snr, stats[(k, b, snr)]) for k in kinds for b in bands for snr in snrs
            if (k, b, snr) in stats and stats[(k, b, snr)]["VF/VT"]]
    if rows and why:
        lines.append("")
        lines.append("Why the VF/VT alerts caused by tremor were not held (own-beat check)")
        lines.append(f"  {'kind':<8}{'band':<9}{'SNR':>5}" + "".join(f"{w:>27}" for w in WHY))
        for k, b, snr, s in rows:
            lines.append(f"  {k:<8}{b:<9}{snr:>5.0f}" + "".join(f"{s['why:' + w]:>27}" for w in WHY))
    return lines, g_ok, e_ok


def plot_levels(rows: dict, kinds, snrs, path: Path) -> bool:
    """What each level looks like: 10 s of one record, a column per kind and
    a row per SNR, with tremor (black) over the record without it (grey)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if not rows:
        return False
    fig, axes = plt.subplots(len(snrs), len(kinds), figsize=(7 * len(kinds), 1.6 * len(snrs)), squeeze=False)
    for i, snr in enumerate(snrs):
        for j, k in enumerate(kinds):
            ax = axes[i, j]
            seg = rows.get((k, snr))
            if seg is None:
                ax.axis("off")
                continue
            y, c, band = seg
            tt = np.arange(len(y)) / FS
            ax.plot(tt, c, color="0.6", lw=0.6)
            ax.plot(tt, y, color="k", lw=0.5)
            ax.set_title(f"{k} {band} {snr:.0f} dB", fontsize=8, loc="left")
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


def plot_alerts(events: list, path: Path) -> bool:
    """One row per alert: 30 s before it to 5 s after, with tremor (black)
    over the same signal without it (grey)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib missing: no picture)")
        return False
    if not events:
        return False
    fig, axes = plt.subplots(len(events), 1, figsize=(14, 1.8 * len(events)), squeeze=False)
    for ax, e in zip(axes[:, 0], events):
        tt = e.get("t0", e["t"] - 30.0) + np.arange(len(e["y"])) / FS - e["t"]   # a record may start later
        ax.plot(tt, e["clean"], color="0.6", lw=0.6)
        ax.plot(tt, e["y"], color="k", lw=0.5)
        ax.axvline(0, color="C3", lw=1)
        ax.axvspan(-C.WINDOW_SEC["shockable"] - 12.5, 0, color="C3", alpha=0.06)    # the confirming windows
        if "beats" in e:
            top = float(np.max(e["y"])) if len(e["y"]) else 1.0
            for bt, own in e["beats"]:
                ax.plot([bt - e["t"]] * 2, [top * 1.05, top * 1.25], color="C2" if own else "C3", lw=1)
        why = f"  not held: {e['why']}" if e.get("why") else ""
        ax.set_title(f"{e['group']}  {e['kind']} {e['band']} {e['snr']:.0f} dB  {e['pid']} {e['record']} "
                     f"t={e['t']:.0f}s{why}   (ticks: green own beat, red other)", fontsize=8, loc="left")
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("seconds from the alert")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


# ------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=C.RAW_DIR)
    ap.add_argument("--tremor", type=Path, default=C.RAW_DIR / "tremordb")
    ap.add_argument("--bank", type=Path, default=C.CACHE_DIR / "noise_bank.npz")
    ap.add_argument("--gate-ckpt", type=Path, default=Path("checkpoints/quality_gate.pt"))
    ap.add_argument("--shock-ckpt", type=Path, default=Path("checkpoints/shockable_final_aha/shockable_net.pt"),
                    help="default: the model in the app (epoch 14, exports/shockable_net.json)")
    ap.add_argument("--comp-ckpt", type=Path, default=Path("checkpoints/template_comparator/template_comparator.pt"))
    ap.add_argument("--patients", type=int, default=20, help="Icentia11k val patients with a template")
    ap.add_argument("--records", type=int, default=1, help="later records per patient")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    ap.add_argument("--bands", nargs="+", default=list(BANDS), choices=list(BANDS))
    ap.add_argument("--snrs", nargs="+", type=float, default=list(SNRS))
    ap.add_argument("--plot", type=int, default=0, help="pictures of up to N tremor-caused alerts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--list", action="store_true", help="list the tremor recordings and stop")
    ap.add_argument("--tremor-subjects", default="test", choices=("test", "train", "all"),
                    help="test: only the held-out subjects (tremor_bank.TEST_SUBJECTS), the default since "
                         "ShockableNet may train on the others; all: as runs 1 to 3")
    ap.add_argument("--skip", type=int, default=0,
                    help="leave out the first N val patients with a template (a fresh set to confirm on)")
    ap.add_argument("--own-beats", nargs="?", const=C.OWN_BEAT_SOURCE, default=None,
                    choices=("notch", "comparator"),
                    help="test with the own-beat check on, whatever config.OWN_BEAT_CHECK says, its beats "
                         f"from this source (alone: {C.OWN_BEAT_SOURCE})")
    a = ap.parse_args(argv)

    if not a.tremor.exists():
        print(f"missing {a.tremor}; download it with\n  aws s3 sync --no-sign-request "
              f"s3://physionet-open/tremordb/1.0.0/ {a.tremor}")
        return 1
    rec_list = load_tremor(a.tremor)
    kept = [r for r in rec_list if r.get("kept")]
    if a.list or not kept:
        for r in rec_list:
            if "error" in r:
                print(f"  {r['name']:<16} could not read: {r['error']}")
            else:
                print(f"  {r['name']:<16} subject {r['subject']:>2}  {r['fs']:>6.0f} Hz  {r['sec']:>5.1f} s  "
                      f"peak {r['peak_hz']:>5.2f} Hz  {'kept' if r['kept'] else 'left out (outside 4-9 Hz)'}"
                      f"{'  (held-out subject)' if r['subject'] in TEST_SUBJECTS else ''}")
        print(f"{len(kept)} of {len([r for r in rec_list if 'error' not in r])} recordings kept, "
              f"{sum(r['sec'] for r in kept):.0f} s of tremor")
        return 0 if kept else 1

    for p in (a.gate_ckpt, a.shock_ckpt, a.comp_ckpt, a.bank):
        if not p.exists():
            print(f"missing {p}")
            return 1
    from munji_ai.data import template_pairs as TP
    from munji_ai.data.loader import load_record
    from munji_ai.data.train_augment import load_noise_bank, split_bank

    noise = split_bank(load_noise_bank(a.bank))[1]["ma"]           # the last 30%
    use = subject_split(rec_list, a.tremor_subjects)
    if not use:
        print(f"no tremor recordings for --tremor-subjects {a.tremor_subjects}")
        return 1
    pieces = {b: [unit_tremor(r["x"], f) for r in use] for b, f in BANDS.items() if b in a.bands}
    app = App(a.gate_ckpt, a.shock_ckpt, a.comp_ckpt, a.device)
    check = bool(a.own_beats) or C.OWN_BEAT_CHECK
    source = a.own_beats or C.OWN_BEAT_SOURCE
    tag = "_notch" if check and source == "notch" else ""
    print(f"{len(use)} tremor recordings (subjects {sorted({r['subject'] for r in use})}, "
          f"--tremor-subjects {a.tremor_subjects}); shockable {a.shock_ckpt}; device {app.device}; "
          f"own-beat check {'on, beats from ' + source if check else 'off'}")

    jobs = TP.plan(("icentia11k",), a.raw).get("val", [])
    stats = defaultdict(empty_stats)
    clean_tot = {"sec": 0.0, "VF/VT": 0, "WCT": 0}
    events, done, no_tpl, t0 = {}, 0, 0, time.time()            # events: the first per condition
    per_patient, levels, skipped = {}, {}, []
    for pi, (key, pid, names) in enumerate(jobs):
        if done >= a.patients:
            break
        first = load_record(key, names[0], a.raw)                  # as bar C: annotations block spans
        _, wide = TP.make_template(first, FS)
        if wide is None:
            no_tpl += 1
            continue
        if a.skip > 0:
            a.skip -= 1
            skipped.append(pid)
            continue
        done += 1
        for ri, name in enumerate(TP.later_records(names, a.records)):
            clean = np.asarray(load_record(key, name, a.raw, with_annotations=False).signal, float)
            pp_row = per_patient.setdefault(pid, {"record_rms_x": round(rms(clean) / ecg_level(clean), 2),
                                                  "caused": defaultdict(int)})
            base = app.run(clean, wide, own_check=check, source=source)
            clean_tot["sec"] += base["sec"]
            for _, g in base["alerts"]:
                clean_tot[g] += 1
            for kind in a.kinds:
                for band in a.bands:                                   # the same artifact at every level
                    rng = np.random.default_rng([a.seed, pi, ri, KINDS.index(kind), list(BANDS).index(band)])
                    art = artifact(kind, tremor_track(pieces[band], len(clean), rng), noise, rng)
                    for snr in a.snrs:
                        arts = at_snr(clean, art, snr)
                        y = clean + arts
                        r = app.run(y, wide, own_check=check, source=source)
                        mine = add_run(stats[(kind, band, snr)], r, base["alerts"], base["p5"],
                                       window_snr(clean, arts))
                        pp_row["caused"][snr] += len(mine)
                        if mine and (kind, band, snr) not in events:
                            t, g = mine[0]
                            lo, hi = max(0, int((t - 30) * FS)), min(len(y), int((t + 5) * FS))
                            bt, un, pl = r["beat_list"]
                            m = (bt >= t - 30) & (bt <= t + 5)
                            events[(kind, band, snr)] = {
                                "group": g, "kind": kind, "band": band, "snr": snr, "pid": pid, "record": name,
                                "t": t, "t0": lo / FS, "y": y[lo:hi], "clean": clean[lo:hi],
                                "beats": list(zip(bt[m].tolist(), (~un[m] & pl[m]).tolist())),
                                "why": why_not_held(r["evidence"].get(round(t, 3), {})) if g == "VF/VT" else ""}
                        if done == 1 and ri == 0 and band == a.bands[0] and len(clean) > 310 * FS:
                            levels[(kind, snr)] = (y[300 * FS:310 * FS], clean[300 * FS:310 * FS], band)
        print(f"  {done}/{a.patients} patients, {time.time() - t0:.0f} s", flush=True)

    snrs = [float(s) for s in a.snrs]
    lines, g_ok, e_ok = bars(stats, a.kinds, a.bands, snrs, why=check)
    h = clean_tot["sec"] / 3600.0
    head = [f"TREMOR STRESS TEST: {done} Icentia11k val patients, {h:.1f} h of ECG per condition"
            + (f" ({no_tpl} skipped: no template)" if no_tpl else "")
            + (f"; the first {len(skipped)} with a template left out (--skip)" if skipped else ""),
            f"  without tremor, on the same records: VF/VT {clean_tot['VF/VT']}, WCT {clean_tot['WCT']} "
            f"({(clean_tot['VF/VT'] + clean_tot['WCT']) / h * 24 if h else float('nan'):.2f} per 24 h)", ""]
    pl = ["", "Per patient: the record's RMS over its typical level, and alerts caused at each SNR",
          f"  {'patient':<22}{'RMS x':>7}" + "".join(f"{s:>6.0f}" for s in snrs)]
    for pid, v in per_patient.items():
        pl.append(f"  {pid:<22}{v['record_rms_x']:>7.2f}" + "".join(f"{v['caused'][s]:>6}" for s in snrs))
    lines = head + lines + pl + ["", f"  BAR G  ->  {'PASS' if g_ok else 'FAIL'}",
                                 f"  BAR E  ->  {'PASS' if e_ok else 'FAIL'}"]
    print("\n" + "\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"bar_g": bool(g_ok), "bar_e": bool(e_ok), "lines": lines, "patients": done,
           "per_patient": {k: {"record_rms_x": v["record_rms_x"], "caused": {f"{s:g}": n for s, n in v["caused"].items()}}
                           for k, v in per_patient.items()},
           "tremor_recordings": [r["name"] for r in use], "args": {k: str(v) for k, v in vars(a).items()},
           "stats": {f"{k}|{b}|{s:g}": v for (k, b, s), v in stats.items()}}
    (OUT / f"tremor_stress{tag}.json").write_text(json.dumps(out, indent=1))
    pick = sorted(events.values(), key=lambda e: (-e["snr"], e["kind"], e["band"]))[:a.plot]
    if a.plot and plot_alerts(pick, OUT / f"tremor_alerts{tag}.png"):
        print(f"  picture: {OUT / f'tremor_alerts{tag}.png'} ({len(pick)} alerts, one per condition, "
              f"mildest tremor first)")
    if a.plot and plot_levels(levels, a.kinds, snrs, OUT / "tremor_levels.png"):
        print(f"  picture: {OUT / 'tremor_levels.png'} (what each level looks like)")
    print(f"\n{time.time() - t0:.0f} s")
    return 0 if (g_ok and e_ok) else 2


if __name__ == "__main__":
    raise SystemExit(main())
