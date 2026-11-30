"""Gate A for the delineator: does it measure QRS width within IEC limits?

    python experiments/delineator_gate.py --checkpoint checkpoints/delineator.pt
    python experiments/delineator_gate.py --checkpoint checkpoints/delineator.pt --baselines   # + NeuroKit2

Pass criteria, written before the first run (docs/delineator.md):

  PRIMARY  LUDB V5, test-split records only (never trained on, never used
           for selection): QRS duration error within IEC 60601-2-25, mean
           within +/-10 ms and SD 10 ms. LUDB's cardiologists marked every
           lead on its own, and V5 is the lead nearest CM5, so this is the
           single-lead question.
  REPORTED QTDB, every lead on its own (never trained on). The expert marked
           both leads together, so one lead is expected to read shorter;
           reported, with the literature's better-lead figure, not gated.
           Also the wide (>= 120 ms) separation on both sets, and P and T
           detection on LUDB, which AV block and SVT would need later.

Scoring is experiments/qrs_delineation.py's, unchanged: the same readers
(model path, 250 Hz), the expert's R peaks, the same matching windows and
tables, so the delineator sits in the same table as the engine's width and
NeuroKit2. The QRS onset and end are read off the predicted mask
(data/delineation.qrs_bounds) over the whole signal, in sliding 10 s windows
(models/delineator.predict_long). Reads only.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai.data.delineation import (ludb_leads, ludb_split, qrs_bounds,  # noqa: E402
                                       wave_scores)

UNET = "unet"


def harness():
    """experiments/qrs_delineation.py as a module (it lives beside this file)."""
    spec = importlib.util.spec_from_file_location("qrs_delineation", ROOT / "experiments" / "qrs_delineation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model(path: Path, device: str = "cpu"):
    import torch
    from munji_ai.models.delineator import build
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build()
    m.load_state_dict(ck["state_dict"])
    m.to(device).eval()
    return m, ck


def rows_for(qd, dataset: str, path: Path, model, baselines: tuple, device: str) -> tuple:
    """Harness rows of one record with the delineator's bounds added, and
    (true mask, predicted mask, lead) for P/T scoring on LUDB. baselines: the
    NeuroKit2 methods to run beside it (empty for none)."""
    from munji_ai.models.delineator import predict_long
    rows, masks = [], []
    true_masks = {}
    if dataset == "ludb":
        true_masks = {ld: m for ld, _, m in ludb_leads(path)}
    for lead, y, marks in qd.READERS[dataset](path):
        if len(marks) < 3:
            continue
        peaks = marks[:, 1]
        pred = predict_long(model, y, device=device)
        on, end = qrs_bounds(pred)
        row = {"set": dataset, "record": path.stem, "lead": lead, "marks": marks,
               qd.ENGINE: qd.qrs_widths_ms(y, peaks, qd.FS),
               UNET: qd.bounds_at(peaks, on, end)}
        if baselines:
            ctx = qd.context_peaks(y, peaks)
            for m in baselines:
                try:
                    row[m] = qd.bounds_at(peaks, *qd.delineate(y, ctx, m))
                except Exception:                    # noqa: BLE001  that lead's beats left unmarked
                    row[m] = (np.full(len(peaks), np.nan), np.full(len(peaks), np.nan))
        rows.append(row)
        if lead in true_masks:
            tm = true_masks[lead]
            n = min(len(tm), len(pred))
            masks.append((tm[:n], pred[:n], lead))
    return rows, masks


def wave_report(masks: list, title: str) -> None:
    if not masks:
        return
    s = wave_scores([m[0] for m in masks], [m[1] for m in masks])
    print(f"\n{title}: detection by overlap (Se / PPV / F1)")
    for c in ("P", "QRS", "T"):
        v = s[c]
        print(f"  {c:<4} {v['n']:>6} waves   {v['se']:.3f} / {v['ppv']:.3f} / {v['f1']:.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/delineator.pt"))
    ap.add_argument("--ludb", type=Path, default=Path("data/ludb"))
    ap.add_argument("--qtdb", type=Path, default=Path("data/qtdb"))
    ap.add_argument("--sets", nargs="*", default=["ludb", "qtdb"], choices=["ludb", "qtdb"])
    ap.add_argument("--baselines", action="store_true", help="also NeuroKit2 dwt and cwt (pip install neurokit2)")
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)

    qd = harness()
    if a.baselines and importlib.util.find_spec("neurokit2") is None:
        print("--baselines needs NeuroKit2:  pip install neurokit2")
        return 1
    nk = tuple(qd.METHODS) if a.baselines else ()       # NeuroKit2's own methods, before the table's list changes
    methods = (qd.ENGINE, UNET) + nk
    qd.ALL = methods
    qd.METHODS = tuple(m for m in methods if m != qd.ENGINE)

    model, ck = load_model(a.checkpoint, a.device)
    print(f"delineator {a.checkpoint} (epoch {ck.get('epoch')}, {ck.get('trained_on', '')})")

    roots = {"ludb": a.ludb, "qtdb": a.qtdb}
    verdict = {}
    for ds in a.sets:
        recs = qd.records(roots[ds], ds)
        if ds == "ludb":
            recs = [p for p in recs if ludb_split(p.stem) == "test"]
        if a.max_records:
            recs = recs[:a.max_records]
        if not recs:
            print(f"\n{ds}: no records under {roots[ds]} (python experiments/qrs_delineation.py --download)")
            continue
        rows, masks = [], []
        for i, p in enumerate(recs, 1):
            r, m = rows_for(qd, ds, p, model, nk, a.device)
            rows += r
            masks += m
            if i % 25 == 0 or i == len(recs):
                print(f"  {ds} {i}/{len(recs)}", flush=True)
        if not rows:
            continue
        n_beats = sum(len(r["marks"]) for r in rows)
        if ds == "ludb":
            qd.table(rows, f"LUDB test split: {n_beats:,} beat-leads from {len(recs)} records, all leads")
            v5 = [r for r in rows if r["lead"] == qd.PATCH_LEAD]
            res = qd.table(v5, f"LUDB {qd.PATCH_LEAD.upper()} test split (PRIMARY)") if v5 else {}
            qd.per_lead(rows, "LUDB test split per lead")
            wave_report(masks, "LUDB test split, all leads")
            wave_report([m for m in masks if m[2] == qd.PATCH_LEAD], f"LUDB {qd.PATCH_LEAD.upper()} test split")
            if UNET in res:
                verdict["ludb_v5"] = res[UNET]
        else:
            res = qd.table(rows, f"QTDB: {n_beats:,} beat-leads from {len(recs)} records, each lead on its own "
                                 "(REPORTED)")
            print("better lead of each beat (the literature's figure, not what one lead can do):")
            for m in qd.METHODS:
                on, off = qd.better_lead(rows, m)
                print(f"  {m:<6} onset {qd._pm(on)}, end {qd._pm(off)}")
            print(f"  {qd.LITERATURE}")
            verdict["qtdb"] = res.get(UNET)

    print("\nGATE A")
    v = verdict.get("ludb_v5")
    if v is None:
        print("  PRIMARY not run (no LUDB test records)")
        return 1
    print(f"  PRIMARY  LUDB V5 test: QRS duration {qd._pm(v['dur'])} ms, found {100 * v['found']:.0f}%  ->  "
          f"{'PASS' if v['iec'] else 'FAIL'} (IEC: mean within +/-10 ms, SD 10 ms)")
    q = verdict.get("qtdb")
    if q is not None:
        print(f"  REPORTED QTDB each lead: QRS duration {qd._pm(q['dur'])} ms "
              f"({'within' if q['iec'] else 'outside'} IEC; the expert marked both leads together)")
    return 0 if v["iec"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
