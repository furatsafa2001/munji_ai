"""Why RhythmNet's numbers say 69 of 76 AF episodes of 6 minutes or more, and filter_path_eval 180 of 187.

    python experiments/af_episodes_why.py

It reads results that are already kept and runs no model.

Why
---
Commit 3f57305 (26 Oct 2026) chose RhythmNet's alert rule (0.60, 4 of 6) on 0.11 false alerts a day on NSRDB and
69 of 76 AF episodes of 6 minutes or more caught on LTAFDB; the team's evaluation results of 4 Nov 2026 give the data
as "LTAFDB 25 recordings, 594 h" and the cross-validation as 16,263 windows (the model card's section 6, written on
17 Oct before the 24 and 25 Oct fixes, says 17,421). On 14 Dec 2026 experiments/filter_path_eval.py, with the
training filter, gave back 0.11 on NSRDB but 180 of 187 on LTAFDB (filter_window_eval.py the same).

The code that turns LTAFDB's annotations into AF episodes and counts them is the same as on 26 Oct, function by
function (eval/af_alarm_rate: truth_flags, count, fired_mask, window_scores, fold_of_records; data/windows:
rhythm_intervals, dominant_label; data/loader: the rhythm annotations; data/preprocess: model_path), and so are the
window, stride, purity and rule settings. How many episodes there are depends on the recordings scored and their
annotations, not on the model. So the recordings scored differ.

What it reads: filter_path_eval.py's kept result for each LTAFDB recording (--keep), the training filter's counts
and the recording's hours; and the windows in the out-of-fold file of the fold models (--oof).

Prints: the LTAFDB recordings and hours scored on 14 Dec, with their episodes of 6 minutes or more, caught and all;
the same for the first 25 in the order eval/af_alarm_rate takes them (by name, as --max-records 25 would); and the
out-of-fold file's windows.

Expected (written before it runs, ours): all of them, 180 of 187 over more than 25 recordings; the first 25, 69 of
76 over about 594 h; the out-of-fold file, 16,263 windows (the cross-validation of the 4 Nov results). If the first
25 hold 76 episodes over 594 h but not 69 caught, they are the same recordings and the fold models differ. If they
do not hold them, the 26 Oct run read another 25 recordings, and only the documented "25 recordings, 594 h" says
where 69 of 76 came from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = ROOT / "checkpoints" / "filter_path" / "rhythm"
OOF = ROOT / "checkpoints" / "rhythm_cv" / "rhythm_oof.npz"
DATASET = "ltafdb"
CARD = {"recordings": 25, "hours": 594.0, "caught": 69, "episodes": 76}      # 26 Oct 2026 (commit 3f57305)
NOW = {"caught": 180, "episodes": 187}                                     # filter_path_eval.py, 14 Dec 2026
HOURS_SLACK = 1.0                                                          # the 594 h was printed rounded
CV_WINDOWS = {"the 4 Nov results": 16263, "the card's section 6 (17 Oct)": 17421}


def oof_windows(path: Path):
    """Windows in the out-of-fold file, or None when it cannot be read."""
    try:
        import numpy as np
        with np.load(path, allow_pickle=False) as d:
            return int(len(d["record"]))
    except (OSError, KeyError, ValueError):
        return None


def read_kept(folder: Path) -> dict:
    """{recording: (hours, long caught, long episodes, caught, episodes)} from the kept training-filter counts."""
    out = {}
    for p in sorted(folder.glob(f"{DATASET}__*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))["result"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        t = r["train"]
        out[p.stem.split("__", 1)[1]] = (float(r["hours"]), int(t["long_caught"]), int(t["long_episodes"]),
                                         int(t["caught"]), int(t["episodes"]))
    return out


def totals(rows: dict, names) -> dict:
    names = list(names)
    return {"recordings": len(names), "hours": sum(rows[n][0] for n in names),
            "caught": sum(rows[n][1] for n in names), "episodes": sum(rows[n][2] for n in names),
            "all_caught": sum(rows[n][3] for n in names), "all_episodes": sum(rows[n][4] for n in names)}


def report(rows: dict, windows=None) -> list:
    names = sorted(rows)                                     # af_alarm_rate: sorted keys, then [:max_records]
    every, first = totals(rows, names), totals(rows, names[:CARD["recordings"]])
    line = ("{recordings} recordings, {hours:.0f} h: episodes of 6 min or more caught {caught} of {episodes}; "
            "all AF episodes caught {all_caught} of {all_episodes}")
    out = [f"AF EPISODES ON LTAFDB: WHERE 69 OF 76 AND {NOW['caught']} OF {NOW['episodes']} COME FROM",
           "  scored on 14 Dec (filter_path_eval, training filter): " + line.format(**every)]
    if names:
        out.append(f"  the first {CARD['recordings']} by name ({names[0]} to {names[:CARD['recordings']][-1]}): "
                   + line.format(**first))
    out.append(f"  26 Oct (commit 3f57305): {CARD['recordings']} recordings, {CARD['hours']:.0f} h: "
               f"{CARD['caught']} of {CARD['episodes']}")
    known = "; ".join(f"{k}: {v:,}" for k, v in CV_WINDOWS.items())
    out.append(f"  the out-of-fold file now: {'not read' if windows is None else f'{windows:,} windows'} ({known})")
    out.append(f"expected (before it ran): all {NOW['caught']} of {NOW['episodes']} over more than "
               f"{CARD['recordings']} recordings; the first {CARD['recordings']} {CARD['caught']} of "
               f"{CARD['episodes']} over about {CARD['hours']:.0f} h; the out-of-fold file "
               f"{CV_WINDOWS['the 4 Nov results']:,} windows")
    same_now = (every["caught"], every["episodes"]) == (NOW["caught"], NOW["episodes"])
    same_recordings = (first["recordings"] == CARD["recordings"] and first["episodes"] == CARD["episodes"]
                       and abs(first["hours"] - CARD["hours"]) <= HOURS_SLACK)
    if not same_now:
        out.append("-> the kept results do not give 14 Dec's numbers: not the run that printed them; nothing judged")
    elif same_recordings and first["caught"] == CARD["caught"]:
        out.append(f"-> the first {CARD['recordings']} by name give the card's number exactly: 26 Oct scored "
                   f"{CARD['recordings']} of the {every['recordings']} LTAFDB recordings, 14 Dec all of them")
    elif same_recordings:
        out.append(f"-> the first {CARD['recordings']} by name hold the card's {CARD['episodes']} episodes over "
                   f"{CARD['hours']:.0f} h but {first['caught']} caught, not {CARD['caught']}: the same recordings, "
                   f"other fold models; 14 Dec scored all {every['recordings']}")
    else:
        out.append(f"-> the first {CARD['recordings']} by name do not hold the card's episodes: 26 Oct scored another "
                   f"{CARD['recordings']}; 14 Dec scored all {every['recordings']}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", type=Path, default=KEEP, help="filter_path_eval.py's kept results for RhythmNet")
    ap.add_argument("--oof", type=Path, default=OOF, help="the fold models' out-of-fold file")
    a = ap.parse_args(argv)
    rows = read_kept(a.keep)
    if not rows:
        print(f"no kept LTAFDB results in {a.keep}: run experiments/filter_path_eval.py first")
        return 1
    print("\n".join(report(rows, oof_windows(a.oof))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
