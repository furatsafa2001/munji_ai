"""Real tremor for testing and training: PhysioNet tremordb, split by subject.

    python -m munji_ai.data.tremor_bank --build     # once; needs data/raw/tremordb and the noise bank

Where it comes from
-------------------
PhysioNet "Effect of Deep Brain Stimulation on Parkinsonian Tremor": rest
tremor velocity of the index finger, about 60 s per recording, 100 Hz. Used:
the 8 high-amplitude subjects (1-8), deep brain stimulation off and
medication off, recordings whose main frequency is in the Parkinsonian range
(4 to 9 Hz). Played 1.5 and 2 times faster it covers essential and enhanced
physiologic tremor (4 to 12 Hz). docs/tremor_stress.md has the reasons.

Two kinds of tremor artifact, the two ways tremor reaches an electrode:
    motion   the tremor waveform itself (electrode and skin movement)
    bursts   real muscle artifact (NSTDB "ma") switched on once per tremor
             cycle, as muscles fire in tremor

Split by subject
----------------
TEST_SUBJECTS never train anything: the tremor stress test of a model trained
with tremor uses them only. They are the first two of the six subjects in the
order of sha256("tremordb:<subject>"), fixed before any training: 8 and 5.
The bursts of each split take muscle artifact from the matching part of the
noise bank (train_augment.split_bank: first 70% for training, last 30% for
testing).

The bank (data/cache/tremor_bank.npz) holds, for each split, kind and speed,
10 minutes of artifact already through the app's filter with unit RMS, for
the training mixer to draw windows from (train_augment.TrainAugment).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from .. import config as C
from . import preprocess as pp

FS = C.TARGET_FS
KINDS = ("motion", "bursts")
BANDS = {"4-6 Hz": 1.0, "6-9 Hz": 1.5, "8-12 Hz": 2.0}
PD_RANGE_HZ = (4.0, 9.0)                         # Parkinsonian tremor, the reported range
HAT_SUBJECTS = range(1, 9)                       # tremordb: subjects 1-8, high-amplitude tremor
OFF_RE = re.compile(r"^([vsg])(\d+)r(\d*)of\.(let|rit)$", re.I)   # DBS off, medication off
TREMOR_BAND = (1.0, 20.0)                        # where a tremor's power is looked for
PIECE_SEC, FADE_SEC = 20.0, 0.25
TEST_SUBJECTS = (8, 5)                           # sha256 order of "tremordb:<n>", first two
BANK_NAME = "tremor_bank.npz"
BANK_SEC = 600.0                                 # 10 minutes per split, kind and speed


# ------------------------------------------------------------ tremor recordings
# tremordb's headers are not WFDB signal headers: the first line gives the
# rate ("rofh 6 100"), the signal lines say "format? gain?", and a comment
# table lists each file with its rate and sample count. The files are plain
# text, one velocity value per line.
ROW_RE = re.compile(r"^#\s*([vsg]\d+)\s+(\S+\.(?:let|rit))\s+\S+\s+\S+\s+\S+\s+(\d+(?:\.\d+)?)\s+(\d+)\s*$",
                    re.I)


def header_rows(text: str) -> list:
    """[(file name, rate in Hz, samples)] from a tremordb header's table; the
    rate falls back to the header's first line."""
    lines = text.splitlines()
    first = lines[0].split() if lines else []
    fs0 = float(first[2]) if len(first) >= 3 else float("nan")
    out = []
    for ln in lines:
        m = ROW_RE.match(ln.strip())
        if m:
            out.append((m.group(2), float(m.group(3)) if m.group(3) else fs0, int(m.group(4))))
    return out


def read_text_signal(path: Path) -> np.ndarray:
    """One value per line (a last column is taken if there are more)."""
    x = np.loadtxt(path, ndmin=2)
    return np.asarray(x[:, -1], float)


def peak_hz(x: np.ndarray, fs: float, band=TREMOR_BAND) -> float:
    """The frequency with the most power inside band (Welch, 4 s segments)."""
    from scipy.signal import welch

    x = np.asarray(x, float) - np.mean(x)
    f, p = welch(x, fs=fs, nperseg=int(min(len(x), 4 * fs)))
    m = (f >= band[0]) & (f <= band[1])
    return float(f[m][np.argmax(p[m])]) if m.any() else float("nan")


def load_tremor(root: Path) -> list:
    """The high-amplitude, DBS-off, medication-off recordings at FS, each with
    its main frequency and whether it is kept (main frequency in PD_RANGE_HZ)."""
    out, seen = [], set()
    for hea in sorted(root.rglob("*.hea")):
        for fname, fs, n in header_rows(hea.read_text(errors="replace")):
            m = OFF_RE.match(fname)
            if not m or int(m.group(2)) not in HAT_SUBJECTS or fname in seen:
                continue
            seen.add(fname)
            path = hea.parent / fname
            try:
                x = read_text_signal(path)
            except Exception as e:                 # noqa: BLE001: listed, not fatal
                out.append({"name": fname, "error": str(e), "kept": False})
                continue
            if len(x) != n:
                out.append({"name": fname, "error": f"{len(x)} samples, the header says {n}", "kept": False})
                continue
            x = pp.resample_to(np.nan_to_num(x - np.mean(x)), int(round(fs)))
            hz = peak_hz(x, FS)
            out.append({"name": fname, "subject": int(m.group(2)), "fs": fs, "sec": len(x) / FS,
                        "peak_hz": hz, "kept": PD_RANGE_HZ[0] <= hz <= PD_RANGE_HZ[1], "x": x})
    return out


# -------------------------------------------------------------- the artifact
def stretch(x: np.ndarray, factor: float) -> np.ndarray:
    """Played `factor` times faster: every frequency times factor."""
    x = np.asarray(x, float)
    if factor == 1.0:
        return x.copy()
    return np.interp(np.arange(0.0, len(x) - 1, factor), np.arange(len(x)), x)


def unit_tremor(x: np.ndarray, factor: float) -> np.ndarray:
    """A recording in the tremor band, at the band's speed, with unit SD."""
    z = stretch(pp.bandpass(x, TREMOR_BAND, FS), factor)
    return (z - z.mean()) / (z.std() + 1e-12)


def tremor_track(pieces: list, n: int, rng: np.random.Generator) -> np.ndarray:
    """n samples of tremor: random pieces of random recordings, joined with
    raised-cosine cross-fades."""
    piece, fade = int(PIECE_SEC * FS), int(FADE_SEC * FS)
    out = np.zeros(n)
    pos = 0
    w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))
    while pos < n:
        src = pieces[int(rng.integers(len(pieces)))]
        ln = min(piece, len(src))
        st = int(rng.integers(0, len(src) - ln + 1))
        seg = src[st:st + ln].copy()
        if pos == 0:
            k = min(ln, n)
            out[:k] = seg[:k]
            pos = k
            continue
        f = min(fade, ln, pos)
        out[pos - f:pos] = out[pos - f:pos] * (1 - w[:f]) + seg[:f] * w[:f]
        k = min(ln - f, n - pos)
        out[pos:pos + k] = seg[f:f + k]
        pos += k
    return out


def bursts(noise: np.ndarray, track: np.ndarray) -> np.ndarray:
    """Muscle artifact switched on once per tremor cycle: noise times the
    positive half of the tremor."""
    return np.asarray(noise, float) * np.maximum(np.asarray(track, float), 0.0)


def noise_piece(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    noise = np.asarray(noise, float)
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / len(noise))) + 1)
    st = int(rng.integers(0, len(noise) - n + 1))
    seg = noise[st:st + n]
    return seg - seg.mean()


def artifact(kind: str, track: np.ndarray, noise: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The artifact through the app's filter, zero mean, unit RMS."""
    raw = track if kind == "motion" else bursts(noise_piece(noise, len(track), rng), track)
    a = pp.model_path(raw, FS)
    a = a - a.mean()
    return a / (np.sqrt(np.mean(a ** 2)) + 1e-12)


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))) + 1e-12)


def subject_split(records: list, split: str) -> list:
    """The kept recordings of one split: "test" (TEST_SUBJECTS), "train"
    (the others) or "all"."""
    kept = [r for r in records if r.get("kept")]
    if split == "all":
        return kept
    test = [r for r in kept if r["subject"] in TEST_SUBJECTS]
    return test if split == "test" else [r for r in kept if r["subject"] not in TEST_SUBJECTS]


def build_bank(records: list, noise_train: np.ndarray, noise_test: np.ndarray, seed: int = 0,
               sec: float = BANK_SEC) -> dict:
    """{"<split>|<kind>|<speed>": artifact} for split train and test."""
    n = int(sec * FS)
    out = {}
    for si, (split, noise) in enumerate((("train", noise_train), ("test", noise_test))):
        recs = subject_split(records, split)
        if not recs:
            raise ValueError(f"no tremor recordings for the {split} split")
        for bi, f in enumerate(BANDS.values()):
            pieces = [unit_tremor(r["x"], f) for r in recs]
            for ki, kind in enumerate(KINDS):
                rng = np.random.default_rng([seed, si, bi, ki])
                out[f"{split}|{kind}|{f:g}"] = artifact(kind, tremor_track(pieces, n, rng), noise, rng
                                                        ).astype(np.float32)
    return out


def load_bank(path: Path, split: str = "train") -> dict:
    """{"<kind>|<speed>": artifact} of one split."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Build it once with\n"
                                f"    python -m munji_ai.data.tremor_bank --build")
    with np.load(path, allow_pickle=False) as d:
        return {k.split("|", 1)[1]: np.array(d[k]) for k in d.files if k.startswith(split + "|")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--tremor", type=Path, default=C.RAW_DIR / "tremordb")
    ap.add_argument("--noise-bank", type=Path, default=C.CACHE_DIR / "noise_bank.npz")
    ap.add_argument("--out", type=Path, default=C.CACHE_DIR / BANK_NAME)
    a = ap.parse_args(argv)
    recs = load_tremor(a.tremor)
    for split in ("train", "test"):
        rs = subject_split(recs, split)
        print(f"  {split:<6} subjects {sorted({r['subject'] for r in rs})}, {len(rs)} recordings, "
              f"{sum(r['sec'] for r in rs):.0f} s")
    if not a.build:
        return 0
    from .train_augment import load_noise_bank, split_bank
    train_n, test_n = split_bank(load_noise_bank(a.noise_bank))
    bank = build_bank(recs, train_n["ma"], test_n["ma"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, fs=FS, **bank)
    print(f"saved {a.out}: {len(bank)} arrays of {BANK_SEC / 60:.0f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
