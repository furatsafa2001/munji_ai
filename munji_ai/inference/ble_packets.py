"""The patch's ECG over Bluetooth, as the app receives it, for tests that start where the app starts.

    packet      18 bytes: the sequence number (uint16, little-endian), then 8 samples (int16, little-endian); one
                packet every 32 ms at 250 samples/s (the patch's firmware, main.cpp, version 2026.12.08)
    scale       1 count = 1.5258789 uV, the app's DeviceConfig.uvPerLsb: the MAX30003's 18-bit sample shifted to
                16 bits, with VREF 1 V and gain 20 (1 V / (2**15 x 20) = 1.52587890625 uV, which the app cuts to
                8 digits; the app's value is used here, because a port is checked against the app)
    sequence    one more each packet, from 65535 back to 0 (about every 35 min); it stands still while the patch
                settles, and a jump means lost packets (gaps are not handled here)
    leads       on the LEAD characteristic, apart from the packets (bit 3: a lead off, confirmed after 1 s)

Counts read as the app reads them: count x 0.0015258789 mV, in float64.
"""

from __future__ import annotations

import numpy as np

SAMPLES = 8                                   # samples a packet
PERIOD_S = 0.032                              # one packet: 8 samples at 250 samples/s
MV_PER_COUNT = 0.0015258789                   # the app's 1.5258789 uV a count
PACKET = np.dtype([("sequence", "<u2"), ("samples", "<i2", (SAMPLES,))])     # 18 bytes
SEQUENCE_MOD = 1 << 16
COUNT_MIN, COUNT_MAX = -(1 << 15), (1 << 15) - 1


def to_counts(mv) -> tuple:
    """(int16 counts, how many samples were past the int16 limits): mV to the nearest count, clipped as the
    16-bit sample is."""
    c = np.rint(np.asarray(mv, np.float64) / MV_PER_COUNT)
    clipped = int(np.count_nonzero((c < COUNT_MIN) | (c > COUNT_MAX)))
    return np.clip(c, COUNT_MIN, COUNT_MAX).astype(np.int16), clipped


def to_mv(counts) -> np.ndarray:
    """Counts to mV, as the app reads them."""
    return np.asarray(counts, np.int16).astype(np.float64) * MV_PER_COUNT


def pack(counts, first_sequence: int = 0) -> bytes:
    """The packets that carry `counts` (whole packets only), numbered from first_sequence, wrapping at 65536."""
    counts = np.asarray(counts, np.int16).ravel()
    if counts.size % SAMPLES:
        raise ValueError(f"{counts.size} samples: not whole packets of {SAMPLES}")
    n = counts.size // SAMPLES
    p = np.empty(n, PACKET)
    p["sequence"] = (int(first_sequence) + np.arange(n)) % SEQUENCE_MOD
    p["samples"] = counts.reshape(n, SAMPLES)
    return p.tobytes()


def unpack(data: bytes) -> tuple:
    """(sequence numbers, counts) of packets laid end to end."""
    if len(data) % PACKET.itemsize:
        raise ValueError(f"{len(data)} bytes: not whole packets of {PACKET.itemsize}")
    p = np.frombuffer(data, PACKET)
    return p["sequence"].astype(np.int64), p["samples"].reshape(-1).astype(np.int16)
