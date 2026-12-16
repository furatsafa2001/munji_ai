"""The patch's ECG over Bluetooth, as the app receives it, for tests that start where the app starts.

    packet      18 bytes: the sequence number (uint16, little-endian), then 8 samples (int16, little-endian); one
                packet every 32 ms at 250 samples/s (the patch's firmware, main.cpp, version 2026.12.08)
    scale       1 count = 1.5258789 uV, the app's DeviceConfig.uvPerLsb: the MAX30003's 18-bit sample shifted to
                16 bits, with VREF 1 V and gain 20 (1 V / (2**15 x 20) = 1.52587890625 uV, which the app cuts to
                8 digits; the app's value is used here, because a port is checked against the app)
    sequence    one more each packet, from 65535 back to 0 (about every 35 min); it stands still while the patch
                settles, and a jump means lost packets (PacketStream, below)
    leads       on the LEAD characteristic, apart from the packets (bit 3: a lead off, confirmed after 1 s)
    status      one byte, every 2 s even with no ECG: bit 0 charging, bit 1 battery full, bit 2 switched off by
                the user, bit 3 settling, bit 4 streaming, bit 5 motion

Counts read as the app reads them: count x 0.0015258789 mV, in float64.

PacketStream: what the app makes of the packets (16 December 2026)
------------------------------------------------------------------
The rule is the app side's, from the patch's firmware (2026.12.08), agreed by the team on 16 December 2026. Facts
from the firmware: a lost Bluetooth link is not a new measurement (the patch keeps measuring and the sequence keeps
counting the packets it could not send, so the first packet back says how many were lost; when the chip's FIFO
overflows, the firmware moves the sequence on by its estimate of the packets lost, +-1); a lead off stops the
sequence without resetting it (an electrode check and 30 s of settling with no ECG, then the sequence goes on from
the last number + 1); the sequence starts again at 0 only when the patch is switched on.

    d = (seq - last) & 0xFFFF       1: the next packet (65535 then 0 gives 1); 0: the same packet again, ignored;
                                    2 or more: d - 1 packets lost
    a new measurement               when, since the last packet, a lead off was confirmed or a status came with
                                    bit 4 (streaming) at 0; or, on the first packet of a new connection, when the
                                    jump differs from the phone's clock by more than CLOCK_MARGIN_S (2 s, the team's
                                    number: the shortest lead off takes more than 30 s). That last test catches a
                                    patch switched on again, a lead off while the link was down, and a link down
                                    for longer than the sequence's 35 min turn.
    within one connection           the sequence is trusted and the clock is not read: a phone late in taking
                                    packets has lost nothing.
    last                            not reset by a new connection: it is what counts the packets lost.
    missing samples                 never filled: d - 1 packets lost are (d - 1) x 8 samples missing; for a new
                                    measurement, the phone's clock gives the gap (packets of 32 ms, rounded).
    the second before a lead off    the patch confirms a lead off 1 s after it sees it, so the samples of that
                                    second came from an electrode coming off: they are marked off (LEAD_CONFIRM_SEC).
    why it stopped                  "patch" (a lead off, or not streaming), "intended" (charging, or switched off
                                    by the user: shown, no notice), "bluetooth" (the link, or packets not coming).

Expected (written 16 December 2026, before the first run; tests/test_ble_stream.py): every case of the rule above
gives what the rule says: the next packet, the wrap from 65535 to 0, a duplicate (ignored), 3 packets lost in one
connection (24 samples missing, the same measurement), a lead off then the sequence + 1 after 35 s (the second
before marked off, the gap from the clock, a new measurement), streaming off (a new measurement), charging
(intended, a new measurement), a link down 60 s with the jump on the clock (the same measurement, 1874 packets
missing), a lead off while the link was down (the jump 20 s against a clock of 60 s: a new measurement), a patch
switched on again (the sequence from 0: a new measurement), a link down 40 min (past the turn: a new measurement),
a late packet in one connection (the clock not read), and the margin (1.9 s off: the same; 2.1 s off: new).
Result (16 December 2026, Linux): as expected, 23 of 23 checks.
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


# ------------------------------------------------------------------ the app's reading of the stream
CLOCK_MARGIN_S = 2.0                          # the team's number (16 December 2026): shortest lead off is over 30 s
LEAD_CONFIRM_SEC = 1.0                        # the patch confirms a lead off 1 s after it sees it
SAMPLE_RATE = 250
LEAD_OFF_BIT = 3                              # on the LEAD characteristic
STATUS_BITS = {"charging": 0, "battery_full": 1, "switched_off": 2, "settling": 3, "streaming": 4, "motion": 5}
CAUSES = ("patch", "bluetooth", "intended")   # why the ECG stopped


def _bit(byte: int, n: int) -> bool:
    return bool((int(byte) >> n) & 1)


class PacketStream:
    """The app's reading of the patch's Bluetooth (module docstring, PacketStream). Each input returns a list of
    items, in order:

        ("samples", mv, lead_off)   a packet's 8 samples (mV) and the lead status then (True, False, or None before
                                    the LEAD characteristic was read)
        ("missing", n, cause)       n samples missing before the next samples (all of the gap: a reader that has
                                    already counted some of it by its clock counts only the rest)
        ("new_measurement",)        the samples after it start a new measurement (after "missing")
        ("lead_off_back", n)        the last n samples given were taken while a lead was coming off
        ("stopped", cause)          the ECG stopped now: why (CAUSES)

    t is the phone's clock in seconds, on every input."""

    def __init__(self):
        self.last_seq: int | None = None
        self.last_t: float | None = None
        self.lead_off: bool | None = None
        self._new_connection = False
        self._stopped: str | None = None        # why the ECG stopped since the last packet
        self._new = False                       # a lead off or streaming off since the last packet
        self.counts = {"packets": 0, "duplicates": 0, "lost_packets": 0, "gaps": 0, "new_measurements": 0}

    # ---------------------------------------------------------------- events
    def connected(self, t: float) -> list:
        self._new_connection = True
        return []

    def disconnected(self, t: float) -> list:
        return self._stop("bluetooth")

    def lead(self, byte: int, t: float) -> list:
        off = _bit(byte, LEAD_OFF_BIT)
        was, self.lead_off = self.lead_off, off
        if not off or was is True:
            return []
        self._new = True
        return [("lead_off_back", int(round(LEAD_CONFIRM_SEC * SAMPLE_RATE)))] + self._stop("patch")

    def status(self, byte: int, t: float) -> list:
        if _bit(byte, STATUS_BITS["streaming"]):
            return []
        self._new = True
        intended = _bit(byte, STATUS_BITS["charging"]) or _bit(byte, STATUS_BITS["switched_off"])
        return self._stop("intended" if intended else "patch")

    def packet(self, data: bytes, t: float) -> list:
        seq, counts = unpack(data)
        if seq.size != 1:
            raise ValueError("one packet a notification")
        seq, mv = int(seq[0]), to_mv(counts)
        out = []
        if self.last_seq is not None:
            d = (seq - self.last_seq) % SEQUENCE_MOD
            dt = float(t) - float(self.last_t)
            new = self._new or (self._new_connection and abs(d * PERIOD_S - dt) > CLOCK_MARGIN_S)
            if d == 0 and not new:
                self.counts["duplicates"] += 1
                self._new_connection = False
                return []
            if new:
                lost = max(0, int(round(dt / PERIOD_S)) - 1)
                cause = self._stopped or "bluetooth"
                self.counts["new_measurements"] += 1
            else:
                lost = d - 1
                cause = self._stopped or "bluetooth"
            if lost:
                self.counts["lost_packets"] += lost
                self.counts["gaps"] += 1
                out.append(("missing", lost * SAMPLES, cause))
            if new:
                out.append(("new_measurement",))
        self.last_seq, self.last_t = seq, float(t)
        self._new_connection = self._new = False
        self._stopped = None
        self.counts["packets"] += 1
        out.append(("samples", mv, self.lead_off))
        return out

    # ---------------------------------------------------------------- helpers
    def _stop(self, cause: str) -> list:
        """The ECG stopped: a cause the patch gave ("patch", "intended") wins over the link; the newest such wins."""
        before = self._stopped
        if cause != "bluetooth" or self._stopped is None:
            self._stopped = cause
        return [("stopped", self._stopped)] if self._stopped != before else []
