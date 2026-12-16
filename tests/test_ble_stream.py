"""munji_ai/inference/ble_packets.PacketStream: the app's reading of the patch's Bluetooth, case by case (the rule in
the module docstring; the app side's proposal, agreed 16 December 2026).

    python tests/test_ble_stream.py

Expected (written 16 December 2026, before the first run): as the module docstring's "Expected" says, case by
case: the next packet; the wrap from 65535 to 0; a duplicate ignored; 3 packets lost in one connection (24 samples
missing, bluetooth, the same measurement); a lead off then the sequence + 1 after 35 s (250 samples marked off, the
gap from the clock, a new measurement, cause patch); streaming off (a new measurement, cause patch); charging
(intended, a new measurement); a link down 60 s with a jump on the clock (the same measurement, 1874 packets
missing); a lead off while the link was down (a new measurement); a patch switched on again (a new measurement); a
link down 40 min (a new measurement); a late packet in one connection (the same measurement); the margin (1.9 s off:
the same; 2.1 s off: new); the samples come back as the packet's, with the lead status.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from munji_ai.inference import ble_packets as BLE  # noqa: E402

P = BLE.PERIOD_S
ON, OFF = 0, 1 << BLE.LEAD_OFF_BIT
STREAMING = 1 << BLE.STATUS_BITS["streaming"]
CHARGING = 1 << BLE.STATUS_BITS["charging"]
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def pkt(seq: int, value: int = 0) -> bytes:
    return BLE.pack(np.full(BLE.SAMPLES, value, np.int16), seq)


def started(seq0: int = 100, n: int = 10) -> tuple:
    """A stream connected at t = 0 with the leads on and n packets in a row from seq0; (stream, last t)."""
    s = BLE.PacketStream()
    s.connected(0.0)
    s.lead(ON, 0.0)
    t = 0.0
    for k in range(n):
        t = (k + 1) * P
        s.packet(pkt(seq0 + k), t)
    return s, t


def kinds(items) -> list:
    return [i[0] for i in items]


def missing(items):
    return [(i[1], i[2]) for i in items if i[0] == "missing"]


def main() -> int:
    print("in one connection")
    s, t = started()
    got = s.packet(pkt(110, 7), t + P)
    check("the next packet: samples only", kinds(got) == ["samples"])
    check("the samples are the packet's, with the lead status", np.allclose(got[0][1], 7 * BLE.MV_PER_COUNT)
          and got[0][2] is False)
    s, t = started(65530, 6)
    got = s.packet(pkt(0), t + P)
    check("65535 then 0: the next packet", kinds(got) == ["samples"])
    s, t = started()
    s.packet(pkt(110), t + P)
    got = s.packet(pkt(110), t + 2 * P)
    check("a duplicate: ignored", got == [] and s.counts["duplicates"] == 1)
    s, t = started()
    got = s.packet(pkt(113), t + 4 * P)
    check("3 packets lost: 24 samples missing (bluetooth), the same measurement",
          missing(got) == [(24, "bluetooth")] and "new_measurement" not in kinds(got), str(got[:2]))
    s, t = started()
    got = s.packet(pkt(111), t + 30.0)
    check("a late packet in one connection: the clock not read", missing(got) == [(8, "bluetooth")]
          and "new_measurement" not in kinds(got))

    print("lead off and status")
    s, t = started()
    got = s.lead(OFF, t)
    check("a lead off: the second before marked off, stopped (patch)",
          got == [("lead_off_back", 250), ("stopped", "patch")], str(got))
    s.lead(ON, t + 34.0)
    got = s.packet(pkt(110), t + 35.0)
    n_clock = (int(round(35.0 / P)) - 1) * BLE.SAMPLES
    check("the sequence + 1 after 35 s: the gap from the clock, a new measurement",
          missing(got) == [(n_clock, "patch")] and kinds(got)[-2:] == ["new_measurement", "samples"], str(got[:2]))
    s, t = started()
    got = s.status(0, t + 0.5)
    check("streaming off: stopped (patch)", got == [("stopped", "patch")], str(got))
    check("the same status again: nothing more", s.status(0, t + 2.5) == [])
    got = s.packet(pkt(110), t + 40.0)
    check("then the next packet: a new measurement", "new_measurement" in kinds(got))
    s, t = started()
    got = s.status(CHARGING, t + 0.5)
    check("charging: stopped (intended)", got == [("stopped", "intended")], str(got))
    s.disconnected(t + 1.0)
    check("the link down after it: still intended", s._stopped == "intended")
    s.connected(t + 600.0)
    s.status(STREAMING, t + 600.5)
    got = s.packet(pkt(110), t + 631.0)
    check("back on: a new measurement, the gap intended", "new_measurement" in kinds(got)
          and missing(got)[0][1] == "intended", str(got[:2]))
    s, t = started()
    s.status(STREAMING, t + 0.5)
    check("a streaming status: nothing", s._stopped is None and not s._new)

    print("a new connection")
    s, t = started()
    s.disconnected(t + 0.1)
    s.connected(t + 59.0)
    got = s.packet(pkt(109 + 1875), t + 60.0)
    check("down 60 s, the jump on the clock: the same measurement, 1874 packets missing",
          missing(got) == [(1874 * 8, "bluetooth")] and "new_measurement" not in kinds(got), str(got[:2]))
    s, t = started()
    s.disconnected(t + 0.1)
    s.connected(t + 59.0)
    got = s.packet(pkt(109 + 625), t + 60.0)
    check("a lead off while down (the jump 20 s, the clock 60 s): a new measurement",
          "new_measurement" in kinds(got) and missing(got)[0][0] == (int(round(60.0 / P)) - 1) * 8, str(got[:2]))
    s, t = started()
    s.disconnected(t + 0.1)
    s.connected(t + 45.0)
    got = s.packet(pkt(0), t + 45.0)
    check("switched on again (the sequence from 0): a new measurement", "new_measurement" in kinds(got))
    s, t = started()
    s.disconnected(t + 0.1)
    s.connected(t + 2400.0)
    got = s.packet(pkt((109 + 75000) % 65536), t + 2400.0)
    check("down 40 min (past the turn): a new measurement", "new_measurement" in kinds(got))
    for off_s, new in ((1.9, False), (2.1, True)):
        s, t = started()
        s.disconnected(t + 0.1)
        s.connected(t + 50.0)
        got = s.packet(pkt(109 + 1875), t + 1875 * P + off_s)
        check(f"the clock {off_s} s off the jump: {'new' if new else 'the same'}",
              ("new_measurement" in kinds(got)) == new)
    s, t = started()
    s.connected(t + 1.0)
    got = s.packet(pkt(110), t + 1.0 + P)
    check("a reconnection with the next number on the clock: the same measurement", kinds(got) == ["samples"])
    check("the last number is not reset by a connection", s.last_seq == 110)

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
