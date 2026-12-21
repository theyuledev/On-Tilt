"""Edges of the app's hand packet check: values right at a bound, odd json, bursts and mixes
in one drain. A fake socket lets each case land in a single latest() call, with no timing."""

import json
import math
import random
import time

import pytest

from src.contracts import Intent
from src.inputs.hand import LEAD, RECENTRE, HandInput
from src.io.settings import load
from src.loop import Loop

pytestmark = pytest.mark.unit

NOW = 100.0
AHEAD_S = 0.25
A, B, C = ("127.0.0.1", 50001), ("127.0.0.1", 50002), ("127.0.0.1", 50003)


class Sock:
    """Datagrams waiting to be read, and what the app sent back."""

    def __init__(self):
        self.queue, self.sent = [], []

    def push(self, data: bytes, peer=A):
        self.queue.append((data, peer))

    def recvfrom(self, n):
        if not self.queue:
            raise BlockingIOError
        data, peer = self.queue.pop(0)
        return data[:n], peer

    def sendto(self, data, peer):
        self.sent.append((data, peer))

    def close(self):
        pass


def fake(ahead_s=AHEAD_S, clock=lambda: NOW) -> tuple[HandInput, Sock]:
    hand_in = HandInput(0, clock=clock, ahead_s=ahead_s)
    hand_in.sock.close()
    hand_in.sock = Sock()
    return hand_in, hand_in.sock


def raw(**over) -> bytes:
    msg = {"x": 0.3, "y": -0.2, "valid": True, "t_s": NOW, "seen": True, **over}
    return json.dumps(msg).encode()


def text(body: str) -> bytes:
    # json written by hand, for literals json.dumps will not write
    return body.encode()


def kept(hand_in, sock, data, peer=A) -> bool:
    before = hand_in.dropped
    sock.push(data, peer)
    hand_in.latest()
    return hand_in.dropped == before


@pytest.mark.parametrize(
    "x, y",
    [(1.0, -1.0), (-1.0, 1.0), (-0.0, -0.0), (1, -1), (0, 0)],
    ids=["1 -1", "-1 1", "minus 0", "whole numbers", "0"],
)
def test_an_intent_on_the_edge_of_the_unit_square_is_kept(x, y):
    hand_in, sock = fake()
    assert kept(hand_in, sock, raw(x=x, y=y))
    got = hand_in.latest()
    assert (got.x, got.y) == (x, y) and got.valid


@pytest.mark.parametrize("key", ["x", "y"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_one_step_past_1_is_dropped(key, sign):
    hand_in, sock = fake()
    assert not kept(hand_in, sock, raw(**{key: math.nextafter(sign, 2 * sign)}))
    assert hand_in.latest() == Intent(0.0, 0.0, False, 0.0)


def test_a_stamp_exactly_ahead_s_ahead_is_kept_and_the_next_float_up_is_dropped():
    hand_in, sock = fake()
    edge = NOW + AHEAD_S
    assert not kept(hand_in, sock, raw(t_s=math.nextafter(edge, math.inf)))
    assert kept(hand_in, sock, raw(t_s=edge))
    assert hand_in.latest().t_s == edge


def test_with_ahead_s_0_a_stamp_at_the_clock_is_kept_and_any_later_one_dropped():
    hand_in, sock = fake(ahead_s=0.0)
    assert not kept(hand_in, sock, raw(t_s=math.nextafter(NOW, math.inf)))
    assert kept(hand_in, sock, raw(t_s=NOW))
    assert kept(hand_in, sock, raw(t_s=NOW - 5.0))


def test_the_clock_is_read_when_the_packet_is_read_not_when_the_input_was_made():
    now = [NOW]
    hand_in, sock = fake(clock=lambda: now[0])
    late = NOW + 1.0
    assert not kept(hand_in, sock, raw(t_s=late))
    now[0] = late
    assert kept(hand_in, sock, raw(t_s=late))


BAD_KINDS = [
    raw(x=1.5),
    raw(y=-7),
    raw(t_s="a"),
    raw(valid=1),
    raw(mode="fist"),
    raw(progress=None),
    b"\xff",
    b"[]",
    raw(t_s=NOW + 10),
    text('{"x": NaN, "y": 0, "valid": true, "t_s": 100}'),
]


def test_a_burst_of_1000_bad_packets_drains_in_one_call_and_keeps_the_last_good(capsys):
    hand_in, sock = fake()
    sock.push(raw(x=0.7, t_s=NOW - 0.05), B)
    for k in range(1000):
        sock.push(BAD_KINDS[k % len(BAD_KINDS)], C)
    start = time.perf_counter()
    got = hand_in.latest()
    assert time.perf_counter() - start < 1.0 and not sock.queue
    assert got == Intent(0.7, -0.2, True, NOW - 0.05)
    assert hand_in.dropped == 1000 and hand_in._peer == B
    assert capsys.readouterr().out.count("hand packet dropped") == 1


def test_good_and_bad_packets_mixed_in_one_drain_end_on_the_last_good_one():
    hand_in, sock = fake()
    sock.push(raw(x=0.1, t_s=NOW - 0.3, progress=0.2, mode="tilt"), A)
    sock.push(raw(x=1.5, seen=False), A)
    sock.push(raw(x=-0.4, t_s=NOW - 0.2, calibrating=True, progress=0.6, mode="tilt"), B)
    sock.push(b"{", C)
    sock.push(raw(x=0.9, valid="yes", calibrating=False, progress=0.9), C)
    got = hand_in.latest()
    assert got == Intent(-0.4, -0.2, True, NOW - 0.2) and hand_in.dropped == 3
    assert hand_in._peer == B and hand_in.calibrating is True and hand_in.progress == 0.6
    assert hand_in.seen is True and not sock.sent


def test_a_mode_on_a_bad_packet_is_neither_taken_nor_answered():
    hand_in, sock = fake()
    sock.push(raw(x=2.0, mode="palm"), A)
    hand_in.latest()
    assert hand_in.mode is None
    sock.push(raw(mode="tilt"), A)
    hand_in.latest()
    assert hand_in.mode == "tilt" and not sock.sent
    # a sender on the other mode is told again, but only from a whole packet
    sock.push(raw(mode="palm", t_s="soon"), A)
    hand_in.latest()
    assert hand_in.mode == "tilt" and not sock.sent
    sock.push(raw(mode="palm"), A)
    hand_in.latest()
    assert sock.sent == [(b"tilt", A)]


def test_a_bad_packet_never_sets_off_the_lead_view_echo():
    hand_in, sock = fake()
    sock.push(raw(lead=None, view_lead=True), A)
    hand_in.latest()
    hand_in.show_lead(True)
    assert sock.sent == [(LEAD[True], A)]
    sock.sent.clear()
    sock.push(raw(x=1.5, lead=None, view_lead=False), A)
    sock.push(raw(valid="no", lead=None, view_lead=False), B)
    hand_in.latest()
    assert not sock.sent and hand_in.view_lead is True
    # a whole packet that has not switched yet is told again
    sock.push(raw(lead=None, view_lead=False), A)
    hand_in.latest()
    assert sock.sent == [(LEAD[True], A)]


def test_a_good_packet_from_a_third_socket_takes_over_and_a_bad_one_after_it_does_not():
    hand_in, sock = fake()
    for peer in (A, B):
        sock.push(raw(), peer)
    sock.push(raw(x=-3.0), C)
    hand_in.latest()
    hand_in.recentre()
    assert hand_in._peer == B and sock.sent == [(RECENTRE, B)]


@pytest.mark.parametrize(
    "data",
    [
        b'{"x": 0.3, "y": 0, "valid": true, "t_s": 100, "note": "\xff"}',
        b'{"x": 0.3, "y": 0, "valid": true, "t_s": 100, "note": "\xc0\xaf"}',
        b"\x80\x81\x82",
        b"",
        b"\x00" * 64,
    ],
    ids=["a lone ff", "an overlong slash", "continuation bytes", "empty", "nul"],
)
def test_bytes_that_are_not_utf_8_json_are_dropped(data):
    hand_in, sock = fake()
    assert not kept(hand_in, sock, data)
    assert hand_in.latest() == Intent(0.0, 0.0, False, 0.0) and hand_in._peer is None


def test_with_a_key_twice_the_last_one_counts_and_is_checked_like_any_other():
    hand_in, sock = fake()
    assert not kept(hand_in, sock, text('{"x": 0.3, "x": 1.5, "y": 0, "valid": true, "t_s": 100}'))
    assert kept(hand_in, sock, text('{"x": 1.5, "x": 0.3, "y": 0, "valid": true, "t_s": 100}'))
    assert hand_in.latest() == Intent(0.3, 0, True, 100)


GOOD = '"x": 0.3, "y": 0, "valid": true, "t_s": 100'


@pytest.mark.parametrize(
    "body",
    [
        '{"x": NaN, "y": 0, "valid": true, "t_s": 100}',
        '{"x": 0, "y": -Infinity, "valid": true, "t_s": 100}',
        '{"x": 0, "y": 0, "valid": true, "t_s": NaN}',
        '{"x": 0, "y": 0, "valid": true, "t_s": -Infinity}',
        "{" + GOOD + ', "progress": NaN}',
        "{" + GOOD + ', "lag_s": Infinity}',
        "{" + GOOD + ', "progress": 1e400}',
    ],
    ids=["x NaN", "y -Infinity", "t_s NaN", "t_s -Infinity", "progress NaN", "lag_s inf", "1e400"],
)
def test_nan_and_infinity_written_as_json_literals_are_dropped(body):
    hand_in, sock = fake()
    assert not kept(hand_in, sock, text(body))


def test_a_nan_in_the_lead_is_no_lead_and_the_intent_still_lands():
    hand_in, sock = fake()
    assert kept(hand_in, sock, text("{" + GOOD + ', "lead": [NaN, 0, 1], "view_lead": true}'))
    assert hand_in.lead is None and hand_in.latest() == Intent(0.3, 0, True, 100)


def sane(intent: Intent) -> bool:
    numbers = (intent.x, intent.y, intent.t_s)
    finite = all(not isinstance(v, bool) and math.isfinite(v) for v in numbers)
    return finite and abs(intent.x) <= 1 and abs(intent.y) <= 1 and isinstance(intent.valid, bool)


ODD_VALUES = [
    None, True, False, 0, -0.0, 1, -1, 1.5, 1e308, -1e308, 10**400, "", "tilt", "palm",
    [], [1, 2, 3], {}, {"x": 1}, "NaN", 2**63, -(2**63),
]  # fmt: skip
KEYS = ["x", "y", "valid", "t_s", "seen", "calibrating", "progress", "lag_s", "mode", "lead",
        "view_lead"]  # fmt: skip


def mangled(rng: random.Random) -> bytes:
    msg = {"x": 0.3, "y": -0.2, "valid": True, "t_s": NOW, "seen": True, "mode": "tilt"}
    for _ in range(rng.randint(1, 3)):
        key = rng.choice(KEYS)
        if rng.random() < 0.2:
            msg.pop(key, None)
        else:
            msg[key] = rng.choice(ODD_VALUES)
    # mostly json, now and then python's own spelling of the dict, which json will not read
    data = json.dumps(msg).encode() if rng.random() < 0.8 else repr(msg).encode()
    if rng.random() < 0.2:
        cut = rng.randrange(len(data))
        data = data[:cut] + bytes([rng.randrange(256)]) + data[cut + 1 :]
    return data


def test_whatever_mix_of_packets_arrives_latest_never_raises_and_only_sends_a_sane_intent():
    rng = random.Random(364)
    hand_in, sock = fake()
    sent = 0
    for _ in range(3000):
        for _ in range(rng.randint(1, 4)):
            sock.push(mangled(rng), rng.choice((A, B, C)))
            sent += 1
        got = hand_in.latest()
        assert sane(got)
        assert hand_in.mode in (None, "tilt", "palm")
        assert isinstance(hand_in.seen, bool) and isinstance(hand_in.calibrating, bool)
        assert hand_in.lead is None or all(math.isfinite(v) for v in hand_in.lead)
    # both kinds came through, so the check above saw kept packets too
    assert 0 < hand_in.dropped < sent - 500


def armed_run(bad: bool) -> tuple[list, int]:
    """An armed hand loop steering a slow circle: its plate and servo commands, and the drops."""
    now = [NOW]
    hand_in, sock = fake(clock=lambda: now[0])
    loop = Loop(load(), hand_in)
    assert loop.mode == "hand"
    loop.arm()
    out = []
    for k in range(60):
        now[0] = NOW + k * 0.01
        x, y = math.cos(k / 10), -math.sin(k / 10)
        sock.push(raw(x=x, y=y, t_s=now[0]), A)
        if bad:
            sock.push(raw(x=1e200 if k % 2 else 1.5 * x, y=-1.5, t_s=now[0]), A)
        rec = loop.tick(now[0], 0.01)
        assert rec.armed and rec.intent == Intent(x, y, True, now[0])
        out.append((rec.plate_cmd, rec.servo_cmd))
    return out, hand_in.dropped


def test_an_armed_loop_steers_the_same_with_hand_packets_past_the_square_in_between():
    clean, none = armed_run(bad=False)
    mixed, dropped = armed_run(bad=True)
    assert none == 0 and dropped == 60
    assert mixed == clean
    assert all(math.isfinite(v) for cmd, _ in mixed for v in (cmd.tilt_x_deg, cmd.tilt_y_deg))
