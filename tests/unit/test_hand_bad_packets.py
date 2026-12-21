import json
import select
import socket

import pytest

from src import app
from src.contracts import Intent
from src.inputs.hand import UDP_MAX, HandInput, send_intent
from src.io.settings import load
from src.loop import Loop
from tests.unit.test_app_start import Cam, Server, boom

pytestmark = pytest.mark.unit

NOW = 100.0
AHEAD_S = 0.25
GOOD = {"seen": True, "calibrating": False, "progress": 0.5, "mode": "tilt"}


def packet(**over) -> bytes:
    msg = {"x": 0.3, "y": -0.2, "valid": True, "t_s": NOW, **over}
    return json.dumps(msg).encode()


def huge(key="x") -> bytes:
    # a json number too big for a float, as text, since json.dumps can't be asked for one
    return packet(**{key: 0}).replace(f'"{key}": 0'.encode(), f'"{key}": 1{"0" * 400}'.encode())


BAD = {
    "garbage bytes": b"\xff\xfe\x00 not json",
    "a list": b"[1, 2]",
    "a string": b'"x"',
    "a number": b"5",
    "null": b"null",
    "no valid": json.dumps({"x": 0.3, "y": -0.2, "t_s": NOW}).encode(),
    "string x": packet(x="0.3"),
    "x too big for a float": huge(),
    "string t_s": packet(t_s="a"),
    "infinite t_s": packet(t_s=float("inf")),
    "valid a string": packet(valid="no"),
    "x a bool": packet(x=True),
    "x 1e200": packet(x=1e200),
    "x 1.5": packet(x=1.5),
    "y -1.01": packet(y=-1.01),
    "seen a string": packet(seen="yes"),
    "progress a list": packet(progress=[1]),
    "lag_s not finite": packet(lag_s=float("nan")),
    "mode a number": packet(mode=5),
    "mode unknown": packet(mode="fist"),
    "stamped past ahead_s": packet(t_s=NOW + AHEAD_S + 0.01),
}


@pytest.fixture
def link():
    hand_in = HandInput(0, clock=lambda: NOW, ahead_s=AHEAD_S)
    good, bad = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2))
    for s in (good, bad):
        s.bind(("127.0.0.1", 0))
    yield hand_in, good, bad
    for s in (hand_in, good, bad):
        s.close()


def arrived(hand_in, t_s):
    for _ in range(200):
        if hand_in.latest().t_s == t_s:
            return hand_in.latest()
    raise AssertionError(f"no packet stamped {t_s}")


def counted(hand_in, n):
    for _ in range(200):
        hand_in.latest()
        if hand_in.dropped == n:
            return
        select.select([hand_in.sock], [], [], 0.01)
    raise AssertionError(f"dropped {hand_in.dropped}, wanted {n}")


def heard(sock, wait=0.2):
    return sock.recv(16) if select.select([sock], [], [], wait)[0] else None


def flags(hand_in):
    names = ("seen", "calibrating", "progress", "lag_s", "mode", "lead", "view_lead", "_peer")
    return {k: getattr(hand_in, k) for k in names}


@pytest.mark.parametrize("raw", BAD.values(), ids=BAD.keys())
def test_a_bad_packet_from_anyone_is_dropped_and_the_good_sender_keeps_steering(link, raw):
    hand_in, good, bad = link
    send_intent(good, Intent(0.3, -0.2, True, NOW - 0.1), hand_in.port, lag_s=0.02, **GOOD)
    steering = arrived(hand_in, NOW - 0.1)
    before = flags(hand_in)
    bad.sendto(raw, ("127.0.0.1", hand_in.port))
    counted(hand_in, 1)
    assert hand_in.latest() == steering and flags(hand_in) == before
    # whoever sent the bad packet, the app still answers the hand process
    assert hand_in._peer == good.getsockname()
    hand_in.recentre()
    assert heard(good) == b"c" and heard(bad, 0.05) is None
    send_intent(good, Intent(-0.4, 0.1, True, NOW), hand_in.port, **GOOD)
    assert arrived(hand_in, NOW) == Intent(-0.4, 0.1, True, NOW) and hand_in.dropped == 1


def test_only_the_first_drop_is_printed_the_rest_are_counted(link, capsys):
    hand_in, _, bad = link
    for raw in list(BAD.values())[:5]:
        bad.sendto(raw, ("127.0.0.1", hand_in.port))
    counted(hand_in, 5)
    out = capsys.readouterr().out
    assert out.count("hand packet dropped") == 1 and hand_in.dropped == 5


def test_a_lead_too_big_for_a_float_is_no_lead_and_the_intent_still_lands(link):
    hand_in, good, _ = link
    raw = packet(lead=[0, 0.1, 1.0]).replace(b"[0, ", b"[1" + b"0" * 400 + b", ")
    good.sendto(raw, ("127.0.0.1", hand_in.port))
    assert arrived(hand_in, NOW) == Intent(0.3, -0.2, True, NOW)
    assert hand_in.lead is None and hand_in.dropped == 0


def test_an_intent_past_the_unit_square_never_reaches_the_tilt(link):
    hand_in, good, bad = link
    loop = Loop(load(), hand_in)
    send_intent(good, Intent(0.3, -0.2, True, NOW - 0.1), hand_in.port, **GOOD)
    arrived(hand_in, NOW - 0.1)
    for x in (1e200, 1.5):
        bad.sendto(packet(x=x), ("127.0.0.1", hand_in.port))
    counted(hand_in, 2)
    rec = loop.tick(NOW, 0.01)
    assert rec.intent == Intent(0.3, -0.2, True, NOW - 0.1)


def test_a_big_but_whole_packet_is_read_whole(link):
    hand_in, good, _ = link
    raw = packet(pad="a" * 5000)
    assert 1024 < len(raw) < 9216 < UDP_MAX
    good.sendto(raw, ("127.0.0.1", hand_in.port))
    assert arrived(hand_in, NOW) == Intent(0.3, -0.2, True, NOW) and hand_in.dropped == 0


def test_a_mode_that_is_not_a_hand_mode_never_becomes_the_mode(link):
    hand_in, good, _ = link
    good.sendto(packet(mode=5, t_s=NOW - 0.1), ("127.0.0.1", hand_in.port))
    counted(hand_in, 1)
    assert hand_in.mode is None
    good.sendto(packet(mode="tilt"), ("127.0.0.1", hand_in.port))
    arrived(hand_in, NOW)
    assert hand_in.mode == "tilt"


def test_a_stamp_ahead_of_the_clock_is_kept_only_within_ahead_s(link):
    hand_in, good, _ = link
    good.sendto(packet(t_s=NOW + AHEAD_S + 0.01), ("127.0.0.1", hand_in.port))
    counted(hand_in, 1)
    assert hand_in.latest().t_s == 0.0
    good.sendto(packet(t_s=NOW + AHEAD_S - 0.01), ("127.0.0.1", hand_in.port))
    assert arrived(hand_in, NOW + AHEAD_S - 0.01).valid and hand_in.dropped == 1


def test_with_no_ahead_s_any_stamp_is_taken():
    hand_in = HandInput(0)
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sender.sendto(packet(t_s=1e9), ("127.0.0.1", hand_in.port))
    assert arrived(hand_in, 1e9).valid and hand_in.dropped == 0
    sender.close()
    hand_in.close()


def test_the_app_drops_hand_stamps_further_ahead_than_the_stale_window(monkeypatch):
    made = []

    def recorder(*a, **k):
        made.append((a, k))
        raise OSError("hand port taken")

    loops = []

    async def keep(loop):
        loops.append(loop)

    monkeypatch.setattr(app, "HandInput", recorder)
    monkeypatch.setattr(app, "open_camera", boom)
    monkeypatch.setattr(app, "CameraSource", Cam)
    monkeypatch.setattr(app.uvicorn, "Server", Server)
    monkeypatch.setattr(app, "run", keep)
    monkeypatch.setenv("RUN_LOG", "0")
    app.main()
    cfg = load()
    assert made == [((cfg["input"]["hand_port"],), {"ahead_s": cfg["rig"]["stale_intent_s"]})]
    assert loops[0].hand is None


def test_nesting_too_deep_for_the_parser_is_dropped_too():
    # a socket here can't send 20000 bytes in one go, so this asks the parser itself
    hand_in = HandInput(0)
    assert hand_in._parse(b"[" * 20000) is None and hand_in.dropped == 1
    hand_in.close()
