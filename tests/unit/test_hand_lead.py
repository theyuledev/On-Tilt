import itertools
import json
import math
import select
import socket
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.contracts import Intent
from src.inputs import hand_process
from src.inputs.hand import HandInput, HandIntent, send_intent
from src.inputs.hand_view import YELLOW, draw
from src.inputs.prediction import HandPredictor, LeadMarker
from src.io.settings import BASE, load
from src.loop import Loop
from src.web.server import make_app
from tests.unit.test_hand import FakeHand

pytestmark = pytest.mark.unit

INPUT = load(local=BASE)["input"]
DT = 1 / 30
# the slope of the last two captures, passed straight through: the gate sees the true speed
BARE = {**INPUT, "lead_frames": 2, "lead_min_cutoff_hz": 1e9, "lead_beta": 0.0}


def moving(marker, speeds, x=0.0, t=0.0, dt=DT, **kw):
    """Feeds a hand moving along x at each speed in turn, one capture each: what came back."""
    outs = []
    for v in speeds:
        x += v * dt
        t += dt
        now = Intent(x, 0.0, True, t)
        outs.append(marker.update(now, now, **kw))
    return outs, x, t


def test_the_tip_is_the_sent_intent_plus_the_speed_times_lead_s():
    marker = LeadMarker(INPUT)
    speed = 1.5
    outs, x, t = moving(marker, [speed] * 20, x=-0.5)
    tip_x, tip_y, alpha = outs[-1]
    assert alpha == 1.0 and tip_y == 0.0
    assert tip_x == pytest.approx(x + speed * INPUT["lead_s"])
    # it starts from the intent actually sent, the predicted one
    sent = Intent(x + 0.02, 0.0, True, t + DT)
    tip = marker.update(Intent(x + speed * DT, 0.0, True, t + DT), sent)
    assert tip[0] == pytest.approx(sent.x + speed * INPUT["lead_s"])


def test_the_stick_is_never_longer_than_lead_max_and_the_tip_stays_on_the_pad():
    outs, x, _ = moving(LeadMarker(INPUT), [3.0] * 10, x=-0.9)
    assert outs[-1][0] == pytest.approx(x + INPUT["lead_max"])
    outs, x, _ = moving(LeadMarker(INPUT), [3.0] * 20, x=0.0)
    assert x > 1 - INPUT["lead_max"] and outs[-1][0] == 1.0


def test_it_shows_above_lead_on_stays_through_the_middle_and_hides_below_lead_off():
    on, off = INPUT["lead_on"], INPUT["lead_off"]
    step = DT / INPUT["lead_fade_s"]
    middle = (on + off) / 2
    outs, _, _ = moving(
        LeadMarker(BARE), [middle] * 3 + [on * 1.1] * 6 + [middle] * 6 + [off * 0.9] * 6
    )
    alphas = [o[2] if o else 0.0 for o in outs]
    # hidden in the middle until shown, then fades in, holds and fades out, a step each capture
    assert alphas[:3] == [0.0] * 3
    assert alphas[3:9] == pytest.approx([min(1.0, step * k) for k in range(1, 7)])
    assert alphas[9:15] == [1.0] * 6
    assert alphas[15:] == pytest.approx([max(0.0, 1 - step * k) for k in range(1, 7)])


def test_a_still_noisy_hand_never_shows_it():
    rng = np.random.default_rng(364)
    marker = LeadMarker(INPUT)
    shown = []
    for i in range(300):
        # about half a degree of palm noise on the 25 degree span
        x, y = rng.normal(0.2, 0.02, 2)
        now = Intent(x, y, True, i * DT)
        shown.append(marker.update(now, now))
    assert shown == [None] * 300


@pytest.mark.parametrize(
    "how",
    [
        {"lost": True},
        {"recentre": True},
        {"calibrating": True},
        {"ramping": True},
        {"gap": True},
        {"older": True},
    ],
    ids=lambda d: next(iter(d)),
)
def test_it_drops_to_nothing_at_once_on_a_loss_a_recentre_a_gap_or_the_ease_in(how):
    marker = LeadMarker(INPUT)
    outs, x, t = moving(marker, [2.0] * 15)
    assert outs[-1][2] == 1.0
    t += DT
    if how.get("gap"):
        t += INPUT["hand_predict_gap_s"]
    if how.get("older"):
        t -= 2 * DT
    now = Intent(x, 0.0, not how.get("lost"), t)
    flags = {k: v for k, v in how.items() if k in ("recentre", "calibrating", "ramping")}
    assert marker.update(now, now, **flags) is None
    assert marker.alpha == 0.0


def test_lead_frames_under_two_is_off():
    outs, _, _ = moving(LeadMarker({**INPUT, "lead_frames": 1}), [3.0] * 20)
    assert outs == [None] * 20


class Frames:
    def __init__(self, n, dt=DT):
        self.left = [SimpleNamespace(image=i, t_s=i * dt) for i in range(n)]

    @property
    def running(self):
        return bool(self.left)

    def read(self):
        return self.left.pop(0)


def sweep(cfg, *, heard=(), show=None, n=60, step=0.02):
    """The hand process on a palm that holds still a second then sweeps right: what it sent."""
    hand = HandIntent({**cfg, "hand_mode": "palm"})
    told = [list(m) for m in heard]
    sent, stamp = [], [0.0]

    def model(i, t):
        stamp[0] = t
        return 0.5 + max(0, i - 35) * step, 0.5

    hand_process.run(
        Frames(n),
        model,
        hand,
        lambda intent, **flags: sent.append((intent, flags)),
        lambda: told.pop(0) if told else [],
        clock=lambda: stamp[0] + 0.03,
        **({"show": show} if show else {}),
    )
    return sent


def test_the_hand_sends_the_same_intents_whatever_the_lead_does(monkeypatch, capsys):
    plain = [i for i, _ in sweep(INPUT)]
    assert any(f["lead"] for _, f in sweep(INPUT))
    tweaks = {"lead_s": 2.0, "lead_on": 0.0, "lead_off": 0.0, "lead_max": 1.0, "lead_frames": 1}
    assert [i for i, _ in sweep({**INPUT, **tweaks})] == plain

    class Broken(LeadMarker):
        def update(self, *a, **kw):
            raise ZeroDivisionError("lead")

    monkeypatch.setattr(hand_process, "LeadMarker", Broken)
    broken = sweep(INPUT)
    assert [i for i, _ in broken] == plain and all(f["lead"] is None for _, f in broken)
    assert capsys.readouterr().out == "lead off: ZeroDivisionError('lead')\n"


def test_a_broken_predictor_sends_the_measured_intent_and_says_so_once(monkeypatch, capsys):
    measured = [i for i, _ in sweep({**INPUT, "hand_predict_s": 0.0})]

    class Broken(HandPredictor):
        def update(self, *a, **kw):
            raise ValueError("predict")

    monkeypatch.setattr(hand_process, "HandPredictor", Broken)
    assert [i for i, _ in sweep(INPUT)] == measured
    assert capsys.readouterr().out == "hand prediction off: ValueError('predict')\n"


def test_lead_0_and_lead_1_switch_what_the_hand_cam_gets():
    shown = []
    easy = {**INPUT, "lead_on": 0.1, "lead_off": 0.05}
    told = [[]] * 59 + [[b"lead 0"]] + [[]] * 10 + [[b"lead 1"]]
    # the picture is its own number here, so each view says which picture it drew
    sent = sweep(easy, heard=told, show=lambda i, *a: shown.append((i, a[-1])), n=90, step=0.005)
    before = [lead for i, lead in shown if i < 59]
    off = [lead for i, lead in shown if 59 <= i < 70]
    back = [lead for i, lead in shown if i >= 70]
    assert any(before) and off and off == [None] * len(off) and any(back)
    assert [f["view_lead"] for _, f in sent] == [True] * 59 + [False] * 11 + [True] * 20
    assert any(f["lead"] for _, f in sent[59:70])  # the page stick still gets it


STAMPS = itertools.count(6)


def received(hand_in, sender, **flags):
    t_s = float(next(STAMPS))
    send_intent(
        sender, Intent(0.3, 0.4, True, t_s), hand_in.port, seen=True, calibrating=False, **flags
    )
    for _ in range(100):
        if hand_in.latest().t_s == t_s:
            break
    return hand_in.lead, hand_in.view_lead


@pytest.fixture
def link():
    hand_in = HandInput(0)
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sender.bind(("127.0.0.1", 0))
    sender.setblocking(False)
    yield hand_in, sender
    sender.close()
    hand_in.close()


def test_the_app_keeps_a_lead_of_three_finite_numbers_and_a_real_bool(link):
    hand_in, sender = link
    assert received(hand_in, sender, lead=(0.5, -0.25, 1.0), view_lead=True) == (
        (0.5, -0.25, 1.0),
        True,
    )
    assert received(hand_in, sender) == (None, None)
    for bad in ([0.5, 0.2], [math.nan, 0.0, 1.0], [0.1, math.inf, 1.0], "x", [True, 0.0, 1.0], 3):
        t_s = float(next(STAMPS))
        msg = {"x": 0.3, "y": 0.4, "valid": True, "t_s": t_s, "lead": bad, "view_lead": 1}
        sender.sendto(json.dumps(msg).encode(), ("127.0.0.1", hand_in.port))
        for _ in range(100):
            if hand_in.latest().t_s == t_s:
                break
        assert hand_in.latest() == Intent(0.3, 0.4, True, t_s)
        assert (hand_in.lead, hand_in.view_lead) == (None, None)


def test_a_field_the_app_does_not_know_never_stops_the_hand_steering(link):
    hand_in, sender = link
    msg = {"x": 0.3, "y": 0.4, "valid": True, "t_s": 6.0, "seen": True, "from_the_future": [1, 2]}
    sender.sendto(json.dumps(msg).encode(), ("127.0.0.1", hand_in.port))
    for _ in range(100):
        if hand_in.latest().t_s == 6.0:
            break
    assert hand_in.latest() == Intent(0.3, 0.4, True, 6.0)
    loop = Loop(load(), hand_in)
    assert loop.tick(6.01, 0.01).intent == Intent(0.3, 0.4, True, 6.0)


def heard(sender, wait=0.2):
    msgs = []
    while select.select([sender], [], [], wait)[0]:
        msgs.append(sender.recv(16))
        wait = 0.02
    return msgs


def test_the_app_tells_the_hand_process_the_lead_view_until_it_echoes_it(link):
    hand_in, sender = link
    received(hand_in, sender, view_lead=True)  # the app learns where the hand process is
    hand_in.show_lead(False)
    assert heard(sender) == [b"lead 0"]
    received(hand_in, sender, view_lead=True)
    assert heard(sender) == [b"lead 0"]
    received(hand_in, sender, view_lead=False)
    assert heard(sender) == []


class LeadHand(FakeHand):
    lead, view_lead = (0.4, 0.1, 1.0), True


def test_the_page_stick_shows_only_while_the_hand_steers():
    cfg = load()
    loop = Loop(cfg, LeadHand(Intent(0.5, 0.0, True, 10.0)))
    loop.tick(10.01, 0.01)
    snap = loop.snapshot()
    assert (snap["hand_lead"], snap["hand_lead_view"]) == ((0.4, 0.1, 1.0), True)
    loop.keys_only = True
    loop.tick(10.02, 0.01)
    assert loop.hand_lead is None and loop.snapshot()["hand_lead"] is None
    loop.keys_only = False
    loop.hand.intent = Intent(0.5, 0.0, False, 10.03)
    loop.tick(10.03, 0.01)
    assert loop.hand_lead is None
    loop.hand.intent = Intent(0.5, 0.0, True, 10.0)
    loop.tick(10.01 + cfg["rig"]["stale_intent_s"], 0.01)
    assert loop.hand_lead is None
    assert Loop(cfg).snapshot()["hand_lead"] is None


def test_the_plate_never_moves_by_the_lead():
    cfg = load()

    def commands(lead):
        hand = FakeHand(Intent(0.0, 0.0, True, 10.0))
        hand.lead = lead
        loop = Loop(cfg, hand)
        loop.arm()
        out = []
        for k in range(50):
            hand.intent = Intent(0.02 * k, -0.01 * k, True, 10.0 + k * 0.01)
            hand.lead = lead if lead is None else (lead[0] * k, -lead[1], lead[2])
            out.append(loop.tick(10.0 + k * 0.01, 0.01))
        return [(r.plate_cmd, r.servo_cmd) for r in out]

    still = commands(None)
    assert commands((1.0, 1.0, 1.0)) == still and commands((-1.0, 0.3, 0.2)) == still


class Switch:
    seen = calibrating = False
    progress, mode, lead, view_lead = 0.0, None, None, True

    def __init__(self):
        self.told = []

    def latest(self):
        return Intent(0.0, 0.0, False, 0.0)

    def show_lead(self, on):
        self.told.append(on)


def test_the_hand_cam_lead_switches_while_armed_and_only_on_a_real_bool():
    loop = Loop(load(), Switch())
    loop.arm()
    with TestClient(make_app(loop)).websocket_connect("/ws") as ws:
        for msg in ({"hand_lead_view": False}, {"hand_lead_view": 1}, {"hand_lead_view": "no"}, {}):
            ws.send_json(msg)
            snap = ws.receive_json()
        ws.send_json({"hand_lead_view": True})
        ws.receive_json()
    assert loop.safety.armed and loop.hand.told == [False, True]
    assert snap["hand_lead_view"] is True


LANDMARKS = [
    SimpleNamespace(x=0.4 + 0.01 * (i % 5), y=0.5 + 0.01 * (i // 5), z=0.0) for i in range(21)
]


@pytest.mark.parametrize("mode", ["tilt", "palm"])
@pytest.mark.parametrize("flip_x", [False, True])
@pytest.mark.parametrize("flip_y", [False, True])
@pytest.mark.parametrize("mirror", [False, True])
def test_the_hand_cam_stick_points_the_way_the_intent_moves(mode, flip_x, flip_y, mirror):
    cfg = {**INPUT, "hand_flip_x": flip_x, "hand_flip_y": flip_y}
    img = np.zeros((480, 640, 3), np.uint8)
    intent = Intent(0.0, 0.0, True, 1.0)

    def stick(lead):
        with_lead = draw(img, LANDMARKS, None, None, intent, mirror, lead, mode=mode, cfg=cfg)
        bare = draw(img, LANDMARKS, None, None, intent, mirror, None, mode=mode, cfg=cfg)
        ys, xs = np.nonzero((with_lead != bare).any(axis=2) & (with_lead == YELLOW).all(axis=2))
        return xs, ys

    # palm spot right is +x unless flipped, a mirror turns the picture round after
    xs, _ = stick((0.6, 0.0, 1.0))
    right = (not flip_x) != mirror
    centre_x = 640 * (1 - 0.42) if mirror else 640 * 0.42
    assert xs.size and ((xs.mean() > centre_x) == right)
    # +y is up the picture unless flipped
    _, ys = stick((0.0, 0.6, 1.0))
    centre_y = 480 * 0.52
    assert ys.size and ((ys.mean() < centre_y) == (not flip_y))
    # half faded in or less it is left off the jpeg
    xs, _ = stick((0.6, 0.0, 0.4))
    assert not xs.size
