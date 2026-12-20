import math
from types import SimpleNamespace

import pytest

from src.contracts import Intent
from src.inputs import hand_process
from src.inputs.hand import HandIntent
from src.io.settings import BASE, load
from src.loop import Loop
from tests.unit.test_hand_angles import FLAT, right_side_down, world

pytestmark = pytest.mark.sim

FPS = 30
MODEL_S = 0.035  # the model's run time between capture and send
TICK_S = 0.01
SKIPS = 15  # half a second of broken palms, past stale_intent_s


def seen(pts):
    spots = [SimpleNamespace(x=0.5, y=0.5, z=0.0)] * 21
    return SimpleNamespace(hand_landmarks=[spots], hand_world_landmarks=[world(pts)])


def broken():
    pts = FLAT.copy()
    pts[9, 2] = math.nan
    return seen(pts)


class Frames:
    def __init__(self, pictures):
        self.left = list(pictures)

    @property
    def running(self):
        return bool(self.left)

    def read(self):
        return self.left.pop(0)


def fly():
    """The plate under a hand that steers, breaks for SKIPS pictures, then comes back,
    with the page's keys held at level throughout: the records, and where the skips sit."""
    cfg = load(local=BASE)
    cfg["control"]["mode"] = "hand"
    runs = [(seen(FLAT), 40), (seen(right_side_down(FLAT, 15)), 30), (broken(), SKIPS)]
    runs.append((seen(right_side_down(FLAT, 15)), 30))
    pictures, k = [], 0
    for res, n in runs:
        for _ in range(n):
            pictures.append(SimpleNamespace(image=res, t_s=k / FPS))
            k += 1
    skip_from, skip_to = 70 / FPS, (70 + SKIPS) / FPS
    hand = HandIntent({**cfg["input"], "hand_mode": "tilt"}, stale_s=cfg["rig"]["stale_intent_s"])
    read = hand_process.readings(cfg["input"])
    published, stamp = [], [0.0]

    def model(res, t):
        stamp[0] = t
        return read["tilt"](res)

    hand_process.run(
        Frames(pictures),
        model,
        hand,
        lambda intent, **flags: published.append((stamp[0] + MODEL_S, intent)),
        clock=lambda: stamp[0] + MODEL_S,
    )
    feed = SimpleNamespace(seen=True, calibrating=False, progress=1.0, mode=None)
    latest = [Intent(0.0, 0.0, False, 0.0)]
    feed.latest = lambda: latest[0]
    loop = Loop(cfg, hand=feed)
    loop.arm()
    records = []
    for i in range(round(k / FPS / TICK_S)):
        now = i * TICK_S
        loop.keys._intent = Intent(0.0, 0.0, True, now)  # an open page with no key held
        while published and published[0][0] <= now:
            latest[0] = published.pop(0)[1]
        records.append((loop.tick(now, TICK_S), loop.stale))
    return cfg, records, skip_from, skip_to


def test_a_skip_run_holds_the_plate_until_stale_then_levels_and_the_hand_eases_back():
    cfg, records, skip_from, skip_to = fly()
    stale_s = cfg["rig"]["stale_intent_s"]
    last_good = skip_from - 1 / FPS
    xs = [(r.t_s, r.plate_cmd.tilt_x_deg) for r, _ in records]
    # the kill ramp never fires, the page's keys stay fresh
    assert not any(stale for _, stale in records)
    # the last intent holds while it is fresh, the keys level it after
    held = [x for t, x in xs if skip_from + MODEL_S + TICK_S <= t <= last_good + stale_s - TICK_S]
    steady = held[0]
    assert steady > 1.0 and held == [steady] * len(held)
    gone = [x for t, x in xs if last_good + stale_s + TICK_S < t <= skip_to + MODEL_S]
    assert gone and all(x == 0.0 for x in gone)
    # back in, it eases up from level and never past where it was
    back = [x for t, x in xs if t > skip_to + MODEL_S]
    assert back[0] < 0.2 * steady and max(back) <= steady * 1.001
    assert all(b >= a - 1e-9 for a, b in zip(back, back[1:], strict=False))
    assert back[-1] == pytest.approx(steady, rel=0.05)
