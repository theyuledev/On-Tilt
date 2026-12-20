from types import SimpleNamespace

import pytest

from src.contracts import Intent
from src.inputs import hand_process
from src.inputs.hand import HandIntent
from src.io.settings import BASE, load
from src.loop import Loop

pytestmark = pytest.mark.sim

FPS = 30
MODEL_S = 0.035  # the model's run time between capture and send
REACH = (1.6, 0.6, 0.15)  # start s, length s, palm travel as an image fraction
TICK_S = 0.01


def palm_x(t):
    # a minimum jerk reach (Flash & Hogan 1985)
    start, length, travel = REACH
    s = min(1.0, max(0.0, (t - start) / length))
    return 0.5 + travel * (10 * s**3 - 15 * s**4 + 6 * s**5)


class Frames:
    def __init__(self, n):
        self.left = [SimpleNamespace(image=None, t_s=i / FPS) for i in range(n)]

    @property
    def running(self):
        return bool(self.left)

    def read(self):
        return self.left.pop(0)


def plate_x(predict_s):
    """The plate's x command each tick, the hand process sending MODEL_S after each capture."""
    cfg = load(local=BASE)
    cfg["control"]["mode"] = "hand"
    inp = {**cfg["input"], "hand_mode": "palm", "hand_predict_s": predict_s}
    published, stamp = [], [0.0]

    def model(img, t):
        stamp[0] = t
        return palm_x(t), 0.5

    hand_process.run(
        Frames(3 * FPS),
        model,
        HandIntent(inp, stale_s=cfg["rig"]["stale_intent_s"]),
        lambda intent, **flags: published.append((stamp[0] + MODEL_S, intent)),
        clock=lambda: stamp[0] + MODEL_S,
    )
    feed = SimpleNamespace(seen=True, calibrating=False, progress=1.0, mode=None)
    latest = [Intent(0.0, 0.0, False, 0.0)]
    feed.latest = lambda: latest[0]
    loop = Loop(cfg, hand=feed)
    loop.arm()
    xs = []
    for k in range(round(3.0 / TICK_S)):
        now = k * TICK_S
        while published and published[0][0] <= now:
            latest[0] = published.pop(0)[1]
        xs.append((now, loop.tick(now, TICK_S).plate_cmd.tilt_x_deg))
    return xs


def halfway(xs):
    top = max(x for _, x in xs)
    return next(t for t, x in xs if x >= top / 2)


def test_the_one_capture_look_ahead_cuts_the_plate_command_lag_on_a_smooth_reach():
    late, early = plate_x(0.0), plate_x(load(local=BASE)["input"]["hand_predict_s"])
    assert max(x for _, x in late) > 1.0
    gained = halfway(late) - halfway(early)
    # it can win back up to one capture, never more
    assert TICK_S <= gained <= 1 / FPS + TICK_S
    # and lands where the plain path lands, give or take the filter's slow last creep
    assert early[-1][1] == pytest.approx(late[-1][1], abs=0.01)
