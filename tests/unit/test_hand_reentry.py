"""A hand back after a short dropout keeps the side of the palm its neutral was set on, so a tilted
resting hand or a held corner is not locked out until the player squares up again."""

import math

import numpy as np
import pytest

from src.inputs.hand import SKIP, HandIntent
from src.inputs.palm import palm_normal
from src.io.settings import BASE, load
from tests.unit.test_hand_angles import FLAT, mirror, right_side_down, world
from tests.unit.test_hand_edges import NO_HAND, STEERING, broken, play, seen, timeline

pytestmark = pytest.mark.unit

INPUT = {**load(local=BASE)["input"], "hand_mode": "tilt"}
STALE_S = load(local=BASE)["rig"]["stale_intent_s"]
DT = 1 / 30


def normal(roll, pitch=0.0):
    n = np.array([math.tan(math.radians(roll)), math.tan(math.radians(pitch)), -1.0])
    return tuple(n / np.linalg.norm(n))


def corner_held(neutral=40.0, corner=66.0):
    """A neutral 40 degrees off square, then a second at the corner: full x."""
    hand, t = HandIntent(INPUT, stale_s=STALE_S), 0.0
    hand.update(hand.tilt(normal(neutral), t), t, recentre=True)
    for _ in range(30):
        t += DT
        out = hand.update(hand.tilt(normal(corner), t), t)
    assert out.valid and out.x == 1.0
    return hand, t


def back_at(hand, t, roll, n=15):
    outs = []
    for k in range(n):
        a = hand.tilt(normal(roll), t + k * DT)
        outs.append(a if a is SKIP else hand.update(a, t + k * DT))
    return outs


def eases_back_in(outs):
    ramp_frames = math.ceil(INPUT["key_ramp_s"] / DT)
    assert all(o is not SKIP and o.valid and o.y == 0.0 for o in outs)
    assert (outs[0].x, outs[0].y) == (0.0, 0.0)
    xs = [o.x for o in outs]
    assert all(b > a for a, b in zip(xs[:ramp_frames], xs[1 : ramp_frames + 1], strict=True))
    assert xs[ramp_frames:] == [1.0] * (len(xs) - ramp_frames)


def test_a_held_corner_reads_again_right_after_one_missed_picture():
    hand, t = corner_held()
    t += DT
    assert not hand.update(None, t).valid
    eases_back_in(back_at(hand, t + DT, 66.0))


def test_a_held_corner_reads_again_after_a_gap_over_stale_under_neutral_keep_s():
    hand, t = corner_held()
    gap = 2 * STALE_S
    assert STALE_S < gap < INPUT["neutral_keep_s"]
    eases_back_in(back_at(hand, t + gap, 66.0))


@pytest.mark.parametrize("over", [180.0, 150.0])
def test_a_hand_turned_over_during_a_dropout_never_steers_and_holds_still_again(over):
    flat = palm_normal(world(FLAT), None)
    hand, t = HandIntent(INPUT, stale_s=STALE_S), 0.0
    for _ in range(40):
        hand.update(hand.tilt(flat, t), t)
        t += DT
    hand.update(None, t)
    turned = palm_normal(world(right_side_down(FLAT, over)), None)
    outs = []
    for k in range(1, 50):
        a = hand.tilt(turned, t + k * DT)
        outs.append(a if a is SKIP else hand.update(a, t + k * DT))
    # it falls back to a fresh side in the entry cone, which drops the neutral
    assert hand.neutral_sign == hand.tilt_sign == -1.0
    calibrating = round(INPUT["neutral_s"] / DT)
    assert not any(o is not SKIP and o.valid for o in outs[:calibrating])
    assert outs[-1].valid and (outs[-1].x, outs[-1].y) == pytest.approx((0, 0), abs=1e-6)


def test_the_other_hand_swapped_in_during_a_dropout_holds_still_once_not_until_neutral_keep_s():
    pictures, starts = timeline(
        *STEERING, (NO_HAND, 10), (seen(right_side_down(mirror(FLAT), 10)), 45)
    )
    sent, hand = play(pictures)
    after = [(t, i) for t, i in sent if t >= starts[3]]
    valid = [t - starts[3] for t, i in after if i.valid]
    assert valid and all(i.x >= 0 for _, i in after)
    # back in about neutral_s, long before neutral_keep_s
    assert valid[0] <= INPUT["neutral_s"] + 2 * DT < INPUT["neutral_keep_s"]
    assert hand.neutral_sign == -1.0


def test_after_neutral_keep_s_the_entry_cone_applies_again():
    hand, t = corner_held()
    t += INPUT["neutral_keep_s"] + DT
    hand.update(None, t)
    assert hand.neutral is None
    assert hand.tilt(normal(60.0), t + DT) is SKIP and hand.palm.sign is None


@pytest.mark.parametrize("away", ["skips past stale", "one lost picture"])
def test_a_recentre_pending_on_re_entry_still_waits_for_a_square_palm(away):
    steep, square = seen(right_side_down(FLAT, 60)), seen(right_side_down(FLAT, 30))
    gone = (NO_HAND, 1) if away == "one lost picture" else (broken(), 12)
    pictures, starts = timeline(*STEERING, gone, (steep, 5), (square, 10))
    # the recentre is heard on the first steep picture; a lost picture would use it up
    heard = [[]] * len(pictures)
    heard[sum(t < starts[3] for t, _ in pictures)] = [b"c"]
    sent, hand = play(pictures, heard=heard)
    assert not any(starts[3] <= t < starts[4] for t, _ in sent)
    first = dict(sent)[starts[4]]
    assert first.valid and (first.x, first.y) == (0.0, 0.0)
    assert hand.neutral == pytest.approx((30.0, 0.0), abs=1e-6)
