"""Edges of the kept side after a short dropout: right at the turn cutoff and at neutral_keep_s,
dropouts back to back, a mode switch or a recentre in the middle, and a cone wider than the
cutoff."""

import math

import pytest

from src.inputs.hand import SKIP, HandIntent
from src.inputs.palm import TURN_LIMIT_DEG, PalmTilt
from tests.unit.test_hand_angles import FLAT, right_side_down
from tests.unit.test_hand_edges import NO_HAND, STEERING, broken, play, seen, timeline
from tests.unit.test_hand_reentry import (
    DT,
    INPUT,
    STALE_S,
    back_at,
    corner_held,
    eases_back_in,
    normal,
)

pytestmark = pytest.mark.unit

TURN = INPUT["hand_max_turn_deg"]
CONE = INPUT["hand_face_cone_deg"]
KEEP_S = INPUT["neutral_keep_s"]
EPS = 1e-6


def test_the_checked_in_cone_is_inside_the_cutoff_and_the_cutoff_inside_the_limit():
    # the cases below lean on this order
    assert 0 < CONE < TURN <= TURN_LIMIT_DEG


def test_re_entry_just_inside_the_turn_cutoff_reads_on_the_kept_side():
    hand, t = corner_held()
    hand.update(None, t + DT)
    eases_back_in(back_at(hand, t + 2 * DT, TURN - EPS))
    assert hand.palm.sign == hand.neutral_sign == 1.0


def test_re_entry_just_past_the_turn_cutoff_reads_nothing_and_keeps_waiting():
    hand, t = corner_held()
    hand.update(None, t + DT)
    outs = back_at(hand, t + 2 * DT, TURN + EPS, n=5)
    assert outs == [SKIP] * 5 and hand.palm.sign is None and not hand.seen
    assert hand.neutral is not None
    # once back inside it reads on the kept side, easing in
    eases_back_in(back_at(hand, t + 7 * DT, TURN - 1.0))


@pytest.mark.parametrize("lost", ["a lost picture first", "a gap with no pictures"])
@pytest.mark.parametrize("off, reads", [(-EPS, True), (EPS, False)], ids=["under", "over"])
def test_re_entry_either_side_of_neutral_keep_s(lost, off, reads):
    hand, t = corner_held()
    last_seen = t
    if lost == "a lost picture first":
        assert not hand.update(None, t + DT).valid
    back = last_seen + KEEP_S + off
    out = back_at(hand, back, 66.0, n=1)[0]
    if reads:
        assert out.valid and (out.x, out.y) == (0.0, 0.0) and hand.neutral is not None
    else:
        assert out is SKIP and hand.neutral is None and hand.palm.sign is None


def test_two_dropouts_back_to_back_each_read_again_on_the_kept_side_and_ease_in_again():
    hand, t = corner_held()
    neutral = hand.neutral
    for _ in range(2):
        t += DT
        assert not hand.update(None, t).valid
        outs = back_at(hand, t + DT, 66.0, n=15)
        eases_back_in(outs)
        t += 15 * DT
    assert hand.neutral == neutral


def test_a_dropout_in_the_middle_of_the_ease_in_starts_it_over_from_zero():
    hand, t = corner_held()
    hand.update(None, t + DT)
    first = back_at(hand, t + 2 * DT, 66.0, n=4)
    assert 0 < first[-1].x < 1
    hand.update(None, t + 6 * DT)
    eases_back_in(back_at(hand, t + 7 * DT, 66.0))


def test_back_from_a_dropout_on_a_held_diagonal_both_axes_ease_in_together():
    hand, t = HandIntent(INPUT, stale_s=STALE_S), 0.0
    tilted = normal(30.0, 30.0)
    hand.update(hand.tilt(tilted, t), t, recentre=True)
    corner = normal(60.0, 60.0)
    for _ in range(30):
        t += DT
        hand.update(hand.tilt(corner, t), t)
    hand.update(None, t + DT)
    outs = []
    for k in range(15):
        a = hand.tilt(corner, t + (2 + k) * DT)
        assert a is not SKIP
        outs.append(hand.update(a, t + (2 + k) * DT))
    assert (outs[0].x, outs[0].y) == (0.0, 0.0)
    assert all(o.valid and o.x == pytest.approx(-o.y, abs=1e-9) for o in outs)
    assert (outs[-1].x, outs[-1].y) == (1.0, -1.0)


def test_a_hand_mode_switch_during_a_dropout_forgets_the_kept_side():
    hand, t = corner_held()
    hand.update(None, t + DT)
    hand.set_mode("palm")
    hand.set_mode("tilt")
    assert hand.neutral is None and hand.neutral_sign is None
    assert back_at(hand, t + 2 * DT, 66.0, n=3) == [SKIP] * 3 and hand.palm.sign is None


def test_a_mode_message_heard_during_a_dropout_waits_for_a_square_palm_again():
    steep, square = seen(right_side_down(FLAT, 60)), seen(right_side_down(FLAT, 20))
    pictures, starts = timeline(*STEERING, (NO_HAND, 2), (steep, 6), (square, 3))
    heard = [[]] * len(pictures)
    lost_at = sum(t < starts[2] for t, _ in pictures) + 1
    heard[lost_at] = [b"palm"]
    heard[lost_at + 1] = [b"tilt"]
    sent, hand = play(pictures, heard=heard)
    # the neutral went with the mode switch, so the steep palm has no side to keep
    assert not any(i.valid for t, i in sent if t >= starts[2])
    assert hand.calibrating and hand.palm.sign == 1.0


def test_a_recentre_held_across_skips_waits_for_a_square_palm_and_lands_there():
    steep, square = seen(right_side_down(FLAT, 60)), seen(right_side_down(FLAT, 30))
    # skips under stale keep the sign, a lost picture then drops it, the recentre is heard
    # after the lost picture so nothing uses it up
    pictures, starts = timeline(
        *STEERING, (broken(), 4), (NO_HAND, 1), (broken(), 3), (steep, 5), (square, 4)
    )
    heard = [[]] * len(pictures)
    heard[sum(t < starts[4] for t, _ in pictures)] = [b"c"]
    sent, hand = play(pictures, heard=heard)
    # the lost picture says so, then nothing until a palm in the entry cone takes the recentre
    assert [i.valid for t, i in sent if starts[3] <= t < starts[6]] == [False]
    first = dict(sent)[starts[6]]
    assert first.valid and (first.x, first.y) == (0.0, 0.0)
    assert hand.neutral == pytest.approx((30.0, 0.0), abs=1e-6)


def test_whatever_breaks_the_hand_off_the_first_intent_back_is_level():
    # every way back from a loss starts from zero: a lost picture, a skip run, the cutoff
    turned = seen(right_side_down(FLAT, 80))
    steep = seen(right_side_down(FLAT, 60))
    for gone in ((NO_HAND, 1), (NO_HAND, 20), (broken(), 12), (turned, 3)):
        pictures, starts = timeline(*STEERING, gone, (steep, 12))
        sent, _ = play(pictures)
        back = [i for t, i in sent if t >= starts[3]]
        assert back and back[0].valid and (back[0].x, back[0].y) == (0.0, 0.0)
        xs = [i.x for i in back]
        assert all(b >= a for a, b in zip(xs, xs[1:], strict=False))


@pytest.mark.parametrize("deg", [80.5, 85.0, 89.9, 90.0, 91.0, 100.0, 135.0])
def test_at_the_limit_the_kept_side_is_never_taken_past_the_cutoff(deg):
    tilt = PalmTilt(CONE, TURN_LIMIT_DEG)
    out = tilt.read(normal_at(deg), keep=1.0)
    # past the cutoff on the kept side: no read, no side; nearer square on the other side the
    # cone may pick a fresh side, which can only be the other one
    assert out is SKIP and tilt.sign is None or tilt.sign == -1.0


@pytest.mark.parametrize("deg", [0.0, 45.0, 79.0, 80.0 - EPS])
def test_at_the_limit_the_kept_side_is_taken_anywhere_inside_the_cutoff(deg):
    tilt = PalmTilt(CONE, TURN_LIMIT_DEG)
    assert tilt.read(normal_at(deg), keep=1.0) == pytest.approx((deg, 0.0), abs=1e-6)
    assert tilt.sign == 1.0


def normal_at(roll):
    # a palm turned roll degrees right side down from square, valid past 90 too
    r = math.radians(roll)
    return (math.sin(r), 0.0, -math.cos(r))


WIDE = {**INPUT, "hand_face_cone_deg": 75.0, "hand_max_turn_deg": 50.0}


@pytest.mark.parametrize("kept", [True, False], ids=["neutral kept", "no neutral"])
def test_with_a_cone_wider_than_the_cutoff_a_palm_between_them_never_steers(kept):
    hand, t = HandIntent(WIDE, stale_s=STALE_S), 0.0
    if kept:
        hand.update(hand.tilt(normal(0.0), t), t, recentre=True)
        for _ in range(10):
            t += DT
            hand.update(hand.tilt(normal(20.0), t), t)
        hand.update(None, t + DT)
        assert hand.neutral is not None
    outs = []
    for k in range(20):
        now = t + (2 + k) * DT
        a = hand.tilt(normal(60.0), now)
        # inside the cone a side is picked, past the cutoff the hand is lost at once
        assert a is None
        outs.append(hand.update(a, now))
    assert not any(o.valid for o in outs) and not hand.seen
    # back inside the cutoff it reads, easing in from zero
    a = hand.tilt(normal(40.0), t + 30 * DT)
    out = hand.update(a, t + 30 * DT)
    if kept:
        assert out.valid and (out.x, out.y) == (0.0, 0.0)
    else:
        assert not out.valid and hand.calibrating
