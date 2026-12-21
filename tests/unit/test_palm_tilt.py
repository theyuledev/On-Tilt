import math
from itertools import pairwise

import numpy as np
import pytest

from src.inputs import hand_process
from src.inputs.hand import SKIP, HandIntent
from src.inputs.palm import PALM, TURN_LIMIT_DEG, TURNS, PalmTilt, palm_angles, palm_normal
from src.io.settings import BASE, load
from tests.unit.test_hand_angles import FLAT, fingertips_down, mirror, right_side_down, world

pytestmark = pytest.mark.unit

INPUT = {**load(local=BASE)["input"], "hand_mode": "tilt"}
HANDS = pytest.mark.parametrize("flat", [FLAT, mirror(FLAT)], ids=["right hand", "left hand"])
DT = 1 / 30


def normal(pts):
    return palm_normal(world(pts), INPUT["hand_min_spread"])


def facing(flat):
    # the sign is picked with the palm square to the camera
    tilt = PalmTilt.from_cfg(INPUT)
    assert tilt.read(normal(flat)) == pytest.approx((0.0, 0.0), abs=1e-6)
    return tilt


def unlimited(flat):
    # the formulas alone, with no turn cutoff on top
    tilt = PalmTilt(INPUT["hand_face_cone_deg"], 180.0)
    tilt.read(normal(flat))
    return tilt


@HANDS
def test_with_the_sign_held_roll_reads_on_past_edge_on_without_a_flip(flat):
    tilt = unlimited(flat)
    rolls = [tilt.read(normal(right_side_down(flat, deg)))[0] for deg in range(0, 125, 5)]
    assert rolls == pytest.approx(list(range(0, 125, 5)), abs=1e-6)
    assert all(0 < b - a <= 10 for a, b in pairwise(rolls))


@HANDS
def test_with_the_sign_held_pitch_reads_on_both_ways_without_a_flip(flat):
    tilt = unlimited(flat)
    reads = [tilt.read(normal(fingertips_down(flat, deg))) for deg in range(-80, 85, 5)]
    pitches = [p for _, p in reads]
    assert pitches == pytest.approx([-deg for deg in range(-80, 85, 5)], abs=1e-6)
    assert all(0 < a - b <= 10 for a, b in pairwise(pitches))
    assert [r for r, _ in reads] == pytest.approx([0.0] * len(reads), abs=1e-6)


def test_the_left_hand_reads_the_same_as_the_right():
    right, left = unlimited(FLAT), unlimited(mirror(FLAT))
    for deg in range(0, 125, 5):
        pts = right_side_down(fingertips_down(FLAT, deg / 3), deg)
        same = right_side_down(fingertips_down(mirror(FLAT), deg / 3), deg)
        assert left.read(normal(same)) == pytest.approx(right.read(normal(pts)), abs=1e-6)


@HANDS
@pytest.mark.parametrize("turn", [right_side_down, fingertips_down], ids=["roll", "pitch"])
@pytest.mark.parametrize("way", [1, -1])
def test_inside_the_cutoff_it_reads_as_today_and_past_it_never_a_wrong_sign(flat, turn, way):
    tilt = facing(flat)
    cutoff = INPUT["hand_max_turn_deg"]
    axis = 0 if turn is right_side_down else 1
    inside = [d for d in range(0, 181) if d < cutoff]
    reads = [tilt.read(normal(turn(flat, way * d))) for d in inside]
    assert reads == [pytest.approx(palm_angles(world(turn(flat, way * d)))) for d in inside]
    along = [r[axis] for r in reads]
    assert all((b - a) * way * (1 if axis == 0 else -1) > 0 for a, b in pairwise(along))
    assert all(tilt.read(normal(turn(flat, way * d))) is None for d in range(0, 181) if d > cutoff)


@HANDS
def test_a_palm_turned_past_edge_on_never_steers_the_wrong_way(flat):
    # today's reading turns the normal to face the camera, so true roll 91 read -89: full tilt left
    hand = HandIntent(INPUT, stale_s=load()["rig"]["stale_intent_s"])
    t = 0.0
    hand.update(hand.tilt(normal(flat), t), t, recentre=True)
    xs = []
    for deg in range(0, 181, 2):
        t += DT
        angles = hand.tilt(normal(right_side_down(flat, deg)), t)
        out = hand.update(angles, t) if angles is not SKIP else SKIP
        if out is not SKIP and out.valid:
            xs.append((deg, out.x))
    assert all(x >= 0 for _, x in xs)
    assert max(deg for deg, _ in xs) <= INPUT["hand_max_turn_deg"]
    assert xs[-1][1] == 1.0


def test_tilt_then_update_steers_the_same_as_todays_angles_fed_straight_in():
    poses = [(r, p) for r in range(-30, 31, 10) for p in range(-20, 21, 10)]
    signed, today = HandIntent(INPUT), HandIntent(INPUT)
    for i, (r, p) in enumerate([(0, 0)] * 40 + poses):
        pts = fingertips_down(right_side_down(FLAT, r), p)
        t = i * DT
        a = signed.update(signed.tilt(normal(pts), t), t)
        b = today.update(palm_angles(world(pts)), t)
        assert (a.x, a.y, a.valid) == pytest.approx((b.x, b.y, b.valid), abs=1e-9)
    assert signed.neutral is not None and a.valid


@HANDS
def test_the_side_facing_the_camera_is_only_picked_inside_the_entry_cone(flat):
    tilt = PalmTilt.from_cfg(INPUT)
    cone = INPUT["hand_face_cone_deg"]
    for deg in (60, 50, cone + 1):
        assert tilt.read(normal(right_side_down(flat, deg))) is SKIP
    assert tilt.sign is None
    assert tilt.read(normal(right_side_down(flat, cone - 1)))[0] == pytest.approx(cone - 1)
    # once picked it reads out to the turn cutoff
    assert tilt.read(normal(right_side_down(flat, 60)))[0] == pytest.approx(60)


def test_a_palm_whose_finger_bases_squash_together_is_skipped():
    # seen from the back mediapipe can fold the knuckles onto a line (mediapipe#5156)
    spread = INPUT["hand_min_spread"]
    assert normal(FLAT) is not SKIP
    squashed = FLAT.copy()
    for i in PALM[1:]:
        squashed[i, 0] *= 0.1
    assert palm_normal(world(squashed), spread) is SKIP
    assert palm_normal(world(squashed), None) is not SKIP
    assert palm_angles(world(squashed), spread) is SKIP


def test_a_palm_missing_points_is_skipped():
    assert palm_normal(world(FLAT[:17]), None) is SKIP
    assert palm_normal([], None) is SKIP
    assert palm_normal(None, None) is SKIP


def calibrated_tilt(flat, t=0.0):
    hand = HandIntent(INPUT)
    for _ in range(round(INPUT["neutral_s"] / DT) + 2):
        hand.update(hand.tilt(normal(flat), t), t)
        t += DT
    assert hand.neutral is not None and not hand.calibrating
    return hand, t


def test_the_other_hand_or_a_turned_over_hand_drops_the_neutral():
    hand, t = calibrated_tilt(FLAT)
    assert hand.neutral_sign == hand.tilt_sign
    # a short dropout keeps the neutral for the same hand
    hand.update(None, t)
    out = hand.update(hand.tilt(normal(FLAT), t + DT), t + DT)
    assert out.valid and hand.neutral is not None
    # the other hand winds the other way, so its normal comes with the other sign
    hand.update(None, t + 2 * DT)
    out = hand.update(hand.tilt(normal(mirror(FLAT)), t + 3 * DT), t + 3 * DT)
    assert not out.valid and hand.neutral is None and hand.calibrating


def corner_normal(roll, pitch):
    n = np.array([math.tan(math.radians(roll)), math.tan(math.radians(pitch)), -1.0])
    return tuple(n / np.linalg.norm(n))


def test_a_neutral_40_degrees_off_square_still_reaches_the_full_corner():
    hand, t = HandIntent(INPUT), 0.0
    neutral = (40.0, 0.0)
    assert hand.tilt(corner_normal(*neutral), t) == pytest.approx(neutral)
    hand.update(neutral, t, recentre=True)
    span = INPUT["hand_tilt_span_deg"]
    # right side further down and fingertips up: +x and +y
    corner = (neutral[0] + 1.05 * span, neutral[1] - 1.05 * span)
    for _ in range(60):
        t += DT
        angles = hand.tilt(corner_normal(*corner), t)
        assert angles == pytest.approx(corner)
        out = hand.update(angles, t)
    assert (out.x, out.y) == (1.0, 1.0)


class CameraReached(Exception):
    pass


def camera_never(*a, **kw):
    raise CameraReached


@pytest.mark.parametrize("key", TURNS)
@pytest.mark.parametrize("bad", [85.0, 90.0, 0.0, -10.0, "70", True])
def test_the_hand_process_will_not_start_with_a_cone_or_cutoff_near_edge_on(monkeypatch, key, bad):
    # a hand edited settings file cannot get round the settings page's limit
    cfg = load(local=BASE)
    cfg["input"][key] = bad
    monkeypatch.setattr(hand_process, "load", lambda: cfg)
    monkeypatch.setattr(hand_process, "find_camera", camera_never)
    with pytest.raises(SystemExit, match=key):
        hand_process.main()


@pytest.mark.parametrize("value", [None, TURN_LIMIT_DEG], ids=["checked in", "at the limit"])
def test_the_hand_process_starts_with_the_checked_in_cone_and_cutoff(monkeypatch, value):
    cfg = load(local=BASE)
    if value is not None:
        cfg["input"].update(dict.fromkeys(TURNS, value))
    monkeypatch.setattr(hand_process, "load", lambda: cfg)
    monkeypatch.setattr(hand_process, "find_camera", camera_never)
    with pytest.raises(CameraReached):
        hand_process.main()


@HANDS
def test_at_the_limit_a_palm_turned_just_past_edge_on_is_never_read_the_other_way(flat):
    # 5 degrees past edge on would read as 85 the other way with an 85 degree cone and cutoff
    for deg in (91, 95, 99):
        tilt = PalmTilt(TURN_LIMIT_DEG, TURN_LIMIT_DEG)
        assert tilt.read(normal(right_side_down(flat, deg))) is SKIP and tilt.sign is None
    wide = PalmTilt(85.0, 85.0)
    assert wide.read(normal(right_side_down(flat, 95)))[0] == pytest.approx(-85.0)


BAD_PALM = [("hand_median_n", v) for v in (0, -1, 3.0, "3", True, None)]
BAD_PALM += [("hand_min_spread", v) for v in (-0.1, 1.0, "0.25", True, None, math.nan)]


@pytest.mark.parametrize(("key", "bad"), BAD_PALM)
def test_the_hand_process_will_not_start_with_a_median_or_spread_it_cannot_use(
    monkeypatch, key, bad
):
    # a median of 0 would stop the hand on its first picture, 3.0 at start, and a spread that
    # is not a number would skip every picture
    cfg = load(local=BASE)
    cfg["input"][key] = bad
    monkeypatch.setattr(hand_process, "load", lambda: cfg)
    monkeypatch.setattr(hand_process, "find_camera", camera_never)
    with pytest.raises(SystemExit, match=key):
        hand_process.main()


@pytest.mark.parametrize("edge", [{}, {"hand_median_n": 1, "hand_min_spread": 0.0}])
def test_the_hand_process_starts_with_the_checked_in_median_and_spread_and_their_edges(
    monkeypatch, edge
):
    cfg = load(local=BASE)
    cfg["input"].update(edge)
    monkeypatch.setattr(hand_process, "load", lambda: cfg)
    monkeypatch.setattr(hand_process, "find_camera", camera_never)
    with pytest.raises(CameraReached):
        hand_process.main()
