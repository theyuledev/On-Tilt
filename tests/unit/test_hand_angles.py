import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.inputs.hand import HandIntent
from src.inputs.hand_process import reading_for
from src.inputs.palm import PALM, SKIP, palm_angles, palm_center, palm_normal
from tests.unit.test_hand import CFG

pytestmark = pytest.mark.unit

TILT = {**CFG, "hand_mode": "tilt"}
# a right hand flat under the camera in metres, fingers pointing away from the player
# image axes: x right, y down (towards the player), z away from the camera
FLAT = np.zeros((21, 3))
FLAT[5] = (0.03, -0.08, 0.0)
FLAT[9] = (0.01, -0.09, 0.0)
FLAT[13] = (-0.01, -0.085, 0.0)
FLAT[17] = (-0.03, -0.07, 0.0)


def rot_x(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def world(pts):
    return [SimpleNamespace(x=x, y=y, z=z) for x, y, z in pts]


def mirror(pts):
    return pts * (-1, 1, 1)


def test_a_flat_palm_reads_zero():
    assert palm_angles(world(FLAT)) == pytest.approx((0.0, 0.0), abs=1e-6)


def test_turning_about_y_is_roll_and_about_x_is_pitch():
    roll, pitch = palm_angles(world(FLAT @ rot_y(20).T))
    assert abs(roll) == pytest.approx(20) and pitch == pytest.approx(0, abs=1e-6)
    roll, pitch = palm_angles(world(FLAT @ rot_x(20).T))
    assert abs(pitch) == pytest.approx(20) and roll == pytest.approx(0, abs=1e-6)


def test_opposite_tilts_read_opposite_signs():
    assert palm_angles(world(FLAT @ rot_y(-20).T))[0] == pytest.approx(
        -palm_angles(world(FLAT @ rot_y(20).T))[0]
    )
    assert palm_angles(world(FLAT @ rot_x(-20).T))[1] == pytest.approx(
        -palm_angles(world(FLAT @ rot_x(20).T))[1]
    )


def test_the_other_hand_at_the_same_tilt_reads_the_same():
    assert palm_angles(world(mirror(FLAT))) == pytest.approx((0.0, 0.0), abs=1e-6)
    pitched = FLAT @ rot_x(20).T
    assert palm_angles(world(mirror(pitched))) == pytest.approx(palm_angles(world(pitched)))
    tilt = (rot_y(15) @ rot_x(-25)).T
    assert palm_angles(world(mirror(FLAT) @ tilt)) == pytest.approx(palm_angles(world(FLAT @ tilt)))


def right_side_down(pts, deg):
    return pts @ rot_y(-deg).T


def fingertips_down(pts, deg):
    return pts @ rot_x(-deg).T


def steer(pts, cfg=TILT):
    hand = HandIntent(cfg)
    hand.update((0.0, 0.0), 0.0, recentre=True)
    return hand.update(palm_angles(world(pts)), 0.1)


@pytest.mark.parametrize("flat", [FLAT, mirror(FLAT)], ids=["right hand", "left hand"])
def test_right_side_down_steers_plus_x_and_fingertips_down_plus_y(flat):
    assert palm_angles(world(right_side_down(flat, 20))) == pytest.approx((20, 0), abs=1e-6)
    i = steer(right_side_down(flat, 20))
    assert i.x > 0 and i.y == pytest.approx(0, abs=1e-6)
    assert palm_angles(world(fingertips_down(flat, 20))) == pytest.approx((0, -20), abs=1e-6)
    i = steer(fingertips_down(flat, 20))
    assert i.y > 0 and i.x == pytest.approx(0, abs=1e-6)


def test_flips_negate_their_own_axis():
    pts = fingertips_down(right_side_down(FLAT, 15), 10)
    i = steer(pts)
    fx = steer(pts, {**TILT, "hand_flip_x": True})
    fy = steer(pts, {**TILT, "hand_flip_y": True})
    assert (fx.x, fx.y) == (-i.x, i.y) and (fy.x, fy.y) == (i.x, -i.y)


# a hand that is there with a broken palm is skipped, not lost: nothing changes, nothing is sent
def test_a_palm_with_no_normal_is_skipped():
    assert palm_angles(world(np.zeros((21, 3)))) is SKIP


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_non_finite_palm_is_skipped(bad):
    pts = FLAT.copy()
    pts[9, 2] = bad
    assert palm_angles(world(pts)) is SKIP


def test_a_collinear_palm_is_skipped():
    pts = np.zeros((21, 3))
    pts[list(PALM), 0] = np.arange(len(PALM))
    assert palm_angles(world(pts)) is SKIP


@pytest.mark.parametrize("flat", [FLAT, mirror(FLAT)], ids=["right hand", "left hand"])
def test_simultaneous_tilt_matches_the_palm_normal(flat):
    rotation = rot_y(-15) @ rot_x(-20)
    pts = flat @ rotation.T
    normal = rotation @ np.array([0.0, 0.0, -1.0])
    expected = np.degrees(np.arctan2(normal[:2], -normal[2]))
    assert palm_angles(world(pts)) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("rotation", [rot_y(-15), rot_x(-20)], ids=["roll", "pitch"])
def test_all_finger_bases_reduce_synthetic_landmark_noise(rotation):
    rng = np.random.default_rng(42)
    pts = FLAT @ rotation.T
    expected = np.array(palm_angles(world(pts)))
    fitted, triangle = [], []
    for _ in range(1000):
        noisy = pts.copy()
        noisy[list(PALM)] += rng.normal(0.0, 0.002, (len(PALM), 3))
        fitted.append(np.array(palm_angles(world(noisy))) - expected)
        normal = np.cross(noisy[5] - noisy[0], noisy[17] - noisy[0])
        if normal[2] > 0:
            normal = -normal
        triangle.append(np.degrees(np.arctan2(normal[:2], -normal[2])) - expected)
    assert (np.std(fitted, axis=0) < np.std(triangle, axis=0)).all()


def test_hand_mode_picks_the_reading_and_a_bad_one_stops_at_startup():
    spots = [SimpleNamespace(x=0.1 * i, y=0.5, z=0.0) for i in range(21)]
    tilted = world(right_side_down(FLAT, 20))
    result = SimpleNamespace(hand_landmarks=[spots], hand_world_landmarks=[tilted])
    # tilt mode reads the palm normal, the hand turns it into angles with its own sign
    normal = reading_for("tilt", CFG)(result)
    assert normal == palm_normal(tilted, CFG["hand_min_spread"])
    assert HandIntent(TILT).tilt(normal, 0.0) == pytest.approx((20, 0), abs=1e-6)
    assert reading_for("palm", CFG)(result) == palm_center(spots)
    with pytest.raises(SystemExit, match="hand_mode"):
        reading_for("roll", CFG)
