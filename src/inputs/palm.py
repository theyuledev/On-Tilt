import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

PALM = (0, 5, 9, 13, 17)  # wrist + the base of each finger
# the widest entry cone and turn cutoff: a sign picked nearer edge on than this comes out wrong
# under ordinary palm noise (about 1 in 10000 pictures at 80, 1 in 200 at 85 with 3 deg wobble)
TURN_LIMIT_DEG = 80.0
TURNS = ("hand_face_cone_deg", "hand_max_turn_deg")


def spread_ok(v) -> bool:
    """A hand_min_spread the palm check can use: s1/s0 runs from 0 to 1, and at 1 every palm
    would be skipped."""
    return isinstance(v, int | float) and not isinstance(v, bool) and 0 <= v < 1


class Skip(Enum):
    SKIP = "skip"


# a hand is there but this reading is broken: it changes nothing and sends nothing
SKIP = Skip.SKIP


def _short(landmarks) -> bool:
    return landmarks is None or len(landmarks) <= max(PALM)


def palm_center(landmarks) -> tuple[float, float] | Skip:
    if _short(landmarks):
        return SKIP
    xs = [landmarks[i].x for i in PALM]
    ys = [landmarks[i].y for i in PALM]
    x, y = sum(xs) / len(xs), sum(ys) / len(ys)
    return (x, y) if math.isfinite(x) and math.isfinite(y) else SKIP


def _fit(world):
    # the palm points, the spread along each axis of their plane fit, and the axes
    if _short(world):
        return None
    pts = np.array([[world[i].x, world[i].y, world[i].z] for i in PALM], dtype=float)
    if not np.isfinite(pts).all():
        return None
    _, spread, axes = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
    return pts, spread, axes


def palm_spread(world) -> float | None:
    """s1/s0 of the palm points: near 0 when the finger bases squash onto a line."""
    fit = _fit(world)
    if fit is None or not fit[1][0] > 0:
        return None
    return float(fit[1][1] / fit[1][0])


def palm_normal(world, min_spread: float | None) -> tuple[float, float, float] | Skip:
    """Unit normal of the plane through the wrist and four finger bases, turned by the palm's
    winding, never towards the camera. min_spread None skips only a palm with no plane at all."""
    fit = _fit(world)
    if fit is None:
        return SKIP
    pts, spread, axes = fit
    # the same cut matrix_rank uses, so float dust on a line still counts as a line
    flat = spread[1] <= spread[0] * max(pts.shape) * np.finfo(float).eps
    # seen from the back the knuckles can squash onto a line (mediapipe#5156)
    if flat or (min_spread is not None and spread[1] < min_spread * spread[0]):
        return SKIP
    p = dict(zip(PALM, pts, strict=True))
    winding = np.cross(p[5] - p[17], p[9] - p[0])
    along = float(np.dot(axes[-1], winding))
    if along == 0 or not math.isfinite(along):
        return SKIP
    n = axes[-1] if along > 0 else -axes[-1]
    return float(n[0]), float(n[1]), float(n[2])


def _angles(n: tuple[float, float, float], s: float) -> tuple[float, float]:
    # roll about the image y axis, pitch about x, 0, 0 with the palm square to the camera
    nx, ny, nz = n
    return math.degrees(math.atan2(s * nx, -s * nz)), math.degrees(math.atan2(s * ny, -s * nz))


def palm_angles(world, min_spread: float | None = None) -> tuple[float, float] | Skip:
    """Roll and pitch in degrees from one picture alone, the normal turned to face the camera."""
    n = palm_normal(world, min_spread)
    if n is SKIP:
        return SKIP
    return _angles(n, -1.0 if n[2] > 0 else 1.0)


def _turn(n: tuple[float, float, float], s: float) -> float:
    # degrees the palm is turned from square to the camera, on side s
    return math.degrees(math.acos(max(-1.0, min(1.0, -s * n[2]))))


@dataclass
class PalmTilt:
    """Roll and pitch with the normal's sign held for as long as the hand is seen, so turning the
    palm past edge on reads as no hand instead of a full tilt the wrong way.

    A fresh sign is picked only within face_cone_deg of square. A hand back after a short dropout
    may keep the sign remembered with its neutral instead, anywhere inside the turn cutoff."""

    face_cone_deg: float
    max_turn_deg: float
    sign: float | None = None

    @classmethod
    def from_cfg(cls, cfg: dict) -> "PalmTilt":
        return cls(cfg["hand_face_cone_deg"], cfg["hand_max_turn_deg"])

    def reset(self) -> None:
        self.sign = None

    def read(self, normal, keep: float | None = None) -> tuple[float, float] | Skip | None:
        n = np.asarray(normal, dtype=float)
        size = float(np.linalg.norm(n)) if n.shape == (3,) else 0.0
        if not (size > 0 and math.isfinite(size)):
            return SKIP
        n = tuple(float(v) for v in n / size)
        if self.sign is None:
            if keep is not None and _turn(n, keep) <= self.max_turn_deg:
                # back on the side the neutral was set on, so no need to square up first
                self.sign = keep
            elif math.degrees(math.acos(min(1.0, abs(n[2])))) > self.face_cone_deg:
                # only a palm square enough to the camera says which side faces it
                return SKIP
            else:
                self.sign = -1.0 if n[2] > 0 else 1.0
        if _turn(n, self.sign) > self.max_turn_deg:
            return None
        return _angles(n, self.sign)
