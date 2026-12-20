import math
import os
import tempfile
from pathlib import Path

import cv2

from src.inputs.hand import SKIP, palm_center, signs

HAND_JPG = Path(tempfile.gettempdir()) / "on-tilt-hand.jpg"
JPEG_WIDTH = 640
JPEG_PERIOD_S = 1 / 15  # the model shares this process, keep the encode cheap
# same edges as mediapipe's HAND_CONNECTIONS
BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)  # fmt: skip
HAND_POINTS = 21  # mediapipe marks 21 points on a hand
WHITE, GREEN, YELLOW, CYAN = (255, 255, 255), (0, 200, 0), (0, 220, 255), (255, 200, 0)
BLACK = (0, 0, 0)
TEXT_PX = 2
# opencv 5 draws no text thicker than 2 px, so the dark outline is the text shifted round itself
OUTLINE = tuple((dx, dy) for dx in (-2, 0, 2) for dy in (-2, 0, 2) if dx or dy)
LEAD_PX, LEAD_RING_PX = 2, 8
LEAD_SHOWN = 0.5  # the jpeg gets no blending, so the lead shows only once half faded in


def label(mode: str, reading) -> str:
    """The view's top line: what this picture read."""
    if reading is None:
        return "no hand"
    if reading is SKIP:
        return "skip"
    a, b = reading
    return f"roll {a:+.0f}  pitch {b:+.0f}" if mode == "tilt" else f"palm x {a:.2f}  y {b:.2f}"


def _finite_points(landmarks) -> bool:
    return len(landmarks) >= HAND_POINTS and all(
        math.isfinite(p.x) and math.isfinite(p.y) for p in landmarks
    )


def _lead(out, centre, lead, intent, cfg) -> None:
    # the stick from the palm to where the hand is heading, mapped back to the picture the way
    # the palm spot maps to an intent, so in tilt mode too it points the way the plate will go
    x, y, alpha = lead
    if alpha < LEAD_SHOWN:
        return
    h, w = out.shape[:2]
    sx, sy = signs(cfg)
    span = cfg["hand_span"]
    tip = (
        round(centre[0] + sx * (x - intent.x) * span * w),
        round(centre[1] + sy * (y - intent.y) * span * h),
    )
    cv2.line(out, centre, tip, YELLOW, LEAD_PX)
    cv2.circle(out, tip, LEAD_RING_PX, YELLOW, LEAD_PX)


def draw(img, landmarks, neutral, reading, intent, mirror, lead=None, *, mode="tilt", cfg=None):
    out = cv2.resize(img, None, fx=JPEG_WIDTH / img.shape[1], fy=JPEG_WIDTH / img.shape[1])
    h, w = out.shape[:2]

    def px(x, y):
        return round(x * w), round(y * h)

    # a short or broken hand draws nothing rather than switching the view off
    if landmarks is not None and _finite_points(landmarks):
        pts = [px(p.x, p.y) for p in landmarks]
        for a, b in BONES:
            cv2.line(out, pts[a], pts[b], GREEN, 2)
        for p in pts:
            cv2.circle(out, p, 3, WHITE, -1)
        centre = palm_center(landmarks)
        if centre is not SKIP:
            cv2.circle(out, px(*centre), 6, YELLOW, -1)
            if lead is not None and cfg is not None:
                _lead(out, px(*centre), lead, intent, cfg)
    if neutral is not None:
        cv2.drawMarker(out, px(*neutral), CYAN, cv2.MARKER_CROSS, 20, 2)
    # an overhead webcam already shows the player's view, one facing them needs a selfie flip
    # the text goes on after the flip so it reads
    if mirror:
        out = cv2.flip(out, 1)
    lines = (label(mode, reading), f"intent x {intent.x:+.2f} y {intent.y:+.2f}")
    for i, line in enumerate(lines):
        x, y = 10, 30 + 30 * i
        for dx, dy in OUTLINE:
            cv2.putText(out, line, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLACK, TEXT_PX)
        cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, TEXT_PX)
    return out


def frame_jpg(img, result, neutral, reading, intent, mirror, lead=None, *, mode="tilt", cfg=None):
    marks = getattr(result, "hand_landmarks", None)
    lm = marks[0] if marks else None
    pic = draw(img, lm, neutral, reading, intent, mirror, lead, mode=mode, cfg=cfg)
    return cv2.imencode(".jpg", pic)[1].tobytes()


def publish(jpg: bytes, path: Path = HAND_JPG) -> None:
    # the server reads this file, a rename means it never sees half a jpeg
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(jpg)
    os.replace(tmp, path)
