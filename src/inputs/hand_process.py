import math
import socket
import time
from collections import Counter
from functools import partial
from statistics import median

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from src.contracts import Intent
from src.inputs.hand import (
    LEAD,
    RECENTRE,
    SKIP,
    SPAN,
    HandIntent,
    asked,
    palm_center,
    palm_normal,
    send_intent,
)
from src.inputs.hand_view import JPEG_PERIOD_S, frame_jpg, publish
from src.inputs.palm import TURN_LIMIT_DEG, TURNS, palm_spread, spread_ok
from src.inputs.prediction import HandPredictor, LeadMarker
from src.io.camera import WARMUP_READS, CameraSource, find_camera, overhead_shape
from src.io.settings import ROOT, env, load

MODEL = ROOT / "models" / "hand_landmarker.task"
MODES = tuple(SPAN)
HEARD_LEAD = {v.decode(): k for k, v in LEAD.items()}


def readings(inp: dict) -> dict:
    """What a model result reads as in each hand mode: SKIP when the palm there is broken."""
    spread = inp["hand_min_spread"]

    def first(marks):
        return marks[0] if marks else None

    return {
        "tilt": lambda result: palm_normal(first(result.hand_world_landmarks), spread),
        "palm": lambda result: palm_center(first(result.hand_landmarks)),
    }


def reading_for(mode: str, inp: dict):
    if mode not in MODES:
        raise SystemExit(f"input.hand_mode must be one of {', '.join(MODES)}, not {mode!r}")
    return readings(inp)[mode]


def check_turns(inp: dict) -> None:
    # a hand edited settings file must not get past the bound the settings page keeps
    for key in TURNS:
        v = inp[key]
        number = isinstance(v, int | float) and not isinstance(v, bool)
        if not (number and 0 < v <= TURN_LIMIT_DEG):
            raise SystemExit(
                f"input.{key} must be above 0 and at most {TURN_LIMIT_DEG:g}, not {v!r}"
            )


def check_palm(inp: dict) -> None:
    # a hand edited median of 0 or 3.0 would stop the hand on its first picture or at start,
    # and a spread that is not a number would skip every picture
    n, spread = inp["hand_median_n"], inp["hand_min_spread"]
    if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
        raise SystemExit(f"input.hand_median_n must be a whole number from 1, not {n!r}")
    if not spread_ok(spread):
        raise SystemExit(
            f"input.hand_min_spread must be a number from 0 to below 1, not {spread!r}"
        )


def tracker(cfg: dict) -> HandIntent:
    # a gap in captures longer than the app waits for an intent reads as a lost hand
    return HandIntent(cfg["input"], stale_s=cfg["rig"]["stale_intent_s"])


class _Fault:
    """Prints the first error of a step that must never stop the intents."""

    def __init__(self, say: str):
        self.say, self.hit = say, False

    def __call__(self, e: Exception) -> None:
        if not self.hit:
            print(f"{self.say}: {e!r}")
        self.hit = True


DEBUG_PERIOD_S = 1.0  # one debug line a second


class HandDebug:
    """HAND_DEBUG=1: a line a second to check the palm on the webcam, palm down against palm up.

    The palm points' s1/s0 spread (min/median/max over the second; hand_min_spread skips below
    it), what the pictures read as, the skips so far, the model's lag and the frame rate."""

    def __init__(self, say=print):
        self.say, self.shown, self.skips = say, None, 0
        self.on = True  # off for good after its first error, and then it costs nothing
        self._spread: float | None = None
        self._clear()

    def _clear(self) -> None:
        self.spreads, self.kinds, self.lags, self.stamps = [], Counter(), [], []

    def saw(self, result) -> None:
        # the spread of the hand in this picture, before it is read; a result it can't read
        # just leaves this picture's spread out of the line
        if not self.on:
            return
        try:
            marks = result.hand_world_landmarks
            self._spread = palm_spread(marks[0]) if marks else None
        except Exception:
            self._spread = None

    def __call__(self, t: float, kind: str, now: float) -> None:
        if not self.on:
            return
        try:
            self._count(t, kind, now)
        except Exception as e:
            # display only: the intents never notice
            self.on = False
            print(f"hand debug off: {e!r}")

    def _count(self, t: float, kind: str, now: float) -> None:
        spread, self._spread = self._spread, None
        if spread is not None:
            self.spreads.append(spread)
        self.kinds[kind] += 1
        self.skips += kind == "skip"
        self.lags.append(now - t)
        self.stamps.append(t)
        if self.shown is None:
            self.shown = now
        if now - self.shown < DEBUG_PERIOD_S:
            return
        self.shown = now
        sp = self.spreads
        span = f"min {min(sp):.2f} med {median(sp):.2f} max {max(sp):.2f}" if sp else "-"
        took = self.stamps[-1] - self.stamps[0]
        fps = f"{(len(self.stamps) - 1) / took:.1f}" if took > 0 else "-"
        k = self.kinds
        self.say(
            f"hand debug: s1/s0 {span} | read {k['read']} skip {k['skip']} none {k['none']}"
            f" | skips so far {self.skips} | lag {1000 * median(self.lags):.0f} ms | {fps} fps"
        )
        self._clear()


def debug_from_env() -> HandDebug | None:
    # HAND_DEBUG=1 in the shell or .env turns the debug line on, it is off otherwise
    return HandDebug() if env("HAND_DEBUG") == "1" else None


def _fresh(t: float, last_t: float | None, last_ms: int | None) -> bool:
    # mediapipe refuses a stamp at or before the last one, in whole ms, and raises
    if not math.isfinite(t):
        return False
    return last_t is None or (t > last_t and int(t * 1000) > last_ms)


def run(
    frames,
    detect,
    hand: HandIntent,
    send,
    heard=lambda: (),
    clock=time.monotonic,
    show=lambda img, intent, label, lead: None,
    debug=None,
) -> None:
    """Runs the model on the newest frame; frames that queued up while it ran are dropped.

    Each picture gives a reading, None for no hand, or SKIP for a hand whose reading is broken.
    A SKIP sends nothing and changes nothing, so the app holds the last intent until it goes
    stale and then falls back to the keys."""
    cfg = hand.cfg
    shown = float("-inf")
    model, view = _Fault("hand model failed, picture skipped"), _Fault("hand view off")
    # the prediction and the lead switch off for good on an error, the measured intent goes out
    predict, leads = _Fault("hand prediction off"), _Fault("lead off")
    debugged = _Fault("hand debug off")
    predictor, marker = HandPredictor.from_cfg(cfg), None
    try:
        marker = LeadMarker(cfg)
    except Exception as e:
        leads(e)  # a lead setting it cannot take: the lead stays off, the hand steers on
    view_lead, recentre = cfg["hand_view_lead"], False
    last_t = last_ms = None
    sent, lead = Intent(0.0, 0.0, False, 0.0), None
    while frames.running:
        frame = frames.read()
        if frame is None:
            time.sleep(0.001)
            continue
        for msg in (m.decode(errors="replace") for m in heard()):
            if msg in MODES and msg != hand.mode:
                hand.set_mode(msg)
            elif msg == RECENTRE.decode():
                # held until a picture is used, a dropped or broken one must not lose it
                recentre = True
            elif msg in HEARD_LEAD:
                view_lead = HEARD_LEAD[msg]
        t = frame.t_s
        if not _fresh(t, last_t, last_ms):
            continue
        last_t, last_ms = t, int(t * 1000)
        try:
            reading = detect(frame.image, t)
        except Exception as e:
            model(e)
            reading = SKIP
        label, out = reading, SKIP
        if reading is not SKIP:
            if hand.mode == "tilt" and reading is not None:
                reading = hand.tilt(reading, t, recentre)
                label = reading if reading is SKIP else hand.angles
            if reading is not SKIP:
                out = hand.update(reading, t, recentre)
        now = clock()
        if debug is not None and not debugged.hit:
            try:
                debug(t, "skip" if out is SKIP else "none" if label is None else "read", now)
            except Exception as e:
                debugged(e)
        if out is not SKIP:
            used, recentre = recentre, False
            sent, lead = out, None
            if not predict.hit:
                try:
                    sent = predictor.update(out, now, recentre=used, ramping=hand.ramping)
                except Exception as e:
                    predict(e)
                    sent = out
            if not leads.hit:
                try:
                    lead = marker.update(
                        out, sent, ramping=hand.ramping, calibrating=hand.calibrating, recentre=used
                    )
                except Exception as e:
                    leads(e)
                    lead = None
            send(
                sent,
                seen=hand.seen,
                calibrating=hand.calibrating,
                progress=hand.progress,
                lag_s=max(0.0, now - t),
                mode=hand.mode,
                lead=lead,
                view_lead=view_lead,
            )
        if now - shown >= JPEG_PERIOD_S:
            # every picture the model saw, so the tile stays fresh through a run of skips
            shown = now
            try:
                show(frame.image, sent, label, lead if view_lead else None)
            except Exception as e:
                # the view is display only, it must never stop the intents
                view(e)


def main() -> None:
    cfg = load()
    inp = cfg["input"]
    # a bad setting stops here, not on the first frame
    reading_for(inp["hand_mode"], inp)
    check_turns(inp)
    check_palm(inp)
    read = readings(inp)
    overhead = overhead_shape(cfg["rig"])
    cap = cv2.VideoCapture(find_camera(lambda s: s != overhead, "a webcam picture"))
    # a fresh capture can miss its first reads, and the grab thread stops on a miss
    if not any(cap.read()[0] for _ in range(WARMUP_READS)):
        raise RuntimeError("webcam sends no frames")
    hand = tracker(cfg)
    debug = debug_from_env()
    last = []
    landmarker = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )
    )

    def detect(img, t: float):
        last[:] = []  # a failed run must not leave the last hand drawn on a new picture
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000)
        )
        last[:] = [result]
        if debug is not None:
            debug.saw(result)
        return read[hand.mode](result) if result.hand_landmarks else None

    def view(img, intent, label, lead):
        # the tilt neutral is two angles, not a place in the image
        spot = hand.neutral if hand.mode == "palm" else None
        result = last[0] if last else None
        mirror = inp["hand_flip_x"]
        publish(frame_jpg(img, result, spot, label, intent, mirror, lead, mode=hand.mode, cfg=inp))

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.setblocking(False)
    frames = CameraSource(cap)
    print(f"hand -> 127.0.0.1:{inp['hand_port']}, hold still to set neutral, c re centres")
    try:
        run(
            frames,
            detect,
            hand,
            partial(send_intent, sock, port=inp["hand_port"]),
            partial(asked, sock),
            show=view,
            debug=debug,
        )
    except KeyboardInterrupt:
        pass
    finally:
        frames.close()
        landmarker.close()


if __name__ == "__main__":
    main()
