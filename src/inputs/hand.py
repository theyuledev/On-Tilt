import json
import math
import socket
import time
from collections import deque
from dataclasses import asdict
from statistics import median

from src.contracts import Intent
from src.inputs.one_euro import one_euro
from src.inputs.palm import (  # noqa: F401
    PALM,
    SKIP,
    PalmTilt,
    Skip,
    palm_angles,
    palm_center,
    palm_normal,
)

RECENTRE = b"c"
LEAD = {True: b"lead 1", False: b"lead 0"}
SPAN = {"tilt": "hand_tilt_span_deg", "palm": "hand_span"}
# the largest udp datagram there is, so a packet is never cut short and thrown away
UDP_MAX = 65535


def _clamp(v: float) -> float:
    return max(-1.0, min(1.0, v))


def signs(cfg: dict) -> tuple[float, float]:
    # webcam above the hand looking down, image top away from the player, not mirrored:
    # tilt: right side down reads roll +, fingertips down reads pitch -
    # palm: image x is the player's right, image y points back at the player
    return (-1.0 if cfg["hand_flip_x"] else 1.0), (1.0 if cfg["hand_flip_y"] else -1.0)


def _finite(v) -> bool:
    try:
        return math.isfinite(v)
    except (TypeError, OverflowError):  # not a number, or an int too big for a float
        return False


def _number(v) -> bool:
    return not isinstance(v, bool) and _finite(v)


class HandIntent:
    """Palm tilt in degrees or palm spot in the image -> intent from -1 to 1.

    A broken reading or capture stamp comes back as SKIP and leaves every bit of state alone."""

    def __init__(self, cfg: dict, *, stale_s: float | None = None):
        self.cfg = cfg
        # a longer gap between used captures is a lost hand; None leaves gaps to the neutral rules
        self.stale_s = stale_s
        self.seen = False
        self.palm = PalmTilt.from_cfg(cfg)
        self.set_mode(cfg["hand_mode"])

    def set_mode(self, mode: str) -> None:
        # tilt reads degrees and palm reads image fractions, so neutral and filter start over
        self.mode, self.span = mode, self.cfg[SPAN[mode]]
        self.neutral: tuple[float, float] | None = None
        self.neutral_sign: float | None = None
        self._samples: list[tuple[float, float, float]] = []
        self._last_seen: float | None = None
        self._used: float | None = None
        self._gapped: float | None = None
        self._euro = (None, None)
        self._readings = deque(maxlen=self.cfg["hand_median_n"])
        self._appear = 0.0
        self.palm.reset()
        self.angles: tuple[float, float] | None = None
        self.tilt_sign: float | None = None

    @property
    def calibrating(self) -> bool:
        return self.seen and self.neutral is None

    @property
    def progress(self) -> float:
        # how far through the hold still window, full once the neutral is set
        if self.neutral is not None:
            return 1.0
        if not self._samples:
            return 0.0
        return min(1.0, (self._samples[-1][0] - self._samples[0][0]) / self.cfg["neutral_s"])

    @property
    def ramping(self) -> bool:
        # still easing in after the hand showed up or the neutral moved
        return self._used is not None and self._used - self._appear < self.cfg["key_ramp_s"]

    def _new(self, t) -> bool:
        return _finite(t) and (self._used is None or t > self._used)

    def tilt(self, normal, t: float, recentre: bool = False) -> tuple[float, float] | Skip | None:
        """Palm normal -> (roll, pitch) degrees, SKIP, or None past the turn cutoff.
        Runs before update in tilt mode; only update moves the stamp on."""
        if not self._new(t):
            return SKIP
        self._gap(t)
        # back from a short dropout the hand keeps the side its neutral was set on; a recentre
        # waits for a square palm, so the new neutral leaves the span before the cutoff
        kept = self.neutral is not None and self.neutral_sign is not None
        keep = self.neutral_sign if self.palm.sign is None and kept and not recentre else None
        angles = self.palm.read(normal, keep)
        if angles is SKIP:
            return SKIP
        self.angles, self.tilt_sign = angles, self.palm.sign
        return angles

    def update(
        self, reading: tuple[float, float] | None, t: float, recentre: bool = False
    ) -> Intent | Skip:
        if not self._new(t):
            return SKIP
        if reading is not None and not all(_finite(v) for v in reading):
            return SKIP
        out = self._update(reading, t, recentre)
        if out is not SKIP:
            self._used = t
        return out

    def _update(self, reading, t: float, recentre: bool) -> Intent | Skip:
        cfg = self.cfg
        if reading is None:
            return self._lost(t)
        self._gap(t)
        if (
            self.mode == "tilt"
            and self.neutral is not None
            and None not in (self.neutral_sign, self.tilt_sign)
            and self.tilt_sign != self.neutral_sign
        ):
            # the other hand, or the hand turned over: its neutral means nothing now
            self.neutral, self.neutral_sign = None, None
            self._samples = []

        was_seen, self.seen = self.seen, True
        self._last_seen = t
        if not was_seen:
            self._appear = t
        if recentre:
            self._euro = (None, None)
            self._readings.clear()
        at = self._smooth(reading, t)
        if not all(math.isfinite(v) for v in at):
            # only a broken stage upstream gets here, and it must never clamp to a full tilt
            self._euro = (None, None)
            self._readings.clear()
            return SKIP
        if recentre:
            self._set_neutral(at, t)
        if self.neutral is None:
            self._samples.append((t, *at))
            if not self._lock_neutral(t):
                return Intent(x=0.0, y=0.0, valid=False, t_s=t)

        sx, sy = signs(cfg)
        # ease in after the hand shows up or the neutral moves, so the plate never jumps
        ramp_s = cfg["key_ramp_s"]
        ramp = min(1.0, (t - self._appear) / ramp_s) if ramp_s > 0 else 1.0
        x = _clamp(sx * (at[0] - self.neutral[0]) / self.span) * ramp
        y = _clamp(sy * (at[1] - self.neutral[1]) / self.span) * ramp
        return Intent(x=x, y=y, valid=True, t_s=t)

    def _gap(self, t: float) -> None:
        # a long gap in captures is a lost hand; once per stamp, so tilt then update agree
        if self.stale_s is None or self._last_seen is None or self._gapped == t:
            return
        if t - self._last_seen > self.stale_s:
            self._gapped = t
            self._lost(t)
            self._samples = []  # time nobody saw cannot count towards a neutral

    def _lost(self, t: float) -> Intent:
        self.seen = False
        self._euro = (None, None)
        self._readings.clear()
        self.palm.reset()
        self.angles = self.tilt_sign = None
        gone = t - self._last_seen if self._last_seen is not None else 0.0
        if gone > self.cfg["neutral_s"]:
            self._samples = []
        # a short dropout keeps the neutral so the player does not hold still again
        if gone > self.cfg["neutral_keep_s"]:
            self.neutral, self.neutral_sign = None, None
        return Intent(x=0.0, y=0.0, valid=False, t_s=t)

    def _smooth(self, reading: tuple[float, float], t: float) -> tuple[float, float]:
        # a median of the last few readings first, so one wild pose never opens the filter
        self._readings.append(reading)
        if len(self._readings) == self._readings.maxlen:
            reading = tuple(median(vs) for vs in zip(*self._readings, strict=True))
        # filtered in spans so hand_beta means the same in both modes
        out = [
            one_euro(s, v / self.span, t, self.cfg)
            for s, v in zip(self._euro, reading, strict=True)
        ]
        self._euro = tuple(s for _, s in out)
        return out[0][0] * self.span, out[1][0] * self.span

    def _lock_neutral(self, t: float) -> bool:
        # a full window of a still hand sets neutral, a moving hand throws the window away
        if t - self._samples[0][0] < self.cfg["neutral_s"]:
            return False
        xs = [s[1] for s in self._samples]
        ys = [s[2] for s in self._samples]
        self._samples = []
        still = self.span / 4
        if max(xs) - min(xs) >= still or max(ys) - min(ys) >= still:
            return False
        self._set_neutral((sum(xs) / len(xs), sum(ys) / len(ys)), t)
        return True

    def _set_neutral(self, at: tuple[float, float], t: float) -> None:
        self.neutral, self.neutral_sign = at, self.tilt_sign
        self._samples = []
        self._appear = t


def asked(sock: socket.socket) -> list[bytes]:
    # the app answers on the sending socket: the re centre key, or a hand mode by name
    msgs = []
    while True:
        try:
            msgs.append(sock.recv(16))
        except BlockingIOError:
            return msgs


def send_intent(
    sock: socket.socket,
    intent: Intent,
    port: int,
    *,
    seen: bool,
    calibrating: bool,
    progress: float = 0.0,
    lag_s: float | None = None,
    mode: str | None = None,
    lead: tuple[float, float, float] | None = None,
    view_lead: bool | None = None,
) -> None:
    msg = {**asdict(intent), "seen": seen, "calibrating": calibrating, "progress": progress}
    if lag_s is not None:
        msg["lag_s"] = lag_s
    if mode is not None:
        msg["mode"] = mode
    if lead is not None or view_lead is not None:
        msg["lead"] = list(lead) if lead is not None else None
        msg["view_lead"] = view_lead
    sock.sendto(json.dumps(msg).encode(), ("127.0.0.1", port))


def _lead(raw) -> tuple[float, float, float] | None:
    # display only: anything but three finite numbers is no lead
    ok = isinstance(raw, list) and len(raw) == 3
    ok = ok and all(not isinstance(v, bool) and _finite(v) for v in raw)
    return tuple(float(v) for v in raw) if ok else None


def _odd(msg: dict) -> str | None:
    """The first optional field of the wrong kind, if any."""
    kinds = {
        "seen": lambda v: isinstance(v, bool),
        "calibrating": lambda v: isinstance(v, bool),
        "progress": _number,
        "lag_s": _number,
        "mode": lambda v: isinstance(v, str) and v in SPAN,
    }
    return next((k for k, ok in kinds.items() if k in msg and not ok(msg[k])), None)


class HandInput:
    """App side: keeps the newest intent the hand process sent. No packet can stop the app: one
    that is not whole and sane is dropped and counted, and the last good intent stays."""

    def __init__(self, port: int, *, clock=time.monotonic, ahead_s: float | None = None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]
        # a stamp further ahead than ahead_s would stay fresh for ever; None takes any stamp
        self.clock, self.ahead_s = clock, ahead_s
        self.dropped = 0
        self._tell_failed = False
        self._intent = Intent(x=0.0, y=0.0, valid=False, t_s=0.0)
        self._peer = None
        self.seen = self.calibrating = False
        self.progress = 0.0
        self.lag_s: float | None = None
        self.mode: str | None = None  # the hand mode wanted, the sender's own until one is set
        # where the hand is heading as x, y, alpha, and whether the hand cam draws it
        self.lead: tuple[float, float, float] | None = None
        self.view_lead: bool | None = None
        self._want_lead: bool | None = None

    def latest(self) -> Intent:
        while True:
            try:
                data, peer = self.sock.recvfrom(UDP_MAX)
            except BlockingIOError:
                return self._intent
            msg = self._parse(data)
            if msg is None:
                continue
            # only a whole packet says who to answer and what the flags are
            self._peer = peer
            # an intent at all means a palm was there, older senders only send the intent
            self.seen = msg.get("seen", True)
            self.calibrating = msg.get("calibrating", False)
            self.progress = msg.get("progress", 0.0)
            self.lag_s = msg.get("lag_s")
            self._heard(msg.get("mode"))
            self.lead = _lead(msg.get("lead"))
            view_lead = msg.get("view_lead")
            self.view_lead = view_lead if isinstance(view_lead, bool) else None
            if self._want_lead is not None and self.view_lead not in (None, self._want_lead):
                self._tell(LEAD[self._want_lead])
            # built by name, so a field a newer sender adds is never a crash here
            self._intent = Intent(x=msg["x"], y=msg["y"], valid=msg["valid"], t_s=msg["t_s"])

    def _parse(self, data: bytes) -> dict | None:
        """The packet when the whole of it is good, else None and it counts as dropped."""
        try:
            # utf-8 only: json.loads would guess utf-16 or 32 from the bytes and take it
            msg = json.loads(data.decode("utf-8"))
            if not isinstance(msg, dict):
                why = "not a json object"
            elif missing := [k for k in ("x", "y", "valid", "t_s") if k not in msg]:
                why = f"no {missing[0]}"
            elif not all(_number(msg[k]) for k in ("x", "y", "t_s")):
                why = "x, y or t_s is not a finite number"
            elif abs(msg["x"]) > 1 or abs(msg["y"]) > 1:
                # an intent runs from -1 to 1, past it the tilt grows without bound
                why = "x or y past 1"
            elif not isinstance(msg["valid"], bool):
                why = "valid is not a bool"
            elif odd := _odd(msg):
                why = f"{odd} is the wrong kind"
            elif self.ahead_s is not None and msg["t_s"] > self.clock() + self.ahead_s:
                why = "stamped in the future"
            else:
                return msg
        except Exception as e:
            # dropping it is the whole point here, whatever the packet did to the parser
            why = repr(e)
        if not self.dropped:
            print(f"hand packet dropped: {why}")
        self.dropped += 1
        return None

    def _heard(self, mode: str | None) -> None:
        if self.mode is None:
            self.mode = mode
        elif mode is not None and mode != self.mode:
            # a restarted or deaf sender is told again until it switches
            self._tell(self.mode.encode())

    def _tell(self, data: bytes) -> None:
        if self._peer is None:
            return
        try:
            self.sock.sendto(data, self._peer)
        except OSError as e:
            # a full send buffer or a gone peer: the next packet asks again, the loop goes on
            if not self._tell_failed:
                print(f"hand message not sent: {e!r}")
            self._tell_failed = True

    def recentre(self) -> None:
        self._tell(RECENTRE)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._tell(mode.encode())

    def show_lead(self, on: bool) -> None:
        # the hand cam's lead marker, display only, so it switches while armed too
        self._want_lead = on
        self._tell(LEAD[on])

    def close(self) -> None:
        self.sock.close()
