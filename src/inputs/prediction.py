import math
from collections import deque

from src.contracts import Intent
from src.inputs.one_euro import one_euro

SLOPE_MIN = 2  # captures a speed needs


def _clamp(v: float) -> float:
    return max(-1.0, min(1.0, v))


def _clamped(intent: Intent) -> Intent:
    # per axis like HandIntent, so full on both axes stays a full corner
    return Intent(_clamp(intent.x), _clamp(intent.y), intent.valid, intent.t_s)


class HandPredictor:
    """Advance consistent movement by at most one captured frame, never across a loss,
    a gap in captures or the ease in. The next measurement always wins."""

    def __init__(self, *, horizon_s: float = math.inf, gap_s: float | None = None):
        # horizon_s 0 sends the measurement as it is
        self.horizon_s = horizon_s
        self.gap_s = gap_s
        self.history: deque[Intent] = deque(maxlen=3)

    @classmethod
    def from_cfg(cls, cfg: dict) -> "HandPredictor":
        return cls(horizon_s=cfg["hand_predict_s"], gap_s=cfg["hand_predict_gap_s"])

    def update(
        self, intent: Intent, published_t: float, *, recentre: bool = False, ramping: bool = False
    ) -> Intent:
        if recentre or ramping:
            # the ease in is a made up movement, pushing it ahead would kick the plate
            self.history.clear()
        finite = all(math.isfinite(v) for v in (intent.x, intent.y, intent.t_s, published_t))
        if not intent.valid or not finite:
            self.history.clear()
            stamp = intent.t_s if math.isfinite(intent.t_s) else 0.0
            return Intent(0.0, 0.0, False, stamp)
        measured = _clamped(intent)
        if ramping or self.horizon_s <= 0:
            return measured
        if self.history and measured.t_s <= self.history[-1].t_s:
            self.history.clear()
            return measured
        gap = measured.t_s - self.history[-1].t_s if self.history else 0.0
        if self.gap_s is not None and gap > self.gap_s:
            # a speed from before a pause says nothing about now
            self.history.clear()
        self.history.append(measured)
        if len(self.history) < 3:
            return measured
        first, middle, last = self.history
        dt0, dt1 = middle.t_s - first.t_s, last.t_s - middle.t_s
        if not (math.isfinite(dt0) and math.isfinite(dt1)):
            self.history.clear()
            return measured
        horizon = min(max(0.0, published_t - last.t_s), dt0, dt1, self.horizon_s)

        def advance(axis: str) -> float:
            v0 = (getattr(middle, axis) - getattr(first, axis)) / dt0
            v1 = (getattr(last, axis) - getattr(middle, axis)) / dt1
            agrees = v0 > 0 and v1 > 0 or v0 < 0 and v1 < 0
            finite = math.isfinite(v0) and math.isfinite(v1)
            speed = math.copysign(min(abs(v0), abs(v1)), v1) if agrees and finite else 0.0
            return getattr(last, axis) + speed * horizon

        return _clamped(Intent(advance("x"), advance("y"), True, last.t_s))


class LeadMarker:
    """Where the hand is heading, lead_s ahead, for the page stick and the hand cam only.

    The speed is a least squares slope over the last lead_frames measured intents, smoothed by a
    one euro filter; a show/hide gap and a short fade keep it from flickering."""

    def __init__(self, cfg: dict):
        self.lead_s, self.frames, self.longest = cfg["lead_s"], cfg["lead_frames"], cfg["lead_max"]
        self.show_above, self.hide_below = cfg["lead_on"], cfg["lead_off"]
        self.fade_s, self.gap_s = cfg["lead_fade_s"], cfg["hand_predict_gap_s"]
        # one_euro reads the hand_ names, the speed gets its own numbers under them
        self.euro_cfg = {
            "hand_min_cutoff_hz": cfg["lead_min_cutoff_hz"],
            "hand_beta": cfg["lead_beta"],
            "hand_d_cutoff_hz": cfg["lead_d_cutoff_hz"],
        }
        self.reset()

    def reset(self) -> None:
        self.samples: deque[Intent] = deque(maxlen=max(SLOPE_MIN, self.frames))
        self._euro = (None, None)
        self.shown, self.alpha = False, 0.0

    def update(
        self,
        measured: Intent,
        sent: Intent,
        *,
        ramping: bool = False,
        calibrating: bool = False,
        recentre: bool = False,
    ) -> tuple[float, float, float] | None:
        """(tip x, tip y, alpha) in intent units, or None with nothing to show."""
        t = measured.t_s
        last = self.samples[-1].t_s if self.samples else None
        broken = not all(math.isfinite(v) for v in (measured.x, measured.y, t, sent.x, sent.y))
        old = last is not None and (t <= last or t - last > self.gap_s)
        off = self.frames < SLOPE_MIN or not measured.valid or calibrating or ramping or recentre
        if off or broken or old:
            # gone at once: a lost hand, a new neutral or a gap says nothing about where it heads
            self.reset()
            if off or broken:
                return None
        self.samples.append(measured)
        # a slope over a part filled window is mostly noise, a still hand would flash it
        if len(self.samples) < self.samples.maxlen:
            return None
        v = self._speed(t)
        if v is None:
            return None
        speed = math.hypot(*v)
        if speed > self.show_above:
            self.shown = True
        elif speed < self.hide_below:
            self.shown = False
        step = (t - last) / self.fade_s
        target = 1.0 if self.shown else 0.0
        self.alpha = max(self.alpha - step, min(self.alpha + step, target))
        if self.alpha <= 0:
            return None
        # a heading, not a landing spot: the stick is never longer than lead_max
        ox, oy = v[0] * self.lead_s, v[1] * self.lead_s
        scale = min(1.0, self.longest / math.hypot(ox, oy)) if (ox or oy) else 1.0
        return _clamp(sent.x + ox * scale), _clamp(sent.y + oy * scale), self.alpha

    def _speed(self, t: float) -> tuple[float, float] | None:
        ts = [s.t_s for s in self.samples]
        mean_t = sum(ts) / len(ts)
        spread = sum((u - mean_t) ** 2 for u in ts)
        if not spread > 0:
            return None

        def slope(axis: str) -> float:
            vs = [getattr(s, axis) for s in self.samples]
            mean_v = sum(vs) / len(vs)
            return sum((u - mean_t) * (v - mean_v) for u, v in zip(ts, vs, strict=True)) / spread

        euro = zip(self._euro, "xy", strict=True)
        out = [one_euro(s, slope(axis), t, self.euro_cfg) for s, axis in euro]
        self._euro = tuple(s for _, s in out)
        vx, vy = out[0][0], out[1][0]
        return (vx, vy) if math.isfinite(vx) and math.isfinite(vy) else None
