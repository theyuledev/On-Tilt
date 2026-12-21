import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.inputs import hand_process
from src.inputs.hand import SKIP, HandIntent
from src.inputs.hand_view import JPEG_PERIOD_S, frame_jpg, publish
from src.inputs.palm import palm_spread
from src.io.settings import BASE, load
from tests.unit.test_hand import CFG
from tests.unit.test_hand_angles import FLAT, right_side_down, world

pytestmark = pytest.mark.unit

RIG = load(local=BASE)["rig"]
INPUT = load(local=BASE)["input"]
DT = 1 / 30
SHOW_S = 1.5 * JPEG_PERIOD_S  # one picture per view


class Frames:
    """Pictures with their capture stamps; the image is the model's whole result."""

    def __init__(self, pictures):
        self.left = list(pictures)

    @property
    def running(self):
        return bool(self.left)

    def read(self):
        return self.left.pop(0)


def result(i, mode, broken=False):
    # a hand that drifts slowly, as the model's result for picture i
    spots = [
        SimpleNamespace(x=0.4 + 0.004 * i + 0.01 * k, y=0.6 - 0.01 * k, z=0.0) for k in range(21)
    ]
    pts = right_side_down(FLAT, 10 * math.sin(i / 6))
    if broken and mode == "tilt":
        pts = pts.copy()
        pts[9, 2] = math.nan
    if broken and mode == "palm":
        spots[5] = SimpleNamespace(x=math.nan, y=0.5, z=0.0)
    return SimpleNamespace(hand_landmarks=[spots], hand_world_landmarks=[world(pts)])


def play(pictures, mode, *, heard=(), show=None, detect=None):
    """Runs the hand process on (stamp, result) pictures: what it sent, and the hand after."""
    hand = HandIntent({**INPUT, "hand_mode": mode}, stale_s=RIG["stale_intent_s"])
    read = hand_process.readings(INPUT)
    told = [list(m) for m in heard]
    sent, stamp = [], [0.0]

    def model(res, t):
        stamp[0] = t
        return read[hand.mode](res) if res.hand_landmarks else None

    hand_process.run(
        Frames(SimpleNamespace(image=res, t_s=t) for t, res in pictures),
        detect or model,
        hand,
        lambda intent, **flags: sent.append((intent, flags)),
        lambda: told.pop(0) if told else [],
        clock=lambda: stamp[0] + 0.03,
        **({"show": show} if show else {}),
    )
    return sent, hand


@pytest.mark.parametrize("mode", ["tilt", "palm"])
def test_a_broken_picture_reads_exactly_like_it_was_never_taken(mode):
    bad = 60
    taken = [(i * DT, result(i, mode, broken=i == bad)) for i in range(90)]
    deleted = taken[:bad] + taken[bad + 1 :]
    recentre = [[b"c"]]
    sent, hand = play(taken, mode, heard=recentre)
    kept, clean = play(deleted, mode, heard=recentre)
    assert sent == kept and any(i.valid and (i.x or i.y) for i, _ in sent)
    assert hand.__dict__ == clean.__dict__
    # and the hand right after it is the hand right before it
    _, before = play(taken[:bad], mode, heard=recentre)
    _, after = play(taken[: bad + 1], mode, heard=recentre)
    assert after.__dict__ == before.__dict__


def test_repeated_older_and_same_ms_stamps_never_reach_the_model_and_send_nothing():
    stamps = [1.0, 1.0, 0.9, 1.0004, math.nan, math.inf, -math.inf, 1.1, 1.1, 1.2]
    called = []

    def model(res, t):
        called.append(t)
        return (0.5, 0.5)

    sent, _ = play([(t, result(0, "palm")) for t in stamps], "palm", detect=model)
    assert called == [1.0, 1.1, 1.2]
    assert [i.t_s for i, _ in sent] == called


def test_a_model_error_skips_that_picture_prints_once_and_the_hand_carries_on(capsys):
    called = []

    def model(res, t):
        called.append(t)
        if len(called) in (3, 5):
            raise ValueError("Input timestamp must be monotonically increasing.")
        return (0.5, 0.5)

    sent, _ = play([(i * DT, result(0, "palm")) for i in range(8)], "palm", detect=model)
    assert len(called) == 8 and len(sent) == 6
    assert [i.t_s for i, _ in sent] == [t for k, t in enumerate(called) if k not in (2, 4)]
    out = capsys.readouterr().out
    assert out.count("hand model failed") == 1 and "monotonically" in out


def test_the_hand_cam_keeps_publishing_through_a_run_of_skips():
    shows = []
    pictures = [(i * SHOW_S, result(i, "tilt", broken=i >= 5)) for i in range(40)]
    sent, _ = play(pictures, "tilt", show=lambda img, intent, label, lead: shows.append(label))
    assert len(sent) == 5 and len(shows) == 40
    assert shows[5:] == [SKIP] * 35


def test_a_hand_with_no_world_points_is_skipped_and_the_view_stays_on(tmp_path, capsys):
    path = tmp_path / "hand.jpg"
    spots = result(0, "palm").hand_landmarks
    odd = [
        SimpleNamespace(hand_landmarks=spots, hand_world_landmarks=[]),
        SimpleNamespace(hand_landmarks=spots, hand_world_landmarks=[world(FLAT[:9])]),
        SimpleNamespace(hand_landmarks=[spots[0][:9]], hand_world_landmarks=[]),
        SimpleNamespace(
            hand_landmarks=[[SimpleNamespace(x=math.nan, y=0.5, z=0.0)] * 21],
            hand_world_landmarks=[],
        ),
    ]
    read = hand_process.readings(INPUT)
    assert [read["tilt"](r) for r in odd] == [SKIP] * 4
    assert [read["palm"](r) for r in odd[2:]] == [SKIP] * 2
    img = np.zeros((48, 64, 3), np.uint8)

    def view(res, intent, label, lead):
        publish(frame_jpg(img, res, None, label, intent, False, lead, mode="tilt", cfg=INPUT), path)
        views.append(path.stat().st_mtime_ns)

    views = []
    pictures = [(i * SHOW_S, odd[i % len(odd)]) for i in range(8)]
    sent, _ = play(pictures, "tilt", show=view)
    assert sent == [] and len(views) == 8
    assert "off" not in capsys.readouterr().out


def settled(median_n):
    # a palm mode hand at rest on its neutral, the filter passing straight through
    hand = HandIntent({**CFG, "hand_median_n": median_n})
    t = 0.0
    while hand.neutral is None:
        hand.update((0.5, 0.5), t)
        t += DT
    return hand, t


@pytest.mark.parametrize("held_on", ["dropped", "skipped"])
def test_a_recentre_on_a_dropped_or_skipped_picture_applies_on_the_next_used_one(held_on):
    hand, t = settled(3)
    first = math.nan if held_on == "dropped" else t + DT
    readings = iter([SKIP, (0.6, 0.6)] if held_on == "skipped" else [(0.6, 0.6)])
    told = [[b"c"]]
    hand_process.run(
        Frames(SimpleNamespace(image=None, t_s=s) for s in (first, t + 2 * DT)),
        lambda img, t: next(readings),
        hand,
        lambda intent, **flags: None,
        lambda: told.pop(0) if told else [],
        clock=lambda: 99.0,
    )
    assert hand.neutral == pytest.approx((0.6, 0.6))


def test_a_recentre_on_a_no_hand_picture_is_dropped_as_before():
    hand, t = settled(3)
    neutral = hand.neutral
    readings = iter([None, (0.6, 0.6)])
    told = [[b"c"]]
    hand_process.run(
        Frames(SimpleNamespace(image=None, t_s=t + k * DT) for k in range(2)),
        lambda img, t: next(readings),
        hand,
        lambda intent, **flags: None,
        lambda: told.pop(0) if told else [],
        clock=lambda: 99.0,
    )
    assert hand.neutral == neutral


def test_a_one_frame_spike_is_voted_out_and_a_ramp_comes_one_frame_later():
    hand, t = settled(3)
    outs = [
        hand.update((0.5 + CFG["hand_span"], 0.5) if k == 5 else (0.5, 0.5), t + k * DT)
        for k in range(10)
    ]
    assert all(o.valid and (o.x, o.y) == (0.0, 0.0) for o in outs)

    def ramp(median_n):
        h, t = settled(median_n)
        return [h.update((0.5 + 0.01 * k, 0.5), t + k * DT).x for k in range(12)]

    plain, voted = ramp(1), ramp(3)
    assert plain[-1] > 0.4
    assert voted == pytest.approx([0.0, *plain[:-1]], abs=1e-6)


def test_a_gap_in_captures_resets_the_filter_and_median_keeps_the_neutral_side_eases_in():
    hand = HandIntent(INPUT, stale_s=RIG["stale_intent_s"])
    t = 0.0
    tilted = palm_normal_at(20)
    for _ in range(40):
        hand.update(hand.tilt(palm_normal_at(0), t), t)
        t += DT
    for _ in range(10):
        out = hand.update(hand.tilt(tilted, t), t)
        t += DT
    assert out.valid and out.x > 0 and hand.palm.sign is not None
    # 55 degrees reads on while the sign is held, and after a gap too, on the neutral's side
    assert copy.deepcopy(hand).tilt(palm_normal_at(55), t) == pytest.approx((55.0, 0.0))
    t += RIG["stale_intent_s"] + DT
    before = copy.deepcopy(hand.__dict__)
    # the neutral is kept, so is the side it was set on: 55 degrees reads at once
    assert hand.tilt(palm_normal_at(55), t) == pytest.approx((55.0, 0.0))
    assert hand._euro == (None, None) and not hand._readings
    assert hand.neutral == before["neutral"] and not hand.seen
    assert hand.palm.sign == hand.neutral_sign == 1.0
    first = hand.update(hand.angles, t)
    assert first.valid and (first.x, first.y) == (0.0, 0.0)
    assert list(hand._readings) == [pytest.approx((55.0, 0.0))]


def test_a_gap_in_captures_with_no_neutral_yet_picks_the_sign_afresh_in_the_entry_cone():
    hand = HandIntent(INPUT, stale_s=RIG["stale_intent_s"])
    t = 0.0
    for _ in range(10):
        hand.update(hand.tilt(palm_normal_at(0), t), t)
        t += DT
    assert hand.neutral is None and hand.palm.sign == 1.0
    t += RIG["stale_intent_s"]
    before = copy.deepcopy(hand.__dict__)
    assert hand.tilt(palm_normal_at(55), t) is SKIP
    assert hand.palm.sign is None and hand._euro == (None, None) and not hand._readings
    assert hand.neutral is None and not hand.seen and hand._samples == []
    assert before["palm"].sign == 1.0


def palm_normal_at(roll):
    return (math.sin(math.radians(roll)), 0.0, -math.cos(math.radians(roll)))


def test_a_reading_too_big_for_the_filter_is_skipped_never_a_full_tilt():
    hand, t = settled(3)
    huge = (1e308, 0.5)
    # one is voted out by the median, two get through and overflow the filter
    first = hand.update(huge, t)
    assert first.valid and (first.x, first.y) == (0.0, 0.0)
    assert hand.update(huge, t + DT) is SKIP
    assert hand._euro == (None, None) and not hand._readings
    after = hand.update((0.5, 0.5), t + 2 * DT)
    assert after.valid and (after.x, after.y) == (0.0, 0.0)


def debugged(debug, pictures):
    """The hand process as main() runs it with a debug line: the intents sent."""
    hand = HandIntent({**INPUT, "hand_mode": "tilt"}, stale_s=RIG["stale_intent_s"])
    read = hand_process.readings(INPUT)
    sent, stamp = [], [0.0]

    def model(res, t):
        stamp[0] = t
        if debug is not None:
            debug.saw(res)
        return read[hand.mode](res) if res.hand_landmarks else None

    hand_process.run(
        Frames(SimpleNamespace(image=res, t_s=t) for t, res in pictures),
        model,
        hand,
        lambda intent, **flags: sent.append(intent),
        clock=lambda: stamp[0] + 0.03,
        debug=debug,
    )
    return sent


NONE = SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[])
# 2.1 s at 30 fps: a hand, a run of broken palms, and a few pictures with no hand
MIXED = [
    (i * DT, NONE if 50 <= i < 55 else result(i, "tilt", broken=20 <= i < 26)) for i in range(63)
]


def test_hand_debug_prints_a_line_a_second_only_when_asked(monkeypatch, capsys):
    monkeypatch.setenv("HAND_DEBUG", "0")  # set, so a line in .env can't turn it on
    assert hand_process.debug_from_env() is None
    quiet = debugged(None, MIXED)
    assert "hand debug" not in capsys.readouterr().out
    monkeypatch.setenv("HAND_DEBUG", "1")
    debug = hand_process.debug_from_env()
    assert debug is not None
    # the line is display only: the same intents go out with it on
    assert debugged(debug, MIXED) == quiet
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("hand debug")]
    assert len(lines) == 2
    assert "read 25 skip 6 none 0" in lines[0] and "skips so far 6" in lines[0]
    assert "skip 0 none 5" in lines[1] and "skips so far 6" in lines[1]
    assert "lag 30 ms" in lines[0] and "30.0 fps" in lines[0]
    spread = palm_spread(world(FLAT))
    assert f"s1/s0 min {spread:.2f}" in lines[0]


def test_a_broken_debug_line_says_so_once_and_the_hand_steers_on(capsys):
    class Broken(hand_process.HandDebug):
        def __call__(self, *a):
            raise ZeroDivisionError("debug")

    quiet = debugged(None, MIXED)
    assert debugged(Broken(), MIXED) == quiet
    assert capsys.readouterr().out == "hand debug off: ZeroDivisionError('debug')\n"


def test_a_debug_line_that_cannot_print_switches_itself_off_and_stops_its_work(monkeypatch, capsys):
    fits = []
    real = hand_process.palm_spread
    monkeypatch.setattr(hand_process, "palm_spread", lambda w: fits.append(1) or real(w))

    def full(line):
        raise OSError("stdout gone")

    debug = hand_process.HandDebug(say=full)
    quiet = debugged(None, MIXED)
    assert debugged(debug, MIXED) == quiet
    assert capsys.readouterr().out == "hand debug off: OSError('stdout gone')\n"
    # the first line was due a second in, after that no picture pays for the fit
    assert not debug.on and len(fits) == 31
