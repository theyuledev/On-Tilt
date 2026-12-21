import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.contracts import Intent
from src.inputs import hand_process
from src.inputs.hand import SKIP, HandIntent
from src.inputs.palm import PalmTilt, palm_center, palm_normal
from src.inputs.prediction import HandPredictor, LeadMarker
from src.io.settings import BASE, load
from src.loop import Loop
from src.web.server import make_app
from tests.unit.test_hand_angles import FLAT, mirror, right_side_down, rot_x, rot_y, world
from tests.unit.test_hand_lead import BARE, link, received, sweep  # noqa: F401
from tests.unit.test_hand_skip import Frames, settled

pytestmark = pytest.mark.unit

RIG = load(local=BASE)["rig"]
INPUT = load(local=BASE)["input"]
STALE_S = RIG["stale_intent_s"]
DT = 1 / 30
SPOTS = [SimpleNamespace(x=0.5 + 0.001 * k, y=0.5, z=0.0) for k in range(21)]
NO_HAND = SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[])


def seen(pts):
    # the model's result for a hand whose world points are pts
    return SimpleNamespace(hand_landmarks=[SPOTS], hand_world_landmarks=[world(pts)])


def broken():
    pts = FLAT.copy()
    pts[9, 2] = math.nan
    return seen(pts)


def play(pictures, mode="tilt", *, heard=None, show=None, cfg=INPUT):
    """The hand process on (stamp, result) pictures: [(stamp, intent)] sent, and the hand."""
    hand = HandIntent({**cfg, "hand_mode": mode}, stale_s=STALE_S)
    read = hand_process.readings(cfg)
    told = [list(m) for m in heard or []]
    sent, stamp = [], [0.0]

    def model(res, t):
        stamp[0] = t
        return read[hand.mode](res) if res.hand_landmarks else None

    hand_process.run(
        Frames(SimpleNamespace(image=res, t_s=t) for t, res in pictures),
        model,
        hand,
        lambda intent, **flags: sent.append((stamp[0], intent)),
        lambda: told.pop(0) if told else [],
        clock=lambda: stamp[0] + 0.03,
        **({"show": show} if show else {}),
    )
    return sent, hand


def timeline(*runs, t=0.0):
    """(result, count) runs at 30 fps: the pictures, and the stamp each run starts at."""
    pictures, starts = [], []
    for res, n in runs:
        starts.append(t)
        for _ in range(n):
            pictures.append((t, res))
            t += DT
    return pictures, starts


# calibrated on a flat right hand palm down, then steering 10 degrees right side down
STEERING = ((seen(FLAT), 40), (seen(right_side_down(FLAT, 10)), 20))


@pytest.mark.parametrize("skips", [5, 12], ids=["under stale", "past stale"])
def test_a_skip_run_past_stale_restarts_the_sign_and_eases_in_under_it_reads_on(skips):
    steep = seen(right_side_down(FLAT, 55))
    pictures, starts = timeline(*STEERING, (broken(), skips), (steep, 1), (steep, 1))
    sent, hand = play(pictures)
    by_t = dict(sent)
    before = [i for t, i in sent if t < starts[2]]
    assert before[-1].valid and before[-1].x == pytest.approx(0.4, abs=0.02)
    # a skip sends nothing, the app holds the last intent meanwhile
    assert not any(starts[2] <= t < starts[3] for t, _ in sent)
    if skips * DT > STALE_S:
        # past stale the filter and median start over, but the neutral is kept and so is the
        # side it was set on: the steep palm reads at once and eases in from zero
        first, second = by_t[starts[3]], by_t[starts[4]]
        assert first.valid and (first.x, first.y) == (0.0, 0.0)
        assert second.valid and second.x == pytest.approx(DT / INPUT["key_ramp_s"])
        assert len(hand._readings) == 2 and hand.palm.sign == hand.neutral_sign == 1.0
    else:
        # under it the sign holds, so the steep palm reads on and the median votes it in
        assert by_t[starts[3]].valid and by_t[starts[3]].x == pytest.approx(0.4, abs=0.02)
        assert by_t[starts[4]].valid and by_t[starts[4]].x > 0.9


def test_a_skip_run_past_stale_with_no_neutral_yet_picks_the_sign_afresh_in_the_entry_cone():
    steep = seen(right_side_down(FLAT, 55))
    pictures, starts = timeline((seen(FLAT), 10), (broken(), 12), (steep, 2))
    sent, hand = play(pictures)
    assert hand.neutral is None
    # past stale the sign is picked afresh, and 55 degrees is outside the entry cone
    assert not any(t >= starts[2] for t, _ in sent)
    assert hand.palm.sign is None and not hand.seen


def test_after_a_skip_run_past_stale_the_first_good_picture_eases_in_from_zero():
    back = seen(right_side_down(FLAT, 10))
    pictures, starts = timeline(*STEERING, (broken(), 12), (back, 20))
    sent, hand = play(pictures)
    neutral = [i for t, i in sent if t < starts[2]][-1]
    after = [i for t, i in sent if t >= starts[3]]
    assert after[0].valid and (after[0].x, after[0].y) == (0.0, 0.0)
    xs = [i.x for i in after]
    # eases back in, never past where it was before the skips
    assert all(b >= a - 1e-9 for a, b in zip(xs, xs[1:], strict=False))
    assert max(xs) <= neutral.x + 1e-3 and xs[-1] == pytest.approx(neutral.x, abs=0.02)
    assert hand.neutral == pytest.approx((0.0, 0.0), abs=1e-6)


@pytest.mark.parametrize("skips", [4, 12], ids=["under stale", "past stale"])
def test_a_hand_turned_over_during_a_skip_run_drops_the_neutral_and_never_steers_wrong(skips):
    over = seen(right_side_down(FLAT, 180))
    pictures, starts = timeline(*STEERING, (broken(), skips), (over, 60))
    sent, hand = play(pictures)
    assert hand.neutral_sign == -1.0 == hand.tilt_sign
    after = [i for t, i in sent if t >= starts[3]]
    assert not any(i.valid for i in after[:30])
    # the turned over palm sets its own neutral after a still second, and reads level there
    assert after[-1].valid and (after[-1].x, after[-1].y) == pytest.approx((0, 0), abs=1e-6)


def test_the_other_hand_swapped_in_without_a_lost_picture_starts_over():
    left = seen(right_side_down(mirror(FLAT), 10))
    pictures, starts = timeline(*STEERING, (left, 45))
    sent, hand = play(pictures)
    after = [i for t, i in sent if t >= starts[2]]
    # it never steers on the right hand's neutral, nor the wrong way, until its own is set
    assert not any(i.valid for i in after[:30])
    assert all(i.x >= 0 for i in after)
    assert hand.neutral_sign == -1.0 and hand.neutral == pytest.approx((10.0, 0.0), abs=0.1)


def test_a_recentre_while_outside_the_entry_cone_waits_for_a_palm_inside_it():
    steep, square, corner = (seen(right_side_down(FLAT, d)) for d in (55, 30, 57.5))
    pictures, starts = timeline((steep, 5), (square, 5), (corner, 30))
    sent, hand = play(pictures, heard=[[], [b"c"]])
    assert not any(t < starts[1] for t, _ in sent)
    first = dict(sent)[starts[1]]
    assert first.valid and (first.x, first.y) == (0.0, 0.0)
    # the neutral is the palm it waited for, and from there the span reaches the full tilt
    assert hand.neutral == pytest.approx((30.0, 0.0), abs=1e-6)
    assert sent[-1][1].x == 1.0


def test_a_mode_switch_with_a_recentre_pending_never_kicks_the_plate():
    palm = SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=0.6, y=0.5, z=0.0)] * 21],
        hand_world_landmarks=[world(right_side_down(FLAT, 10))],
    )
    resting = SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=0.5, y=0.5, z=0.0)] * 21],
        hand_world_landmarks=[world(right_side_down(FLAT, 10))],
    )
    still_spot = SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=math.nan, y=0.5, z=0.0)] * 21],
        hand_world_landmarks=[world(FLAT[:9])],  # a broken palm for either mode
    )
    pictures, starts = timeline((resting, 40), (palm, 20), (still_spot, 3), (palm, 40))
    told = [[]] * 60 + [[b"c"]] + [[]] * 2 + [[b"tilt"]]
    sent, hand = play(pictures, "palm", heard=told)
    assert hand.mode == "tilt"
    steering = [i for t, i in sent if t < starts[2]][-1]
    assert steering.valid and steering.x > 0.3
    after = [i for t, i in sent if t >= starts[3]]
    # the hand holds still in the new mode, so whatever the recentre does it reads level
    assert after and all(abs(i.x) < 1e-6 and abs(i.y) < 1e-6 for i in after)


def test_past_the_turn_cutoff_the_hand_is_lost_once_and_reads_again_back_inside_it(monkeypatch):
    monkeypatch.setattr(hand_process, "JPEG_PERIOD_S", 0.0)  # a view for every picture
    labels = []
    turned, back = seen(right_side_down(FLAT, 80)), seen(right_side_down(FLAT, 60))
    pictures, starts = timeline(*STEERING, (turned, 4), (back, 3))
    sent, hand = play(pictures, show=lambda img, intent, label, lead: labels.append(label))
    # the first turned picture is a lost hand, never the last angles; the sign goes with it,
    # and while it stays past the cutoff nothing reads and nothing is sent
    assert labels[-7:-3] == [None, SKIP, SKIP, SKIP]
    after = [i for t, i in sent if starts[2] <= t < starts[3]]
    assert len(after) == 1 and not after[0].valid
    # back inside the cutoff with the neutral kept it reads at once, on the neutral's side,
    # easing in from zero
    assert labels[-3:] == [pytest.approx((60.0, 0.0), abs=1e-6)] * 3
    back_in = [i for t, i in sent if t >= starts[3]]
    assert [i.valid for i in back_in] == [True] * 3 and (back_in[0].x, back_in[0].y) == (0, 0)
    assert 0 < back_in[1].x < back_in[2].x < 1 and hand.seen


def test_the_lead_still_shows_with_the_plate_look_ahead_off():
    off = {**INPUT, "hand_predict_s": 0.0}
    plain = sweep(off)
    leads = [f["lead"] for _, f in plain if f["lead"]]
    assert leads and all(all(math.isfinite(v) for v in lead) for lead in leads)
    assert all(-1 <= x <= 1 and -1 <= y <= 1 and 0 < a <= 1 for x, y, a in leads)
    # and the plate gets the measurement as it is
    measured = [i for i, _ in sweep({**off, "lead_frames": 1})]
    assert [i for i, _ in plain] == measured


def test_the_lead_fades_in_and_out_by_time_across_uneven_frame_gaps():
    marker = LeadMarker(BARE)
    fade = BARE["lead_fade_s"]
    gaps = [0.01, 0.05, 0.02, 0.06, 0.01, 0.03, 0.05, 0.01]
    speed = BARE["lead_on"] * 2
    t, x, ts, alphas = 0.0, 0.0, [], []
    for g in [0.0, *gaps]:
        t += g
        x += speed * g
        ts.append(t)
        out = marker.update(Intent(x, 0.0, True, t), Intent(x, 0.0, True, t))
        alphas.append(out[2] if out else 0.0)
    expect = [0.0] + [min(1.0, (u - ts[0]) / fade) for u in ts[1:]]
    assert alphas == pytest.approx(expect)
    # it fades out the same way once the hand slows under lead_off
    slow, out_ts, outs = BARE["lead_off"] / 2, [], []
    for g in gaps[:4]:
        t += g
        x += slow * g
        out_ts.append(t)
        out = marker.update(Intent(x, 0.0, True, t), Intent(x, 0.0, True, t))
        outs.append(out[2] if out else 0.0)
    assert outs == pytest.approx([max(0.0, 1 - (u - ts[-1]) / fade) for u in out_ts])


def test_whatever_the_stamps_the_model_only_gets_strictly_later_whole_ms():
    rng = np.random.default_rng(364)
    steps = rng.choice([0.0, 0.0004, 0.001, 0.0015, DT, -0.002, 1 / 15], size=400)
    stamps = list(1000.0 + np.cumsum(steps))
    called = []

    def model(res, t):
        called.append(int(t * 1000))
        return (0.5, 0.5)

    hand = HandIntent({**INPUT, "hand_mode": "palm"}, stale_s=STALE_S)
    hand_process.run(
        Frames(SimpleNamespace(image=None, t_s=t) for t in stamps),
        model,
        hand,
        lambda intent, **flags: None,
        clock=lambda: 2000.0,
    )
    assert len(called) > 50
    assert all(b > a for a, b in zip(called, called[1:], strict=False))


def test_the_look_ahead_carries_on_through_a_drop_to_15_fps_and_stays_one_capture_at_most():
    cap = INPUT["hand_predict_s"]
    speed, lag = 0.6, 0.03
    predictor = HandPredictor.from_cfg(INPUT)
    stamps = [k * DT for k in range(10)] + [9 * DT + k / 15 for k in range(1, 10)]
    ahead = []
    for t in stamps:
        out = predictor.update(Intent(speed * t, 0.0, True, t), t + lag)
        ahead.append((out.x - speed * t) / speed)
    for k, a in enumerate(ahead):
        assert -1e-9 <= a <= min(lag, cap) + 1e-9, k
    # three captures in, every one at either rate is pushed ahead the full horizon
    assert ahead[2:] == pytest.approx([min(lag, cap)] * (len(stamps) - 2))
    # and a stop at 15 fps overshoots by at most one step, gone at the next capture
    t = stamps[-1]
    held = speed * t
    for k in (1, 2):
        out = predictor.update(Intent(held, 0.0, True, t + k / 15), t + k / 15 + lag)
        assert out.x - held <= speed * min(lag, cap) + 1e-9
    assert out.x == pytest.approx(held)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_palm_spot_that_is_not_a_number_is_skipped_and_changes_nothing(bad):
    hand, t = settled(3)
    for spot in ((bad, 0.5), (0.5, bad)):
        before = copy.deepcopy(hand.__dict__)
        assert hand.update(spot, t) is SKIP
        assert hand.__dict__ == before
    marks = [SimpleNamespace(x=bad, y=0.5, z=0.0)] + SPOTS[1:]
    assert palm_center(marks) is SKIP


def test_huge_palm_spots_never_leave_the_unit_square_and_one_alone_is_voted_out():
    hand, t = settled(3)
    out = hand.update((1e6, -1e6), t)
    assert out.valid and (out.x, out.y) == (0.0, 0.0)
    for k in range(1, 4):
        out = hand.update((1e6, -1e6), t + k * DT)
        assert out is SKIP or (abs(out.x) <= 1 and abs(out.y) <= 1)
    # spots so big their mean overflows read as broken, not as a corner
    assert palm_center([SimpleNamespace(x=1e308, y=1e308, z=0.0)] * 21) is SKIP


@pytest.mark.parametrize("scale", [1e-150, 1e-6, 1.0, 1e6, 1e150])
def test_any_size_of_palm_reads_as_a_finite_tilt_or_a_skip(scale):
    rng = np.random.default_rng(int(abs(math.log10(scale))))
    tilt = PalmTilt.from_cfg(INPUT)
    for _ in range(50):
        turn = rot_y(rng.uniform(-60, 60)) @ rot_x(rng.uniform(-60, 60))
        pts = (FLAT + rng.normal(0, 0.003, FLAT.shape)) @ turn.T * scale
        n = palm_normal(world(pts), INPUT["hand_min_spread"])
        if n is SKIP:
            continue
        assert np.linalg.norm(n) == pytest.approx(1.0)
        tilt.reset()
        out = tilt.read(n)
        assert out in (SKIP, None) or all(math.isfinite(v) for v in out)


def calibrated_flat():
    hand = HandIntent({**INPUT, "hand_mode": "tilt"}, stale_s=STALE_S)
    flat = palm_normal(world(FLAT), None)
    t = 0.0
    for _ in range(40):
        hand.update(hand.tilt(flat, t), t)
        t += DT
    assert hand.neutral is not None
    return hand, t


def test_a_palm_outside_the_entry_cone_after_a_loss_changes_nothing():
    # with no neutral to keep the side of: lost while still holding still for the first one
    hand = HandIntent({**INPUT, "hand_mode": "tilt"}, stale_s=STALE_S)
    flat = palm_normal(world(FLAT), None)
    t = 0.0
    for _ in range(10):
        hand.update(hand.tilt(flat, t), t)
        t += DT
    hand.update(None, t)
    assert hand.neutral is None and hand.calibrating is False
    steep = palm_normal(world(right_side_down(FLAT, 60)), None)
    before = copy.deepcopy(hand.__dict__)
    assert hand.tilt(steep, t + DT) is SKIP
    assert hand.__dict__ == before


def test_a_palm_outside_the_entry_cone_after_a_short_loss_reads_on_the_neutral_side():
    hand, t = calibrated_flat()
    hand.update(None, t)
    steep = palm_normal(world(right_side_down(FLAT, 60)), None)
    assert hand.tilt(steep, t + DT) == pytest.approx((60.0, 0.0), abs=1e-6)
    assert hand.palm.sign == hand.neutral_sign == 1.0


def test_a_kill_and_a_lead_switch_in_one_message_both_happen():
    from tests.unit.test_hand_lead import Switch

    loop = Loop(load(), Switch())
    loop.arm()
    with TestClient(make_app(loop)).websocket_connect("/ws") as ws:
        ws.send_json({"kill": True, "hand_lead_view": False, "arm": True})
        ws.receive_json()
    assert loop.safety.killing or not loop.safety.armed
    assert loop.hand.told == [False]


def test_a_lead_switch_with_no_hand_process_is_quietly_ignored(capsys):
    loop = Loop(load())
    with TestClient(make_app(loop)).websocket_connect("/ws") as ws:
        ws.send_json({"hand_lead_view": True})
        snap = ws.receive_json()
    assert snap["hand_lead"] is None and snap["hand_lead_view"] is None
    assert "dropped" not in capsys.readouterr().out


def test_odd_lead_view_values_from_the_hand_process_read_as_unknown(link):  # noqa: F811
    hand_in, sender = link
    for view in ("yes", 1.0, [True], {"on": True}):
        assert received(hand_in, sender, lead=(0.1, 0.2, 0.5), view_lead=view) == (
            (0.1, 0.2, 0.5),
            None,
        )
    for lead in ((0.1, 0.2, 0.5, 0.9), ("0.1", 0.2, 0.5), ([0.1], 0.2, 0.5)):
        assert received(hand_in, sender, lead=lead, view_lead=False) == (None, False)


@pytest.mark.xfail(
    strict=True,
    reason="hand_process.run builds LeadMarker outside the lead's fault guard, so a lead "
    "setting it cannot take (lead_frames = 5.0 in a hand edited local file) stops the hand",
)
def test_a_lead_that_cannot_be_built_switches_itself_off_and_the_hand_steers_on(capsys):
    plain = [i for i, _ in sweep(INPUT)]
    sent = sweep({**INPUT, "lead_frames": 5.0})
    assert [i for i, _ in sent] == plain and all(f["lead"] is None for _, f in sent)
    assert capsys.readouterr().out.count("lead off") == 1
