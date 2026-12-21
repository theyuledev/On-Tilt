"""Hand settings a hand edited file can get wrong: a lead setting of the wrong kind only switches
the lead off, and the palm cone and cutoff stop at 80 degrees on the page and in the hand
process alike."""

import math

import pytest

from src.inputs import hand_process
from src.inputs.palm import TURN_LIMIT_DEG, TURNS
from src.io.settings import BASE, load
from src.web.form import check
from tests.unit.test_hand_lead import INPUT, sweep

pytestmark = pytest.mark.unit

LEADS = [
    "lead_s",
    "lead_frames",
    "lead_min_cutoff_hz",
    "lead_beta",
    "lead_d_cutoff_hz",
    "lead_on",
    "lead_off",
    "lead_max",
    "lead_fade_s",
]
WRONG = ["5", -1.0, -5, True, False, None, 0, 0.0, math.nan, math.inf, -math.inf, [5], {}]


@pytest.fixture(scope="module")
def plain():
    return [i for i, _ in sweep(INPUT)]


def test_every_lead_setting_is_covered():
    assert set(LEADS) == {k for k in INPUT if k.startswith("lead_")}


@pytest.mark.parametrize("value", WRONG, ids=repr)
@pytest.mark.parametrize("key", LEADS)
def test_a_lead_setting_of_the_wrong_kind_never_changes_or_stops_the_intents(
    plain, key, value, capsys
):
    sent = sweep({**INPUT, key: value})
    assert [i for i, _ in sent] == plain
    assert capsys.readouterr().out.count("lead off") <= 1


@pytest.mark.parametrize("key", LEADS)
def test_a_missing_lead_setting_switches_the_lead_off_and_the_hand_steers_on(plain, key, capsys):
    cfg = {k: v for k, v in INPUT.items() if k != key}
    sent = sweep(cfg)
    assert [i for i, _ in sent] == plain and all(f["lead"] is None for _, f in sent)
    assert capsys.readouterr().out.count("lead off") == 1


@pytest.mark.parametrize("value", ["0.1", None, math.nan, -1.0, True], ids=repr)
def test_a_bad_gap_setting_shared_with_the_lead_still_sends_every_measured_intent(value):
    # hand_predict_gap_s feeds the predictor and the lead: at worst both switch off
    measured = [i for i, _ in sweep({**INPUT, "hand_predict_s": 0.0})]
    sent = [i for i, _ in sweep({**INPUT, "hand_predict_gap_s": value})]
    assert [i.valid for i in sent] == [i.valid for i in measured]
    assert all(math.isfinite(i.x) and abs(i.x) <= 1 and abs(i.y) <= 1 for i in sent)
    if isinstance(value, str):
        # a gap it cannot compare switches the prediction off: the measurement goes out
        assert sent == measured


@pytest.mark.parametrize("key", TURNS)
@pytest.mark.parametrize(
    "value",
    [math.nextafter(TURN_LIMIT_DEG, math.inf), 80.0001, 81],
    ids=["one float over", "80.0001", "81 whole"],
)
def test_the_page_refuses_a_cone_or_cutoff_just_over_80(key, value):
    with pytest.raises(ValueError, match="at most 80"):
        check(load(), {f"input.{key}": value})


@pytest.mark.parametrize("key", TURNS)
@pytest.mark.parametrize("value", [80, 80.0, 1e-9], ids=["80 whole", "80.0", "a hair over 0"])
def test_the_page_takes_a_cone_or_cutoff_up_to_80_itself(key, value):
    out = check(load(), {f"input.{key}": value})
    assert out == {("input", key): float(value)} and isinstance(out["input", key], float)


@pytest.mark.parametrize("key", TURNS)
@pytest.mark.parametrize("value", [math.nan, math.inf, -0.0, "80", None], ids=repr)
def test_the_page_refuses_a_cone_or_cutoff_that_is_no_angle(key, value):
    with pytest.raises(ValueError):
        check(load(), {f"input.{key}": value})


@pytest.mark.parametrize("key", TURNS)
@pytest.mark.parametrize(
    "value",
    [math.nextafter(TURN_LIMIT_DEG, math.inf), 80.0001, 81, math.nan, math.inf, -0.0, None, [80]],
    ids=repr,
)
def test_the_hand_process_refuses_a_cone_or_cutoff_just_over_80_or_no_angle(key, value):
    inp = {**load(local=BASE)["input"], key: value}
    with pytest.raises(SystemExit, match=key):
        hand_process.check_turns(inp)


@pytest.mark.parametrize("key", TURNS)
@pytest.mark.parametrize("value", [80, 80.0, 1e-9], ids=["80 whole", "80.0", "a hair over 0"])
def test_the_hand_process_takes_a_cone_or_cutoff_up_to_80_itself(key, value):
    hand_process.check_turns({**load(local=BASE)["input"], key: value})
