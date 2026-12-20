import json
import shutil
import subprocess

import pytest

from src.web.server import STATIC

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("node") is None, reason="needs node"),
]

RUN = """
const fs = require("fs"), vm = require("vm");
const box = {};
vm.runInNewContext(fs.readFileSync(process.argv[1], "utf8"), box);
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map(([s, ctx]) => box.guide(s, ctx))));
"""

ON = {"live": True, "watch": False, "hand": True, "lost": False}
BALL = {"ball": {"valid": True}}
ARMED = {**BALL, "armed": True, "hand_seen": True}


def guide(*cases):
    cases = [(s, {**ON, **ctx}) for s, ctx in cases]
    out = subprocess.run(
        ["node", "-e", RUN, str(STATIC / "guide.js")],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        check=True,
    )
    return [(g["text"], g["tone"]) for g in json.loads(out.stdout)]


def race(state, **kw):
    return {**ARMED, "race": {"state": state, **kw}}


def test_each_branch_says_one_next_step():
    cases = {
        ("connecting...", "warn"): ({**ARMED, "board_lost": True}, {"live": False}),
        ("board lost, check the usb cable", "stop"): ({"board_lost": True}, {}),
        ("camera lost, press restart", "stop"): ({"camera_lost": True}, {}),
        ("stopped", "stop"): ({"killing": True}, {}),
        ("stopped: camera lost", "stop"): ({"stopped_by": "camera lost"}, {}),
        ("", ""): ({}, {"watch": True}),
        ("mode needs a hand", "warn"): ({"arm_blocked": "mode needs a hand"}, {}),
        ("no input, plate levelled", "warn"): ({**ARMED, "stale": True}, {}),
        ("HAND LOST", "stop"): ({**ARMED, "hand_seen": False}, {"lost": True}),
        ("calibrating... keep your hand off, place the ball in the middle", "warn"): (
            race("calibrating"),
            {},
        ),
        ("2 of 3", "warn"): (race("calibrating", cal={"msg": "2 of 3"}), {}),
        ("roll the ball into the start ring", ""): (race("staging"), {}),
        ("put the ball on the plate", ""): ({"ball": {"valid": False}}, {}),
        ("click arm to start", ""): (BALL, {}),
        ("the plate rolls the ball round the path", ""): (
            {**ARMED, "choices": {"mode": "path"}},
            {"hand": False},
        ),
        ("arrows / wasd to tilt, r to race", ""): (ARMED, {"hand": False}),
        ("hold still... locking neutral", "warn"): ({**ARMED, "hand_calibrating": True}, {}),
        ("hand flat under the webcam, palm down", ""): ({**ARMED, "hand_seen": False}, {}),
        ("tilt your hand to roll the ball, r to race", ""): (ARMED, {}),
    }
    assert guide(*cases.values()) == list(cases)


def test_countdown_and_dnf_leave_the_line_to_the_overlay():
    assert guide(*[(race(st), {}) for st in ("countdown", "dnf")]) == [("", "")] * 2


def test_a_running_race_names_the_next_gate_and_a_finish_says_how_it_went():
    gates = {"gates": 4}
    assert guide(
        (race("running", reached=0), gates),
        (race("running", reached=2), gates),
        (race("running", reached=3), gates),
        (race("finished", delta_s=-0.3), gates),
        (race("finished", delta_s=0.0), gates),
        (race("finished", delta_s=None), gates),
    ) == [
        ("gate 1 is next", ""),
        ("gate 3 is next", ""),
        ("head for the finish", ""),
        ("you beat the ghost!", ""),
        ("the ghost wins, r to race again", ""),
        ("finished! type a name to save it", ""),
    ]


def test_stop_states_win_in_order_and_watch_still_sees_them():
    lost = {**ARMED, "hand_seen": False}
    assert guide(
        ({**lost, "killing": True, "race": {"state": "running"}}, {"lost": True}),
        ({**lost, "board_lost": True, "camera_lost": True, "killing": True}, {"lost": True}),
        ({"camera_lost": True}, {"watch": True}),
        (lost, {"watch": True, "lost": True}),
        (None, {}),
        ({**ARMED, "hand_calibrating": True, "stale": True}, {}),
    ) == [
        ("stopped", "stop"),
        ("board lost, check the usb cable", "stop"),
        ("camera lost, press restart", "stop"),
        ("", ""),
        ("put the ball on the plate", ""),
        ("hold still... locking neutral", "warn"),
    ]


PAD = """
const fs = require("fs"), vm = require("vm");
const calls = [];
// a canvas that writes down every call and every setting it gets
const ctx = new Proxy({}, {
  get: (t, k) => (k in t ? t[k] : (...a) => { calls.push([k, ...a]); }),
  set: (t, k, v) => { t[k] = v; calls.push([k, v]); return true; },
});
const box = {};
vm.createContext(box);
for (const f of process.argv.slice(1)) vm.runInContext(fs.readFileSync(f, "utf8"), box);
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
const drawn = s => { calls.length = 0; box.padLead(ctx, s); return [...calls]; };
console.log(JSON.stringify(cases.map(drawn)));
"""


def pad_lead(*snaps):
    out = subprocess.run(
        ["node", "-e", PAD, str(STATIC / "race.js"), str(STATIC / "pad.js")],
        input=json.dumps(snaps),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def test_the_pad_draws_the_lead_only_when_there_is_one_and_keeps_it_on_the_pad():
    still = {"intent": {"x": 0.2, "y": 0.1}}
    none, faded, lead = pad_lead(
        {**still, "hand_lead": None},
        {**still, "hand_lead": [0.5, 0.1, 0]},
        {"intent": {"x": 0.6, "y": 0.0}, "hand_lead": [1.0, 1.0, 0.5]},
    )
    assert none == [] and faded == []
    # a corner tip is drawn on the rim, the way padDot keeps the dot on it
    r = 2**-0.5
    assert ["globalAlpha", 0.5] in lead
    drawn = {c[0]: c[1:] for c in lead}
    assert drawn["moveTo"] == [0.6, 0] and drawn["lineTo"] == pytest.approx([r, r])
    assert drawn["arc"][:2] == pytest.approx([r, r]) and drawn["arc"][2] < 0.14
    assert lead[0] == ["save"] and lead[-1] == ["restore"]
