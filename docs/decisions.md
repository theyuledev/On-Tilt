# decisions

running notes on the calls we made and why. newest at the bottom. add to it when something gets decided so nobody has to re-argue it at 3 am.

## sat nov 7

**~3 pm, contracts first.** before anyone writes real code we agreed the shared vocabulary. plate frame origin is the centre of the plate, +x right and +y up in the overhead image. servo pulses are in microseconds, commands go out as tilt degrees. every number lives in settings with a label saying where it came from: measured, sim-tuned, or untested default. no magic constants in code.

**~4:30 pm, kill switch before any servo moves.** nothing gets powered until the kill layers are checked. key kill eases the plate back to level then disarms, and the board self levels on its own if it is armed and goes 250 ms without a command. both verified before the first servo test.

**5:24 pm, camera settings locked.** 1280x800 at 120 fps with 3 ms manual exposure, auto exposure off so the ball doesnt smear. lens calibrated, 0.29 px rms reprojection, good enough.

**6:07 pm / 7:57 pm, servo bench.** benched servos 1 to 3. dead band is 12 to 20 us, delay is 44 to 48 ms including the camera, slew is about 110 deg/s. mounting 1 and 2, not bothering to bench 4 to 6, out of time. only buying better servos if balancing actually fails with these.

**7:41 pm, merging while the frame gets built.** safety prs on the app side (41, 57, 65, 76) merge on the reviewers pass while the hardware lead is heads down on the frame, he reads them after. anything that touches firmware still waits for him.

**7:44 pm, camera remounted, real clips.** camera is now centred over the plate with the whole plate in view. recorded three hand rolled clips (squash ball, lacrosse ball, small ball) and tuned detection against those instead of guessing thresholds.

**8:10 pm, servo tool finds the horn by motion.** rebuilt the servo tool so it finds the horn by what moves, not by shape. there is a fake servo test that proves the numbers come out right. no more shape filters on sticky notes.

**8:15 pm, plate pose from aruco.** four aruco markers on the plate corners plus two on the table so a table shake doesnt read as a tilt. ball position comes from intersecting the camera ray with the plane at ball height. markers printed at 50 mm.

**8:20 pm, sim gets the measured servo numbers.** dead band, delay and slew from the bench go into the sim. the pd has to show 45 deg phase margin with the measured delay before it is allowed to run on the real plate.

**8:30 pm, research then build, software dead band.** anything big gets researched, written up and checked by someone else before it gets built. dead band gets handled in software with an inverter plus a small integral term rather than swapping servos.

## sat dec 19

**~9 pm, hand input: skip a broken reading, reset only on a real loss.** a hand thats there with a broken reading (a nan, knuckles squashed onto a line, a model error, a repeated or older stamp) is skipped like it never happened: nothing changes and nothing is sent. the app holds the last hand intent for stale_intent_s, then falls back to the keys, so a run of skips levels the plate the same way a dead hand process does. only no hand, a gap in captures over stale_intent_s or a palm turned past the cutoff resets the filter. mediapipe's own one euro leaves its state alone on a bad stamp and a kalman filter skips a missing measurement, same idea.

**~9 pm, hand input: the corner tilt stays per axis.** #365 capped the intent to the unit circle, so both axes at full gave about 0.71 each, 3.6 deg a side instead of 6.4. kept the per axis clamp HandIntent already had, and the one capture predictor clamps the same way.

**~9 pm, hand input: signed palm normal plus a 70 deg cutoff, todays formulas kept.** the palm normal comes from a plane through the wrist and the four finger bases, turned by the palm's winding, and the side facing the camera is picked once each time the hand shows up, only within 45 deg of square. past 70 deg from the camera it reads as no hand, so turning past edge on can never be a full tilt the wrong way. roll and pitch are still atan2(n_x, -n_z) and atan2(n_y, -n_z), now with that sign, so a flat palm reads as before. the AN3461 pitch would have read about 2.5 deg differently at the 25/25 corner. a new sign (the other hand, or the hand turned over) drops the neutral.

**~9 pm, this replaces #365.** started from its two commits with lucas as the author, then changed the nan rule (skip, not lost), the plane's sign, the corner cap and the gap fallback (no gap rule unless stale_intent_s is passed in), and added the display only lead marker.
