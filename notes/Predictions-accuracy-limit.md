# How close to the best possible accuracy? Written before any of this code ran (2 Jan 2027, 02:53)
**Why noise.** The simulated video so far has none. With perfect pictures the best possible error is zero, so a comparison means nothing. Here every pixel (0 = black, 1 = white) gets independent Gaussian noise of size s. Levels: 0.05, 0.1, 0.2, 0.4.

**The limit.** Cramer-Rao bound. Unknown in each clip: both starting places, both starting speeds, gravity, drag, charge (11 numbers). The bound uses the true simulator and the true picture formula, every pixel of every frame, and holds for any reader that is right on average. It is worked out separately for each clip, and the ratio reported is (root mean square error of a reader) / (root mean square of the bound) over the same clips.

**Check on the limit itself.** Least squares on the pixels with the true simulator, started at the true answer. If the sums are right this lands on the bound. It is told the physics, so it is a ruler, not a rival.

**Readers, both with the same frozen model (no retraining of the physics).**
- *old*: what the page does now. Solve for the code from frame-to-frame changes.
- *new*: choose the starting state and the code whose imagined path best fits everything seen over the whole clip. Uses no labels. Any setting is chosen on seeds 0 to 3 only.
Both turn the code into forces with the same kind of straight-line readout, fitted on labelled clips inside the training range. A fair caveat: the bound has no such calibration and no model error.

**Worlds.** Inside the training range; charge -0.001 (attraction, never seen); gravity -0.005 (never seen).

| id | Guess for seeds 11 to 13, new clips, s = 0.2 | Failure |
|---|---|---|
| B1 | the ruler lands within 10% of the bound for all three forces | outside: the bound or the code is wrong, stop |
| B2 | old reader's error is more than 5 times the bound for gravity and charge | less |
| B3 | new reader's error on charge is under 2 times the bound, inside the range and for attraction | 2 or more |
| B4 | new reader's error on gravity is under 2 times the bound, inside the range and for gravity up | 2 or more |
| B5 | new reader beats old by at least 3 times on gravity and charge | less |
At small s I expect both readers to stop improving, because the learned physics is slightly wrong however clean the picture. I expect the ratio at s = 0.05 to be worse than at 0.2 for that reason, and will report every level.
Seeds 11 to 13 have been scored before, without noise. They are new to this test, not new models.
