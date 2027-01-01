# Predictions for the open-air version, written before any training (31 Dec, 20:00)
**What changed and why.** With walls, no model met the first predictions (see Log, rounds 1 to 13). Diagnosis 2 found that bounces dominate the training loss. Here there are no walls: a ball is thrown through open space, with hidden gravity and hidden drag. This is an easier world, chosen because the harder one failed.

**Set-up.** Ball radius 0.09 of the frame. Gravity 0.001 to 0.005 per frame^2, always down. Drag 0 to 0.04. Clips of 18 frames, kept only if the ball stays in view. Test gravity -0.005 to 0.009. Scored only on frames where the real ball is fully in view.

**Models.** Same eye, same 4-number state. `solve` (surprise solve, 3 code numbers), `push_solve` (the push cannot depend on the state, 2 code numbers), `concat` (ordinary: a network reads the clip into a code that is fed to the predictor). Three seeds each, every seed reported.

| id | Prediction | Counts as failure |
|---|---|---|
| Q1 | R^2 for g on new clips > 0.9 for `solve` | < 0.7 |
| Q2 | At g = -0.005, pull within 15% of the true value for `solve`, all seeds | off by more than 30% in any seed |
| Q3 | At g = -0.005, position error of `solve` is under a third of the "knob off" error | more than half |
| Q4 | `concat` is worse than `solve` at g = -0.005 in every seed and no worse than 1.5x at g = 0.003 | `concat` equal or better at -0.005 |

Labels name and calibrate the knob and score the result. They are never used in training.
