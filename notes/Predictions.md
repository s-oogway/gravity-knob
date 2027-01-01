# Predictions, written before any training
**Question.** A small JEPA-style world model watches videos of a bouncing ball. Each video has its own hidden gravity, drag and bounciness. Gravity always points down. Nobody tells the model these quantities exist. Does it build an internal gravity knob, and can the knob be turned past zero, to upward gravity it never saw?

**Model.** Encoder (3 stacked 32x32 frames -> state z). Code c (4 numbers) averaged over the first 10 transitions. Predictor rolls z forward given c. Trained only by predicting its own future states, with VICReg-style terms against collapse. A decoder is trained on frozen states, only so that we can look.

Two predictors, same training:
- **concat**: z' = z + MLP(z, c). The usual choice.
- **linear**: z' = z + F0(z) + sum_k c_k F_k(z). The effect of the code is linear, as gravity, drag and restitution are in the real equations of motion.

**Training range** g in [0.004, 0.016] per frame^2. **Test range** -0.016 to 0.028.

| id | Prediction | Counts as failure |
|---|---|---|
| P1 | A linear readout of c predicts g on new videos with R^2 > 0.9 | R^2 < 0.7 |
| P2 | Turning the knob inside the training range changes the imagined fall by the right amount (slope 0.8 to 1.2) | slope < 0.5 |
| P3 | Turning it to g = -0.010 makes imagined balls accelerate upward, within 30% of the true value, for **linear** | wrong sign |
| P4 | **linear** beats **concat** outside the training range and ties inside it | no difference across seeds |

Acceleration is measured from the decoded pictures, by the ball's centre, before it touches a wall. Labels are used only to evaluate and to name the knob, never in training.

**Stop rule.** No usable knob by 18:45: say so and change direction.
