# The calm knob: prediction written before any run (31 Dec, 22:30)
**Observation (soft box, seed 0).** `solve`, whose push F(z)c may depend on where the ball is, is best inside the training range and reads drag at R^2 0.98, but its gravity knob is 35% short upside down. `push_solve` and `push_concat`, whose push is the same everywhere, carry gravity over but cannot express drag at all (R^2 near 0), because drag depends on speed.

**Idea.** Keep F(z)c, but charge for how much one clip's push would change from state to state: CALM x variance over other states z' of F(z')c. A push that is truly the same everywhere (gravity) costs nothing. One that has to vary (drag) pays only what it needs. Nobody tells the model which is which.

**Prediction (`calm_solve`, soft box).**
- C1: gravity pull at -0.005 within 10% of true.
- C2: R^2 for drag above 0.8.
- C3: error over 20 frames at 0.003 no more than 1.5x that of `solve`.
Failure: pull still more than 20% short, or drag R^2 below 0.5, for every weight tried. Weights 0.1, 1 and 10 on seed 0, pick one, then seeds 1 to 3.

# Second knob: air drag (written 22:46, before any drag knob was turned)
Training drag is 0 to 0.04. Test -0.02 (air that speeds the ball up, which never happens in training), 0.06, 0.08 and 0.12. Frozen calm weight 30, seeds 1 to 3.
- D1: at drag 0.08, `calm_solve` 20-frame error under half of knob-off.
- D2: at drag -0.02, the same.
- D3: turning the drag knob leaves gravity alone: free-flight vertical pull at drag 0.08 within 15% of true.
Failure: error not smaller than knob-off.
