# Predictions for the soft box, written before any training (31 Dec, 21:30)
**Why.** In open air a plain linear model matched the neural one, so nothing there needed a neural network. Hard walls failed. Here the box has cushions: near a wall the ball is pushed back by a spring, so it bounces smoothly. The motion is no longer linear, the ball never leaves the view, and dreams can run long.

**World.** Ball radius 0.09. Cushion 0.20 deep, spring 0.6 per frame^2. Hidden gravity 0.001 to 0.005, always down, hidden drag 0 to 0.04. Starts anywhere, speed up to 0.09 per frame on each axis. 18-frame clips, none thrown away. Test gravity -0.005 to 0.009, 40 imagined frames.

**Models.** As in open air: push_concat, push_solve, push_linear_solve, solve, concat, all with the same settings. push_concat is the main one, because it had the best neural scores in open air. Seed 0 for tuning, seeds 1 to 3 for judging.

| id | Prediction | Counts as failure |
|---|---|---|
| S1 | push_concat: pull in free flight at g = -0.005 within 10% of true, all three seeds | off by more than 25% in any |
| S2 | push_linear_solve: position error over 20 frames at -0.005 more than twice that of push_concat | not larger |
| S3 | push_concat: error over 20 frames at -0.005 under half of knob-off | not smaller |
| S4 | concat: pull at -0.005 more than 20% short in every seed | within 10% in any |
| S5 | push_concat ends up on the ceiling: mean height of the ball in frames 21 to 40 at -0.005 within 0.05 of true | off by more than 0.15 |
