# Two balls: predictions written before any training (31 Dec, 23:59)
**World.** Two balls (radius 0.09) in the soft box. Hidden per clip: gravity 0.001 to 0.005 (down), drag 0 to 0.04, and a charge 0.0002 to 0.001: the balls always push each other apart, acceleration charge x d / (d^2 + 0.15^2)^1.5 each. They never attract in training. Each ball is drawn in its own colour channel and the same frozen eye looks at each channel, so telling the balls apart is built in.

**Test.** Turn charge to -0.001 (attract), which never happens in training. Also gravity to -0.005.

**Designs.** solve, calm (solve + calm rule), concat, push (constant push). Code of 4 numbers. 4,000 steps. Seed 0: calm weight 10 or 30, chosen on seed 0. Seeds 1 to 3 judge.

| id | Prediction | Failure |
|---|---|---|
| T1 | solve reads charge with R^2 > 0.8 | < 0.5 |
| T2 | charge at -0.001: error over 20 frames under half of knob untouched, for calm | not smaller |
| T3 | charge at -0.001: balls accelerate toward each other at 75 to 125% of the true rate, for calm | wrong sign |
| T4 | gravity at -0.005: calm closer to the true pull than solve in every seed | solve closer |
| T5 | push cannot turn charge: error at -0.001 at least twice that of calm | not larger |
| T6 | concat worse than calm on both knobs in every seed | better on either in any seed |
My main doubt: the calm rule charges for a push that varies, and charge has to vary, so it may hurt the charge knob.
