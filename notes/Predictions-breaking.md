# Trying to break it. Written before any model was run on this (2 Jan 2027, about 10:30)
**Why.** Every test so far used worlds that follow the rule the model learned. Real data won't. Two questions: where does it stop working, and does it notice?

**Tested:** the whole-clip reader (limit.py) with its 90% ranges (errbars.py, rule frozen earlier, unchanged), on the ten fresh models trained for the rivals test, seeds 14 to 23. All ten are reported. New clips, 300 per condition, clip seed 12000000. Practice only on seeds 0 and 2.

**Three ways to break it** (stress.py)
1. *Noise*: 0.1, 0.2, 0.3, 0.4, 0.6.
2. *Missing frames*: 3, 6, 9 or 12 of the 18 gone at random, noise 0.1. The reader is told which.
3. *Wrong physics*, noise 0.1, balls that repel: the force falls with another power of distance (1, 1.5, 2.5, 3, 4; it learned 2), or a sideways wind blows (0.0001 to 0.003; it has never seen one). Forces are matched at distance 0.4, which is what "true charge" means when the power changes.

**"Works" means**, for charge: the 90% range contains the truth in at least 80% of clips, AND attraction gets the right sign in at least 95%.

**The alarm** (new): how badly the best imagined path still misses the clip. It rings above the level that 1 in 100 ordinary clips reach. That level is set per model on 600 separate clips inside the training range, never on attraction or wrong physics. Yardstick: the best any watcher could do, even one told the true rules and exactly what might be wrong (results/stress_ceiling.json): power 1 96%, 1.5 84%, 2.5 91%, 3 97%, 4 99.9%.

| id | Bar | My guess |
|---|---|---|
| K1 | works at noise 0.1 and 0.2, all ten models | met |
| K2 | works with 6 of 18 frames missing, all ten models | met |
| K3 | when it stops working it says so with wider ranges: charge ranges cover at least 80% inside the range at EVERY noise and gap level, all ten models | fails at noise 0.4 and above |
| K4 | the alarm stays quiet when forces are new but the rule is the same: rings on at most 5% of clips for attraction and for gravity up, averaged over models | unsure; attraction may fail, since the learned force is about a tenth too weak up close |
| K5 | the alarm notices wrong physics: rings on at least half the clips for powers 1 and 3, and on at least 90% for wind 0.001, averaged over models | wind met, powers unsure |
| K6 | no quiet mistakes: in every wrong-physics world, among clips where the alarm did NOT ring, charge ranges still cover at least 80%, averaged over models | fails for power 4 |

Breaking points are reported as the first level where "works" fails, for each model, whatever they are.

**Notes added after a code review (2 Jan, 12:20). Practice seed 0 had been seen; none of the ten fresh models existed.** No bar moved. Where the text was open, the stricter reading is taken.
- "Works" needs charge coverage of at least 80% on inside clips AND, separately, on attraction clips, plus the right sign in at least 95% of attraction clips. K4 and K5 need each named world to pass, not their average.
- K1, and K3 at noise 0.4, repeat what was already seen on seeds 11 to 13 with the same reader. They are repeats on new models, not new guesses.
- K6: "true charge" under another power is matched at distance 0.4, which is a convention. The balls are mostly closer than that, so even a perfect reader that believes the learned rule reads a different charge and would fail K6 for powers 1 to 4. K6 is still scored as written. Two columns are added, with no bar: how often a perfect reader would cover the matched charge, and how often our ranges cover the charge that the learned rule fits best to the same clip. This does not clear the model: for wind the charge has a plain meaning, and on practice it was quietly wrong there too.
- A world where the alarm rings on every clip of every model counts as "not tested" in K6, neither met nor failed.
- The reader is told the noise level, as well as which frames are missing. So ranges that widen with noise are partly handed to it.
- The alarm's value is the misfit of the best path plus a small penalty for unusual codes. Its limit only means something for full clips at noise 0.1, so it is shown only there. The limit rests on about 6 of 600 clips, so its uncertainty is printed.
- The yardstick is the best possible watcher that is allowed 1 false alarm in 100 at every setting of the forces. An alarm held to 1 in 100 only on average could beat it by a few points.
- `stress.py score` decides K1 to K6 and the breaking points, and was written before the real run.
