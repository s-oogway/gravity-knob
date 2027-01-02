# Does it know when it's unsure? Written before any of this code ran (2 Jan 2027, 04:30)
**Claim to test.** With every reading the model also gives a 90% range. A good range contains the truth about 90% of the time, in worlds it knows and in worlds it has never seen, and is not uselessly wide.

**Two kinds of range, both from the new whole-clip reader in limit.py.**
- *plain*: how far the forces could move before the path stops fitting the clip (the curvature of the fit). It knows about noise only. It assumes the learned physics is exactly right.
- *corrected*: the plain range plus an allowance for the learned physics being slightly off, one number per force, set once on labelled clips inside the training range with no noise. Then one stretch factor per force, set on other clips inside the training range so that 90% of them are covered. Nothing is set using attraction or gravity up.
The same settings are used for every noise level. Any choice is made on practice seeds 0 to 3.

**Worlds.** Inside the range, charge -0.001, charge -0.0005, gravity -0.005, and both at once. Noise 0.05, 0.1, 0.2. Noise 0.4 is reported but has no bar, because the eye already fails there.
**Width.** Compared with the narrowest honest 90% range, 1.645 times the Cramer-Rao bound either side.

| id | Guess for seeds 11 to 13, new clips | Failure |
|---|---|---|
| E1 | plain ranges cover far less than 90% at noise 0.05 (under 70% for charge, inside the range) | 70% or more |
| E2 | corrected ranges cover 85 to 95% inside the range, every force, noise 0.05 to 0.2 | any outside |
| E3 | corrected ranges cover 80 to 97% in worlds never seen, for the force that was changed, noise 0.05 to 0.2 | any outside |
| E4 | at noise 0.2, corrected ranges for gravity and charge are under 3 times the narrowest honest width, inside the range | 3 or more |
| E5 | the size of the range is informative: the widest fifth of ranges has at least 1.5 times the typical error of the narrowest fifth, charge, noise 0.2 | less |
Main doubt: E3 for attraction. Attraction pulls the balls together, where the learned force is about a tenth too weak, and an allowance set on repelling balls doesn't know that.
