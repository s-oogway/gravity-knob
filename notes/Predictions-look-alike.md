# Look-alike balls: predictions written before any code ran (1 Jan, 08:07)
**World.** Same two-ball world, but both balls are the same grey and drawn in ONE picture (the brighter of the two at each pixel). Nothing in the picture says which is which.

**Looking.** The single-ball eye and its picture drawer stay frozen. A new network guesses two places from one picture, trained only to redraw the picture with two balls. Then a few least-squares steps improve the guess against the picture. Then the two places are followed through time by choosing, over the whole clip, the order with the smoothest motion. No labels in any of this. Built in: there are two balls, and what one ball looks like was learned from single-ball pictures.

**Physics.** Unchanged: solve for 4,000 steps, then grow for 2,000.

Development on seeds 0 to 3. Then fresh seeds 11 to 13 on new test clips. Bars, all three fresh seeds:

| id | Prediction | Failure |
|---|---|---|
| L1 | the two balls are mixed up part-way in fewer than 5% of ordinary clips | 5% or more |
| L2 | all three forces read at R^2 above 0.9 | any below |
| L3 | attract slope above 0.85 and right sign in over 90% of clips | below |
| L4 | gravity-up slope above 0.85 | below |
| L5 | 20-frame attract error below 0.033 (1.5 times the coloured-ball result) | above |
| L6 | concat given the true forces has at least twice the attract error | less |
Main doubt: frames where the balls overlap. Two equal discs on top of each other say little about where each is, and that is exactly where the force between them is strongest.
