# Tougher rivals. Written before any rival was built (2 Jan 2027, 04:54)
**Why.** So far one ordinary network was compared, on three seeds. That is easy to dismiss.

**Everyone gets the same thing:** the same 40,000 clips, the same eye and the same followed places. Only the physics part differs. Trained without noise, as before.

**Rivals**
1. *ordinary*: the concat network from before, now tuned (width, depth, activation, learning rate, code size, longer training).
2. *switchboard*: an ordinary network whose layers are scaled and shifted by the code (FiLM). Learns its own code.
3. *memory*: a recurrent network (GRU) that watches the clip and carries on by itself, with no separate code.
4. *told the answers*: a network trained directly to read the three forces from the followed places, with the TRUE forces as labels. Ours never gets labels, so this rival has a large advantage.
5. *classical*: least squares with the TRUE equations of motion, started from the followed places, not from the truth. This is the strongest possible rival, and it is told the physics.

**Tuning favours the rivals.** Each of 1 to 4 gets at least 8 settings on practice seeds, and the one kept is the one that does best on ATTRACTION there, the very thing it is tested on. Ours is not retuned: grow as it stands, 6,000 steps.

**Test.** 10 fresh seeds, 11 to 20. Two questions, no noise, 1,000 clips:
- *measure*: shown balls that attract (charge -0.001), what charge is read? Same straight-line readout for 1 to 3 as for ours. The GRU is read from its memory after the last frame.
- *imagine*: turn the knob to charge -0.001 and imagine 20 frames. Only for models with a knob (ours, 1, 2).

| id | Guess | Failure |
|---|---|---|
| R1 | ours reads attraction with a smaller error than rivals 1 to 3 on all 10 seeds | any seed lost |
| R2 | ours also beats rival 4 on attraction on all 10 seeds, though rival 4 has labels | any seed lost |
| R3 | INSIDE the training range rival 4 reads charge better than ours | ours is as good or better |
| R4 | classical beats ours on everything | ours matches it anywhere |
| R5 | ours imagines attraction with less than half the error of rivals 1 and 2, on average over seeds | half or more |
| R6 | ours holds up on every seed: attraction's right sign in over 95% of clips, all 10 | any seed below |
All seeds are reported, including any that go wrong. If a rival wins, the README says so.

**Changed before any rival was built or run (2 Jan, 05:30).** Seeds are 14 to 23, not 11 to 20: 11 to 13 have been scored on attraction already, so they aren't fresh. Every bar stays the same. Two details the text above left open: (a) rivals with a knob may keep two settings, the best at measuring attraction and the best at imagining it, each used for its own question, which favours them further; (b) all 8 or more settings run on practice seed 0, and the best 3 per question run again on seeds 1 and 2 to choose.

**Changed after a code review (2 Jan, 12:20), before any fresh model was trained or scored.** Practice seed 0 had been seen. No bar moved. Every change helps the rivals or takes the stricter reading.
- *memory* was set up too weakly: 7 of its 8 settings barely learned charge even inside the training range, and it alone was not handed the change between frames. It gets 7 more settings, 6 with that input, some with longer training.
- *told* overfitted its clips. It gets 5 more settings with real weight decay and the two balls' names swapped at random.
- R3 is about accuracy INSIDE the range, so *told* also keeps the setting that is best there on practice seeds, used for R3 only. R2 uses the one best on attraction.
- The final run uses clips nobody was tuned on: clip seed 14000000, the same 1,000 clips for all ten models. The code now refuses to score on the tuning clips (3000000).
- How the open points are read: R3 is met only if the labelled rival is better on all ten models. R4 uses root mean square error for all three forces in all three worlds; imagining was not scored for classical. R5 must hold against ordinary and switchboard separately. `score_rivals.py` decides all six and was written before the final run.
- Seeds 20 to 23: their single-ball eyes were trained on 1 January in an earlier check. Eye 22 fails the label-free 99% eye check, so the existing rule replaces it with eye 122. Any other swap will be listed.
