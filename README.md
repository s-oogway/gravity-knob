# gravity-knob

A small video world model watches two **identical** balls in one grey picture. It was trained only on balls that push apart, and it can imagine them pulling together.

Two balls (0.18 wide) bounce between soft spring cushions under hidden gravity, drag, and repulsion. With no labels in training, it imagines attraction and upside-down gravity, and measures unseen forces from new clips. Demos: `demo/twins.html` (identical), `demo/two-balls.html` (coloured), `demo/index.html` (one ball).

## Two identical balls

`solve` fits a clip code by least squares over learned pushes. `grow` starts from `solve` (4,000 steps), adds 2 constant slots, and trains 2,000 steps with a weight-10 penalty on varying pushes.

Fresh seeds 11, 12, 13 (`grow`):

| Seed | Attraction strength | Upside-down gravity | Attract error (20 frames) |
|---|---|---|---|
| 11 | 94% | 99% | 0.031 |
| 12 | 95% | 98% | 0.030 |
| 13 | 93% | 97% | 0.028 |

Attract error is mean position error as a share of frame width after 20 imagined frames (pass mark 0.033, set before the code was written; it was close).

**Measuring unseen forces, in videos without noise.** Shown 2,000 clips of attracting balls at -0.00100, `grow` reads -0.00099 on average, right sign in 100%, with 90% of readings between -0.00107 and -0.00089. An ordinary network (`concat`, reading a code fed beside state) says weak repulsion (+0.00016 to +0.00020), right sign in 4 to 12% of clips, and is less accurate inside the training range (R^2 0.88 to 0.89 against 0.99). Only one ordinary design was tried for this.

**Why it works.** `push = force strength x learned push` is built in, so attraction is learned repulsion with a minus sign. It is not reasoning about a new force. A network with this structure given the true forces reaches 98 to 100%; an ordinary one given the true forces reaches 24 to 40%. The structure explains attraction; what the unlabelled model adds is finding the forces itself.

**Finding, following, and labels.** Built in: the model is told there are exactly two balls of equal size and how overlap is drawn (the brighter ball wins). Mix-ups: 0.10 to 0.15% of ordinary clips, 0.5 to 0.6% when they attract, and 2.1 to 2.8% when they attract and overlap is drawn by another rule. Matching each ball to the nearest place in the last frame mixes up 17% of ordinary clips, and a model trained that way barely learns drag or charge (R^2 0.17 to 0.31). No labels are used in training; afterwards, 4,000 in-range clips with true forces find which direction of the code is which force, and for scoring the two imagined balls are matched to the simulator's at the last seen frame.

## Earlier versions

**Two coloured balls.** Each ball had its own colour channel (telling them apart was built in), and a frozen autoencoder ("eye") read positions and speeds. Given exact true forces, `concat_true` (ReLU) and `concat_true_silu` (SiLU) flip gravity well while still missing attraction.

Seeds 0–3 developed `grow`. The fresh test (seeds 4, 5, 6) failed as written because seed 5's eye held 90.6% of variance in its top 2 directions (vs. 99.7%+) and failed all designs (`grow` attract slope -0.53, error 0.230, upside-down 0.156). Seed 7 was extra; seeds 8–10 added a >99% eye check (eye 9 replaced). Ranges below: slopes over 500 clips (1.00 exact), 20-frame mean errors (untouched: ~0.19, 0.15).

| Design | Seeds | Attraction | Upside-down | Attract error | Upside-down error |
|---|---|---|---|---|---|
| `grow` | 4, 6, 7, 8, 9, 10 | 0.95–1.02 | 0.95–0.99 | 0.019–0.023 | 0.011–0.013 |
| `solve` 6,000 | 4, 6, 7 | 0.99–1.03 | 0.57–0.69 | 0.016–0.019 | 0.022–0.030 |
| `concat` 6,000 | 4, 6, 7 | 0.12–0.21 | 0.61–0.70 | 0.099–0.109 | 0.045–0.049 |
| `concat_true` | 4, 6, 7 | 0.23–0.40 | 0.96–1.00 | 0.073–0.107 | 0.015–0.016 |
| `concat_true_silu` | 4, 6, 7 | 0.24–0.44 | 0.95–1.04 | 0.076–0.098 | 0.018–0.021 |

**One ball.** Earlier gravity-and-drag box adding `slots` (2 constant, 3 varying slots from scratch, weight 10) and `calm_solve` (`solve` penalizing push variance across other clips). Seeds 1–3 with the half-push fix (corrects a half-frame speed lag); pull at gravity -0.005, thick air at drag 0.08:

| Design | Pull | Upside-down error | Thick-air error |
|---|---|---|---|
| `slots` | 0.94–0.96 | 0.009–0.010 | 0.008–0.009 |
| `calm_solve` | 0.93–0.97 | 0.009 | 0.013–0.017 |
| `solve` | 0.72–0.74 | 0.019–0.022 | 0.006–0.009 |
| `concat` | 0.32–0.63 | 0.053–0.093 | 0.051–0.075 |

## Limits and failures

- **Noise hurts.** With pixel noise of 0.2, the reading above is off by 23 to 27% of the force on attracting balls (root mean square), and at 0.4 by more than the force itself. A slower reader that fits the whole clip does better. Of the bars set in advance, 2 of 5 were met for accuracy under noise and 3 of 5 for error bars (`notes/Log.md`, 2 January).
- **Close pairs and drift:** Pairs closer than 0.15 pull at 87 to 90% strength. Exact paths are wrong by about a ball width after 40 frames. Over 600 frames (coloured seeds 4, 8, 10), balls stay in the box and keep close to the true average distance under attraction (0.23–0.26, true 0.26), but with attraction and upside-down gravity settle too low (0.32–0.37 from top, true 0.30).
- **Simulated world only:** Soft cushions only (hard walls failed in 13 rounds). Position and speed are built in, plus ball count, size, and overlap rule (identical) or colour channels (coloured).
- **Training failures:** 4 of 22 trained eyes failed the 99% check (5, 9, 22, 28). `slots` from scratch failed on two-ball seeds 1–3 and 4 (worked on 6), so `solve` first makes `grow` reliable. Calm rule broke two-ball charge (R^2 0.13, 0.23). `grow` missed bar G5 on coloured seeds 4 and 6 (0.022–0.023 vs. 1.25 times `solve`'s 0.016–0.017); on identical balls `solve` gets 0.020–0.024 attract error but weak upside-down gravity (62–64%).

## How to run

Needs PyTorch and a Mac GPU, or `DEV=cpu`.

Identical balls (`demo/twins.html`):

```bash
python twins.py 11 4000 solve
SLOT=10 python twins.py 11 2000 grow
TEST=5000000 python evaluate6.py out.json grow=runs6/grow_11.pt
TEST=5000000 python measure.py runs6/grow_11.pt
python export8.py runs6/grow_11.pt
```

Coloured balls (`demo/two-balls.html`; first command trains and checks the eye via `eyecheck.py`):

```bash
python twoballs.py 4 4000 solve
SLOT=10 python twoballs.py 4 2000 grow
TEST=3000000 python evaluate6.py out.json grow=runs5/grow_4.pt solve=runs5/solve_4.pt
python export7.py runs5/grow_4.pt
```

One ball: `demo/index.html`, `softbox.py`, `openair.py`, `world2.py`, `evaluate5.py`. Results in `results/`; logs and predictions in `notes/Log.md` and `notes/Predictions*.md`; audits in `notes/Neon-audit*.md`. Neon's audit of the identical-ball version (`notes/Neon-audit-look-alike.md`) was a pass with fixes: all four checks it asked for were run; for following, nearest-place matching was trained, while straight-line matching was only measured.

## Credits

Least-squares clip codes over learned pushes are in the same family as [Zero-Shot Transfer of Neural ODEs](https://openreview.net/forum?id=OgnYoIxtIN) (NeurIPS 2024), not new. The calm rule is in the same spirit as [PLSM](https://openreview.net/forum?id=CwNevJONgq) (NeurIPS 2024), not new. Related: [CAMEL](https://arxiv.org/abs/2312.00477) (ICLR 2024), [CoDA](https://arxiv.org/abs/2202.01889) (ICML 2022), [DWM](https://arxiv.org/abs/2607.18715), and CoPhy (ICLR 2020).

README and audits by Gemini 4 Neon, checked against the results by Claude, which wrote the code.
