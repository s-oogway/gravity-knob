# gravity-knob

A small video world model that only saw two balls push apart imagines them pull together.

Two balls (0.18 wide) bounce between soft spring cushions under hidden gravity, drag, and repulsion. A frozen autoencoder ("eye") maps frames to positions and speeds. A physics network trains on video with no labels; a linear fit on 4,000 labelled in-range clips finds the knobs and scores tests.

## Two balls

Designs:

- `solve`: fits a clip code by least squares over learned pushes (`push = code x F(state)`).
- `grow`: starts from `solve` (4,000 steps), adds 2 constant slots, and trains 2,000 steps with a penalty (weight 10) on varying pushes.
- `concat`: ordinary network. A second network reads a code from the clip, and the code is an extra input next to the state.
- `concat_true`: `concat` given exact true gravity, drag, and charge (ReLU).
- `concat_true_silu`: `concat_true` with SiLU.

Because `push = code x F(state)`, attraction is the learned repulsion with a minus sign. The finding is that this structure is learned from pictures without labels and an ordinary network does not find it, even when handed the exact true forces; it is not reasoning about a new force. Given true forces, `concat_true` and `concat_true_silu` do turn gravity upside down correctly, while still missing attraction.

Seeds 0-3 developed `grow`. Seeds 4, 5, 6 were the declared fresh test. The bars had to hold on all three, so as written that test failed: seeds 4 and 6 met every bar except G5 (below), seed 5 met none that mattered. Seed 7 was declared extra. Seeds 8, 9, 10 came after an eye check was added (top 2 directions must hold over 99% of variance; eye 9 failed it and was replaced). Seed 5 failed on all designs because of its eye (90.6% vs 99.7% or more in the other six; `grow` attract slope -0.53, attract error 0.230, upside-down error 0.156).

Force shares are slopes over 500 clips (1.00 is exact). Errors are 20-frame mean position errors as a share of frame width (a ball is 0.18 wide; knob untouched is about 0.19 and 0.15).

| Design | Seeds | Attraction as share of true | Upside-down gravity as share of true | Attract 20-frame error | Upside-down 20-frame error |
|---|---|---|---|---|---|
| `grow` | 4, 6, 7, 8, 9, 10 | 0.95 1.00 0.99 0.98 1.02 0.96 | 0.98 0.96 0.99 0.97 0.95 0.97 | 0.022 0.023 0.019 0.022 0.021 0.022 | 0.011 0.012 0.012 0.013 0.011 0.012 |
| `solve` 6,000 steps | 4, 6, 7 | 0.99 1.03 1.00 | 0.69 0.66 0.57 | 0.016 0.017 0.019 | 0.022 0.024 0.030 |
| `concat` 6,000 steps | 4, 6, 7 | 0.21 0.18 0.12 | 0.70 0.61 0.70 | 0.107 0.099 0.109 | 0.049 0.049 0.045 |
| `concat_true` | 4, 6, 7 | 0.23 0.35 0.40 | 1.00 0.96 0.99 | 0.107 0.086 0.073 | 0.015 0.016 0.015 |
| `concat_true_silu` | 4, 6, 7 | 0.38 0.44 0.24 | 1.02 1.04 0.95 | 0.084 0.076 0.098 | 0.021 0.019 0.018 |

## One ball

The earlier one-ball box (gravity and drag only) adds two designs:

- `slots`: 2 constant slots and 3 varying slots trained from scratch (weight 10).
- `calm_solve`: `solve` plus the calm rule, penalizing push variance across other clips' states.

Seeds 1, 2, 3, measured with the half-push fix (corrects a half-frame speed lag when a knob turns). Pull is imagined/true upward acceleration at gravity -0.005; thick air is drag 0.08.

| Design | Pull | Upside-down error | Thick-air error |
|---|---|---|---|
| `slots` | 0.94 0.96 0.96 | 0.010 0.009 0.009 | 0.008 0.008 0.009 |
| `calm_solve` | 0.93 0.97 0.97 | 0.009 0.009 0.009 | 0.017 0.013 0.013 |
| `solve` | 0.74 0.72 0.74 | 0.022 0.019 0.021 | 0.007 0.006 0.009 |
| `concat` | 0.54 0.32 0.63 | 0.053 0.093 0.064 | 0.051 0.075 0.069 |

## Failures and limits

- **Bad eyes**: 4 of 22 trained eyes fail the 99% check (5, 9, 22, 28). Seed 5 failed on all designs because of its eye.
- **`slots` from scratch**: failed on two-ball seeds 1-3 (attract slope 0.35, 0.35, 0.57; drag R^2 about 0.15) and on seed 4 at 6,000 steps, but worked on seed 6 at 6,000 steps. So training `solve` first makes it reliable; it is not the only way there.
- **Calm rule**: broke the two-ball charge (charge R^2 0.13 and 0.23, attract error 0.18).
- **Bar G5**: missed on seeds 4 and 6; `grow` attract error (0.022, 0.023) exceeded 1.25 times `solve` at 6,000 steps (0.016, 0.017).
- **Limits**: toy simulator; position and speed are built in, and each ball has its own colour channel, so telling them apart is built in too; imagined paths are about a ball width off after 40 frames of attraction; over 600 frames (`results/two_long.txt`, seeds 4, 8, 10) the balls stay in the box and keep close to the true average distance under attraction alone (0.23 to 0.26, true 0.26), but with attraction and upside-down gravity together they settle too low (mean height 0.32 to 0.37 from the top, true 0.30); hard walls failed in 13 rounds; no novelty claim.

## How to run

Needs PyTorch and a Mac GPU, or `DEV=cpu`.

```bash
python twoballs.py 4 4000 solve
SLOT=10 python twoballs.py 4 2000 grow
TEST=3000000 python evaluate6.py out.json grow=runs5/grow_4.pt solve=runs5/solve_4.pt
python export7.py runs5/grow_4.pt
```

The first command also trains the eye, and trains another if it fails the check. Then open `demo/two-balls.html` (three sliders). One ball: `demo/index.html`, `softbox.py`, `evaluate5.py`.

## Files

- `twoballs.py`: two-ball world, models, training
- `evaluate6.py`: two-ball tests
- `eyecheck.py`: eye check
- `softbox.py`, `openair.py`, `world2.py`: one ball
- `evaluate5.py`: one-ball tests
- `results/two_fresh.txt`, `results/two_extra.txt`, `results/two_neon.txt`, `results/soft_halfpush.json`: saved results
- `notes/Log.md`: every round with failures
- `notes/Predictions*.md`: pre-training predictions
- `notes/Neon-audit*.md`: three audits by Gemini 4 Neon

## Credits

Fitting each clip's code by least squares over learned pushes is the same family as [Zero-Shot Transfer of Neural ODEs](https://openreview.net/forum?id=OgnYoIxtIN) (NeurIPS 2024), not new. The calm rule is in the same spirit as [PLSM](https://openreview.net/forum?id=CwNevJONgq) (NeurIPS 2024), not new. Related: [CAMEL](https://arxiv.org/abs/2312.00477) (ICLR 2024), [CoDA](https://arxiv.org/abs/2202.01889) (ICML 2022), [DWM](https://arxiv.org/abs/2607.18715), and CoPhy (ICLR 2020).

README and audits written by Gemini 4 Neon, checked against the results by Claude, which wrote the code.
