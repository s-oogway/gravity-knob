# gravity-knob

## What it is

A small video world model (about 430,000 numbers in the version on the demo page) trained on 18-frame, 32x32 clips of one ball thrown in open space, with hidden downward gravity (`0.001` to `0.005` per frame squared) and drag (`0` to `0.04`).

First, a single-frame autoencoder (the eye) trains and is frozen. It averages the positions of four learned features; principal components turn those into four state numbers, so the eye's design builds in position and speed. Next, a physics predictor trains on 40,000 clips to predict its next state without physics labels.

After training, labels from 4,000 clips are used to find a linear gravity knob in the clip code (and to score tests), but not in training. Turning the knob to `-0.005` asks the model to imagine upside-down gravity.

## What I found

After tuning on seed 0 and freezing the recipe, seeds 1 to 3 were tested on 2,000 new clips. Constant-push designs (`push_linear_solve`, `push_solve`, `push_concat`) reach 97% to 102% of true upward pull in every fresh seed, while the ordinary design (`concat`) reaches 45% to 70%. A plain linear model (`push_linear_solve`) does as well as the neural ones. With the push penalty, `concat_pen` is erratic across seeds (1.05, 0.39, 0.49).

| Design | Pull/true at -0.005 (seeds 1, 2, 3) | Mean position error `err8` at -0.005 |
| --- | --- | --- |
| `push_linear_solve` | 0.98, 0.97, 0.98 | 0.015, 0.018, 0.014 |
| `push_solve` | 1.01, 1.02, 1.01 | 0.016, 0.016, 0.016 |
| `push_concat` | 0.98, 0.98, 0.99 | 0.014, 0.015, 0.014 |
| `solve` | 0.73, 0.79, 0.83 | 0.017, 0.011, 0.008 |
| `concat` | 0.70, 0.45, 0.63 | 0.028, 0.023, 0.022 |
| `concat_pen` | 1.05, 0.39, 0.49 | 0.034, 0.027, 0.019 |

Pull is median acceleration and `err8` is mean position error (share of frame width) over the first 8 imagined frames; knob-off `err8` is `0.087` to `0.090`. Written predictions about `solve` were only partly met, and `push_solve` winning was not predicted (noticed on seed 0, held on seeds 1 to 3).

## What it does not show

This is a toy one-ball world; a hand-written ball tracker and parabola fit could do it too, though this model got no physics labels while training. The version with walls failed first: 13 rounds in a walled box failed because bounces dominated the loss, so walls were removed. A constant push fits gravity, not position-dependent forces. `push_solve` never learned drag (`R^2` 0.00) and reads one clip's gravity roughly (`R^2` 0.73–0.74). No novelty is claimed; two literature searches found no example of reversing gravity in a latent model learned from video.

## How to run

Train, test, and export the demo (in order), then open `demo/index.html`:

```bash
python openair.py 1 2000 push_solve
python evaluate3.py out.json runs3/push_solve_1.pt
python export3.py runs3/push_solve_1.pt demo/facts.json
```

## Credits

Prior work: [CAMEL](https://arxiv.org/abs/2312.00477) (Blanke and Lelarge, ICLR 2024; linear codes on known states recovering physical parameters) and [CoDA](https://arxiv.org/abs/2202.01889) (Kirchmeyer et al., ICML 2022).

README and audit written by Gemini 4 Neon, checked against the results by Claude, which wrote the code. Full notes, including every failed round, are in `notes/Log.md`; the audit is `notes/Neon-audit-open-air.md`.
