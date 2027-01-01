# gravity-knob

## What it is

A small video world model of one ball bouncing between soft spring cushions can turn hidden gravity and air drag past anything seen in training—including upside-down gravity and double drag.

Each 18-frame, 32x32 clip shows a ball (0.18 of the frame wide) between spring cushions. Hidden per clip, gravity pulls down at 0.001–0.005 per frame squared and drag runs 0–0.04. A frozen picture autoencoder ("eye") maps frames into a 4-number state, so position and speed are built in. A physics network learns the next step on 40,000 clips with no physics labels. Labels are not used in training; a linear fit on 4,000 labelled in-range clips only finds the knobs and scores tests.

## What I found

Only solving each clip's code by least squares plus the "calm rule"—penalizing how much a clip's push varies across other clips' states—handled both gravity and drag (`calm_solve`). Neither alone did. Plain `solve` already turns drag well but falls short on upside-down gravity. The calm rule with a network-read code (`calm_read`) did clearly worse on both; the prediction that `calm_read` would match `calm_solve` was wrong. Constant-push (`push_solve`) reversed gravity but missed drag; ordinary concatenation (`concat`, even trained 2x longer or with strong calm weight) lagged; a linear model (`push_linear_solve`) broke on bounces.

Fresh seeds 1, 2, 3 (seed 0 set choices). **Pull**: imagined/true upward acceleration at gravity -0.005 (1.00 is exact). **Upside-down** and **thick-air** (drag 0.08): 20-frame mean position error as a share of frame width (ball: 0.18).

| Model | Pull (seeds 1, 2, 3) | Upside-down error | Thick-air error |
| --- | --- | --- | --- |
| `calm_solve` | 0.92 0.95 0.95 | 0.016 0.019 0.018 | 0.018 0.010 0.011 |
| `solve` | 0.72 0.71 0.73 | 0.025 0.022 0.023 | 0.012 0.011 0.013 |
| `calm_read` | 0.63 0.61 0.65 | 0.033 0.033 0.032 | 0.040 0.034 0.036 |
| `push_solve` | 0.92 0.96 0.94 | 0.032 0.032 0.032 | 0.117 0.118 0.116 |
| `concat` | 0.52 0.30 0.62 | 0.050 0.091 0.062 | 0.047 0.072 0.066 |
| `concat_2x` | 0.56 0.49 0.45 | 0.045 0.065 0.055 | 0.027 0.045 0.035 |
| `concat_calm300` | 0.79 0.79 0.75 | 0.027 0.027 0.030 | 0.077 0.078 0.077 |
| `push_linear_solve` | 0.29 0.40 0.25 | 0.204 0.202 0.206 | 0.162 0.159 0.165 |

In an earlier open-air world (no walls), constant-push designs hit 97–102% of true pull versus 45–70% for `concat`, though a plain linear model did equally well.

## What it does not show

This is one clean ball in a toy simulator over three fresh seeds, with position and speed built in; there is no novelty claim. Hard walls failed in 13 rounds. Calm weight 30 was outside the weights planned in advance (0.1, 1, 10), added after seed 0 fell 12% short. Over 600 frames flipping gravity every 60, height tracks gravity stably, though exact paths drift after 60–120 frames and late speed is up to 11% low.

## How to run

Needs PyTorch and a Mac GPU, or set `DEV=cpu`. Run in order:

```bash
python openair.py 1 2000 push_solve
CALM=30 python softbox.py 1 2500 calm_solve
python evaluate5.py out.json calm_solve=runs4/calm_solve_1.pt
python export4.py runs4/calm_solve_1.pt
```

The first command also trains the eye that the soft box reuses. Then open `demo/index.html`.

## Files

- `softbox.py`: world and training loop entry
- `openair.py`: training
- `world2.py`: models
- `evaluate5.py`: test
- `results/soft_final_table.txt`: all 12 designs
- `notes/Log.md`: every round including failures
- `notes/Predictions*.md`: predictions committed before training
- `notes/Neon-audit*.md`: two outside audits by Gemini 4 Neon, and what they made me fix

## Credits

The calm rule is in the same spirit as [PLSM](https://openreview.net/forum?id=CwNevJONgq) ("Simplifying Latent Dynamics with Softly State-Invariant World Models", NeurIPS 2024), applied to hidden physics instead of actions, and is not new. Related: [CAMEL](https://arxiv.org/abs/2312.00477) (Blanke and Lelarge, ICLR 2024) and [CoDA](https://arxiv.org/abs/2202.01889) (Kirchmeyer et al., ICML 2022).

README and audits written by Gemini 4 Neon, checked against the results by Claude, which wrote the code.
