**PASS WITH FIXES**

As a small, transparent demo (credit for freezing after seed 0, reporting failed pre-registered predictions, and logging the 13 failed wall-box runs), there is a real effect here. However, **your proposed one-line claim cannot be published as written**: the baseline comparison is confounded, the headline accuracy metric hides large per-clip errors and worse trajectory error, and the numbers themselves expose an evaluation-horizon artifact.

Here are the 6 most serious problems, ordered by severity:

---

### 1. Unfair, heavily confounded comparison against `concat` (breaks your causal claim)
Your claim attributes the 30–55% gap over `concat` to *"when the knob's push is not allowed to depend on the state."* The experiment does not isolate that variable:
- **Asymmetric tuning and regularization:** `solve` and `push_solve` were tuned on seed 0 and given an L2 push penalty (`weight 1.0`); `concat` got **no penalty and no tuning**. Benchmarking a tuned, regularized model against an untuned, unregularized baseline invalidates the "30 to 55 percent short" headline.
- **Four simultaneous changes vs. `concat`:** `push_solve` differs from `concat` in (i) state-independent push (`B`), (ii) explicitly additive linear conditioning (`+ Bc` vs. nonlinear MLP input), (iii) test-time least-squares code inference vs. amortized encoder, and (iv) push penalty + 2D code (and `concat`'s code dimension is not even stated).
- **Even `push_solve` vs. `solve` is confounded:** you changed both `F(z) -> B` *and* code dimension (`3 -> 2`).

**Fix:** Match tuning/regularization on `concat`, match code dimensions (`2` vs. `3`) between `solve` and `push_solve`, and add an amortized-encoder model with a constant additive push (`push_concat`: $z' = z + F_0(z) + Bc$) to separate test-time least squares from additive constant-push structure.

---

### 2. "Accurate to 0.0004" hides large per-clip errors, worse trajectory error, and mixed units
- **Median-over-clips hides per-clip error larger than `0.0004`:** Assuming $g \sim \text{Uniform}(0.001, 0.005)$, $\text{SD}(g) = 0.004/\sqrt{12} \approx 0.00115$. Because `push_solve` only achieves $R^2_g \approx 0.733$ and the knob starts from *"the model's own estimate of $g$,"* the per-clip RMSE of the starting estimate $\hat{g}$ alone is $\sqrt{1 - 0.733} \times 0.00115 \approx \mathbf{0.00060}$—already **1.5× worse than `0.0004`**, *before* accounting for unmodeled drag ($R^2 = 0.001$). Taking the median across 2,000 clips cancels zero-mean per-clip noise and leaves only the systematic bias.
- **Trajectory error contradicts the headline:** Over 10–16 frames, a `0.0001` pull miss shifts position by only `~0.002–0.005`, yet `push_solve`'s `err -.005` is `0.027–0.028` (~6–10× larger, driven by per-clip $\hat{g}$ and drag errors). On decoded position error at `-0.005`, **`solve` actually beats `push_solve` in 2 of 4 seeds** (seed 0: `0.021` vs. `0.025`; fresh seed 3: `0.020` vs. `0.027`). In-distribution (`err .003`), `push_solve` is the **worst of all three models** (`0.012–0.013` vs. `solve` `0.006–0.011` and `concat` `0.008–0.012`).
- **Misleading scale and error diagnosis:** `0.0004` is **10% of the entire training span** (`0.004`), and represents a **50% error at $g=0.001$** (`0.0003` vs. `0.0006`) and **100% error at $g=0$** (`-0.0006` vs. `-0.0003`). Pairing an unscaled absolute number (`0.0004`) against a relative percentage (`30–55%`) exaggerates the contrast. Also, check your own slope arithmetic: true pull itself has slope `(0.0079 - (-0.0050)) / 0.014 = 0.921` vs. set $g$ (because of drag), while `push_solve` seed 3 has slope `0.0127 / 0.014 = 0.907`—so relative to *true* pull, the slope is `0.984` (~1.6% off, not 9% off), with a near-constant `-0.0003` bias.

**Fix:** Report per-clip pull error (MAE and IQR/90th percentile), quote pull error in relative terms or as a fraction of the training range, and state explicitly that `push_solve` trades away drag and in-range accuracy for cleaner median extrapolation.

---

### 3. Variable-horizon truncation artifact visible in the numbers (`err .009 < err .003`)
Test clips are *"scored on decoded pictures while the real ball is fully in view."* Because position error grows roughly as $t^2$, stronger gravity makes the real ball exit the frame sooner, truncating the rollout and artificially lowering error.

The table catches this directly: across **all four seeds** of `push_solve`, extreme extrapolation at `g = 0.009` (nearly 2× max training gravity) has **25–38% lower position error** (`0.008–0.009`) than in-distribution `g = 0.003` (`0.012–0.013`). Even `concat` seed 1 is lower at `0.009` (`0.009`) than at `0.003` (`0.010`). Similarly, filtering training clips to stay in view induces selection bias between $g$, drag, and initial velocity (visible in true pull being `-0.0003` rather than `0` at `g = 0`).

**Fix:** Report the average number of scored frames at each $g$ setting, and report fixed-horizon position error (e.g., frames 1–6 or 1–8 on clips still in view across conditions).

---

### 4. Overclaiming "trained from pixels" and "never told any physics"
Your architecture embeds nearly the entire kinematic structure of open-air gravity:
1. **Spatial soft-argmax** on a single ball in empty space is an explicit 2D centroid tracker.
2. **PCA + finite differences** produces an explicit 4D `(position, velocity)` state up to a linear transform.
3. **Constant additive step** (`+ Bc`) hard-codes constant acceleration in state space—once you regress `c` on **4,000 ground-truth labelled clips**, linear extrapolation of a constant force is mathematically guaranteed by linearity in `c`.

Combine this with the fact that you removed walls after **13 failed rounds** specifically because wall bounces broke the model (and `push_solve` still fails completely on state-dependent drag, `R^2 = 0.001`), and the honest finding is narrower: *linear state-independent conditioning on an extracted `(pos, vel)` bottleneck enforces linear extrapolation for a constant force, at the cost of failing on state-dependent dynamics (drag, walls).*

**Fix:** Drop "never told any physics" and qualify "from pixels" by noting the spatial soft-argmax `(pos, vel)` bottleneck and the 4,000 labelled clips used to fit the knob.

---

### 5. Post-hoc winner selection, failed pre-registration, and thin statistics ($N=3$)
- Your pre-registered predictions were about **`solve`**, and they largely failed: Q1 (`1/3`), Q2 (`0/3`), and Q4 barely passed (seed 1 is a `1.01` tie at `-0.005`, seed 2 hits the `1.50` limit at `0.003`: `0.012 / 0.008 = 1.50`). `push_solve` was promoted post-hoc from seed 0.
- While running 3 fresh seeds (`1, 2, 3`) after freezing is good practice, **$N=3$ is small** given the seed instability in the other models (`solve` `R^2 g` ranges `0.73–0.94`, `err -.005` ranges `0.020–0.047`; `concat` pull ratio ranges `0.45–0.70`).
- **Undefined columns & minor rounding mismatches:** `slope` and `size` are never defined in the setup. In particular, `concat` has `slope = 0.95–0.98` while missing `-0.005` by 30–55%, implying `slope` is an in-range diagnostic—yet in the text you compare `push_solve`'s `0.91` to the full-range slope. Also check rounding consistency between the per-seed table and summaries (`solve` seed 1 `-0.0037 / -0.0050 = 0.74` vs. `0.73`; seed 3 `-0.0041 / -0.0050 = 0.82` vs. `0.83`; `concat` seed 1 `R^2 g = 0.875` rounded down to `0.87`).

**Fix:** Define every table column explicitly, compute summary ratios from consistent precision, report dispersion across clips and seeds (or add 2–5 more seeds, since training is tiny), and frame `push_solve` explicitly as a post-hoc finding confirmed on 3 held-out seeds in a simplified obstacle-free setting.

---

### 6. Missing controls: linear dynamics baseline and starting-point ablation
- **No pure linear dynamics baseline (`z' = Az + Bc`):** Given Stage 1 already extracts linear 4D `(pos, vel)` coordinates, a purely linear state-space model with no MLP $F_0(z)$ at all would likely extrapolate gravity *and* capture linear drag (via `A`) better than `push_solve`. Without it, it's unclear whether the neural predictor $F_0(z)$ is helping or just introducing the `-0.0003` bias.
- **No starting-point ablation (true $g$ vs. $\hat{g}$, or fixed $\Delta g$ shift):** Because the knob starts from each model's own noisy $\hat{g}$, knob extrapolation is confounded with per-clip $g$-estimation accuracy (where `concat` at `R^2 = 0.87–0.92` actually beats `push_solve` at `0.73–0.74`). Testing a fixed $\Delta g$ intervention (or true $g$ start) cleanly separates the two.
- **Random-direction control underspecified:** In 2D code space (`push_solve`), one random vector per seed can trivially align with or oppose the knob; specify whether it is sampled per clip or per seed (note in `solve` seed 3, random `0.191` beat knob-off `0.198`).

---

### Bottom line on the one-line claim
Before running the missing baselines/controls, an honest version of the claim would read something like:
> *"In an obstacle-free single-ball video world using a spatial soft-argmax position/velocity bottleneck, constraining the latent code to a state-independent additive push (`+Bc`) lets a linear gravity knob fit on downward-only clips reverse gravity with median pull within `0.0004` (`~8%` of `|-0.005|`) across 3 fresh seeds—at the cost of losing drag (`R^2 = 0`) and worse in-range trajectory error than a state-dependent model."* (Hold the `concat` comparison until `concat` is tuned/regularized and ablated against `push_concat`.)
