# Gemini Neon's audit of the two-ball result (1 Jan, 06:01), as written

**Audit Summary**
The log is unusually transparent—preregistering pass bars, reporting failed ideas (`calm`, `thrift`, `K=3`, `slots`), and keeping seed 5—and `evaluate6.py` has no train/test seed leak (`TEST`, `TEST+1`, `TEST+5` are disjoint from `seed+50`). However, one major unfair comparison, several confounds, a flawed force-slope metric, and small fresh-seed power undermine parts of the claims.

**Claim Verdicts**
- **Claim 1 (Supported, with caveats):** Given a good eye, `solve` and `grow` flip repulsion into attraction (`slope` 0.95–1.03, 93–96% right sign; 20-frame error 0.016–0.023 vs 0.189 untouched). Caveats: heavy scaffolding is built in—per-ball colour channels, 2D position/velocity state axes, linear-in-code push (`c * F(z)`), a post-hoc velocity-lag fix (`HALF=0.5`), and 4,000 labeled calibration clips. Because true charge enters linearly, sign reversal follows mathematically once `F_q(z)` is isolated. Moreover, the force test selects `0.15 < s < 0.4` over 4 frames, avoiding close-range attraction (`s < 0.15`) where repulsive training clips are sparse.
- **Claim 2 (Not supported — unfair comparison):** `concat` does **not** "read the same code." Instead of per-clip least-squares (`fit`), it trains a weak 2-layer mean-pooled MLP encoder (`s.code`), getting far worse R^2 (`0.90/0.61/0.90` vs `0.99+`) and 3× worse *in-distribution* ("ordinary") error (`0.023` vs `0.007–0.008`). Because `s.code` can curve latent coordinates nonlinearly, linear knob extrapolation (`c + (tg - est) @ A`) confounds poor, curved code inference with concatenation.
- **Claim 3 (Partially supported):** `grow` halves upside-down 20-frame error (`0.022–0.030` to `0.011–0.012`), and `grow_nocharge` nicely controls for `grow`'s training confounders (`K=6`, `late=0` giving 3,200 vs 1,800 rollout steps, restarted LR), isolating the `SLOT` penalty + constant slots (a task-specific prior matching constant gravity). However, after iterating across five designs on dev seeds 0–3, only 2 of 3 preregistered fresh seeds worked (plus 1 post-hoc seed 7), and both working fresh seeds failed G5 (~35% higher attract error). Also, the through-origin `gravity up` slope is a ratio of means on a near-constant target—tellingly, broken `grow s5` scores `0.98` despite R^2 = `0.22`.
- **Claim 4 (Correlational, not proven):** The >99% top-2 variance rule is post-hoc from N=1 failure (90.6% vs ≥99.7%), with no causal test and unaudited `eyecheck.py`/`softbox.py`. A 1-in-8 eye failure rate also exposes a fragile vision stage.

**Cheapest Checks That Would Change My Mind**
1. **Fix Claim 2:** Train `concat` taking *frozen `solve` codes* (or exact `(g, d, q)`) so in-distribution error matches `solve`; test ReLU and smooth activations.
2. **Prove Claim 4:** Swap a passing eye into seed 5 (and seed 5's eye into seed 4) to establish causality; train 5–10 new eyes to check the >99% gate's false-positive/negative rate.
3. **Harden Claims 1 & 3:** Report `HALF=0` vs `0.5` on two-ball fresh seeds, stratify attract error on close approaches (`s < 0.15`), add dispersion/R^2 alongside force slope, and run 3+ fresh preregistered seeds for `grow`.

PASS WITH FIXES
