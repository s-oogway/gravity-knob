# Gemini Neon's audit of the look-alike result (1 Jan, 10:28), as written

**Leaks & Integrity:** No label leaks found. `sharpen`, `train_pair`, `refine`, `follow`, and `solve`/`grow` training use images only (`ph` is logged, not backpropagated). `align=True` uses `pos[:,-1]` only for a 1-bit ball-ID permutation before rollout, which is fair for scoring. Pre-registration and dev/fresh separation (seeds 0–3 vs 11–13) are solid, though `check(m)` hardcodes `seed=777`, so fresh L1 mix-up scores reused the dev test clips.

**Claim Audit:**
- **Claim A (partially supported):** Unsupervised localization and tracking work well on repelling clips (0.0% mix-ups), but two caveats weaken it: (1) `drawn()`/`refine()` hardcode the exact `torch.maximum` pixel-compositing law of `both()`—an undisclosed built-in that makes overlap inversion far easier than real occlusion; (2) `check(m)` and `m.see()` only ever observe *repelling* clips (`throws2`), where balls push apart and rarely cross—the 93% close passes (`<0.15`) in `attract` occur only in imagined rollouts, never through vision/tracking. Fresh-seed position errors are also omitted.
- **Claim B (supported, with scope caveats):** Fresh `grow` hits 93–95% attraction slope and 97–99% upside-down gravity, meeting L2–L5. However, the 4-frame force test filters to `0.15 < s < 0.4` (`pool()`), excluding close-range attraction (`s < 0.15`), and fresh `grow` regressed from dev (attract slope 0.93–0.95 vs 0.96–1.00; error 0.028–0.031 vs bar 0.033) while still trading ~35% worse attract error than `solve` (0.020–0.024).
- **Claim C (overclaimed / unfair framing):** `concat_true` indeed gets only 24–40% attraction, but the claim omits that it matches/beats `grow` on **upside-down gravity** (93–102%; ReLU 98–100%) and **ordinary rollouts** (0.006–0.010 vs 0.010–0.012). Moreover, `grow` hardcodes `code x F(state)`—exact linearity matching the linear-in-`(g,d,q)` simulator—against a plain concatenated MLP. That tests multiplicative inductive bias, not unsupervised vs supervised dynamics (`concat_solved` wasn't even run).
- **Claim D (weakly supported):** `NOFOLLOW=1` ran on 1 seed (`s11`, `solve` only, no bar) and is near-tautological: `to_state` computes slot-indexed differences `y[t,b]-y[t-1,b]`, so `Pair`'s `gx >= 0` slot swaps (78.8% of clips) inject huge velocity spikes. This proves *this* velocity formula needs consistent slots, not that global minimum-acceleration DP (`follow`) is necessary.

**Cheapest Checks:**
1. Run `check(m)` on fresh `TEST` clips with `q = -0.001` and `q = 0` (frequent crossings/overlaps), reporting fresh position errors and mix-ups.
2. Add a supervised bilinear/FiLM control (`f0(z) + ph @ F(z)`) and report `concat_true`'s gravity/ordinary scores alongside attraction.
3. Run 3-seed ablations comparing `follow` against greedy frame-to-frame nearest-neighbor matching.
4. Report the 4-frame attraction slope on `s < 0.15` pairs.

PASS WITH FIXES
