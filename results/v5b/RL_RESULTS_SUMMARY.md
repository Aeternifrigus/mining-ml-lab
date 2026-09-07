# Phase 5 Model-Residual RL: Honest Results

## Summary: RL Is Not Shown to Be Necessary

**The "RL wins" claim was invalid.** The honest comparison (RL vs Corrected Rule without RL) shows no significant improvement. Nearly all reported gain came from a **rule fix**, not RL.

---

## Honest Comparison: RL vs Corrected Rule (No RL)

| Metric | Sigma 0.5 | Sigma 0.8 |
|--------|-----------|-----------|
| Corrected Rule (no RL) | 2,094,999 | 4,405,598 |
| RL Agent | 2,134,498 | 4,422,456 |
| **RL Gain** | **+1.9%** | **+0.4%** |
| 95% CI (paired bootstrap) | [-15,694, 110,452] | [-24,160, 56,681] |
| CI excludes 0? | ✗ NO | ✗ NO |
| >3% improvement? | ✗ NO | ✗ NO |

**Conclusion**: RL does not significantly outperform the corrected rule on either sigma.

---

## Where the Gain Actually Came From: The Rule Fix

The "RL win" was almost entirely from fixing the waste-stripping logic in `CorrectedBayesianDrillRule.act()` to use corrected beliefs instead of raw estimated grades.

### Control: Corrected Rule vs Original Baseline (Rule Fix Alone)

| Metric | Sigma 0.5 | Sigma 0.8 |
|--------|-----------|-----------|
| Original Baseline | 1,882,999 | 4,166,177 |
| Corrected Rule (no RL) | 2,094,999 | 4,405,598 |
| **Rule Fix Gain** | **+11.3%** | **+5.7%** |
| 95% CI | [60,070, 384,161] | [32,871, 488,544] |
| CI excludes 0? | ✓ YES | ✓ YES |

**85-90% of the reported "RL gain" was actually the rule fix.**

---

## Headroom Test: Maximum Possible from Bias-Correction Channel

Oracle bias corrections (perfect knowledge of all true grades) applied through the same channel RL controls:

| Metric | Sigma 0.5 | Sigma 0.8 |
|--------|-----------|-----------|
| Original Baseline | 1,882,999 | 4,166,177 |
| Oracle Bias | 2,141,809 | 4,462,129 |
| **Total Oracle Gain** | **+13.7%** | **+7.1%** |
| **Additional over Rule Fix** | **~2.2%** | **~1.3%** |

The bias-correction channel has **very little headroom left** (~2% at σ=0.5, ~1% at σ=0.8). The rule fix already captured most of the available value.

---

## Problems Found in the Original "RL Wins" Claim

1. **Unfair baseline**: RL wrapped `CorrectedBayesianDrillRule` (with fixed stripping), but baseline was original `BayesianDrillRule` (old logic).

2. **Test leakage**: Training picked best checkpoint on seeds 83000-83039 (first 40 of 80 test seeds).

3. **Gate 1 failed** but was reinterpreted as success (σ=0.8 baseline beat oracle due to variance).

4. **Training stopped early**: ~27k of 300k planned steps; entropy constant at ~10.1 suggests barely trained policy.

5. **Training code bugs** (not fixed, but irrelevant given headroom):
   - Fixed exploration noise across ~47 dimensions
   - One PPO update per episode
   - Entropy term has no gradient
   - Pile/buffer corrections never reach the rule

6. **Selection bias**: Earlier residual variants (-8.7%, -10.3%, +14.5%) evaluated on same test seeds; picking winner adds bias.

---

## Honest Project Status

| Stage | Status |
|-------|--------|
| Strong conventional baseline (Bayesian + VOI + MILP) | ✓ Done |
| Rule fix (corrected beliefs for stripping) | ✓ Done, +6-11% |
| Residual RL on bias-correction channel | ✗ No significant gain |
| Residual RL on other channels (plant level, dig split, drilling) | Not tested |

**The honest status remains: "RL ties or loses to strong rules."**

The one real finding: **correcting the rule's inputs (e.g., waste-stripping beliefs) is worth 6-11% on its own.**

---

## Recommended Next Steps (If Pursuing RL)

Per the headroom-first methodology:

1. **Run headroom tests first** on channels where rules/MILP handle things poorly:
   - Plant level selection (discrete, non-differentiable)
   - Dig split across faces (continuous allocation)
   - Drilling timing (sequential, non-myopic)

2. **If a channel shows real headroom** (>5% with CI excluding 0):
   - Train a small policy on that channel only
   - Compare against rule tuned on same knobs
   - Use fresh, non-overlapping seeds

3. **If no channel shows headroom**: No RL can help; training produces only noise.

---

## Files Created for Honest Evaluation

| Script | Purpose |
|--------|---------|
| `v5b_control_corrected_rule.py` | Corrected rule (no RL) vs original baseline |
| `v5b_headroom_oracle_bias.py` | Oracle bias vs baseline (max headroom) |
| `train_model_residual_rl.py` | Fixed: validation seeds 82000-82039 (no test leak) |
| `test_model_residual_rl.py` | Fixed: RL vs corrected rule (fair baseline) |

Run with:
```bash
python scripts/v5b_control_corrected_rule.py
python scripts/v5b_headroom_oracle_bias.py
python scripts/test_model_residual_rl.py
```