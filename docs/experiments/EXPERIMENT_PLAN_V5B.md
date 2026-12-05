# V5b: Stronger Conventional Baseline — Pre-registered Protocol

**Committed before any V5b code execution.**

## Objective
Build and evaluate a stronger conventional baseline incorporating:
1. **Bayesian grade updating** (Kriging with known spatial correlation: face_corr=0.3, AR ρ=0.7)
2. **Value-of-Information (VOI) drilling** (myopic VOI > drill_cost)
3. **Longer-horizon rolling MILP** (H=15 with terminal value for exposed ore)

Compare against V4 `drill_rule` baseline. If any conventional method clears the gate, Phase 5 (residual RL) is justified.

## Hypotheses
- **H1**: Bayesian updating + VOI drilling captures >15% of the info-oracle gap.
- **H2**: Longer-horizon MILP with exposed-value captures >15% of the info-oracle gap.
- **H3**: Combined (Bayesian + long MILP) captures >15% of the info-oracle gap.

## Methods Compared
| Method | Description |
|--------|-------------|
| `drill_rule` | V4 baseline (exponential smoothing belief, myopic drilling) |
| `bayesian_no_drill_rule` | Bayesian beliefs, no drilling |
| `bayesian_drill_rule` | Bayesian beliefs + VOI drilling |
| `rolling_milp_long` | H=15 MILP with exposed-value terminal, point beliefs |
| `bayesian_rolling` | Bayesian beliefs + H=15 MILP (uses posterior mean in spec) |
| `info_oracle_rule` | Free perfect information (reference only) |

## Protocol

### 1. Tuning (seeds 1000–1039, 40 scenarios, alternating σ=0.5/0.8)
Tune each rule with CMA-ES on 12,000 episodes (same budget as V4).
- `bayesian_no_drill_rule`: 9 knobs (KNOBS_BAYESIAN_DRILL_BASE)
- `bayesian_drill_rule`: 10 knobs (KNOBS_BAYESIAN_DRILL)
- `rolling_milp_long`: No knobs (fixed H=15, time_limit=30s)
- `bayesian_rolling`: Uses `bayesian_drill_rule` beliefs in MILP spec

### 2. Gates (seeds 60000–60099, σ=0.5, 100 scenarios)
**Gate A (Information matters):**
`info_oracle_rule` must beat `drill_rule` by ≥8% of `drill_rule` profit.

**Gate B (Rules not saturating info value):**
Best new conventional method must capture <85% of the info gap.
Gap = `info_oracle` - `drill_rule`
Capture = (best_new - `drill_rule`) / Gap
Must be < 0.85.

**Both gates must PASS to proceed to test.**

### 3. Test (seeds 83000–83079, 80 scenarios, alternating σ=0.5/0.8)
Paired comparison against `drill_rule` baseline.
Bootstrap 95% CI on paired differences, 10,000 resamples.

**Success criteria (ALL must hold):**
1. Best new method captures >15% of info gap at BOTH σ=0.5 and σ=0.8.
2. Validation profit improvement over `drill_rule` >3% at BOTH sigmas.
3. Paired bootstrap 95% CI lower bound >0 at BOTH sigmas.

If all three met → Phase 5 (residual RL) justified.
If not → Iterate Phase 4 or conclude RL not necessary.

## Tuning Budgets
| Method | Episodes | Wall-time target |
|--------|----------|------------------|
| `bayesian_no_drill_rule` | 12,000 | ~5 min |
| `bayesian_drill_rule` | 12,000 | ~5 min |
| `rolling_milp_long` | N/A (no tuning) | N/A |
| `bayesian_rolling` | N/A (uses tuned Bayesian rule) | N/A |

## Data Splits (fixed, same as V5)
- Training: seeds 81000–81119 (240 episodes)
- Validation: seeds 82000–82039 (40 scenarios)
- Test: seeds 83000–83079 (80 scenarios)

## Pre-registration
This plan is committed before any V5b results exist.
Code changes: `src/minerl/bayes.py`, `src/minerl/voi.py`, `src/minerl/rules.py`,
`src/minerl/milp.py`, `src/minerl/planners.py`, `scripts/v5b_prepare.py`,
`scripts/v5b_evaluate.py`, `tests/test_bayes.py`.