# v3 experiment plan (committed before any v3 code or result existed)

## Question
If the plant's behaviour differs from episode to episode and can only be learned from noisy feedback,
is a reinforcement learning controller better than the strongest non-RL controllers we can build?

## The scenario
Each episode draws three hidden plant parameters that stay fixed inside the episode:
* `g_mid` ~ U(0.9, 1.6): feed grade at which recovery is half way up its S-curve
* `g_scale` ~ U(0.15, 0.35): steepness of that S-curve
* `util_pen` ~ U(0, 1.5): recovery lost per unit of utilisation above 80% of effective capacity

Everything from v2 stays (hidden ore hardness, grade error, rain, breakdowns, prices). After every shift in
which the plant ran, the controller observes its own feed grade, utilisation and a **noisy measured
recovery** (3% noise). It gets the last 8 shifts of this feedback as input. It never sees the three parameters.
The MILP and the rules designed for earlier versions keep their linear revenue belief.

## Gate: does knowing the parameters even matter? (run before any RL)
For 8 parameter bins (each of `g_mid`, `util_pen`, `g_scale` above or below 1.25, 0.75, 0.25):
tune the six-knob rule separately per bin (as if the parameters were known), and tune one rule across
all bins. Evaluate both on fresh scenarios.

**If the per-bin rules are not at least 5% better in mean profit than the single global rule, adaptation
has no value in this design. In that case no RL training is run, and the write-up says no learner can
be necessary here.**

## Opponents (all given comparable or larger tuning effort than PPO)
* `global_rule`: six-knob rule tuned across all scenarios (CMA-ES, 8,000 episodes).
* `adaptive_rule`: the same rule plus four knobs that let it react to the observed feedback history
  (estimated recovery slope against feed grade, and recovery loss at high utilisation), tuned by CMA-ES
  on 12,000 episodes. This is the non-RL answer to hidden parameters.
* `rolling_milp`: only if time allows, with no online estimation (reported as a reference).
* `ppo_s0/s1/s2`: PPO over the same observation including the 8-shift feedback window, three training
  seeds, 400k steps each, v1 hyperparameters, best checkpoint on validation seeds 2000-2029.

## Evaluation
Fresh test seeds 30000-30199 at uncertainty 0.1, 0.3 and 0.5 (never used before). Paired differences versus
the **better** of `global_rule` and `adaptive_rule` (chosen by mean profit on the same test set), with 95%
bootstrap intervals (10,000 resamples).

## Decision rule (same shape as v2)
RL is called **necessary in this setting** only if all hold:
1. At uncertainty 0.3, every PPO seed has an interval lower bound above 0 against the better non-RL rule.
2. Every seed gains at least 3% of that rule's mean profit at uncertainty 0.3.
3. At 0.1 and 0.5, at least 2 of 3 seeds have a positive mean difference.

Otherwise the write-up says RL was not shown to be necessary, whatever else the numbers show.

## Weaknesses stated in advance
* One pit, synthetic weather and prices, a synthetic plant. "Hidden plant parameters" are an assumption
  about what real plants are like, not something measured here.
* The adaptive rule's estimator is simple. A better engineered estimator could close any gap.
* Three PPO seeds and one hyperparameter setting.
