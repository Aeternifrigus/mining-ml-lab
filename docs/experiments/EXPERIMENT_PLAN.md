# v2 experiment plan (written and committed before any v2 result existed)

## Question
In a mine where the plant behaves in ways that rules and linear optimization models describe badly,
is a reinforcement learning controller better than the strongest non-RL alternatives we can build
with comparable effort?

## What is added in v2 (chosen for realism, not tuned toward an outcome)
1. **Hidden ore hardness.** Each segment has a hardness (mean 1, log-sd 0.25, partly shared inside a
   face). Harder ore lowers plant capacity (capacity = nominal / pile hardness, capped at 125%).
   Hardness is never observed directly. The operator sees the capacity ratio of the last shift and
   the share of the pile coming from each face, so it can be inferred, not read.
2. **Nonlinear recovery.** Recovery rises along an S-curve of feed grade, and falls by 0.5 per unit of
   utilisation above 80% of effective capacity. Revenue per grade-tonne was raised so a typical feed
   (grade 1.5) earns the same as in v1.
3. The MILP and the rules keep believing in the linear v1 revenue and the nominal plant capacity.
   That mismatch is the point: real planners work with simplified models.

Everything else (pit, scenarios, penalties, horizon) is as in v1. Parameters: `minerl.config.v2_params()`.

## Methods
* `blend_greedy`: the hand-written v1 rule, untuned.
* `tuned_rule`: the same kind of rule with six knobs tuned by CMA-ES on 40 training scenarios
  (seeds 1000-1039, uncertainty cycled over 0.1, 0.3, 0.5), about 8,000 simulator episodes. It can use
  the same observed plant capacity ratio as the agent. Tuning budget is above the RL budget per run.
* `rolling_milp`: 8-shift rolling MILP on the linear model, executed in the true v2 simulator.
* `ppo`: PPO, same architecture and hyperparameters as v1 (not tuned), 300k steps, **three training
  seeds (0, 1, 2) all reported**. Best checkpoint per seed chosen on 30 validation episodes
  (seeds 2000-2029, uncertainty mixed). No cherry-picking of seeds.

## Evaluation
* Test scenarios: seeds 0-199 at each uncertainty level (0.1, 0.3, 0.5). Never used for training,
  tuning or checkpoint choice.
* Metric: mean profit per scenario; paired differences versus `tuned_rule` with 95% bootstrap
  intervals (10,000 resamples).
* Rolling MILP is slow, so it runs on seeds 0-14 at uncertainty 0.3 only and is compared on those seeds.

## Pre-registered decision rule
Primary endpoint: paired difference PPO minus `tuned_rule` at uncertainty 0.3.

RL is called **shown to be useful here** only if all of these hold:
1. For every one of the three PPO seeds the interval lower bound is above 0 at uncertainty 0.3.
2. The mean gain is at least 3% of `tuned_rule` mean profit at uncertainty 0.3, for every seed.
3. At uncertainty 0.1 and 0.5 the mean difference is positive for at least two of three seeds.

If any of these fails, the write-up will say RL was **not shown to be necessary** in this setting, whatever
the other numbers look like. A result that RL ties or loses will be reported as it is.

## Diagnostics (reported, not used for the decision)
* PPO with the extra observation features zeroed at test time (indicates whether it uses them; it is
  not a clean ablation because the policy was trained with them).
* PPO versus the rolling MILP on the 15-seed subset.

## Known weaknesses of this design (stated in advance)
* One pit, synthetic weather and prices.
* The tuned rule has no online estimator for hardness. A rule engineered with such an estimator might
  close a gap that this experiment attributes to RL.
* Three training seeds is a small sample of training randomness.
