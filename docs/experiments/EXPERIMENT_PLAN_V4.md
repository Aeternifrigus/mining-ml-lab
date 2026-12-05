# v4 experiment plan: grade-control drilling (committed before any v4 code or result existed)

## Question
Grade estimates are poor and spatially correlated. The controller can pay to drill ahead and learn the true
grade of a segment before it is dug. When, where and whether to drill is a sequential decision with a
value-of-information trade-off. Is an RL controller better at it than the strongest tuned rule we can build?

## What is added (on top of the v1 mine: Newman1 faces, same economics, 60 shifts)
* **Spatially correlated grade error.** True log-grade error of a segment = face-shared part (share 0.3) plus
  an AR(1) series along the face (rho 0.7) for the rest. Learning one segment's true grade is informative about
  its neighbours. Uncertainty level (log-sd): **0.5 (base)** and **0.8 (high)**.
* **Drilling.** Each shift the controller may drill one segment (the first not yet drilled or dug segment of a
  chosen face, current segment included) for 8,000 money units. Drilling reveals that segment's exact true
  grade. A revealed segment is routed to the pile or the dump on its **true** grade versus the cutoff, an
  unrevealed one on its estimate. Digging also reveals a segment's true grade.
* Everything else as v1 (no hardness or recovery layers, same rain, breakdowns and price model).
* The rolling MILP is not included: it is slow and was the weakest method in v1 and v2.

## Methods
* `no_drill_rule`: a rule with 9 knobs (the v1 six, plus three belief knobs: weight on the face-average bias,
  weight on the nearest revealed segment, and the decay of that weight with distance), drilling disabled.
* `drill_rule`: the same rule plus two drilling knobs (how close to the cutoff a believed grade must be, in
  log terms, to be worth drilling, and how many segments ahead it may drill). 11 knobs.
* `info_oracle_rule` (reference only, not an opponent): the same rule in a world where every true grade is
  known for free. It bounds the value of information for this rule class.
* `ppo_s0/s1/s2`: PPO with the same observation as the rules plus the revealed grades, the last revealed
  log-ratio per face and its distance; action = dig fractions, plant feed level, and a drill choice
  (none or one of four faces). 500k steps, MlpPolicy 2x128, v1 hyperparameters, best checkpoint on validation
  seeds 2000-2029, three seeds all reported.
All three rule variants are tuned by CMA-ES on 12,000 episodes (training seeds 1000-1039, uncertainty
alternating 0.5 and 0.8).

## Gates before any RL training (100 scenarios, seeds 60000-60099, uncertainty 0.5)
* **Gate A (information matters):** `info_oracle_rule` must beat `no_drill_rule` by at least 8% of
  `no_drill_rule` mean profit.
* **Gate B (rules are not already saturating it):** `drill_rule` must capture less than 85% of the gap between
  `no_drill_rule` and `info_oracle_rule`.
If either fails, no RL is trained and the write-up says so.

## Evaluation and decision rule
Test seeds 70000-70199 at uncertainty 0.5 and 0.8. Best non-RL = the better of `no_drill_rule` and `drill_rule`
by mean profit at that level. Paired 95% bootstrap intervals (10,000 resamples).
RL is called **necessary in this setting** only if:
1. At 0.5, every PPO seed has an interval lower bound above 0 against the best non-RL rule.
2. At 0.5, every seed gains at least 3% of that rule's mean profit.
3. At 0.8, at least 2 of 3 seeds have a positive mean difference.
Otherwise: RL not shown to be necessary.

## Weaknesses stated in advance
* One pit, synthetic weather, prices and breakdowns, synthetic grade-error structure.
* Rules are tuned by CMA-ES, not engineered with a proper Bayesian estimator; a stronger non-RL baseline
  (for example kriging-style updating) could widen the gap in either direction.
* No MILP or rolling-horizon opponent in this version.
* Three PPO seeds, one hyperparameter setting.
