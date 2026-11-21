# Learned congestion forecaster study

## Chronology and scope

This is a new post-failure study. It tests supervised prediction of public congestion outcomes, not end-to-end reinforcement learning. A successful forecast error result alone will not count as a profit improvement. All earlier data, policies, reports, and conclusions remain untouched.

The earlier record is:

| Attempt | Gate or comparison | Result |
|---|---|---|
| Stockpile V1 | Held-out profit against blend-aware rule | Small gain at low uncertainty and ties at higher uncertainty; the comparator was designed after early results. |
| Stockpile V2 | Preregistered PPO criteria against tuned rule | Failed all criteria. |
| Stockpile V3 | Parameter information opportunity | Failed, minus 0.2%. |
| Stockpile V4 | Information and final RL gates | Opportunity gates passed, final RL criteria failed. |
| Stockpile V5 | Validation of learned grade correction | Zero correction selected. |
| Stockpile V5b | Held-out PPO uplift | Intervals included zero. |
| Moderate 3 original comparison | Exploratory RL Hero claim against untuned rule | Claim withdrawn after identifying the weak reference, a loss-making scenario, and test-seed leakage. |
| Moderate 3 checkpoint audit | Paired profit against retuned rule, constant draw, and idle | Plus 0.361M versus retuned rule, but constant-draw and idle checks failed. |
| Moderate 3 bounded costs | Loss-size and idle gates | Loss-size gate passed, idle gate failed. |
| Moderate 3 tail calibration | Validation and final RL | Validation passed, 0 of 3 final seeds passed. |
| Drift V1 oracle | Relative mean and median against static rule | Failed at minus 33.45% and minus 33.54%. |
| Drift V1 regime-informed amendment | Relative mean and median | Failed at plus 2.65% and plus 1.85%. |
| Drift V1 Route 1 | Five percent opportunity gate | Failed at plus 2.84% mean and plus 1.97% median. |
| Drift V2 Route 2 | Planner opportunity gate | Failed at plus 2.96% mean and plus 1.53% median. |
| Dispatch V1 through V3.1 | Simulator plausibility gates | Receiving bottleneck and service-step issues were found and corrected; these were not learned-policy wins. |
| Dispatch V3.2 | Adaptive opportunity gate | Failed at all sizes. |
| Dispatch ROM pilot | Six-shovel exploratory opportunity | Passed the pilot. |
| Dispatch ROM confirmation | Public planner against tuned rule | Normal condition passed, slowdown condition failed. |
| Dispatch routing V2 | Planner gate at 4, 6, and 8 shovels | Every size failed the full gate. Normal-only results at 4 and 6 did not satisfy the two-condition gate. |
| Dispatch exploratory PPO | Fresh routing results | 0 of 3 seeds passed at every size; update zero was selected throughout, with only 19 to 29 updates completed. |
| Dispatch Phase 5 fair test | Tier A profit and Tier B planner-lift/latency | Both tiers failed at 4 and 6 shovels after 300 updates. Two six-shovel policies had mean gains, but medians and latency missed the preregistered bars. |
| Dispatch Phase 6 Part A | Frozen six-shovel replication on 200 fresh mines per condition | Both tiers failed. Means were plus 1.33% to plus 2.24%; medians were plus 0.31% to plus 1.75%. |
| Dispatch Phase 6 Part B | Eight-shovel planner and tuned-rule gate | Failed. Planner mean lift was minus 0.28% normal and minus 6.25% under slowdown; no RL was trained. |
| Six-shovel synthetic joint-control opportunity | Joint planner against rule and matched routing ablation | Failed the opportunity gate; joint-control lift over matched routing plus weighted reclaim was small and uncertain. |
| Eight-shovel ROM joint RL8 | Planner imitation plus PPO | Failed, 0 of 3 seeds. Selected policies substantially underperformed the tuned rule. |
| Eight-shovel ROM joint RL8 V2 | Tuned-rule imitation plus PPO and confidence fallback | Failed, 0 of 3 seeds. Final mean lift versus the tuned rule was negative in both conditions for every seed. |

The withdrawn RL Hero claim remains withdrawn. This protocol does not reopen or revise any earlier gate.

## Question and fixed environment

Test whether a supervised forecaster trained only on tuning mines can predict public shovel queue waits and shovel-to-crusher route arrival ETAs better than deterministic public projections, and whether substituting those forecasts into the existing ROM rule or public planner improves profit.

Use the existing Dispatch V3.2 ROM simulator, 4, 6, and 8 shovels, normal and crusher-slowdown conditions, the four existing destination lanes, and the existing binary reclaim decision. Keep weighted truck assignment unchanged. Keep all existing rule and planner decision thresholds, costs, and action masks unchanged. Freeze each size's weighted parameters, tuned rule settings, planner settings, and strongest existing comparator from `results/dispatch_rom_routing_v2/selected.json` before training.

The best tuned rule comparator at each size is the frozen `best` policy in that file. At 4 and 6 shovels this is the tuned forecast rule; at 8 shovels it is the weighted rule. Evaluate both the tuned-rule-plus-forecaster and public-planner-plus-forecaster variants at every size, regardless of which is the best comparator.

## Public observations, labels, and model

Take a public-state snapshot at every five-minute decision window. Inputs may include time, shovel and truck phases, public shovel queues and downtime, current buffer and ROM inventory, current crusher rates and capacities, nominal route distances and truck speeds, and public commitments. Exclude simulator seed, random stream state, future events, true grades, hidden future crusher schedules, and all other private simulator state.

For each snapshot, create labels from subsequent realized events in that same tuning mine:

* For each shovel, time from the snapshot until the next truck begins loading at that shovel.
* For each shovel-to-crusher route, time from the snapshot until the next loaded truck from that shovel reaches the destination queue.

Train four clipped time-to-event targets per output, for horizons of 5, 10, 15, and 20 minutes. If no event has occurred by horizon H, use the fixed censored label H plus 5 minutes. These labels are targets only. Train one size-specific shared MLP with two 128-unit ReLU layers and linear output heads. Standardize inputs and targets using tuning data only. Train for 100 epochs with Adam, learning rate 0.001, batch size 512, and squared error averaged equally over shovel-wait and route-ETA outputs. Fix framework and NumPy seeds to 20261204. Do not select architecture, epoch, or hyperparameters on validation or final data.

For the deterministic benchmark, use the existing planner's public projections: current shovel queue commitments times public nominal loading time for shovel wait, and public nominal loaded route time plus the existing two-minute receiving allowance for route ETA. Apply the same 5, 10, 15, and 20-minute censoring to both deterministic and learned predictions.

## Accuracy gate, in order

Train only from the training split below. First evaluate both forecaster and deterministic projections on the validation split. Report MAE by task, size, condition, and horizon, plus the observed and predicted shares of queue waits and route ETAs beyond each horizon.

Proceed to policy integration only if, pooled across sizes, conditions, and horizons:

1. Mean route-ETA MAE is at least 5% lower than the deterministic projection and the paired 95% bootstrap lower bound on MAE reduction is above zero.
2. Mean shovel-queue-wait MAE is at least 5% lower and the paired 95% bootstrap lower bound on MAE reduction is above zero.

Use 20,000 paired mine bootstrap resamples with NumPy seed 20261204. If either accuracy check fails, stop. Do not run policy comparisons or open final seeds after a failed accuracy gate. Report the failed gate.

## Integration and policy evaluation

If the accuracy gate passes, substitute the learned queue-wait and route-ETA projections in the existing tuned rule and public-information planner. Use the same forecaster with each controller. Preserve their existing action selection logic and thresholds. The forecaster may alter projected event times only. It may not change truck assignments, legal actions, reclaim thresholds, reward, or environment dynamics.

Evaluate the two integrated variants and all unmodified references on the validation split. For each size, select one integrated variant by the greatest paired mean profit improvement over that size's frozen best tuned rule, pooled equally across the two conditions. Ties select tuned-rule-plus-forecaster. Report both integrated variants whether selected or not. Validation is used for model selection only. No retraining or threshold changes are allowed after validation.

## Seeds and final gate

Use new mine seeds: training 12000 through 12199, validation 12200 through 12319, and final 12400 through 12519. Each range is reused across sizes and conditions for paired comparisons, but not across splits. This provides 200 tuning mines and 120 validation and 120 final mines per size-condition cell. The final split remains unopened until the forecaster, selected integrations, scripts, configurations, and their hashes are committed.

A size passes only if its validation-selected integrated policy beats that size's frozen best tuned rule in both normal and slowdown conditions. In each condition, per-mine relative mean and median lift must each exceed 2%, paired 95% bootstrap lower bounds must each be above zero, and fewer than 40% of mines may lose. Relative lift is `(integrated profit - best tuned rule profit) / abs(best tuned rule profit)`. A zero reference profit makes that mine's relative comparison fail. Use 20,000 paired bootstrap resamples with NumPy seed 20261204.

Open the final split once, with at least 120 paired mines per size-condition cell, only after the freeze commit. Report every cell, the forecast accuracy gate, relative mean and median with 95% intervals, share of mines lost, five worst paired mines, and the results for each size and condition. Report failure as failure. Add a case-study row to the README for the forecasting gate and, if reached, the policy result. Do not alter earlier case-study rows or results.
