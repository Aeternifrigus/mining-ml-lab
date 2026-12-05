# Exploratory eight-shovel ROM RL improvement test

This is a new exploratory algorithm-development test after the failed eight-shovel joint PPO result in commit `4434159`. That run selected planner imitation at update zero for seed 0, and all three selected policies materially underperformed the tuned rule. The earlier result remains unchanged and visible. This protocol tests whether the avoidable gap came from distilling the weaker planner rather than the strongest rule.

This is not a confirmatory continuation of the earlier study and cannot erase its failure. No performance claim will be made unless the frozen policy passes the criteria below on the untouched final split.

## Fixed task and opponents

Use the existing eight-shovel synthetic persistent-regime world without changing its dynamics, reward, action space, observations, public-information boundary, truck assignments, or tuned opponents. Evaluate both mild and severe conditions. Keep the four destination lanes and binary reclaim action. Compare with the weighted policy, tuned `BlendRule`, public joint planner, and routing-only planner. Reuse the frozen eight-shovel parameter and opponent selections from `4434159`.

The protocol changes only the learning method: behavior-clone the strongest tuned rule instead of the weaker public planner, then fine-tune with PPO. This hypothesis follows inspection of the earlier report, so any eventual success is explicitly exploratory.

## Data splits and training

Use new mine seeds: training and imitation mines 11000 through 11099 in both conditions; validation mines 11100 through 11149 per condition; final mines 11200 through 11299 per condition. None of these ranges appeared in the prior eight-shovel study. Final mines remain unopened until all three policy checkpoints, code, configuration, and hashes are committed.

Train three independent seeds, 0, 1, and 2. Collect imitation actions from the frozen tuned `BlendRule` on training mines only. Initialize the policy from those demonstrations, then run 300 PPO updates with the previous run's four continuing trajectories per update, two per condition, 25-window truncated segments, bootstrapped values, and unchanged PPO optimizer, clipping, discount, GAE, and entropy schedule. Keep the previous observation and action masks. Do not tune hyperparameters or change the environment after training starts.

At update 0 and every 100 updates, evaluate on validation mines only. Per seed, retain the checkpoint with the greatest paired mean profit versus the tuned rule across both conditions. Keep a tuned-rule fallback shield: at deployment, use the learned action only when its masked categorical probability is at least 0.60; otherwise use the tuned rule's action. Freeze and commit all checkpoints and the shield threshold before opening final seeds once.

## Outcomes and gate

Report results for all three seeds, both conditions, and every opponent. Include per-mine relative mean and median lift with paired 95% bootstrap lower bounds, paired loss share, absolute profit, ROM deposited and reclaimed, and the learned-action / rule-fallback share. Relative lift divides paired profit difference by absolute reference profit; zero-profit references fail that comparison.

The severe-condition success threshold is unchanged from the earlier eight-shovel test: mean and median lift above 2%, paired 95% lower bounds above zero, and loss share below 40%, against both the tuned rule and public joint planner. The mild-condition threshold is mean lift of at least -1% against both. At least two of three seeds must pass every comparison. The shield does not change the thresholds.

Report every failed check. If the gate fails, report failure and stop. No additional seed search or threshold revision is permitted after the final split is opened. Do not edit earlier results. No real-mine benefit is inferred from this synthetic study.
