# Exploratory adaptive drilling RL

## Status and chronology

This is a new exploratory study after several failed gates. It does not reopen or alter any earlier study or result. The routing follow-ups, ROM PPO attempts, Phase 5, Phase 6, and the learned congestion forecaster all failed their preregistered policy-success criteria. The congestion forecaster reduced validation forecast error by 76% for queue wait and 78% for route arrival, but all 6 size-condition policy cells failed on final mines. Earlier Moderate 3 PPO also failed its overall criteria despite positive validation headroom. The historical RL Hero claim remains withdrawn.

This study gives RL one narrower role: choose whether and where to drill for information about upcoming geology. The frozen conventional policy continues to choose digging, stockpile assignment, and reclaim. This is a sequential information-acquisition problem, not an end-to-end replacement of mine operations. The hypothesis is that a policy trained on delayed simulator outcomes can time geological information acquisition better than the existing fixed drill rule. This is not a claim that RL has already succeeded.

## Frozen environment and decision role

Use the frozen Moderate 3 tail-calibration v1 environment and its existing best validation-selected conventional policy, including its selected reclaim offsets, as the operational base. Do not edit that environment, policy, or any of its results. At each shift, the RL component sees only the simulator's currently public observations, the public geological estimates and uncertainty, the visible mining position, available stockpile state, price, capacity, and time remaining. It selects one categorical action: do not drill, or drill one of the four faces. The base policy retains all dig, assignment, and reclaim decisions. The simulator reveals geology only through its existing drill operation. RL receives no true unrevealed grade, future price, or simulator-only state.

Compare against the frozen best conventional policy, the same policy with drilling disabled, and the existing tuned rule with its original drill choice. Also report idle for context. All policies use identical mine seeds and unchanged simulation costs and rewards.

## Seeds and separation

Use new disjoint mine ranges: tuning 900000 to 900199, validation 901000 to 901199, and final 902000 to 902199. Each contains 200 mines. These ranges were selected after checking preregistration files and are not listed among prior study ranges. Use three PPO random seeds 12026, 12027, and 12028. Do not inspect final results until training, hyperparameters, checkpoints, and analysis code are frozen and committed.

## Tuning and training

Use tuning mines only to select the conventional drill-rule comparator from a fixed grid of lookahead values 1, 2, 3, 5 and drill-value multipliers 0.5, 0.75, 1.0, 1.25, 1.5. Keep all other conventional policy parameters frozen at the existing selected values. Evaluate each grid point on all 200 tuning mines and select the highest mean profit, breaking ties by shorter lookahead and then smaller multiplier.

Train a categorical PPO drilling policy with a 2-layer 128-unit MLP, learned categorical logits, separate value head, 16 complete mine episodes per update, 300 updates, gamma 0.99, GAE lambda 0.95, clip 0.2, learning rate 0.0003, 4 PPO epochs per update, minibatches of 64, critic coefficient 0.5, gradient norm limit 0.5, reward scale 100000, learned state-independent action entropy schedule annealed linearly from 0.01 to 0. Use only tuning mines for training, sampled without replacement within each update. Start from the tuned conventional policy's drill choice as a behavior-cloning prior, then fine-tune with PPO. A safety shield limits drilling to one face per shift and falls back to the tuned rule if the learned action is invalid. The shield does not use hidden simulator state.

Train three seeds. Evaluate checkpoints every 10 updates on validation mines only. For each training seed, retain the checkpoint with the greatest validation mean profit, breaking ties in favor of the earlier update. Freeze all hyperparameters before training. Validation may select the checkpoint and tuned rule grid point, but may not change the final gate.

## Final evaluation and success

Evaluate the three selected policies and all frozen reference policies on the same 200 final mines exactly once. For every PPO seed, report paired per-mine relative mean and median lift over the selected tuned conventional drill rule, bootstrap 95% confidence intervals, share of mines lost, mean profit, median profit, 10% trimmed mean, and worst five mine outcomes. Bootstrap paired mine outcomes with 20000 percentile resamples using seed 20261205.

The study succeeds only if at least two of three PPO seeds each exceed 2% relative lift on both mean and median, both paired 95% lower bounds are above zero, and fewer than 40% of final mines lose to the tuned conventional drill rule. Report failure as failure. Do not change the baseline, thresholds, reward, action definition, or success criteria after opening final mines. No follow-up attempt on these seeds is allowed.

## Provenance

Preregistration commit must precede implementation runs that inspect tuning outcomes, training, validation, or final evaluation. All new code and frozen checkpoints must be committed before final seeds are opened. Final seeds are opened once. Commit authorship is Aeternifrigus and commit messages contain no Co-Authored-By trailer. Do not edit history or touch earlier result directories.
