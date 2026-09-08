# Moderate 3 tail calibration v1

Scenario ID: `moderate3_tail_v1`. Freeze the existing Moderate 3 scenario with band penalty 0.005 and true Fe clipped to [0, 100] percent. Retain all other inputs and simulator dynamics, including impurity penalties. Compare policies on identical mine seeds and label every experiment output with this scenario ID.

## Seeds and conventional gate

CMA-ES and PPO mine seeds are 0 to 99. Validation is 100 to 139. Final test is 700 to 779 and will be opened once, after all selection. PPO random seeds are 0, 1, and 2. CMA-ES random seed is 1.

CMA-ES tunes fixed additive reclaim offsets per blending pile in [-0.2, 0.2], open at the endpoints, with initial offsets zero, initial standard deviation 0.2/3, population 12, and 100 generations. Each generation uses 10 training mines, cycling through a fixed randomized permutation of the 100 tuning mines. Keep the generation winner with the greatest validation mean across the 40 validation mines. This uses 12,000 tuning episodes plus validation. The constant draws are 0.20, 0.35, 0.50 and 0.65, applied to all blending piles on the same underlying stockpile rule. Choose the constant with the highest validation mean, breaking ties in favor of the smaller draw. Idle digs, reclaims, and drills nothing.

On validation, require a strictly positive lower endpoint of the paired 95% bootstrap interval for mean tuned minus idle profit and a strictly less than 10% fraction of seeds with tuned profit below idle. Ties are not losses. Stop before PPO and keep final seeds closed if this gate fails.

## Reclaim headroom

Use validation mines only. For each shift, preserve the tuned rule's dig, assignment, and drill decisions. Evaluate the unchanged reclaim action and exhaustively evaluate the finite set of single-pile replacements drawn from the scenario's existing discrete reclaim levels and full reclaim. Run each candidate on a copy of the exact state with true scenario inputs, and choose highest immediate profit, breaking ties toward the tuned action and then candidate enumeration order. This oracle exhausts the declared one-pile neighborhood. It is not a joint continuous optimizer or a bound on full-episode profit. Report its paired episode profit difference and 95% bootstrap interval versus the tuned rule. Record it independently of the conventional gate.

## PPO

Use 16 complete episodes per update, training mines sampled without replacement within each update, and 625 updates of 100 shifts per episode, for 1,000,000 shifts per training seed. Use PPO with a 2-layer 128-unit policy and value trunk, learning rate 0.0003, discount 0.99, GAE lambda 0.95, clip 0.2, critic coefficient 0.5, maximum gradient norm 0.5, 4 epochs per update, minibatches of 64, and reward scale 100,000. Use state-independent learned log standard deviation initialized to -2 and anneal the entropy coefficient linearly from 0.01 to 0 over updates. Use the same bounded per-pile correction range as CMA-ES. Initialize deterministic decisions to the selected CMA-ES rule. Evaluate deterministic checkpoints at initialization, every 10 updates, and at update 625 on validation only. Select the greatest validation mean, breaking ties in favor of the earlier update.

## Final evaluation and success

Evaluate the three selected PPO checkpoints, tuned rule, validation-selected constant and idle together once on seeds 700 to 779. Save per-seed profits. Report means, medians, symmetrically 10% trimmed means, worst mine seed and its profit, and fraction of negative profits. Also report paired mean and paired median profit differences and intervals against each of the three references. Bootstrap the episode pairs with 20,000 percentile resamples using random seed 20261202. Calculate the median difference as the median of within-mine differences.

A training seed passes only when all four lower endpoints for mean and median differences against the tuned rule and selected constant are strictly positive. Overall success requires at least two of three training seeds to pass. Idle is a reported reference for final comparisons. The validation gate is evaluated separately.
