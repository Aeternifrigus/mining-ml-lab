# Drift V1 amendment: regime-informed tuned reference

The preregistered one-step oracle was rejected after validation because it scored below the static tuned rule on 38 of 40 mines. It maximized immediate profit and did not provide a credible full-episode ceiling. Replace that benchmark with a regime-informed tuned rule. This amendment follows the original validation and precedes any run of the replacement benchmark. The scenario, seeds, thresholds, previously selected conventional policies, PPO protocol and final tier definitions remain unchanged.

## Regime-informed reference

Use the adaptive rule's load multiplier, pad-pressure coefficient and price sensitivity with a distinct vector for each of the three regimes. Supply the actual regime each shift, replacing the adaptive rule's EWMA and its rate knob. The mining plan and action calculation otherwise use the same code. Fit the nine parameters jointly with CMA-ES using whole-episode profit. Joint fitting lets pad inventories carry across regime changes. Allocate 12,000 tuning episodes total, the same budget as each existing active reference. Use algorithm seed 1, population 12, 100 generations, normalized bounds [0, 1], midpoint initialization and standard deviation 0.25. Score candidates on 10 shared tuning mines per generation in the original seeded cycling permutation of seeds 1000 to 1099. Select the generation winner with the greatest validation mean across seeds 1100 to 1139. Ties favor the earlier winner. This is a practical informed benchmark, not a mathematical optimum.

## Validation gate and final evaluation

Retain the original static minus idle requirement for the paired mean lower endpoint. Require the paired mean and paired median improvements of the regime-informed reference over the original static rule to exceed 5% of the respective positive static summary, with both paired 95% bootstrap lower endpoints above zero. Report the paired gain over adaptive separately. Use the original 20,000 percentile resamples and seed 20261203.

If the gate fails, stop and report the verified adaptive gain. Do not train PPO or open seeds 1200 to 1279. If it passes, run the original history-conditioned PPO protocol with 16 episodes per update, learned log standard deviation, entropy annealing, 1 million steps per training seed and three training seeds. Initialize from the original adaptive rule and select checkpoints on validation only.

Open the final split once after qualification and checkpoint selection. Replace the old oracle by the regime-informed reference in the final data and use its gap over static as the denominator for fraction of mean gap closed. Tier A requires strictly positive paired mean and median lower endpoints against static for at least two of three PPO seeds. Tier B independently requires the same against adaptive. Report both tiers as computed.
