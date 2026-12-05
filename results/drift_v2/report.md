# Drift V2 Route 2 results

Profit is expressed in millions of simulator currency units.

**Gate: FAIL.** Horizon 8 was selected on tuning seeds only. The planner matched or exceeded adaptive within tolerance on all validation mines. Paired lift versus adaptive was 2.96% by mean and 1.53% by median.

| Paired validation comparison | Mean | 95% mean CI | Median | 95% median CI | Below reference |
|---|---:|---:|---:|---:|---:|
| Planner versus adaptive | 0.090515 | [0.060643, 0.123608] | 0.045550 | [0.021717, 0.093298] | 0.00% |

The strongest conventional rule by validation mean was adaptive.
Each active reference and the regime-informed proposal received 12,000 tuning episodes. Idle has no parameters and was evaluated on all 40 validation mines.

- static validation mean 2.963629
- adaptive validation mean 3.054642
- constant validation mean 2.886106
- informed validation mean 3.047324

| Policy | Mean | Median | Trimmed mean | Worst seed | Worst profit | Loss rate |
|---|---:|---:|---:|---:|---:|---:|
| adaptive | 3.054642 | 2.975852 | 3.023059 | 2100 | -0.028250 | 2.50% |
| planner | 3.145156 | 3.027977 | 3.116853 | 2100 | -0.019129 | 2.50% |

The preliminary launch was interrupted before any generation was logged to correct the FIFO age implementation to the preregistered exact mean age. The completed tuning generations were then retained when an exact policy cache accelerated the run. Both interruption logs are preserved. Sixteen stored conventional episode profits matched the cached implementation exactly.

No PPO training or final evaluation ran for this route. Tier A and Tier B were not evaluated.

No third world was built. Drift V1 final seeds also remained unopened.

[Validation data](validation.json) · [Run log](run.log)

[Drift V2 preregistration and source notes](../../docs/experiments/PREREGISTRATION_DRIFT_V2.md) · [Drift V1 Route 1 report](../drift_v1/route1/report.md)
