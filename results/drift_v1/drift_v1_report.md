# Drift V1 results

Profit is expressed in millions of simulator currency units.

**Validation gate: FAIL.** Oracle uplift over static was -33.45% on paired mean and -33.54% on paired median.

| Validation comparison | Mean | 95% mean interval | Median | 95% median interval | Below reference |
|---|---:|---:|---:|---:|---:|
| Oracle minus static | -0.865820 | [-1.071557, -0.669064] | -0.773823 | [-1.070147, -0.586550] | 95.00% |
| Static minus idle | 2.588543 | [2.223282, 2.978481] | 2.307476 | [2.030385, 2.839248] | 0.00% |
| Oracle minus blind search | 0.353151 | [0.285965, 0.425143] | 0.345289 | [0.294245, 0.380307] | 0.00% |
| Adaptive minus static | 0.054507 | [0.036038, 0.077780] | 0.029306 | [0.020258, 0.059394] | 5.00% |

| Policy | Mean | Median | 10% trimmed mean | Worst seed | Worst profit | Loss rate |
|---|---:|---:|---:|---:|---:|---:|
| static | 2.588543 | 2.307476 | 2.474063 | 1112 | 0.610087 | 0.00% |
| adaptive | 2.643050 | 2.328866 | 2.531327 | 1112 | 0.614924 | 0.00% |
| constant | 2.540962 | 2.267725 | 2.445969 | 1105 | 0.609644 | 0.00% |
| idle | 0.000000 | 0.000000 | 0.000000 | 1100 | 0.000000 | 0.00% |
| oracle | 1.722722 | 1.661090 | 1.645847 | 1105 | 0.303912 | 0.00% |
| blind | 1.369572 | 1.267466 | 1.288558 | 1105 | 0.195539 | 0.00% |

Online adaptation lifted validation mean profit by 2.11% over the static rule. True regime information also improved the matched blind search, but the one-step objective ignores the future value of holding inventory for recovery and price conditions. Its episode profit fell below static on 38 of 40 mines, so the oracle did not serve as a ceiling in this run.

PPO training and final testing did not run. Tier A and Tier B were not evaluated.

## Reproduction and limitations

The oracle maximizes immediate profit over its discrete grid. Blind search uses the same grid and exact non-regime state, scores the three regimes uniformly, and isolates the oracle's additional regime information under that search. Neither search is an episode-optimal bound.

The initial tuning exposed an ineffective one-truck delivery forecast. The full equal-budget qualification restarted after correcting the forecast, with the original scenario and split unchanged. The incomplete first attempt and the pycma 4.6 one-dimensional step-scale error log are preserved under invalid_forecast.

To reproduce in a fresh results directory, run `python scripts/drift_experiment.py --workers 8` with NumPy 2.5.5, SciPy 1.18.1, pycma 4.6.0 and Torch 2.15.0.

[Preregistration](../../docs/experiments/PREREGISTRATION_DRIFT.md) · [Scenario assumptions and sources](../../docs/experiments/DRIFT_V1_SCENARIO.md) · [Validation data](drift_v1_gate.json) · [Run log](drift_v1_run.log)
