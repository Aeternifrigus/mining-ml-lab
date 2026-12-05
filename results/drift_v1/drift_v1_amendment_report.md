# Drift V1 regime-informed amendment results

Profit is expressed in millions of simulator currency units.

**Validation gate: FAIL.** Regime-informed uplift over static was 2.65% on paired mean and 1.85% on paired median.

| Validation comparison | Mean | 95% mean interval | Median | 95% median interval | Below reference |
|---|---:|---:|---:|---:|---:|
| Informed minus static | 0.068513 | [0.041548, 0.097350] | 0.042689 | [0.028291, 0.078922] | 20.00% |
| Static minus idle | 2.588543 | [2.223282, 2.978481] | 2.307476 | [2.030385, 2.839248] | 0.00% |
| Informed minus adaptive | 0.014006 | [-0.009997, 0.038474] | 0.004152 | [-0.003362, 0.021943] | 47.50% |
| Adaptive minus static | 0.054507 | [0.036038, 0.077780] | 0.029306 | [0.020258, 0.059394] | 5.00% |

| Policy | Mean | Median | 10% trimmed mean | Worst seed | Worst profit | Loss rate |
|---|---:|---:|---:|---:|---:|---:|
| static | 2.588543 | 2.307476 | 2.474063 | 1112 | 0.610087 | 0.00% |
| adaptive | 2.643050 | 2.328866 | 2.531327 | 1112 | 0.614924 | 0.00% |
| constant | 2.540962 | 2.267725 | 2.445969 | 1105 | 0.609644 | 0.00% |
| ceiling | 2.657056 | 2.348861 | 2.550009 | 1105 | 0.622615 | 0.00% |
| idle | 0.000000 | 0.000000 | 0.000000 | 1100 | 0.000000 | 0.00% |

The adaptive rule already captured about 80% of the measured mean gap to the regime-informed reference. Its verified gain over static was 2.11% by mean profit. The additional paired gains from giving the rule the true regime had intervals that included zero.

PPO training and final testing did not run. Tier A and Tier B were not evaluated.

## Reproduction and limitations

The regime-informed reference receives the true current regime and uses its tuned table of load-target coefficients. It is a same-budget conventional reference rather than a mathematical optimum.

Run the amendment with `python scripts/drift_amendment.py --workers 8` using the original Drift V1 tuned and gate files. The amendment reuses the original conventional validation profits and never reads the final split unless its own gate passes.

[Amendment](../../docs/experiments/PREREGISTRATION_DRIFT_AMENDMENT.md) · [Validation data](drift_v1_amendment_gate.json) · [Run log](drift_v1_amendment_run.log)
