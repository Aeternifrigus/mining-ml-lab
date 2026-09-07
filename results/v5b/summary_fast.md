| sigma | method | mean profit | s.e. | share with a loss | segments drilled per episode |
|---|---|---|---|---|---|
| 0.5 | drill_rule | 2,732,431 | 346,372 | 15% | 17.9 |
| 0.5 | bayesian_no_drill_rule | 2,809,025 | 384,254 | 15% | 0.0 |
| 0.5 | bayesian_drill_rule | 2,690,970 | 322,142 | 10% | 15.2 |
| 0.5 | info_oracle_rule | 3,136,204 | 320,436 | 5% | 0.0 |
| 0.5 | bayesian_no_drill_rule vs drill | diff | +76,595 | [-294,102, +438,764] | +2.8% |
| 0.5 | bayesian_drill_rule vs drill | diff | -41,460 | [-290,204, +218,007] | -1.5% |
| 0.5 | bayesian_no_drill_rule info capture | -1054.3% |
| 0.5 | bayesian_drill_rule info capture | 52.7% |
| 0.8 | drill_rule | 3,332,675 | 534,355 | 15% | 16.8 |
| 0.8 | bayesian_no_drill_rule | 2,890,566 | 529,663 | 25% | 0.0 |
| 0.8 | bayesian_drill_rule | 3,306,151 | 510,750 | 15% | 15.3 |
| 0.8 | info_oracle_rule | 4,006,481 | 478,788 | 5% | 0.0 |
| 0.8 | bayesian_no_drill_rule vs drill | diff | -442,109 | [-979,955, +98,366] | -13.3% |
| 0.8 | bayesian_drill_rule vs drill | diff | -26,524 | [-423,697, +374,741] | -0.8% |
| 0.8 | bayesian_no_drill_rule info capture | -58.8% |
| 0.8 | bayesian_drill_rule info capture | 5.0% |

## Gate A (information matters):
sigma=0.5: info oracle beats drill_rule by 14.8% (need >= 8%): PASS
sigma=0.8: info oracle beats drill_rule by 20.2% (need >= 8%): PASS

## Gate B (best new method not saturating info value):
sigma=0.5: best new captures 19.0% of info gap (need < 85%): PASS
sigma=0.8: best new captures -3.9% of info gap (need < 85%): PASS

## Test: paired comparison vs drill_rule (40 seeds per sigma)
| sigma | method | mean diff | 95% CI | % of drill | pass? |
|---|---|---|---|---|---|
| 0.5 | bayesian_no_drill_rule | +76,595 | [-294,102, +438,764] | +2.8% | FAIL |
| 0.5 | bayesian_drill_rule | -41,460 | [-290,204, +218,007] | -1.5% | FAIL |
| 0.8 | bayesian_no_drill_rule | -442,109 | [-979,955, +98,366] | -13.3% | FAIL |
| 0.8 | bayesian_drill_rule | -26,524 | [-423,697, +374,741] | -0.8% | FAIL |

## Overall: PHASE 5 NOT JUSTIFIED
Criteria: >3% improvement, CI lower bound > 0, at BOTH sigmas, for BOTH Bayesian methods
