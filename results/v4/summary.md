| sigma | method | mean profit | s.e. | share with a loss | segments drilled per episode |
|---|---|---|---|---|---|
| 0.5 | no_drill_rule | 2,995,562 | 145,871 | 6% | 0.0 |
| 0.5 | drill_rule | 2,831,334 | 129,903 | 6% | 17.5 |
| 0.5 | ppo_s0 | 3,071,617 | 138,641 | 4% | 22.3 |
| 0.5 | ppo_s1 | 2,863,608 | 142,421 | 6% | 22.3 |
| 0.5 | ppo_s2 | 2,877,709 | 141,354 | 6% | 24.1 |
| 0.5 | info_oracle_rule | 3,633,341 | 137,693 | 2% | 0.0 |
| 0.8 | no_drill_rule | 2,992,600 | 213,938 | 16% | 0.0 |
| 0.8 | drill_rule | 3,481,426 | 201,448 | 6% | 16.9 |
| 0.8 | ppo_s0 | 3,308,271 | 196,738 | 9% | 21.0 |
| 0.8 | ppo_s1 | 3,023,039 | 176,701 | 11% | 21.9 |
| 0.8 | ppo_s2 | 3,222,109 | 190,447 | 9% | 23.4 |
| 0.8 | info_oracle_rule | 4,402,912 | 212,320 | 2% | 0.0 |

PPO minus the best non-RL rule (positive means PPO earns more):

| sigma | best non-RL | seed | mean difference | 95% interval | % of that rule's mean profit |
|---|---|---|---|---|---|
| 0.5 | no_drill_rule | 0 | +76,055 | [-36,712, +190,268] | +2.5% |
| 0.5 | no_drill_rule | 1 | -131,954 | [-254,497, -8,856] | -4.4% |
| 0.5 | no_drill_rule | 2 | -117,854 | [-242,533, +6,186] | -3.9% |
| 0.8 | drill_rule | 0 | -173,155 | [-326,558, -21,333] | -5.0% |
| 0.8 | drill_rule | 1 | -458,387 | [-658,614, -276,857] | -13.2% |
| 0.8 | drill_rule | 2 | -259,316 | [-417,080, -101,209] | -7.4% |

## Pre-registered decision rule
1. Every seed's interval lower bound above 0 at uncertainty 0.5: **FAIL**
2. Every seed gains at least 3% at uncertainty 0.5: **FAIL**
3. At least 2 of 3 seeds positive at uncertainty 0.8: **FAIL**
Overall: **RL NOT shown to be necessary in this setting**
