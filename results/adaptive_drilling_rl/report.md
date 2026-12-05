# Adaptive drilling: PPO for geological information acquisition

## Executive summary

PPO is used as a bounded information-acquisition policy. It chooses no drill or one unrevealed face; the frozen tuned rule controls digging, assignment, and reclaim. The study uses only generated simulator mines and follows the separate exploratory protocol in the [preregistration](../../docs/experiments/PREREGISTRATION_ADAPTIVE_DRILLING_RL.md).

On 200 fresh final mines, all three PPO seeds passed the registered mean, median, confidence-interval, and loss-rate gate against the tuning-selected thresholded drilling rule. The lift was +2.88% to +4.38% on mean and +5.34% to +5.50% on median. The no-drill policy was nearly tied and had higher mean profit than one PPO seed, so the result is a scoped win over the selected drilling rule, not evidence that RL beats every baseline.

Final mines were opened once after the study code and selected checkpoints were frozen. Each training seed is compared on identical final mines with the tuning-selected drill rule. The registered gate is against that selected rule. No-drill and original-drill comparisons are reported separately so a pass against the selected reference is not mistaken for winning against every baseline.

| PPO seed | Mean lift | Median lift | Mean lift 95% CI | Median lift 95% CI | Mines lost | Success |
|---:|---:|---:|---:|---:|---:|---|
| 12026 | +3.77% | +5.50% | [+1.34%, +6.26%] | [+2.24%, +15.62%] | 7.0% | PASS |
| 12027 | +4.38% | +5.50% | [+1.92%, +6.93%] | [+1.90%, +15.51%] | 7.5% | PASS |
| 12028 | +2.88% | +5.34% | [+0.57%, +5.19%] | [+1.35%, +14.29%] | 14.0% | PASS |

**Overall gate: PASS. Passing PPO seeds: [12026, 12027, 12028].**

## Profit summaries

| PPO seed | RL mean | RL median | RL 10% trimmed mean | Rule mean | Rule median | Rule 10% trimmed mean |
|---:|---:|---:|---:|---:|---:|---:|
| 12026 | 3,227,783 | 3,215,803 | 3,156,738 | 3,110,650 | 3,048,046 | 3,013,933 |
| 12027 | 3,246,913 | 3,215,803 | 3,169,837 | 3,110,650 | 3,048,046 | 3,013,933 |
| 12028 | 3,200,376 | 3,210,901 | 3,124,632 | 3,110,650 | 3,048,046 | 3,013,933 |

## Validation checkpoint selection

| PPO seed | Selected update | Validation mean profit |
|---:|---:|---:|
| 12026 | 250 | 3,373,952 |
| 12027 | 190 | 3,370,407 |
| 12028 | 170 | 3,362,908 |

## Reference policies

| Policy | Mean profit | Median profit | 10% trimmed mean |
|---|---:|---:|---:|
| best_tuned_drill_rule | 3,110,650 | 3,048,046 | 3,013,933 |
| no_drill | 3,225,352 | 3,199,725 | 3,146,887 |
| original_drill_rule | 3,109,459 | 2,961,710 | 3,012,983 |
| idle | 0 | 0 | 0 |

The registered primary gate passes against the tuned thresholded drilling rule. The no-drill policy is a strong competing reference: its mean profit is 3,225,352, close to the RL means of 3,200,376 to 3,246,913. The per-seed no-drill comparisons below do not show a 2% RL advantage with positive intervals. Therefore this result supports a narrow adaptive-drilling role against the selected drill rule, not a general claim that RL is superior to a simple no-drill policy.

## Paired comparisons against the other registered references

These are reported for context and were not part of the numeric success gate.

| PPO seed | Reference | Mean lift (95% CI) | Median lift (95% CI) | Mines lost |
|---:|---|---:|---:|---:|
| 12026 | no_drill | +0.08% [-0.56%, +0.85%] | +0.50% [-0.04%, +3.68%] | 12.5% |
| 12026 | original_drill_rule | +3.81% [+0.84%, +6.97%] | +8.58% [+3.43%, +16.47%] | 23.0% |
| 12027 | no_drill | +0.67% [-0.02%, +1.71%] | +0.50% [-1.00%, +3.40%] | 14.0% |
| 12027 | original_drill_rule | +4.42% [+1.39%, +7.64%] | +8.58% [+3.06%, +16.21%] | 23.0% |
| 12028 | no_drill | -0.77% [-1.55%, -0.01%] | +0.35% [-3.19%, +3.22%] | 18.0% |
| 12028 | original_drill_rule | +2.92% [-0.02%, +5.91%] | +8.41% [+2.47%, +15.20%] | 26.5% |

## Worst five mines

| PPO seed | Mine seed | Profit difference from tuned drill rule | RL profit | Rule profit |
|---:|---:|---:|---:|---:|
| 12026 | 902071 | -2,802,446 | 583,540 | 3,385,986 |
| 12026 | 902191 | -2,668,945 | 3,589,608 | 6,258,553 |
| 12026 | 902020 | -1,610,928 | -759,203 | 851,725 |
| 12026 | 902126 | -1,571,811 | 5,477,061 | 7,048,872 |
| 12026 | 902104 | -1,353,995 | 3,463,440 | 4,817,436 |
| 12027 | 902071 | -2,802,446 | 583,540 | 3,385,986 |
| 12027 | 902191 | -2,668,945 | 3,589,608 | 6,258,553 |
| 12027 | 902020 | -1,610,928 | -759,203 | 851,725 |
| 12027 | 902126 | -1,571,811 | 5,477,061 | 7,048,872 |
| 12027 | 902104 | -1,353,995 | 3,463,440 | 4,817,436 |
| 12028 | 902071 | -2,802,446 | 583,540 | 3,385,986 |
| 12028 | 902191 | -2,668,945 | 3,589,608 | 6,258,553 |
| 12028 | 902020 | -1,610,928 | -759,203 | 851,725 |
| 12028 | 902126 | -1,571,811 | 5,477,061 | 7,048,872 |
| 12028 | 902104 | -1,353,995 | 3,463,440 | 4,817,436 |
