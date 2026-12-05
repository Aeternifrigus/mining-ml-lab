# Synthetic joint ROM control

This exploratory mechanism study follows the failed Phase 6 replication. It uses a synthetic six-shovel world with persistent complementary ore shifts and delayed, noisy crusher capacity reports. Capacity, true grade and regime schedules are internal to the simulator.

**Development gate FAIL.** 60 fresh paired mines in each condition. Tuning used eight different mines per condition and equal search sizes.

The strongest tuning rule was **rule**. The forecast rule used [20, 10] minutes (lookahead, reserve), and the planner used [45, 10] minutes (horizon, forecast reserve). Joint and routing-only planners used the same routing computation.

| Condition | Joint planner vs. | Relative mean (95% CI) | Relative median (95% CI) | Mines lost | Result | Failed checks |
|---|---|---:|---:|---:|---|---|
| Mild | routing | +0.33% [-0.81%, +1.69%] | +0.00% [+0.00%, +0.01%] | 31.7% | PASS | None |
| Mild | rule | +7.88% [+5.78%, +9.99%] | +7.60% [+5.59%, +9.83%] | 16.7% | PASS | None |
| Severe | routing | +1.62% [+0.44%, +2.88%] | +1.09% [-0.37%, +1.79%] | 41.7% | FAIL | mean over 2pct, median over 2pct, median lower above zero |
| Severe | rule | +11.71% [+8.59%, +15.12%] | +8.78% [+5.35%, +10.83%] | 13.3% | PASS | None |

## Profit, throughput, ROM and latency

Profit is in simulator currency. Timings include public-state transfer and controller execution under concurrent episode evaluation.

| Condition | Policy | Mean profit | Median profit | 10% trimmed profit | Loss rate | Tonnes/h | ROM deposit t | ROM reclaim t | Routing µs | Reclaim µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mild | weighted | 17,293,250 | 17,446,506 | 17,622,312 | 0.0% | 13,477 | 6,266 | 3,186 | 184.4 | 137.0 |
| Mild | rule | 17,604,088 | 18,250,784 | 17,844,058 | 0.0% | 13,425 | 43,133 | 34,477 | 349.8 | 255.1 |
| Mild | joint | 18,914,797 | 19,441,791 | 19,221,919 | 0.0% | 13,443 | 6,049 | 4,776 | 1059.8 | 755.9 |
| Mild | routing | 18,880,575 | 19,590,784 | 19,215,511 | 0.0% | 13,475 | 4,834 | 4,460 | 925.7 | 143.0 |
| Severe | weighted | 15,043,965 | 15,703,412 | 15,302,971 | 0.0% | 13,000 | 17,515 | 6,029 | 198.5 | 144.2 |
| Severe | rule | 15,991,079 | 16,246,907 | 16,458,194 | 0.0% | 12,987 | 67,633 | 51,206 | 309.5 | 222.4 |
| Severe | joint | 17,518,806 | 17,916,059 | 17,986,834 | 0.0% | 13,076 | 68,312 | 59,003 | 1336.1 | 720.8 |
| Severe | routing | 17,272,671 | 17,797,400 | 17,752,888 | 0.0% | 13,077 | 72,281 | 65,750 | 1237.3 | 141.2 |

## Five worst paired differences per gate comparison

| Condition | Reference | Mine | Joint profit | Reference profit | Difference |
|---|---|---:|---:|---:|---:|
| Mild | routing | 9545 | 17,806,363 | 20,523,164 | -2,716,802 |
| Mild | routing | 9524 | 23,866,625 | 25,470,327 | -1,603,703 |
| Mild | routing | 9503 | 19,269,801 | 20,689,512 | -1,419,711 |
| Mild | routing | 9505 | 20,064,937 | 21,140,328 | -1,075,391 |
| Mild | routing | 9523 | 15,995,157 | 16,801,218 | -806,062 |
| Mild | rule | 9535 | 16,686,392 | 18,194,074 | -1,507,682 |
| Mild | rule | 9546 | 13,864,257 | 15,118,304 | -1,254,047 |
| Mild | rule | 9545 | 17,806,363 | 18,994,942 | -1,188,580 |
| Mild | rule | 9505 | 20,064,937 | 21,110,152 | -1,045,215 |
| Mild | rule | 9555 | 16,898,555 | 17,864,962 | -966,407 |
| Severe | routing | 9573 | 20,085,088 | 21,143,707 | -1,058,619 |
| Severe | routing | 9608 | 11,626,158 | 12,560,843 | -934,685 |
| Severe | routing | 9609 | 17,180,726 | 18,095,820 | -915,094 |
| Severe | routing | 9616 | 15,350,358 | 16,206,665 | -856,307 |
| Severe | routing | 9568 | 18,047,112 | 18,705,734 | -658,621 |
| Severe | rule | 9563 | 18,631,839 | 19,835,760 | -1,203,921 |
| Severe | rule | 9608 | 11,626,158 | 12,810,753 | -1,184,596 |
| Severe | rule | 9564 | 21,353,884 | 22,300,183 | -946,299 |
| Severe | rule | 9573 | 20,085,088 | 20,453,400 | -368,312 |
| Severe | rule | 9609 | 17,180,726 | 17,457,145 | -276,419 |

## Conditional PPO and history ablation

The failed opportunity gate kept PPO, the history ablation and the final splits closed.

[Preregistration](../../docs/experiments/PREREGISTRATION_ROM_JOINT_SYNTHETIC.md) · [Paired mine data](gate.json) · [Frozen tuning selections](selected.json)
