# ROM control confirmation

**Primary gate FAIL.** 40 fresh seeds at each of 4, 6 and 8 shovels in each condition. Each pooled comparison includes 120 paired outcomes.

Dispatch V3.2 previously failed its adaptive-versus-static opportunity condition at 4, 6 and 8 shovels. Dispatch V1, V2 ROM, V3 and V3.1 reached only plausibility. The exploratory six-shovel ROM pilot passed its own gate. [Protocol history](../../docs/experiments/PREREGISTRATION_ROM_CONFIRM.md)

## Public-information replay

| Condition | Pilot reference | Mean lift | Below 3% | Exact planner profit parity |
|---|---|---:|---|---|
| Normal | weighted | +7.53% | No | Yes |
| Normal | inventory | +7.35% | No | Yes |
| Slowdown | weighted | +5.23% | No | Yes |
| Slowdown | inventory | +6.08% | No | Yes |

## Tuning selections

Each adjustable family used 96 tuning episodes per size.

| Shovels | Best rule | Forecast rule settings | Planner settings |
|---:|---|---|---|
| 4 | weighted | [10, 5, 5] | [40, 30] |
| 6 | weighted | [10, 5, 5] | [50, 30] |
| 8 | weighted | [10, 5, 5] | [20, 10] |

## Primary gate

| Condition | Controller | Shovels | Relative mean (95% CI) | Relative median (95% CI) | Failed checks |
|---|---|---|---:|---:|---|
| Normal | planner | 4, 6, 8 | +9.00% [+4.20%, +15.51%] | +3.22% [+1.36%, +5.64%] | None |
| Slowdown | planner | 4, 6, 8 | +6.70% [+2.53%, +11.55%] | +1.06% [-1.33%, +4.12%] | median over 3pct, median lower above zero |

## Size diagnostics and action ablations

Threshold checks in this table are descriptive.

| Condition | Controller | Shovels | Relative mean (95% CI) | Relative median (95% CI) | Failed checks |
|---|---|---|---:|---:|---|
| Normal | planner | 4 | +15.72% [+8.69%, +24.37%] | +6.63% [+3.37%, +10.68%] | None |
| Normal | planner | 6 | +13.78% [+6.18%, +24.84%] | +5.58% [+2.92%, +11.20%] | None |
| Normal | planner | 8 | -2.49% [-5.97%, +0.97%] | -1.65% [-4.02%, -0.09%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Normal | routing_only | 4, 6, 8 | +8.67% [+4.11%, +14.59%] | +3.15% [+1.35%, +5.25%] | None |
| Normal | routing_only | 4 | +14.53% [+8.41%, +21.64%] | +6.63% [+3.37%, +10.67%] | None |
| Normal | routing_only | 6 | +14.49% [+6.50%, +26.45%] | +5.66% [+2.70%, +12.43%] | None |
| Normal | routing_only | 8 | -3.01% [-6.47%, +0.40%] | -1.72% [-5.21%, +0.00%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Normal | reclaim_only | 4, 6, 8 | +0.22% [+0.02%, +0.47%] | +0.00% [+0.00%, +0.00%] | mean over 3pct, median over 3pct, median lower above zero |
| Normal | reclaim_only | 4 | +0.59% [-0.08%, +1.53%] | +0.00% [+0.00%, +0.00%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Normal | reclaim_only | 6 | -0.05% [-0.42%, +0.27%] | +0.00% [+0.00%, +0.00%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Normal | reclaim_only | 8 | +0.13% [+0.00%, +0.38%] | +0.00% [+0.00%, +0.00%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Slowdown | planner | 4 | +12.14% [+6.02%, +19.42%] | +5.72% [+1.04%, +10.59%] | None |
| Slowdown | planner | 6 | +12.49% [+6.14%, +19.74%] | +5.60% [-1.04%, +11.78%] | median lower above zero |
| Slowdown | planner | 8 | -4.52% [-7.39%, -1.70%] | -4.09% [-5.99%, -0.12%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Slowdown | routing_only | 4, 6, 8 | +6.97% [+2.87%, +11.73%] | +1.06% [-0.62%, +4.23%] | median over 3pct, median lower above zero |
| Slowdown | routing_only | 4 | +12.31% [+6.22%, +19.51%] | +7.11% [+3.21%, +9.81%] | None |
| Slowdown | routing_only | 6 | +12.47% [+6.29%, +19.41%] | +5.21% [-0.54%, +13.27%] | median lower above zero |
| Slowdown | routing_only | 8 | -3.88% [-6.32%, -1.35%] | -3.80% [-6.27%, -1.99%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Slowdown | reclaim_only | 4, 6, 8 | +0.10% [-0.26%, +0.47%] | +0.00% [+0.00%, +0.00%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Slowdown | reclaim_only | 4 | +0.08% [-0.39%, +0.59%] | +0.00% [+0.00%, +0.00%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Slowdown | reclaim_only | 6 | +0.22% [-0.63%, +1.24%] | +0.00% [+0.00%, +0.00%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |
| Slowdown | reclaim_only | 8 | -0.00% [-0.44%, +0.42%] | +0.00% [+0.00%, +0.00%] | mean over 3pct, mean lower above zero, median over 3pct, median lower above zero |

## Profit, throughput, ROM and latency

Decision times include the public-state copy and exclude truck assignment. Mean latencies weight by decision count. Parallel process scheduling can affect timings.

| Condition | Shovels | Controller | Mean profit | Worst profit | Loss rate | Tonnes/h | ROM deposited t | ROM reclaimed t | Routing µs | Reclaim µs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 4 | weighted | 11,333,956 | 2,733,233 | 0.0% | 8,912 | 967 | 780 | 90.2 | 59.9 |
| Normal | 4 | rule | 12,111,490 | 5,843,627 | 0.0% | 8,834 | 27,269 | 24,595 | 104.3 | 78.0 |
| Normal | 4 | planner | 12,524,664 | 6,070,129 | 0.0% | 8,991 | 95 | 95 | 290.3 | 153.4 |
| Normal | 4 | routing_only | 12,489,214 | 4,872,098 | 0.0% | 8,982 | 90 | 90 | 322.2 | 43.3 |
| Normal | 4 | reclaim_only | 11,383,139 | 2,733,233 | 0.0% | 8,932 | 1,034 | 838 | 94.6 | 151.2 |
| Normal | 6 | weighted | 17,309,386 | 5,337,302 | 0.0% | 13,413 | 2,981 | 1,369 | 117.2 | 82.7 |
| Normal | 6 | rule | 17,678,047 | 8,822,315 | 0.0% | 13,113 | 25,974 | 20,206 | 137.7 | 105.7 |
| Normal | 6 | planner | 18,699,156 | 9,500,498 | 0.0% | 13,201 | 409 | 399 | 434.9 | 227.1 |
| Normal | 6 | routing_only | 18,762,944 | 9,500,498 | 0.0% | 13,173 | 380 | 380 | 380.5 | 86.0 |
| Normal | 6 | reclaim_only | 17,298,661 | 5,337,302 | 0.0% | 13,384 | 4,256 | 2,861 | 139.6 | 232.4 |
| Normal | 8 | weighted | 21,844,845 | 12,838,750 | 0.0% | 17,519 | 722 | 252 | 149.0 | 94.1 |
| Normal | 8 | rule | 21,887,989 | 13,136,913 | 0.0% | 17,181 | 23,854 | 19,564 | 177.1 | 140.5 |
| Normal | 8 | planner | 21,297,462 | 10,119,381 | 0.0% | 18,398 | 1,972 | 1,942 | 425.9 | 225.5 |
| Normal | 8 | routing_only | 21,192,236 | 10,119,381 | 0.0% | 18,396 | 2,080 | 2,068 | 413.6 | 112.5 |
| Normal | 8 | reclaim_only | 21,864,333 | 12,838,750 | 0.0% | 17,525 | 477 | 5 | 181.5 | 182.9 |
| Slowdown | 4 | weighted | 11,450,480 | 3,530,073 | 0.0% | 8,917 | 2,133 | 1,433 | 94.2 | 61.0 |
| Slowdown | 4 | rule | 11,953,057 | 3,795,216 | 0.0% | 8,708 | 41,136 | 37,981 | 105.2 | 78.5 |
| Slowdown | 4 | planner | 12,356,307 | 6,397,146 | 0.0% | 8,868 | 6,219 | 5,896 | 290.4 | 146.9 |
| Slowdown | 4 | routing_only | 12,394,369 | 6,332,491 | 0.0% | 8,874 | 6,325 | 6,046 | 303.5 | 67.3 |
| Slowdown | 4 | reclaim_only | 11,472,659 | 3,530,073 | 0.0% | 8,927 | 3,337 | 2,816 | 97.4 | 154.6 |
| Slowdown | 6 | weighted | 17,314,185 | 6,400,368 | 0.0% | 13,230 | 5,135 | 2,482 | 123.4 | 86.4 |
| Slowdown | 6 | rule | 17,685,345 | 8,934,171 | 0.0% | 12,874 | 41,482 | 33,883 | 138.6 | 109.4 |
| Slowdown | 6 | planner | 18,616,175 | 10,386,021 | 0.0% | 13,104 | 4,229 | 3,539 | 442.6 | 229.5 |
| Slowdown | 6 | routing_only | 18,621,234 | 10,002,596 | 0.0% | 13,122 | 4,434 | 4,016 | 395.4 | 89.6 |
| Slowdown | 6 | reclaim_only | 17,314,251 | 6,416,401 | 0.0% | 13,230 | 6,909 | 4,588 | 151.6 | 251.1 |
| Slowdown | 8 | weighted | 22,730,680 | 12,819,264 | 0.0% | 17,696 | 2,480 | 1,686 | 149.7 | 109.1 |
| Slowdown | 8 | rule | 22,946,633 | 10,977,153 | 0.0% | 17,108 | 39,870 | 33,371 | 173.3 | 131.7 |
| Slowdown | 8 | planner | 21,714,641 | 11,522,591 | 0.0% | 18,100 | 47,250 | 46,298 | 420.6 | 211.0 |
| Slowdown | 8 | routing_only | 21,831,189 | 13,112,756 | 0.0% | 18,238 | 50,369 | 50,244 | 427.0 | 120.3 |
| Slowdown | 8 | reclaim_only | 22,724,454 | 12,819,264 | 0.0% | 17,673 | 2,323 | 723 | 180.2 | 221.8 |

## Conditional RL and final split

The failed primary gate stopped the study before imitation, PPO and final evaluation. ROM final seeds 6800 through 6839 and Dispatch V3.2 final seeds 5200 through 5279 stayed closed.

[Protocol](../../docs/experiments/PREREGISTRATION_ROM_CONFIRM.md) · [Confirmation rows and intervals](confirmation.json) · [Public replay](information_replay.json) · [Tuning selections](selected.json)
