# Exploratory eight-shovel joint ROM PPO

This exploratory training run followed the earlier eight-shovel and six-shovel joint-control opportunity failures. It used the separate synthetic persistent-regime world.

**Final result FAIL.** Qualifying PPO seeds []. Every comparison uses 100 fresh paired mines in its condition.

## Frozen opponents and checkpoint selection

The strongest tuning rule was **rule**. Forecast-rule settings were [10, 10] (lookahead and reserve minutes). Both planner variants used [45, 25] (horizon and forecast reserve minutes).

| PPO seed | Imitation examples | PPO updates | Selected update | Paired validation mean vs rule |
|---:|---:|---:|---:|---:|
| 0 | 40,696 | 300 | 0 | -7,168,418 |
| 1 | 40,696 | 300 | 300 | -6,445,174 |
| 2 | 40,696 | 300 | 100 | -3,923,390 |

Paired currency mean versus the tuned rule at each validation checkpoint.

| Seed | Imitation | Update 100 | Update 200 | Update 300 |
|---:|---:|---:|---:|---:|
| 0 | -7,168,418 | -8,508,741 | -12,572,941 | -8,920,856 |
| 1 | -7,410,817 | -7,101,935 | -7,212,224 | -6,445,174 |
| 2 | -7,180,997 | -3,923,390 | -8,296,127 | -6,061,647 |

## Final paired comparisons

Each relative difference uses the absolute paired reference profit. The severe gate requires mean and median strictly above 2%, both 95% lower bounds above zero, and fewer than 40% of mines below reference. The mild gate requires a mean of at least −1%.

| Seed | Condition | Reference | Relative mean (95% CI) | Relative median (95% CI) | Mines lost | Result | Failed checks |
|---:|---|---|---:|---:|---:|---|---|
| 0 | Mild | rule | -28.92% [-31.56%, -26.17%] | -30.08% [-33.43%, -27.03%] | 96.0% | FAIL | mean at least minus 1pct |
| 0 | Mild | joint | -28.61% [-31.48%, -25.63%] | -28.89% [-33.53%, -27.38%] | 97.0% | FAIL | mean at least minus 1pct |
| 0 | Severe | rule | -33.05% [-37.04%, -27.51%] | -36.36% [-38.95%, -32.85%] | 98.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 0 | Severe | joint | -35.27% [-37.98%, -32.37%] | -36.43% [-39.09%, -33.28%] | 99.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 1 | Mild | rule | -33.03% [-36.25%, -29.83%] | -32.13% [-35.59%, -29.04%] | 99.0% | FAIL | mean at least minus 1pct |
| 1 | Mild | joint | -32.99% [-36.12%, -29.96%] | -29.65% [-34.16%, -26.93%] | 99.0% | FAIL | mean at least minus 1pct |
| 1 | Severe | rule | -24.97% [-27.68%, -22.37%] | -24.32% [-26.90%, -20.96%] | 98.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 1 | Severe | joint | -26.05% [-29.10%, -23.22%] | -24.21% [-26.22%, -21.87%] | 97.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 2 | Mild | rule | -17.88% [-20.62%, -15.11%] | -18.22% [-21.20%, -14.21%] | 91.0% | FAIL | mean at least minus 1pct |
| 2 | Mild | joint | -17.73% [-20.59%, -14.81%] | -17.48% [-20.89%, -14.25%] | 92.0% | FAIL | mean at least minus 1pct |
| 2 | Severe | rule | -18.11% [-23.24%, -10.74%] | -19.51% [-23.47%, -16.89%] | 94.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 2 | Severe | joint | -21.10% [-24.30%, -17.57%] | -20.70% [-22.65%, -17.09%] | 97.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |

## Profit, throughput, ROM and decision latency

Timings include public-state transfer and controller execution during concurrent episode evaluation. Profit is in synthetic simulator currency.

| Condition | Policy | Mean profit | Median profit | 10% trimmed mean | Loss rate | Tonnes/h | ROM deposit t | ROM reclaim t | Routing µs | Reclaim µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mild | weighted | 23,996,594 | 24,800,797 | 24,293,919 | 0.0% | 17,996 | 1,570 | 451 | 248.9 | 192.6 |
| Mild | rule | 23,912,179 | 24,059,500 | 24,053,963 | 0.0% | 18,020 | 29,159 | 24,001 | 363.8 | 269.1 |
| Mild | joint | 23,865,237 | 24,003,334 | 24,087,869 | 0.0% | 17,292 | 855 | 789 | 927.8 | 602.8 |
| Mild | routing | 23,827,987 | 24,003,331 | 24,079,613 | 0.0% | 17,269 | 922 | 900 | 938.9 | 190.9 |
| Mild | ppo0 | 16,677,747 | 16,920,861 | 16,773,361 | 0.0% | 11,859 | 0 | 0 | 323.5 | 0.0 |
| Mild | ppo1 | 15,958,327 | 16,039,064 | 16,121,453 | 0.0% | 13,365 | 0 | 0 | 284.6 | 0.0 |
| Mild | ppo2 | 19,404,383 | 18,965,409 | 19,451,506 | 0.0% | 13,875 | 0 | 0 | 320.9 | 0.0 |
| Severe | weighted | 20,389,577 | 21,569,925 | 20,860,398 | 0.0% | 17,277 | 16,649 | 5,818 | 297.1 | 213.1 |
| Severe | rule | 22,352,388 | 23,177,512 | 22,689,445 | 0.0% | 17,432 | 59,815 | 42,662 | 338.5 | 251.9 |
| Severe | joint | 22,515,994 | 22,861,886 | 22,846,168 | 0.0% | 17,006 | 44,421 | 38,204 | 1232.8 | 783.8 |
| Severe | routing | 22,207,405 | 22,919,983 | 22,636,393 | 0.0% | 16,914 | 43,104 | 39,565 | 1147.3 | 175.0 |
| Severe | ppo0 | 14,325,255 | 14,177,353 | 14,466,129 | 0.0% | 11,231 | 12,415 | 0 | 287.2 | 268.9 |
| Severe | ppo1 | 16,948,757 | 18,029,182 | 17,477,693 | 0.0% | 14,535 | 0 | 0 | 287.1 | 0.0 |
| Severe | ppo2 | 17,506,723 | 17,862,999 | 17,807,148 | 0.0% | 13,436 | 0 | 0 | 296.5 | 0.0 |

## Worst five paired differences per comparison

| Seed | Condition | Reference | Mine | PPO profit | Reference profit | Difference |
|---:|---|---|---:|---:|---:|---:|
| 0 | Mild | rule | 10242 | 12,204,395 | 28,381,781 | -16,177,386 |
| 0 | Mild | rule | 10270 | 16,804,961 | 31,598,761 | -14,793,800 |
| 0 | Mild | rule | 10280 | 19,085,253 | 33,864,713 | -14,779,460 |
| 0 | Mild | rule | 10274 | 14,152,223 | 28,820,346 | -14,668,123 |
| 0 | Mild | rule | 10240 | 13,929,141 | 28,356,770 | -14,427,629 |
| 0 | Mild | joint | 10242 | 12,204,395 | 28,678,767 | -16,474,372 |
| 0 | Mild | joint | 10270 | 16,804,961 | 32,557,688 | -15,752,728 |
| 0 | Mild | joint | 10281 | 16,069,548 | 29,713,461 | -13,643,913 |
| 0 | Mild | joint | 10200 | 15,514,607 | 29,006,222 | -13,491,614 |
| 0 | Mild | joint | 10285 | 14,050,790 | 27,416,820 | -13,366,030 |
| 0 | Severe | rule | 10349 | 15,844,450 | 33,798,502 | -17,954,052 |
| 0 | Severe | rule | 10385 | 14,330,903 | 29,028,181 | -14,697,278 |
| 0 | Severe | rule | 10305 | 13,465,990 | 27,883,050 | -14,417,060 |
| 0 | Severe | rule | 10382 | 14,189,430 | 28,256,643 | -14,067,212 |
| 0 | Severe | rule | 10379 | 13,096,415 | 26,934,413 | -13,837,998 |
| 0 | Severe | joint | 10367 | 14,078,718 | 29,470,585 | -15,391,868 |
| 0 | Severe | joint | 10349 | 15,844,450 | 30,716,781 | -14,872,332 |
| 0 | Severe | joint | 10331 | 11,989,730 | 25,713,693 | -13,723,962 |
| 0 | Severe | joint | 10376 | 12,789,308 | 26,505,297 | -13,715,989 |
| 0 | Severe | joint | 10368 | 13,359,006 | 26,506,055 | -13,147,048 |
| 1 | Mild | rule | 10201 | 3,830,866 | 22,826,412 | -18,995,547 |
| 1 | Mild | rule | 10261 | 7,652,327 | 26,016,961 | -18,364,634 |
| 1 | Mild | rule | 10275 | 8,314,747 | 25,039,339 | -16,724,592 |
| 1 | Mild | rule | 10264 | 12,696,716 | 28,944,408 | -16,247,692 |
| 1 | Mild | rule | 10215 | 7,700,809 | 23,350,366 | -15,649,558 |
| 1 | Mild | joint | 10201 | 3,830,866 | 23,376,527 | -19,545,662 |
| 1 | Mild | joint | 10261 | 7,652,327 | 26,801,031 | -19,148,705 |
| 1 | Mild | joint | 10275 | 8,314,747 | 25,074,775 | -16,760,028 |
| 1 | Mild | joint | 10215 | 7,700,809 | 22,656,546 | -14,955,737 |
| 1 | Mild | joint | 10264 | 12,696,716 | 27,542,486 | -14,845,769 |
| 1 | Severe | rule | 10314 | 5,212,997 | 17,743,186 | -12,530,188 |
| 1 | Severe | rule | 10378 | 5,146,276 | 17,491,768 | -12,345,492 |
| 1 | Severe | rule | 10338 | 19,191,601 | 30,344,777 | -11,153,175 |
| 1 | Severe | rule | 10361 | 15,436,485 | 25,665,921 | -10,229,436 |
| 1 | Severe | rule | 10380 | 12,816,345 | 22,947,719 | -10,131,373 |
| 1 | Severe | joint | 10378 | 5,146,276 | 18,863,604 | -13,717,328 |
| 1 | Severe | joint | 10345 | 13,490,418 | 25,494,493 | -12,004,075 |
| 1 | Severe | joint | 10314 | 5,212,997 | 16,844,657 | -11,631,660 |
| 1 | Severe | joint | 10369 | 10,776,255 | 21,741,387 | -10,965,133 |
| 1 | Severe | joint | 10341 | 12,461,455 | 22,483,313 | -10,021,857 |
| 2 | Mild | rule | 10219 | 11,963,718 | 25,668,641 | -13,704,923 |
| 2 | Mild | rule | 10292 | 15,245,850 | 28,707,196 | -13,461,347 |
| 2 | Mild | rule | 10256 | 14,034,094 | 26,802,131 | -12,768,037 |
| 2 | Mild | rule | 10281 | 16,154,326 | 28,468,514 | -12,314,188 |
| 2 | Mild | rule | 10270 | 19,364,471 | 31,598,761 | -12,234,290 |
| 2 | Mild | joint | 10281 | 16,154,326 | 29,713,461 | -13,559,135 |
| 2 | Mild | joint | 10292 | 15,245,850 | 28,443,669 | -13,197,819 |
| 2 | Mild | joint | 10270 | 19,364,471 | 32,557,688 | -13,193,217 |
| 2 | Mild | joint | 10285 | 14,842,571 | 27,416,820 | -12,574,249 |
| 2 | Mild | joint | 10238 | 14,666,272 | 27,183,554 | -12,517,282 |
| 2 | Severe | rule | 10349 | 17,299,839 | 33,798,502 | -16,498,663 |
| 2 | Severe | rule | 10350 | 9,552,447 | 23,516,911 | -13,964,464 |
| 2 | Severe | rule | 10302 | 15,897,359 | 27,670,421 | -11,773,062 |
| 2 | Severe | rule | 10329 | 13,913,712 | 25,680,283 | -11,766,571 |
| 2 | Severe | rule | 10335 | 12,416,161 | 23,200,463 | -10,784,302 |
| 2 | Severe | joint | 10350 | 9,552,447 | 25,460,014 | -15,907,567 |
| 2 | Severe | joint | 10369 | 7,859,736 | 21,741,387 | -13,881,651 |
| 2 | Severe | joint | 10349 | 17,299,839 | 30,716,781 | -13,416,942 |
| 2 | Severe | joint | 10329 | 13,913,712 | 26,007,522 | -12,093,810 |
| 2 | Severe | joint | 10367 | 18,254,648 | 29,470,585 | -11,215,938 |

[Preregistration](../../docs/experiments/PREREGISTRATION_ROM_JOINT_RL8.md) · [Final paired results](final.json) · [Frozen manifest](manifest.json)
