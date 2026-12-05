# Exploratory eight-shovel tuned-rule-imitation PPO

This post-failure exploratory algorithm test followed the failed eight-shovel joint PPO. It uses the same synthetic persistent-regime world and frozen opponents, with the strongest tuned rule as the imitation teacher and a confidence-based tuned-rule fallback shield.

The first invocation stopped during initial checkpoint validation because of a runner defect in the fallback shield. It opened no final seeds and saved no checkpoint. The defect and restart are recorded in the [execution amendment](../../docs/experiments/PREREGISTRATION_ROM_JOINT_RL8_V2_AMENDMENT.md). The corrected run restarted imitation and completed all 300 updates for each seed.

**Final result FAIL.** Qualifying PPO seeds []. Every comparison uses 100 fresh paired mines in its condition.

## Frozen opponents and checkpoint selection

The strongest tuning rule was **rule**. Forecast-rule settings were [10, 10] (lookahead and reserve minutes). Both planner variants used [45, 25] (horizon and forecast reserve minutes).

| PPO seed | Imitation examples | PPO updates | Selected update | Paired validation mean vs rule |
|---:|---:|---:|---:|---:|
| 0 | 119,254 | 300 | 100 | -943,314 |
| 1 | 119,254 | 300 | 100 | -2,408,698 |
| 2 | 119,254 | 300 | 300 | -1,736,216 |

Paired currency mean versus the tuned rule at each validation checkpoint.

| Seed | Imitation | Update 100 | Update 200 | Update 300 |
|---:|---:|---:|---:|---:|
| 0 | -4,999,378 | -943,314 | -1,678,903 | -2,502,851 |
| 1 | -4,932,409 | -2,408,698 | -4,127,020 | -7,825,621 |
| 2 | -4,930,619 | -5,620,871 | -4,148,632 | -1,736,216 |

## Final paired comparisons

Each relative difference uses the absolute paired reference profit. The severe gate requires mean and median strictly above 2%, both 95% lower bounds above zero, and fewer than 40% of mines below reference. The mild gate requires a mean of at least −1%.

| Seed | Condition | Reference | Relative mean (95% CI) | Relative median (95% CI) | Mines lost | Result | Failed checks |
|---:|---|---|---:|---:|---:|---|---|
| 0 | Mild | rule | -6.48% [-8.28%, -4.69%] | -4.51% [-7.59%, -3.62%] | 76.0% | FAIL | mean at least minus 1pct |
| 0 | Mild | joint | -6.88% [-10.02%, -3.52%] | -8.84% [-11.83%, -5.96%] | 78.0% | FAIL | mean at least minus 1pct |
| 0 | Severe | rule | -5.62% [-7.65%, -3.76%] | -3.75% [-5.35%, -2.42%] | 73.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 0 | Severe | joint | -3.19% [-5.67%, -0.69%] | -2.19% [-3.98%, -0.58%] | 62.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 1 | Mild | rule | -7.79% [-10.20%, -5.43%] | -5.68% [-8.89%, -3.52%] | 74.0% | FAIL | mean at least minus 1pct |
| 1 | Mild | joint | -8.28% [-11.61%, -4.80%] | -7.49% [-10.98%, -5.75%] | 80.0% | FAIL | mean at least minus 1pct |
| 1 | Severe | rule | -13.11% [-16.33%, -10.19%] | -11.17% [-13.07%, -7.36%] | 85.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 1 | Severe | joint | -10.48% [-14.04%, -7.11%] | -6.48% [-11.90%, -3.75%] | 75.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 2 | Mild | rule | -7.20% [-9.78%, -4.76%] | -5.99% [-8.76%, -2.46%] | 67.0% | FAIL | mean at least minus 1pct |
| 2 | Mild | joint | -7.84% [-11.11%, -4.35%] | -7.71% [-11.42%, -4.13%] | 76.0% | FAIL | mean at least minus 1pct |
| 2 | Severe | rule | -7.82% [-10.09%, -5.72%] | -5.86% [-8.42%, -3.64%] | 76.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |
| 2 | Severe | joint | -5.34% [-8.01%, -2.76%] | -4.40% [-6.02%, -1.68%] | 67.0% | FAIL | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero |

## Profit, throughput, ROM and decision latency

Timings include public-state transfer and controller execution during concurrent episode evaluation. Profit is in synthetic simulator currency.

| Condition | Policy | Mean profit | Median profit | 10% trimmed mean | Loss rate | Tonnes/h | ROM deposit t | ROM reclaim t | Shield fallback | Routing µs | Reclaim µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| Mild | weighted | 22,980,111 | 23,395,756 | 23,211,299 | 0.0% | 17,967 | 3,413 | 1,138 | 0.0% | 221.4 | 163.3 |
| Mild | rule | 22,938,345 | 23,319,545 | 22,958,740 | 0.0% | 17,964 | 36,611 | 30,856 | 0.0% | 359.9 | 270.3 |
| Mild | joint | 23,300,288 | 23,861,305 | 23,390,267 | 0.0% | 17,365 | 1,131 | 1,087 | 0.0% | 1277.1 | 727.5 |
| Mild | routing | 23,302,994 | 23,979,964 | 23,388,736 | 0.0% | 17,365 | 1,114 | 1,107 | 0.0% | 1345.9 | 285.2 |
| Mild | ppo0 | 21,461,313 | 22,176,189 | 21,467,763 | 0.0% | 17,461 | 19,911 | 19,905 | 36.7% | 537.6 | 430.4 |
| Mild | ppo1 | 21,093,424 | 21,296,951 | 21,120,710 | 0.0% | 17,470 | 18,935 | 18,933 | 36.8% | 499.9 | 389.7 |
| Mild | ppo2 | 21,391,712 | 21,904,837 | 21,561,025 | 0.0% | 17,774 | 6,575 | 6,093 | 16.7% | 665.7 | 727.3 |
| Severe | weighted | 21,491,068 | 21,670,826 | 21,872,727 | 0.0% | 17,443 | 16,069 | 5,919 | 0.0% | 227.4 | 171.4 |
| Severe | rule | 23,798,214 | 24,275,604 | 24,184,354 | 0.0% | 17,702 | 57,894 | 43,326 | 0.0% | 347.3 | 253.0 |
| Severe | joint | 23,099,844 | 23,237,399 | 23,359,189 | 0.0% | 17,044 | 46,079 | 39,896 | 0.0% | 1859.0 | 1157.2 |
| Severe | routing | 23,092,840 | 23,479,671 | 23,391,889 | 0.0% | 17,093 | 46,975 | 43,583 | 0.0% | 1628.7 | 246.8 |
| Severe | ppo0 | 22,467,535 | 22,911,260 | 22,867,339 | 0.0% | 17,169 | 46,118 | 46,071 | 35.2% | 548.1 | 422.6 |
| Severe | ppo1 | 20,743,033 | 21,073,451 | 21,040,447 | 1.0% | 16,182 | 25,429 | 25,372 | 31.4% | 566.9 | 478.3 |
| Severe | ppo2 | 21,961,152 | 22,793,827 | 22,346,879 | 0.0% | 17,388 | 12,312 | 9,797 | 18.9% | 491.3 | 487.4 |

## Worst five paired differences per comparison

| Seed | Condition | Reference | Mine | PPO profit | Reference profit | Difference |
|---:|---|---|---:|---:|---:|---:|
| 0 | Mild | rule | 11203 | 18,748,629 | 25,246,812 | -6,498,183 |
| 0 | Mild | rule | 11295 | 17,732,480 | 24,207,222 | -6,474,742 |
| 0 | Mild | rule | 11212 | 15,074,169 | 21,490,931 | -6,416,762 |
| 0 | Mild | rule | 11216 | 18,681,973 | 24,352,647 | -5,670,674 |
| 0 | Mild | rule | 11279 | 26,384,628 | 31,709,623 | -5,324,995 |
| 0 | Mild | joint | 11203 | 18,748,629 | 29,025,461 | -10,276,832 |
| 0 | Mild | joint | 11256 | 9,807,463 | 18,750,283 | -8,942,820 |
| 0 | Mild | joint | 11212 | 15,074,169 | 22,861,120 | -7,786,951 |
| 0 | Mild | joint | 11208 | 20,387,889 | 27,981,918 | -7,594,030 |
| 0 | Mild | joint | 11298 | 16,359,287 | 22,394,741 | -6,035,455 |
| 0 | Severe | rule | 11310 | 12,033,579 | 24,708,596 | -12,675,017 |
| 0 | Severe | rule | 11316 | 25,068,205 | 31,860,552 | -6,792,347 |
| 0 | Severe | rule | 11308 | 14,945,806 | 21,621,525 | -6,675,719 |
| 0 | Severe | rule | 11323 | 14,269,180 | 20,210,566 | -5,941,386 |
| 0 | Severe | rule | 11329 | 19,849,070 | 25,553,969 | -5,704,899 |
| 0 | Severe | joint | 11308 | 14,945,806 | 24,904,263 | -9,958,457 |
| 0 | Severe | joint | 11389 | 5,377,662 | 10,872,899 | -5,495,238 |
| 0 | Severe | joint | 11376 | 20,625,532 | 25,841,960 | -5,216,428 |
| 0 | Severe | joint | 11345 | 17,159,871 | 22,167,597 | -5,007,727 |
| 0 | Severe | joint | 11303 | 15,488,373 | 20,451,830 | -4,963,457 |
| 1 | Mild | rule | 11229 | 17,407,485 | 27,554,847 | -10,147,363 |
| 1 | Mild | rule | 11266 | 7,138,114 | 16,864,302 | -9,726,188 |
| 1 | Mild | rule | 11279 | 23,108,975 | 31,709,623 | -8,600,649 |
| 1 | Mild | rule | 11277 | 19,194,961 | 27,072,535 | -7,877,575 |
| 1 | Mild | rule | 11240 | 20,740,449 | 28,327,064 | -7,586,615 |
| 1 | Mild | joint | 11266 | 7,138,114 | 20,845,721 | -13,707,607 |
| 1 | Mild | joint | 11229 | 17,407,485 | 30,444,117 | -13,036,632 |
| 1 | Mild | joint | 11208 | 18,827,952 | 27,981,918 | -9,153,967 |
| 1 | Mild | joint | 11212 | 14,634,739 | 22,861,120 | -8,226,381 |
| 1 | Mild | joint | 11277 | 19,194,961 | 27,329,754 | -8,134,794 |
| 1 | Severe | rule | 11363 | 10,780,570 | 21,875,657 | -11,095,086 |
| 1 | Severe | rule | 11316 | 20,775,176 | 31,860,552 | -11,085,376 |
| 1 | Severe | rule | 11374 | 18,690,670 | 28,119,115 | -9,428,445 |
| 1 | Severe | rule | 11354 | 12,677,822 | 21,687,974 | -9,010,152 |
| 1 | Severe | rule | 11387 | 17,951,364 | 26,867,737 | -8,916,372 |
| 1 | Severe | joint | 11363 | 10,780,570 | 22,658,449 | -11,877,878 |
| 1 | Severe | joint | 11389 | -236,155 | 10,872,899 | -11,109,055 |
| 1 | Severe | joint | 11300 | 9,227,698 | 19,267,754 | -10,040,056 |
| 1 | Severe | joint | 11317 | 10,451,506 | 20,479,187 | -10,027,681 |
| 1 | Severe | joint | 11354 | 12,677,822 | 22,490,815 | -9,812,993 |
| 2 | Mild | rule | 11212 | 11,716,667 | 21,490,931 | -9,774,263 |
| 2 | Mild | rule | 11288 | 9,896,396 | 18,230,666 | -8,334,270 |
| 2 | Mild | rule | 11207 | 12,900,037 | 20,093,040 | -7,193,003 |
| 2 | Mild | rule | 11295 | 17,025,664 | 24,207,222 | -7,181,558 |
| 2 | Mild | rule | 11267 | 15,111,967 | 21,801,274 | -6,689,307 |
| 2 | Mild | joint | 11256 | 7,194,037 | 18,750,283 | -11,556,246 |
| 2 | Mild | joint | 11212 | 11,716,667 | 22,861,120 | -11,144,453 |
| 2 | Mild | joint | 11208 | 18,475,932 | 27,981,918 | -9,505,987 |
| 2 | Mild | joint | 11267 | 15,111,967 | 23,394,383 | -8,282,416 |
| 2 | Mild | joint | 11266 | 13,411,148 | 20,845,721 | -7,434,573 |
| 2 | Severe | rule | 11316 | 22,793,477 | 31,860,552 | -9,067,075 |
| 2 | Severe | rule | 11329 | 16,662,050 | 25,553,969 | -8,891,919 |
| 2 | Severe | rule | 11323 | 13,073,655 | 20,210,566 | -7,136,911 |
| 2 | Severe | rule | 11311 | 24,640,800 | 31,465,424 | -6,824,623 |
| 2 | Severe | rule | 11310 | 18,376,487 | 24,708,596 | -6,332,109 |
| 2 | Severe | joint | 11308 | 16,804,187 | 24,904,263 | -8,100,076 |
| 2 | Severe | joint | 11329 | 16,662,050 | 24,585,242 | -7,923,192 |
| 2 | Severe | joint | 11389 | 3,032,354 | 10,872,899 | -7,840,546 |
| 2 | Severe | joint | 11306 | 13,803,316 | 19,852,978 | -6,049,662 |
| 2 | Severe | joint | 11322 | 11,850,623 | 17,596,913 | -5,746,290 |

[Preregistration](../../docs/experiments/PREREGISTRATION_ROM_JOINT_RL8_V2.md) · [Final paired results](final.json) · [Frozen manifest](manifest.json)
