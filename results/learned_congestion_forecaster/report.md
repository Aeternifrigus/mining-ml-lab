# Learned congestion forecaster

This is a supervised public-state forecasting study, not end-to-end RL. It follows the failed dispatch and ROM PPO studies listed in the [preregistration](../../docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER.md). Earlier results remain unchanged.

This project was exploratory after multiple failed gates. The chronology and earlier results are listed in the preregistration. The first tuning collection attempt failed before saving any data because an empty collection list was treated as false; the fix and restart are recorded in the [execution amendment](../../docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER_EXECUTION_AMENDMENT.md). Forecast models trained on tuning mines only. The first accuracy-gate write then failed on NumPy JSON serialization, with no final mines opened. Validation was repeated on the same mines using the documented [validation amendment](../../docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER_VALIDATION_AMENDMENT.md). The first policy validation attempt failed because a one-state forecast vector was indexed as a batch; it produced no comparison or selection and opened no final mines. The adapter correction was committed before rerunning those same validation mines, as documented in the [policy validation amendment](../../docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER_POLICY_VALIDATION_AMENDMENT.md). The completed final range was opened once after the frozen models, selection, and evaluation code were committed.

**Forecast accuracy gate: PASS.** Training generated 1200 tuning-mine episodes and 720,000 window-level samples.

## Accuracy gate

MAE compares learned forecasts and deterministic public projections with realized event targets. The beyond-horizon columns give observed, learned, and deterministic shares at each horizon.

| Task | Deterministic MAE | Forecaster MAE | Relative reduction | 95% interval | Gate |
|---|---:|---:|---:|---:|---|
| queue | 4.18 min | 0.99 min | +76.00% | [+75.47%, +76.51%] | PASS |
| route | 2.49 min | 0.52 min | +78.16% | [+77.81%, +78.52%] | PASS |

### Accuracy by size and condition

| Shovels | Condition | Queue MAE projection | Queue MAE learned | Route MAE projection | Route MAE learned |
|---:|---|---:|---:|---:|---:|
| 4 | Normal | 2.70 | 0.55 | 1.55 | 0.33 |
| 4 | Slowdown | 2.70 | 0.57 | 1.55 | 0.35 |
| 6 | Normal | 4.31 | 0.96 | 2.35 | 0.56 |
| 6 | Slowdown | 4.33 | 0.99 | 2.38 | 0.58 |
| 8 | Normal | 5.53 | 1.42 | 3.55 | 0.63 |
| 8 | Slowdown | 5.50 | 1.43 | 3.55 | 0.66 |

### ETA shares beyond each horizon

| Shovels | Condition | Horizon | Queue observed | Queue learned | Queue projection | Route observed | Route learned | Route projection |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | Normal | 5 min | 18.0% | 17.1% | 60.5% | 84.4% | 84.9% | 80.6% |
| 4 | Normal | 10 min | 13.6% | 13.8% | 31.1% | 75.6% | 75.3% | 68.2% |
| 4 | Normal | 15 min | 12.1% | 12.5% | 13.6% | 71.8% | 72.1% | 41.0% |
| 4 | Normal | 20 min | 11.2% | 9.3% | 4.6% | 69.4% | 70.4% | 12.4% |
| 4 | Slowdown | 5 min | 18.2% | 17.2% | 60.3% | 84.4% | 85.2% | 80.4% |
| 4 | Slowdown | 10 min | 13.7% | 13.8% | 31.5% | 75.5% | 75.3% | 68.0% |
| 4 | Slowdown | 15 min | 12.2% | 12.3% | 13.5% | 71.6% | 71.9% | 40.8% |
| 4 | Slowdown | 20 min | 11.2% | 9.2% | 4.4% | 69.0% | 70.2% | 12.4% |
| 6 | Normal | 5 min | 19.9% | 18.9% | 60.7% | 84.8% | 86.7% | 79.7% |
| 6 | Normal | 10 min | 14.9% | 14.5% | 33.6% | 76.3% | 75.7% | 68.8% |
| 6 | Normal | 15 min | 13.0% | 12.8% | 15.6% | 72.9% | 72.7% | 43.8% |
| 6 | Normal | 20 min | 11.9% | 9.4% | 5.5% | 70.7% | 71.2% | 14.7% |
| 6 | Slowdown | 5 min | 19.9% | 19.0% | 59.6% | 84.9% | 86.7% | 79.3% |
| 6 | Slowdown | 10 min | 14.7% | 14.2% | 33.0% | 76.5% | 75.9% | 68.7% |
| 6 | Slowdown | 15 min | 12.8% | 12.4% | 15.3% | 73.1% | 72.9% | 43.9% |
| 6 | Slowdown | 20 min | 11.6% | 8.9% | 5.2% | 70.9% | 71.4% | 14.8% |
| 8 | Normal | 5 min | 20.7% | 19.2% | 55.3% | 85.7% | 87.2% | 80.5% |
| 8 | Normal | 10 min | 14.8% | 14.3% | 29.3% | 79.2% | 78.3% | 70.2% |
| 8 | Normal | 15 min | 12.8% | 12.8% | 13.1% | 77.7% | 77.5% | 43.0% |
| 8 | Normal | 20 min | 11.6% | 9.0% | 4.7% | 77.0% | 77.1% | 12.8% |
| 8 | Slowdown | 5 min | 20.4% | 19.1% | 56.3% | 85.6% | 87.3% | 80.5% |
| 8 | Slowdown | 10 min | 14.7% | 14.2% | 30.1% | 79.1% | 78.3% | 70.1% |
| 8 | Slowdown | 15 min | 12.8% | 12.7% | 13.4% | 77.6% | 77.4% | 42.9% |
| 8 | Slowdown | 20 min | 11.7% | 9.1% | 4.6% | 76.8% | 76.9% | 12.8% |

## Validation selection

| Shovels | Rule plus forecaster mean gain | Planner plus forecaster mean gain | Selected |
|---:|---:|---:|---|
| 4 | -198,727 | -1,529,620 | rule_forecast |
| 6 | -533,125 | -1,391,515 | rule_forecast |
| 8 | -911,754 | -2,573,236 | rule_forecast |

**Final policy gate: FAIL.** Passing sizes: [].

Each comparison is paired against the frozen best tuned rule for that size.

| Shovels | Condition | Candidate | Selected | Mean lift (95% CI) | Median lift (95% CI) | Mines lost | Result | Failed checks |
|---:|---|---|---|---:|---:|---:|---|---|
| 4 | Normal | rule_forecast | Yes | +0.99% [-2.33%, +6.61%] | -1.27% [-2.05%, -0.31%] | 62.5% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 4 | Normal | planner_forecast | No | -16.24% [-21.90%, -12.49%] | -12.14% [-13.82%, -9.60%] | 95.8% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 4 | Slowdown | rule_forecast | Yes | +1.02% [-1.87%, +5.12%] | -0.94% [-1.89%, -0.27%] | 60.0% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 4 | Slowdown | planner_forecast | No | -11.97% [-13.78%, -10.22%] | -9.60% [-12.06%, -8.77%] | 94.2% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 6 | Normal | rule_forecast | Yes | -2.51% [-3.62%, -1.31%] | -3.33% [-4.37%, -2.17%] | 75.0% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 6 | Normal | planner_forecast | No | -10.86% [-12.80%, -8.96%] | -9.56% [-12.63%, -7.38%] | 89.2% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 6 | Slowdown | rule_forecast | Yes | -2.65% [-3.90%, -1.40%] | -2.43% [-4.02%, -1.62%] | 70.0% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 6 | Slowdown | planner_forecast | No | -9.63% [-11.28%, -7.94%] | -10.42% [-11.81%, -7.59%] | 88.3% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 8 | Normal | rule_forecast | Yes | -2.61% [-4.84%, -0.15%] | -4.61% [-6.36%, -2.13%] | 65.8% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 8 | Normal | planner_forecast | No | -9.94% [-12.04%, -7.86%] | -8.63% [-12.33%, -6.86%] | 85.8% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 8 | Slowdown | rule_forecast | Yes | -0.34% [-3.91%, +5.07%] | -3.30% [-4.95%, -1.30%] | 67.5% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |
| 8 | Slowdown | planner_forecast | No | -9.04% [-11.30%, -6.19%] | -11.12% [-12.23%, -8.87%] | 88.3% | FAIL | mean over 2pct, median over 2pct, mean lower above zero, median lower above zero, loss share under 40pct |

### Final profit and latency

| Shovels | Condition | Policy | Mean profit | Median profit | 10% trimmed mean | Tonnes/h | Routing ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 4 | Normal | rule | 11,860,210 | 12,246,607 | 12,085,868 | 9,085 | 0.079 |
| 4 | Normal | planner | 12,203,775 | 12,750,091 | 12,484,247 | 9,138 | 0.382 |
| 4 | Normal | rule_forecast | 11,660,678 | 11,953,112 | 11,876,669 | 8,903 | 0.411 |
| 4 | Normal | planner_forecast | 10,303,184 | 10,631,293 | 10,472,404 | 9,090 | 0.688 |
| 4 | Slowdown | rule | 11,711,865 | 12,203,345 | 11,998,736 | 8,991 | 0.086 |
| 4 | Slowdown | planner | 11,889,607 | 12,457,461 | 12,176,191 | 9,006 | 0.441 |
| 4 | Slowdown | rule_forecast | 11,557,179 | 12,048,693 | 11,804,401 | 8,793 | 0.451 |
| 4 | Slowdown | planner_forecast | 10,363,967 | 10,664,097 | 10,587,281 | 8,940 | 0.813 |
| 6 | Normal | rule | 17,798,628 | 18,481,558 | 17,997,011 | 13,331 | 0.118 |
| 6 | Normal | planner | 18,502,519 | 19,123,433 | 18,822,233 | 13,642 | 0.495 |
| 6 | Normal | rule_forecast | 17,282,394 | 17,510,490 | 17,532,024 | 13,280 | 0.590 |
| 6 | Normal | planner_forecast | 15,912,349 | 16,393,057 | 16,133,490 | 13,602 | 0.936 |
| 6 | Slowdown | rule | 17,763,198 | 18,468,574 | 18,051,596 | 13,185 | 0.124 |
| 6 | Slowdown | planner | 18,166,956 | 18,791,690 | 18,523,931 | 13,371 | 0.546 |
| 6 | Slowdown | rule_forecast | 17,266,417 | 17,643,941 | 17,523,349 | 13,113 | 0.633 |
| 6 | Slowdown | planner_forecast | 16,099,033 | 16,706,064 | 16,382,863 | 13,344 | 1.084 |
| 8 | Normal | weighted | 22,307,154 | 23,153,438 | 22,580,140 | 17,682 | 0.140 |
| 8 | Normal | rule | 21,873,938 | 22,300,726 | 22,035,133 | 17,011 | 0.163 |
| 8 | Normal | planner | 21,959,945 | 22,829,236 | 22,227,754 | 17,678 | 0.561 |
| 8 | Normal | rule_forecast | 21,445,629 | 21,559,744 | 21,625,615 | 16,871 | 0.813 |
| 8 | Normal | planner_forecast | 19,974,985 | 19,927,695 | 20,077,026 | 17,783 | 1.157 |
| 8 | Slowdown | weighted | 22,998,442 | 23,888,705 | 23,364,570 | 17,582 | 0.147 |
| 8 | Slowdown | rule | 23,157,396 | 23,645,898 | 23,510,882 | 17,022 | 0.171 |
| 8 | Slowdown | planner | 21,711,187 | 22,046,040 | 21,894,575 | 17,344 | 0.612 |
| 8 | Slowdown | rule_forecast | 22,261,382 | 22,525,507 | 22,500,376 | 16,661 | 0.873 |
| 8 | Slowdown | planner_forecast | 20,626,042 | 20,911,263 | 20,812,651 | 17,307 | 1.336 |

### Five worst paired mines by cell and candidate

| Shovels | Condition | Candidate | Mine | Profit difference | Candidate profit | Reference profit |
|---:|---|---|---:|---:|---:|---:|
| 4 | Normal | rule_forecast | 12510 | -3,036,510 | 10,921,015 | 13,957,525 |
| 4 | Normal | rule_forecast | 12501 | -2,474,973 | 7,744,991 | 10,219,964 |
| 4 | Normal | rule_forecast | 12420 | -1,970,350 | 10,198,524 | 12,168,874 |
| 4 | Normal | rule_forecast | 12414 | -1,765,284 | 11,902,265 | 13,667,549 |
| 4 | Normal | rule_forecast | 12459 | -1,755,612 | 16,422,544 | 18,178,157 |
| 4 | Normal | planner_forecast | 12486 | -5,559,278 | 10,110,108 | 15,669,386 |
| 4 | Normal | planner_forecast | 12411 | -4,733,951 | 7,380,990 | 12,114,941 |
| 4 | Normal | planner_forecast | 12470 | -4,270,857 | 6,248,305 | 10,519,162 |
| 4 | Normal | planner_forecast | 12502 | -4,067,032 | 6,840,516 | 10,907,547 |
| 4 | Normal | planner_forecast | 12501 | -4,042,940 | 6,177,023 | 10,219,964 |
| 4 | Slowdown | rule_forecast | 12408 | -2,799,599 | 4,220,224 | 7,019,823 |
| 4 | Slowdown | rule_forecast | 12501 | -2,670,928 | 7,368,555 | 10,039,484 |
| 4 | Slowdown | rule_forecast | 12434 | -1,920,720 | 10,045,991 | 11,966,711 |
| 4 | Slowdown | rule_forecast | 12446 | -1,719,769 | 7,916,205 | 9,635,974 |
| 4 | Slowdown | rule_forecast | 12510 | -1,717,801 | 12,764,601 | 14,482,403 |
| 4 | Slowdown | planner_forecast | 12486 | -4,434,366 | 10,713,208 | 15,147,574 |
| 4 | Slowdown | planner_forecast | 12501 | -4,087,723 | 5,951,761 | 10,039,484 |
| 4 | Slowdown | planner_forecast | 12494 | -3,671,200 | 9,121,836 | 12,793,035 |
| 4 | Slowdown | planner_forecast | 12447 | -3,386,458 | 9,723,632 | 13,110,090 |
| 4 | Slowdown | planner_forecast | 12439 | -3,306,146 | 8,390,552 | 11,696,698 |
| 6 | Normal | rule_forecast | 12438 | -3,123,432 | 19,777,855 | 22,901,287 |
| 6 | Normal | rule_forecast | 12453 | -2,753,991 | 22,874,972 | 25,628,963 |
| 6 | Normal | rule_forecast | 12511 | -2,448,798 | 17,003,479 | 19,452,277 |
| 6 | Normal | rule_forecast | 12410 | -2,424,618 | 16,830,504 | 19,255,121 |
| 6 | Normal | rule_forecast | 12479 | -2,394,566 | 16,064,257 | 18,458,822 |
| 6 | Normal | planner_forecast | 12420 | -7,552,582 | 11,446,051 | 18,998,633 |
| 6 | Normal | planner_forecast | 12503 | -7,439,507 | 13,301,170 | 20,740,677 |
| 6 | Normal | planner_forecast | 12470 | -4,996,800 | 4,859,522 | 9,856,322 |
| 6 | Normal | planner_forecast | 12486 | -4,867,755 | 15,966,485 | 20,834,240 |
| 6 | Normal | planner_forecast | 12483 | -4,611,595 | 15,322,886 | 19,934,481 |
| 6 | Slowdown | rule_forecast | 12410 | -3,472,187 | 15,210,053 | 18,682,240 |
| 6 | Slowdown | rule_forecast | 12438 | -3,469,792 | 18,116,736 | 21,586,529 |
| 6 | Slowdown | rule_forecast | 12408 | -3,374,552 | 16,692,120 | 20,066,672 |
| 6 | Slowdown | rule_forecast | 12497 | -3,328,404 | 16,376,587 | 19,704,991 |
| 6 | Slowdown | rule_forecast | 12506 | -3,260,136 | 10,261,371 | 13,521,507 |
| 6 | Slowdown | planner_forecast | 12447 | -5,063,623 | 14,760,321 | 19,823,945 |
| 6 | Slowdown | planner_forecast | 12492 | -4,438,076 | 14,937,563 | 19,375,640 |
| 6 | Slowdown | planner_forecast | 12420 | -4,266,388 | 14,810,168 | 19,076,556 |
| 6 | Slowdown | planner_forecast | 12426 | -4,156,416 | 11,295,888 | 15,452,304 |
| 6 | Slowdown | planner_forecast | 12470 | -4,057,324 | 5,372,130 | 9,429,453 |
| 8 | Normal | rule_forecast | 12515 | -7,121,023 | 12,846,352 | 19,967,375 |
| 8 | Normal | rule_forecast | 12493 | -5,497,864 | 14,197,233 | 19,695,097 |
| 8 | Normal | rule_forecast | 12473 | -5,360,500 | 20,900,540 | 26,261,040 |
| 8 | Normal | rule_forecast | 12447 | -5,066,978 | 18,919,493 | 23,986,471 |
| 8 | Normal | rule_forecast | 12503 | -4,662,683 | 18,077,365 | 22,740,048 |
| 8 | Normal | planner_forecast | 12420 | -12,005,068 | 12,449,451 | 24,454,519 |
| 8 | Normal | planner_forecast | 12417 | -9,721,773 | 13,588,242 | 23,310,015 |
| 8 | Normal | planner_forecast | 12494 | -8,830,077 | 9,884,450 | 18,714,527 |
| 8 | Normal | planner_forecast | 12502 | -8,661,474 | 16,325,546 | 24,987,020 |
| 8 | Normal | planner_forecast | 12495 | -8,012,751 | 20,828,000 | 28,840,751 |
| 8 | Slowdown | rule_forecast | 12474 | -11,643,382 | 13,933,663 | 25,577,045 |
| 8 | Slowdown | rule_forecast | 12451 | -6,182,403 | 24,596,618 | 30,779,021 |
| 8 | Slowdown | rule_forecast | 12407 | -5,129,141 | 18,804,635 | 23,933,776 |
| 8 | Slowdown | rule_forecast | 12497 | -4,862,532 | 18,423,638 | 23,286,169 |
| 8 | Slowdown | rule_forecast | 12406 | -4,608,613 | 18,093,715 | 22,702,328 |
| 8 | Slowdown | planner_forecast | 12419 | -7,947,055 | 16,298,438 | 24,245,493 |
| 8 | Slowdown | planner_forecast | 12469 | -6,522,660 | 24,719,038 | 31,241,698 |
| 8 | Slowdown | planner_forecast | 12420 | -6,429,287 | 18,562,859 | 24,992,145 |
| 8 | Slowdown | planner_forecast | 12502 | -6,293,101 | 17,609,555 | 23,902,656 |
| 8 | Slowdown | planner_forecast | 12474 | -6,212,751 | 19,364,294 | 25,577,045 |

[Preregistration](../../docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER.md) · [Accuracy gate](forecast_gate.json) · [Final paired results](final.json)
