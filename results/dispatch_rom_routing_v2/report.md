# Final ROM routing study

This exploratory hypothesis followed the failed ROM confirmation.

## Eight-shovel diagnosis

All 240 archived profits replayed exactly. The archived search evaluated 20, 30, 40 and 50 minute horizons, each with a 10 or 30 minute forecast reserve. It selected 20 and 10 minutes at eight shovels. The rollout used at most four five-minute buckets per projection. Each routing decision used two baseline projections without the incoming load and two to four candidate projections, for four to six deterministic projections total. Full-planner reclaim compared two projections when space was available. There were zero stochastic rollouts and no hard ROM wall-clock deadline or early truncation based on runtime.

| Condition | Controller | Loss share | Mean routing µs | Max per-mine p95 µs | Candidate ETAs at or beyond 20 min |
|---|---|---:|---:|---:|---:|
| Normal | planner | 65.0% | 393.2 | 1171.8 | 15.2% |
| Normal | routing_only | 65.0% | 481.9 | 1767.7 | 15.3% |
| Slowdown | planner | 65.0% | 413.1 | 1367.7 | 15.3% |
| Slowdown | routing_only | 70.0% | 459.2 | 1442.5 | 15.4% |

Mean profit components versus weighted, signed by contribution.

| Condition | Controller | Throughput value | Grade premium | Blend penalty | Mining | Haul | ROM | Profit |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | planner | +3,298,973 | -20,440 | -2,159,249 | -1,668,309 | +5,864 | -4,223 | -547,384 |
| Normal | routing_only | +3,289,763 | -21,801 | -2,258,406 | -1,661,535 | +3,908 | -4,539 | -652,610 |
| Slowdown | planner | +1,514,436 | +17,318 | -1,795,981 | -660,915 | +20,633 | -111,531 | -1,016,039 |
| Slowdown | routing_only | +2,033,119 | +8,282 | -1,889,112 | -941,780 | +11,395 | -121,394 | -899,492 |

Both planners processed more tonnes in both conditions. Additional blend penalties, followed by additional mining costs, outweighed the value of the extra tonnes. Roughly 15% of candidate direct-lane nominal ETAs reached or exceeded the selected horizon.

The old forecast clipped overflow commitments, could admit arrivals outside a partial terminal bucket, and projected a different reserve from actual weighted reclaim. Loads beyond the horizon had zero projected processing value. The cost accounting identifies realized sources of loss. This replay leaves the causal contribution of each projection defect unresolved.

### Every archived paired loss

| Condition | Controller | Mine | Planner profit | Weighted profit | Difference |
|---|---|---:|---:|---:|---:|
| Normal | planner | 6601 | 14,220,969 | 15,388,016 | -1,167,048 |
| Normal | planner | 6602 | 25,246,552 | 26,724,933 | -1,478,380 |
| Normal | planner | 6604 | 25,335,572 | 25,427,433 | -91,861 |
| Normal | planner | 6605 | 11,842,017 | 12,838,750 | -996,733 |
| Normal | planner | 6606 | 10,119,381 | 14,930,387 | -4,811,006 |
| Normal | planner | 6607 | 18,396,509 | 18,908,556 | -512,047 |
| Normal | planner | 6608 | 23,195,976 | 24,156,918 | -960,943 |
| Normal | planner | 6609 | 29,784,233 | 30,216,604 | -432,370 |
| Normal | planner | 6610 | 20,874,873 | 23,533,340 | -2,658,467 |
| Normal | planner | 6611 | 29,851,632 | 30,074,389 | -222,758 |
| Normal | planner | 6612 | 27,338,513 | 27,509,601 | -171,087 |
| Normal | planner | 6615 | 12,328,939 | 17,877,257 | -5,548,318 |
| Normal | planner | 6619 | 19,095,579 | 19,203,500 | -107,921 |
| Normal | planner | 6621 | 19,068,331 | 20,913,856 | -1,845,525 |
| Normal | planner | 6622 | 22,765,858 | 22,869,366 | -103,508 |
| Normal | planner | 6623 | 23,541,671 | 24,489,280 | -947,609 |
| Normal | planner | 6624 | 26,191,661 | 26,971,673 | -780,012 |
| Normal | planner | 6626 | 25,295,199 | 27,903,420 | -2,608,222 |
| Normal | planner | 6628 | 18,949,443 | 19,565,715 | -616,272 |
| Normal | planner | 6629 | 23,425,354 | 26,680,899 | -3,255,544 |
| Normal | planner | 6632 | 14,824,236 | 15,452,742 | -628,505 |
| Normal | planner | 6635 | 19,861,107 | 23,352,788 | -3,491,682 |
| Normal | planner | 6636 | 17,339,918 | 21,144,769 | -3,804,850 |
| Normal | planner | 6637 | 24,251,423 | 26,962,139 | -2,710,715 |
| Normal | planner | 6638 | 16,523,179 | 16,838,536 | -315,357 |
| Normal | planner | 6639 | 23,184,842 | 26,720,390 | -3,535,548 |
| Normal | routing_only | 6601 | 14,218,818 | 15,388,016 | -1,169,198 |
| Normal | routing_only | 6602 | 25,244,724 | 26,724,933 | -1,480,209 |
| Normal | routing_only | 6604 | 25,338,891 | 25,427,433 | -88,542 |
| Normal | routing_only | 6605 | 11,842,017 | 12,838,750 | -996,733 |
| Normal | routing_only | 6606 | 10,119,381 | 14,930,387 | -4,811,006 |
| Normal | routing_only | 6607 | 17,183,482 | 18,908,556 | -1,725,074 |
| Normal | routing_only | 6608 | 23,203,968 | 24,156,918 | -952,951 |
| Normal | routing_only | 6609 | 29,794,091 | 30,216,604 | -422,513 |
| Normal | routing_only | 6610 | 20,568,878 | 23,533,340 | -2,964,462 |
| Normal | routing_only | 6611 | 29,602,611 | 30,074,389 | -471,779 |
| Normal | routing_only | 6612 | 27,338,513 | 27,509,601 | -171,087 |
| Normal | routing_only | 6615 | 12,330,126 | 17,877,257 | -5,547,131 |
| Normal | routing_only | 6617 | 19,233,795 | 20,218,902 | -985,107 |
| Normal | routing_only | 6619 | 19,097,713 | 19,203,500 | -105,787 |
| Normal | routing_only | 6621 | 19,068,331 | 20,913,856 | -1,845,525 |
| Normal | routing_only | 6622 | 22,762,246 | 22,869,366 | -107,120 |
| Normal | routing_only | 6623 | 23,536,673 | 24,489,280 | -952,606 |
| Normal | routing_only | 6624 | 26,191,661 | 26,971,673 | -780,012 |
| Normal | routing_only | 6626 | 25,295,199 | 27,903,420 | -2,608,222 |
| Normal | routing_only | 6628 | 18,949,443 | 19,565,715 | -616,272 |
| Normal | routing_only | 6629 | 23,255,443 | 26,680,899 | -3,425,455 |
| Normal | routing_only | 6635 | 19,861,712 | 23,352,788 | -3,491,076 |
| Normal | routing_only | 6636 | 17,339,918 | 21,144,769 | -3,804,850 |
| Normal | routing_only | 6637 | 24,147,915 | 26,962,139 | -2,814,223 |
| Normal | routing_only | 6638 | 16,524,854 | 16,838,536 | -313,682 |
| Normal | routing_only | 6639 | 22,381,172 | 26,720,390 | -4,339,218 |
| Slowdown | planner | 6600 | 22,387,339 | 23,688,281 | -1,300,941 |
| Slowdown | planner | 6601 | 15,235,196 | 16,584,294 | -1,349,098 |
| Slowdown | planner | 6604 | 25,251,680 | 26,082,622 | -830,943 |
| Slowdown | planner | 6606 | 11,522,591 | 16,218,258 | -4,695,667 |
| Slowdown | planner | 6610 | 20,177,018 | 21,823,841 | -1,646,823 |
| Slowdown | planner | 6611 | 31,035,763 | 31,994,741 | -958,977 |
| Slowdown | planner | 6612 | 27,133,742 | 27,848,052 | -714,311 |
| Slowdown | planner | 6613 | 21,368,362 | 22,814,342 | -1,445,980 |
| Slowdown | planner | 6615 | 13,953,710 | 17,568,525 | -3,614,815 |
| Slowdown | planner | 6618 | 20,283,059 | 21,117,991 | -834,933 |
| Slowdown | planner | 6619 | 19,864,828 | 20,484,334 | -619,506 |
| Slowdown | planner | 6621 | 16,849,151 | 21,711,202 | -4,862,051 |
| Slowdown | planner | 6622 | 21,304,056 | 22,244,830 | -940,774 |
| Slowdown | planner | 6623 | 24,047,671 | 25,619,569 | -1,571,898 |
| Slowdown | planner | 6624 | 26,063,024 | 26,218,179 | -155,155 |
| Slowdown | planner | 6626 | 25,359,726 | 26,926,473 | -1,566,746 |
| Slowdown | planner | 6628 | 19,469,939 | 20,679,068 | -1,209,129 |
| Slowdown | planner | 6629 | 23,451,036 | 25,753,850 | -2,302,814 |
| Slowdown | planner | 6630 | 18,495,496 | 19,396,556 | -901,060 |
| Slowdown | planner | 6632 | 15,096,447 | 16,724,767 | -1,628,320 |
| Slowdown | planner | 6634 | 22,997,005 | 24,078,456 | -1,081,451 |
| Slowdown | planner | 6635 | 19,990,756 | 23,333,032 | -3,342,277 |
| Slowdown | planner | 6636 | 18,786,160 | 20,876,888 | -2,090,728 |
| Slowdown | planner | 6637 | 23,462,192 | 27,268,069 | -3,805,877 |
| Slowdown | planner | 6638 | 16,400,941 | 20,376,748 | -3,975,807 |
| Slowdown | planner | 6639 | 22,281,026 | 26,984,224 | -4,703,197 |
| Slowdown | routing_only | 6600 | 22,375,319 | 23,688,281 | -1,312,962 |
| Slowdown | routing_only | 6601 | 15,902,215 | 16,584,294 | -682,080 |
| Slowdown | routing_only | 6603 | 20,483,648 | 21,168,530 | -684,883 |
| Slowdown | routing_only | 6604 | 25,576,419 | 26,082,622 | -506,203 |
| Slowdown | routing_only | 6606 | 13,713,959 | 16,218,258 | -2,504,299 |
| Slowdown | routing_only | 6607 | 19,575,475 | 21,339,359 | -1,763,883 |
| Slowdown | routing_only | 6608 | 23,653,561 | 25,121,240 | -1,467,679 |
| Slowdown | routing_only | 6610 | 20,843,316 | 21,823,841 | -980,525 |
| Slowdown | routing_only | 6611 | 29,697,155 | 31,994,741 | -2,297,586 |
| Slowdown | routing_only | 6613 | 22,349,446 | 22,814,342 | -464,897 |
| Slowdown | routing_only | 6614 | 28,452,690 | 29,382,216 | -929,526 |
| Slowdown | routing_only | 6615 | 13,112,756 | 17,568,525 | -4,455,768 |
| Slowdown | routing_only | 6618 | 20,546,052 | 21,117,991 | -571,939 |
| Slowdown | routing_only | 6619 | 19,126,349 | 20,484,334 | -1,357,985 |
| Slowdown | routing_only | 6621 | 19,694,759 | 21,711,202 | -2,016,443 |
| Slowdown | routing_only | 6623 | 24,439,581 | 25,619,569 | -1,179,988 |
| Slowdown | routing_only | 6626 | 25,199,960 | 26,926,473 | -1,726,513 |
| Slowdown | routing_only | 6627 | 19,977,240 | 20,197,337 | -220,097 |
| Slowdown | routing_only | 6628 | 19,127,997 | 20,679,068 | -1,551,071 |
| Slowdown | routing_only | 6629 | 23,571,800 | 25,753,850 | -2,182,050 |
| Slowdown | routing_only | 6631 | 23,186,210 | 24,023,637 | -837,427 |
| Slowdown | routing_only | 6632 | 14,046,902 | 16,724,767 | -2,677,865 |
| Slowdown | routing_only | 6634 | 23,546,030 | 24,078,456 | -532,426 |
| Slowdown | routing_only | 6635 | 20,202,029 | 23,333,032 | -3,131,003 |
| Slowdown | routing_only | 6636 | 19,150,316 | 20,876,888 | -1,726,572 |
| Slowdown | routing_only | 6637 | 24,417,040 | 27,268,069 | -2,851,029 |
| Slowdown | routing_only | 6638 | 19,127,581 | 20,376,748 | -1,249,167 |
| Slowdown | routing_only | 6639 | 22,559,929 | 26,984,224 | -4,424,294 |

## Corrected projection and tuning

The corrected projection carries overflow across buckets, excludes out-of-horizon arrivals and projects the common weighted reclaim threshold and rate. Each decision still evaluates four to six deterministic projections with no stochastic rollouts or hard deadline. The horizon grid, destination actions, physics and statistical thresholds follow the protocol.

| Size | Selected rule | Forecast reserve/lookahead | Horizon min |
|---:|---|---|---:|
| 4 | rule | [30, 15] | 40 |
| 6 | rule | [30, 5] | 40 |
| 8 | weighted | [10, 5] | 30 |

## Fresh gate

Each cell has 60 fresh paired mines. A size requires both conditions to pass.

| Size | Condition | Relative mean (95% CI) | Relative median (95% CI) | Loss share | Planner µs | Result | Failed checks |
|---:|---|---:|---:|---:|---:|---|---|
| 4 | Normal | +4.31% [+1.63%, +7.48%] | +3.29% [+1.13%, +4.84%] | 26.7% | 601.3 | PASS | None |
| 4 | Slowdown | +1.61% [-0.48%, +3.56%] | +2.39% [+0.79%, +4.27%] | 31.7% | 635.4 | FAIL | mean exceeds 3%, mean lower bound above zero, median exceeds 3% |
| 6 | Normal | +4.05% [+2.47%, +5.71%] | +3.68% [+1.49%, +4.74%] | 26.7% | 678.3 | PASS | None |
| 6 | Slowdown | +1.90% [+0.34%, +3.52%] | +0.82% [-0.34%, +3.59%] | 41.7% | 804.2 | FAIL | mean exceeds 3%, median exceeds 3%, median lower bound above zero |
| 8 | Normal | -3.68% [-7.50%, +0.25%] | -4.53% [-7.80%, +0.78%] | 58.3% | 716.0 | FAIL | mean exceeds 3%, mean lower bound above zero, median exceeds 3%, median lower bound above zero |
| 8 | Slowdown | -7.00% [-9.73%, -4.24%] | -7.33% [-11.01%, -4.75%] | 80.0% | 691.9 | FAIL | mean exceeds 3%, mean lower bound above zero, median exceeds 3%, median lower bound above zero |

**4 shovels: FAIL.**

**6 shovels: FAIL.**

**8 shovels: FAIL.**

### Worst five paired differences per gate cell

| Size | Condition | Training seed | Mine | Policy profit | Reference profit | Difference |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Normal | n/a | 7002 | 14,059,110 | 15,659,968 | -1,600,858 |
| 4 | Normal | n/a | 7043 | 12,026,323 | 13,611,019 | -1,584,696 |
| 4 | Normal | n/a | 7027 | 12,950,406 | 14,462,670 | -1,512,264 |
| 4 | Normal | n/a | 7049 | 10,946,403 | 12,231,248 | -1,284,844 |
| 4 | Normal | n/a | 7055 | 6,895,721 | 8,121,689 | -1,225,967 |
| 4 | Slowdown | n/a | 7003 | 9,272,384 | 12,505,015 | -3,232,631 |
| 4 | Slowdown | n/a | 7012 | 11,265,625 | 13,051,902 | -1,786,277 |
| 4 | Slowdown | n/a | 7027 | 12,962,034 | 14,443,395 | -1,481,361 |
| 4 | Slowdown | n/a | 7002 | 13,986,062 | 15,298,878 | -1,312,816 |
| 4 | Slowdown | n/a | 7037 | 14,553,369 | 15,638,940 | -1,085,571 |
| 6 | Normal | n/a | 7017 | 15,557,003 | 16,950,232 | -1,393,228 |
| 6 | Normal | n/a | 7043 | 18,542,473 | 19,541,725 | -999,251 |
| 6 | Normal | n/a | 7027 | 9,409,829 | 10,293,300 | -883,471 |
| 6 | Normal | n/a | 7029 | 21,102,132 | 21,918,406 | -816,275 |
| 6 | Normal | n/a | 7059 | 18,119,758 | 18,795,696 | -675,938 |
| 6 | Slowdown | n/a | 7008 | 23,424,435 | 25,247,205 | -1,822,771 |
| 6 | Slowdown | n/a | 7002 | 22,054,157 | 23,490,276 | -1,436,119 |
| 6 | Slowdown | n/a | 7055 | 14,304,213 | 15,647,858 | -1,343,645 |
| 6 | Slowdown | n/a | 7049 | 11,839,879 | 12,902,666 | -1,062,787 |
| 6 | Slowdown | n/a | 7027 | 8,802,960 | 9,813,381 | -1,010,421 |
| 8 | Normal | n/a | 7033 | 10,062,691 | 17,746,778 | -7,684,087 |
| 8 | Normal | n/a | 7048 | 19,192,975 | 26,436,967 | -7,243,992 |
| 8 | Normal | n/a | 7024 | 18,388,858 | 25,357,945 | -6,969,087 |
| 8 | Normal | n/a | 7040 | 14,962,616 | 21,154,933 | -6,192,317 |
| 8 | Normal | n/a | 7025 | 14,841,864 | 20,878,426 | -6,036,562 |
| 8 | Slowdown | n/a | 7040 | 15,870,207 | 22,234,782 | -6,364,575 |
| 8 | Slowdown | n/a | 7024 | 20,606,708 | 26,821,123 | -6,214,415 |
| 8 | Slowdown | n/a | 7048 | 20,465,554 | 26,470,546 | -6,004,992 |
| 8 | Slowdown | n/a | 7046 | 15,859,233 | 21,633,642 | -5,774,408 |
| 8 | Slowdown | n/a | 7025 | 16,892,568 | 22,467,932 | -5,575,364 |

## Conditional RL and one-time final test

Every size failed. RL training and final evaluation stayed closed. The Dispatch study is closed.

[Preregistration](../../docs/experiments/PREREGISTRATION_ROM_ROUTING_V2.md) · [Archived replay rows](diagnosis.json) · [Fresh per-mine rows](gate.json) · [Frozen tuning selections](selected.json)
