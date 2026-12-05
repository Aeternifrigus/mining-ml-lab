# Phase 6 replication and eight-shovel gate

The six-shovel replication was selected after the Phase 5 near-miss. It reused the policies frozen at 5612517 with their original observations, shield and timing. The separate eight-shovel gate followed the earlier planner failure.

## Part A. Six-shovel replication

Each condition contains 200 new paired mines. Seed 2 deployed the exact tuned-rule fallback. Only learned seeds 0 and 1 can qualify the replication.

| Condition | Seed | Relative mean (95% CI) | Relative median (95% CI) | Mines lost | Planner lift captured | Routing ms | Planner ms | Latency vs planner | Tier A | Tier B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Normal | 0 | +1.33% [+0.42%, +2.31%] | +0.79% [+0.14%, +1.46%] | 35.0% | +28.88% | 0.2436 | 0.6486 | 37.6% | FAIL | FAIL |
| Normal | 1 | +1.38% [+0.32%, +2.45%] | +0.31% [+0.00%, +1.10%] | 36.0% | +34.46% | 0.2457 | 0.6486 | 37.9% | FAIL | FAIL |
| Normal | 2 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | +0.00% | 0.1779 | 0.6486 | 27.4% | FAIL | FAIL |
| Slowdown | 0 | +1.47% [+0.47%, +2.51%] | +0.97% [+0.47%, +1.55%] | 38.5% | +59.11% | 0.2423 | 0.6992 | 34.7% | FAIL | FAIL |
| Slowdown | 1 | +2.24% [+1.34%, +3.16%] | +1.75% [+1.08%, +2.24%] | 31.0% | +78.61% | 0.2419 | 0.6992 | 34.6% | FAIL | FAIL |
| Slowdown | 2 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | +0.00% | 0.1694 | 0.6992 | 24.2% | FAIL | FAIL |

**Tier A FAIL.** Learned seeds clearing both conditions [].

**Tier B FAIL.** Learned seeds clearing both conditions [].

### Failed checks

| Condition | Seed | Tier A failed checks | Tier B failed checks |
|---|---:|---|---|
| Normal | 0 | mean over threshold, median over threshold | captured at least 60pct, latency under 10pct |
| Normal | 1 | mean over threshold, median over threshold, median lower above zero | captured at least 60pct, latency under 10pct |
| Normal | 2 | mean over threshold, mean lower above zero, median over threshold, median lower above zero | captured at least 60pct, latency under 10pct |
| Slowdown | 0 | mean over threshold, median over threshold | captured at least 60pct, latency under 10pct |
| Slowdown | 1 | median over threshold | latency under 10pct |
| Slowdown | 2 | mean over threshold, mean lower above zero, median over threshold, median lower above zero | captured at least 60pct, latency under 10pct |

### Profit, routing latency and realized tails

Routing timings include the original Phase 5 public-state copy and decision logic. Idle has zero routing calls. Nonpositive-profit rates include zero.

| Condition | Policy | Mean profit | Median profit | 10% trimmed mean | Nonpositive profit | Below tuned rule | Routing ms | Latency vs planner |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | rule | 17,376,535 | 17,839,885 | 17,647,638 | 0.0% | 0.0% | 0.1779 | 27.4% |
| Normal | weighted | 17,123,483 | 17,839,743 | 17,396,575 | 0.0% | 54.5% | 0.1381 | 21.3% |
| Normal | planner | 18,136,181 | 18,722,908 | 18,474,825 | 0.0% | 25.5% | 0.6486 | 100.0% |
| Normal | idle | 0 | 0 | 0 | 100.0% | 100.0% | n/a | n/a |
| Normal | ppo0 | 17,595,889 | 18,035,676 | 17,938,213 | 0.0% | 35.0% | 0.2436 | 37.6% |
| Normal | ppo1 | 17,638,340 | 18,209,130 | 17,982,363 | 0.0% | 36.0% | 0.2457 | 37.9% |
| Normal | ppo2 | 17,376,535 | 17,839,885 | 17,647,638 | 0.0% | 0.0% | 0.1779 | 27.4% |
| Slowdown | rule | 17,641,262 | 18,215,063 | 18,044,232 | 0.0% | 0.0% | 0.1694 | 24.2% |
| Slowdown | weighted | 17,369,068 | 17,941,427 | 17,768,768 | 0.0% | 54.5% | 0.1321 | 18.9% |
| Slowdown | planner | 18,055,357 | 18,630,243 | 18,478,066 | 0.0% | 35.0% | 0.6992 | 100.0% |
| Slowdown | idle | 0 | 0 | 0 | 100.0% | 100.0% | n/a | n/a |
| Slowdown | ppo0 | 17,886,054 | 18,509,744 | 18,370,236 | 0.0% | 38.5% | 0.2423 | 34.7% |
| Slowdown | ppo1 | 17,966,768 | 18,578,045 | 18,410,308 | 0.0% | 31.0% | 0.2419 | 34.6% |
| Slowdown | ppo2 | 17,641,262 | 18,215,063 | 18,044,232 | 0.0% | 0.0% | 0.1694 | 24.2% |

| Condition | Policy | Five worst realized mines (seed and profit) |
|---|---|---|
| Normal | rule | 8445 (2,244,874) · 8545 (3,155,301) · 8411 (4,930,480) · 8506 (6,246,801) · 8423 (9,144,725) |
| Normal | weighted | 8445 (2,489,785) · 8411 (2,899,275) · 8545 (3,855,384) · 8506 (6,647,560) · 8589 (7,515,118) |
| Normal | planner | 8445 (775,639) · 8545 (2,287,185) · 8411 (4,823,472) · 8478 (7,158,685) · 8506 (7,759,751) |
| Normal | idle | 8400 (0) · 8401 (0) · 8402 (0) · 8403 (0) · 8404 (0) |
| Normal | ppo0 | 8445 (1,520,391) · 8545 (3,024,406) · 8411 (5,039,862) · 8506 (6,859,295) · 8423 (9,304,750) |
| Normal | ppo1 | 8445 (917,926) · 8545 (3,062,865) · 8411 (4,331,003) · 8506 (6,733,248) · 8423 (9,144,725) |
| Normal | ppo2 | 8445 (2,244,874) · 8545 (3,155,301) · 8411 (4,930,480) · 8506 (6,246,801) · 8423 (9,144,725) |
| Slowdown | rule | 8740 (1,546,269) · 8696 (3,069,523) · 8697 (4,982,293) · 8721 (6,452,032) · 8750 (6,502,959) |
| Slowdown | weighted | 8740 (1,187,704) · 8678 (2,904,247) · 8696 (3,238,067) · 8697 (3,852,546) · 8695 (5,344,320) |
| Slowdown | planner | 8740 (3,216,634) · 8696 (3,336,476) · 8695 (5,998,543) · 8697 (6,098,313) · 8721 (6,624,502) |
| Slowdown | idle | 8600 (0) · 8601 (0) · 8602 (0) · 8603 (0) · 8604 (0) |
| Slowdown | ppo0 | 8740 (1,691,437) · 8696 (2,498,956) · 8697 (4,869,280) · 8750 (5,947,567) · 8643 (6,368,257) |
| Slowdown | ppo1 | 8740 (1,543,122) · 8696 (4,041,202) · 8697 (5,123,184) · 8721 (6,069,924) · 8643 (6,102,049) |
| Slowdown | ppo2 | 8740 (1,546,269) · 8696 (3,069,523) · 8697 (4,982,293) · 8721 (6,452,032) · 8750 (6,502,959) |

### Worst five paired differences for each deployment

| Condition | Seed | Mine | Deployed profit | Tuned rule profit | Difference |
|---|---:|---:|---:|---:|---:|
| Normal | 0 | 8446 | 24,224,054 | 26,825,968 | -2,601,914 |
| Normal | 0 | 8452 | 16,712,115 | 18,597,610 | -1,885,495 |
| Normal | 0 | 8440 | 17,122,247 | 19,004,122 | -1,881,875 |
| Normal | 0 | 8470 | 16,274,085 | 17,977,628 | -1,703,543 |
| Normal | 0 | 8599 | 10,169,656 | 11,805,307 | -1,635,650 |
| Normal | 1 | 8446 | 23,237,796 | 26,825,968 | -3,588,171 |
| Normal | 1 | 8502 | 12,376,459 | 14,404,534 | -2,028,075 |
| Normal | 1 | 8599 | 9,993,718 | 11,805,307 | -1,811,589 |
| Normal | 1 | 8471 | 17,564,336 | 19,212,916 | -1,648,580 |
| Normal | 1 | 8550 | 21,121,164 | 22,618,008 | -1,496,844 |
| Normal | 2 | 8400 | 18,580,887 | 18,580,887 | +0 |
| Normal | 2 | 8401 | 16,850,974 | 16,850,974 | +0 |
| Normal | 2 | 8402 | 14,213,903 | 14,213,903 | +0 |
| Normal | 2 | 8403 | 16,711,773 | 16,711,773 | +0 |
| Normal | 2 | 8404 | 16,544,273 | 16,544,273 | +0 |
| Slowdown | 0 | 8707 | 23,575,212 | 26,482,664 | -2,907,452 |
| Slowdown | 0 | 8658 | 14,493,638 | 17,124,831 | -2,631,193 |
| Slowdown | 0 | 8681 | 16,429,078 | 18,952,575 | -2,523,497 |
| Slowdown | 0 | 8690 | 13,446,392 | 15,837,593 | -2,391,202 |
| Slowdown | 0 | 8660 | 18,156,815 | 20,195,999 | -2,039,184 |
| Slowdown | 1 | 8694 | 15,116,420 | 17,842,495 | -2,726,076 |
| Slowdown | 1 | 8639 | 18,577,495 | 21,107,026 | -2,529,531 |
| Slowdown | 1 | 8608 | 22,765,742 | 25,111,978 | -2,346,236 |
| Slowdown | 1 | 8665 | 18,932,601 | 21,161,541 | -2,228,940 |
| Slowdown | 1 | 8781 | 16,123,061 | 17,804,695 | -1,681,634 |
| Slowdown | 2 | 8600 | 16,557,112 | 16,557,112 | +0 |
| Slowdown | 2 | 8601 | 19,367,910 | 19,367,910 | +0 |
| Slowdown | 2 | 8602 | 15,477,296 | 15,477,296 | +0 |
| Slowdown | 2 | 8603 | 19,522,082 | 19,522,082 | +0 |
| Slowdown | 2 | 8604 | 22,079,590 | 22,079,590 | +0 |

### Exploratory queue-length tertiles

Tertiles use the frozen tuned rule's mean shovel queue within each condition. All policy comparisons within a tertile use the same mines. These descriptive results do not qualify a tier.

| Condition | Queue tertile | Reference queue range | Policy | Mines | Mean lift | Median lift | Mean currency difference | Mines lost |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Normal | Low | 0.550 to 1.327 | ppo0 | 67 | +0.82% | +0.00% | +217,122 | 47.8% |
| Normal | Low | 0.550 to 1.327 | ppo1 | 67 | +1.07% | +0.00% | +323,305 | 43.3% |
| Normal | Low | 0.550 to 1.327 | ppo2 | 67 | +0.00% | +0.00% | +0 | 0.0% |
| Normal | Low | 0.550 to 1.327 | planner | 67 | +1.42% | +2.56% | +465,394 | 34.3% |
| Normal | Low | 0.550 to 1.327 | weighted | 67 | -1.87% | -0.89% | -299,926 | 53.7% |
| Normal | Middle | 1.332 to 1.658 | ppo0 | 67 | +2.00% | +1.38% | +272,233 | 28.4% |
| Normal | Middle | 1.332 to 1.658 | ppo1 | 67 | +1.68% | +1.10% | +262,752 | 35.8% |
| Normal | Middle | 1.332 to 1.658 | ppo2 | 67 | +0.00% | +0.00% | +0 | 0.0% |
| Normal | Middle | 1.332 to 1.658 | planner | 67 | +7.04% | +6.03% | +1,114,121 | 13.4% |
| Normal | Middle | 1.332 to 1.658 | weighted | 67 | -1.07% | -0.05% | -154,453 | 50.7% |
| Normal | High | 1.662 to 2.550 | ppo0 | 66 | +1.18% | +0.66% | +167,939 | 28.8% |
| Normal | High | 1.662 to 2.550 | ppo1 | 66 | +1.39% | +0.41% | +198,409 | 28.8% |
| Normal | High | 1.662 to 2.550 | ppo2 | 66 | +0.00% | +0.00% | +0 | 0.0% |
| Normal | High | 1.662 to 2.550 | planner | 66 | +4.88% | +3.33% | +698,509 | 28.8% |
| Normal | High | 1.662 to 2.550 | weighted | 66 | -1.67% | -0.58% | -305,563 | 59.1% |
| Slowdown | Low | 0.643 to 1.325 | ppo0 | 67 | +2.75% | +1.54% | +458,729 | 40.3% |
| Slowdown | Low | 0.643 to 1.325 | ppo1 | 67 | +4.44% | +3.31% | +576,386 | 28.4% |
| Slowdown | Low | 0.643 to 1.325 | ppo2 | 67 | +0.00% | +0.00% | +0 | 0.0% |
| Slowdown | Low | 0.643 to 1.325 | planner | 67 | +6.67% | +5.10% | +844,460 | 28.4% |
| Slowdown | Low | 0.643 to 1.325 | weighted | 67 | +0.40% | +2.52% | +49,874 | 46.3% |
| Slowdown | Middle | 1.339 to 1.697 | ppo0 | 67 | +0.69% | +0.96% | +126,786 | 41.8% |
| Slowdown | Middle | 1.339 to 1.697 | ppo1 | 67 | +0.86% | +1.59% | +156,136 | 35.8% |
| Slowdown | Middle | 1.339 to 1.697 | ppo2 | 67 | +0.00% | +0.00% | +0 | 0.0% |
| Slowdown | Middle | 1.339 to 1.697 | planner | 67 | +2.19% | +1.66% | +292,313 | 38.8% |
| Slowdown | Middle | 1.339 to 1.697 | weighted | 67 | -3.52% | -2.83% | -545,449 | 61.2% |
| Slowdown | High | 1.699 to 2.544 | ppo0 | 66 | +0.98% | +0.94% | +147,407 | 33.3% |
| Slowdown | High | 1.699 to 2.544 | ppo1 | 66 | +1.41% | +1.26% | +242,759 | 28.8% |
| Slowdown | High | 1.699 to 2.544 | ppo2 | 66 | +0.00% | +0.00% | +0 | 0.0% |
| Slowdown | High | 1.699 to 2.544 | planner | 66 | +2.31% | +0.75% | +100,836 | 37.9% |
| Slowdown | High | 1.699 to 2.544 | weighted | 66 | -2.55% | -0.99% | -321,747 | 56.1% |

## Part B. Eight-shovel gate

**Gate FAIL.** The selected forecast settings were [10, 15]. The tuning-selected best rule was forecast. The fixed public planner used a 30-minute horizon. Each validation cell contains 100 new paired mines.

| Condition | Candidate | Reference | Relative mean (95% CI) | Relative median (95% CI) | Mines lost | Result | Failed checks |
|---|---|---|---:|---:|---:|---|---|
| Normal | forecast | weighted | +5.94% [-1.59%, +18.54%] | -0.44% [-2.86%, +2.60%] | 52.0% | FAIL | mean lower above zero, median over threshold, median lower above zero |
| Normal | forecast | forecast | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | FAIL | mean over threshold, mean lower above zero, median over threshold, median lower above zero |
| Normal | planner | weighted | +2.47% [-2.55%, +9.48%] | -1.46% [-2.75%, +2.35%] | 52.0% | FAIL | mean over threshold, mean lower above zero, median over threshold, median lower above zero |
| Normal | planner | forecast | -0.28% [-3.29%, +2.70%] | +0.98% [-1.49%, +3.63%] | 44.0% | FAIL | mean over threshold, mean lower above zero, median over threshold, median lower above zero |
| Slowdown | forecast | weighted | +1.64% [-1.43%, +5.50%] | +0.66% [-1.82%, +2.16%] | 47.0% | FAIL | mean over threshold, mean lower above zero, median over threshold, median lower above zero |
| Slowdown | forecast | forecast | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | FAIL | mean over threshold, mean lower above zero, median over threshold, median lower above zero |
| Slowdown | planner | weighted | -4.90% [-8.21%, -1.00%] | -6.02% [-8.39%, -4.45%] | 72.0% | FAIL | mean over threshold, mean lower above zero, median over threshold, median lower above zero |
| Slowdown | planner | forecast | -6.25% [-8.12%, -4.39%] | -6.32% [-7.63%, -3.70%] | 75.0% | FAIL | mean over threshold, mean lower above zero, median over threshold, median lower above zero |

Eight-shovel RL training, checkpoint validation and final seeds remained closed.

[Preregistration and chronology](../../docs/experiments/PREREGISTRATION_PHASE6.md) · [Replication per-mine results](replication.json) · [Gate per-mine results](gate.json)
