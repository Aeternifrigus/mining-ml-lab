# Phase 5 exploratory RL fair test

This study followed the earlier failed gates. The three seeds each completed 300 shielded PPO updates after planner imitation on tuning mines. Each update used four continuing mine trajectories and bootstrapped at 25-window cuts.

## Validation decisions

Each checkpoint was scored on 25 fresh mines per condition and size. The best paired mean had to exceed one standard error to deploy a learned checkpoint.

| Shovels | Seed | Reference | Best candidate update | Paired mean | Standard error | Deployed |
|---:|---:|---|---:|---:|---:|---|
| 4 | 0 | rule [30, 5] | 300 | +81,109 | 96,874 | Tuned rule |
| 6 | 0 | rule [30, 5] | 300 | +292,145 | 193,363 | Learned checkpoint |
| 4 | 1 | rule [30, 5] | 100 | +57,193 | 95,025 | Tuned rule |
| 6 | 1 | rule [30, 5] | 100 | +241,236 | 187,812 | Learned checkpoint |
| 4 | 2 | rule [30, 5] | 300 | +156,581 | 152,153 | Learned checkpoint |
| 6 | 2 | rule [30, 5] | 100 | +161,793 | 172,088 | Tuned rule |

Paired currency mean versus the tuned rule at each scheduled checkpoint.

| Shovels | Seed | Imitation | Update 100 | Update 200 | Update 300 |
|---:|---:|---:|---:|---:|---:|
| 4 | 0 | -791,737 | +14,950 | -3,234,576 | +81,109 |
| 6 | 0 | -627,812 | +167,685 | -6,329,325 | +292,145 |
| 4 | 1 | -504,464 | +57,193 | +28,736 | +705 |
| 6 | 1 | -804,127 | +241,236 | +123,805 | -632,834 |
| 4 | 2 | -545,580 | -267 | -13,781 | +156,581 |
| 6 | 2 | -956,064 | +161,793 | +90,308 | -881,757 |

## Final tiers

Each cell uses the same 100 final mines across all policies. The relative metric divides each paired difference by the absolute rule profit. Brackets give paired 95% intervals.

| Size | Condition | Seed | Relative mean | Relative median | Paired losses | Planner gain captured | Latency vs planner | Tier A | Tier B |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 4 | Normal | 0 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | 0.0% | 24.3% | FAIL | FAIL |
| 4 | Normal | 1 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | 0.0% | 24.7% | FAIL | FAIL |
| 4 | Normal | 2 | -1.02% [-2.58%, +0.54%] | -0.64% [-2.39%, +0.28%] | 58.0% | -28.3% | 44.4% | FAIL | FAIL |
| 4 | Slowdown | 0 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | 0.0% | 25.2% | FAIL | FAIL |
| 4 | Slowdown | 1 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | 0.0% | 27.6% | FAIL | FAIL |
| 4 | Slowdown | 2 | -1.11% [-3.70%, +1.19%] | +0.27% [-1.27%, +1.23%] | 48.0% | -12.9% | 41.6% | FAIL | FAIL |
| 6 | Normal | 0 | +2.96% [+1.10%, +5.35%] | +0.98% [+0.00%, +2.64%] | 35.0% | 33.4% | 43.7% | FAIL | FAIL |
| 6 | Normal | 1 | +2.47% [+0.99%, +4.34%] | +0.93% [+0.14%, +1.33%] | 28.0% | 35.8% | 66.9% | FAIL | FAIL |
| 6 | Normal | 2 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | 0.0% | 31.2% | FAIL | FAIL |
| 6 | Slowdown | 0 | +2.65% [+1.17%, +4.19%] | +1.78% [+0.47%, +3.13%] | 36.0% | 69.2% | 35.1% | FAIL | FAIL |
| 6 | Slowdown | 1 | +2.42% [+0.90%, +4.05%] | +1.53% [+0.46%, +3.42%] | 38.0% | 59.9% | 35.7% | FAIL | FAIL |
| 6 | Slowdown | 2 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | 0.0% | 0.0% | 19.5% | FAIL | FAIL |

**4 shovels. Tier A FAIL. Tier B FAIL.** Seeds passing both conditions by tier: {'tier_a': [], 'tier_b': []}.

**6 shovels. Tier A FAIL. Tier B FAIL.** Seeds passing both conditions by tier: {'tier_a': [], 'tier_b': []}.

### Failed checks by cell

| Size | Condition | Seed | Tier A | Tier B |
|---:|---|---:|---|---|
| 4 | Normal | 0 | mean over 2pct, mean lower above zero, median over 2pct, median lower above zero | fraction at least 60pct, latency under 10pct |
| 4 | Normal | 1 | mean over 2pct, mean lower above zero, median over 2pct, median lower above zero | fraction at least 60pct, latency under 10pct |
| 4 | Normal | 2 | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero | fraction at least 60pct, latency under 10pct |
| 4 | Slowdown | 0 | mean over 2pct, mean lower above zero, median over 2pct, median lower above zero | fraction at least 60pct, latency under 10pct |
| 4 | Slowdown | 1 | mean over 2pct, mean lower above zero, median over 2pct, median lower above zero | fraction at least 60pct, latency under 10pct |
| 4 | Slowdown | 2 | loss share under 40pct, mean over 2pct, mean lower above zero, median over 2pct, median lower above zero | fraction at least 60pct, latency under 10pct |
| 6 | Normal | 0 | median over 2pct, median lower above zero | fraction at least 60pct, latency under 10pct |
| 6 | Normal | 1 | median over 2pct | fraction at least 60pct, latency under 10pct |
| 6 | Normal | 2 | mean over 2pct, mean lower above zero, median over 2pct, median lower above zero | fraction at least 60pct, latency under 10pct |
| 6 | Slowdown | 0 | median over 2pct | latency under 10pct |
| 6 | Slowdown | 1 | median over 2pct | fraction at least 60pct, latency under 10pct |
| 6 | Slowdown | 2 | mean over 2pct, mean lower above zero, median over 2pct, median lower above zero | fraction at least 60pct, latency under 10pct |

## Final profit, throughput and latency

Loss rate is the share of mines with nonpositive profit. Routing latency includes public feature extraction and fallback, measured during concurrent episode execution.

| Size | Condition | Policy | Mean profit | Median profit | 10% trimmed mean | Loss rate | Worst profit | Tonnes/h | Routing µs |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | Normal | rule | 11,495,306 | 12,318,538 | 11,937,631 | 2.0% | -3,131,612 | 8,968 | 119.1 |
| 4 | Normal | planner | 11,836,221 | 12,622,651 | 12,278,117 | 2.0% | -2,185,892 | 9,128 | 733.3 |
| 4 | Normal | ppo0 | 11,495,306 | 12,318,538 | 11,937,631 | 2.0% | -3,131,612 | 8,968 | 177.8 |
| 4 | Normal | ppo1 | 11,495,306 | 12,318,538 | 11,937,631 | 2.0% | -3,131,612 | 8,968 | 181.0 |
| 4 | Normal | ppo2 | 11,398,785 | 12,184,581 | 11,813,636 | 2.0% | -3,010,829 | 8,993 | 325.7 |
| 4 | Slowdown | rule | 12,275,356 | 12,833,042 | 12,618,987 | 0.0% | 1,787,803 | 8,958 | 119.8 |
| 4 | Slowdown | planner | 12,427,071 | 12,959,367 | 12,819,030 | 0.0% | 838,649 | 9,067 | 788.1 |
| 4 | Slowdown | ppo0 | 12,275,356 | 12,833,042 | 12,618,987 | 0.0% | 1,787,803 | 8,958 | 198.6 |
| 4 | Slowdown | ppo1 | 12,275,356 | 12,833,042 | 12,618,987 | 0.0% | 1,787,803 | 8,958 | 217.7 |
| 4 | Slowdown | ppo2 | 12,255,734 | 12,828,053 | 12,641,270 | 0.0% | 479,478 | 8,971 | 328.0 |
| 6 | Normal | rule | 17,762,036 | 18,486,478 | 18,357,305 | 1.0% | -866,089 | 13,331 | 188.1 |
| 6 | Normal | planner | 18,525,907 | 19,173,162 | 19,033,189 | 0.0% | 93,178 | 13,632 | 832.7 |
| 6 | Normal | ppo0 | 18,016,827 | 18,775,846 | 18,572,421 | 1.0% | -98,341 | 13,515 | 364.3 |
| 6 | Normal | ppo1 | 18,035,649 | 18,853,674 | 18,589,082 | 1.0% | -244,705 | 13,539 | 557.0 |
| 6 | Normal | ppo2 | 17,762,036 | 18,486,478 | 18,357,305 | 1.0% | -866,089 | 13,331 | 259.6 |
| 6 | Slowdown | rule | 16,819,362 | 17,463,007 | 17,211,647 | 1.0% | -8,108,312 | 13,142 | 195.6 |
| 6 | Slowdown | planner | 17,472,183 | 18,052,826 | 17,889,457 | 1.0% | -8,023,044 | 13,363 | 1127.2 |
| 6 | Slowdown | ppo0 | 17,271,396 | 18,009,691 | 17,752,762 | 1.0% | -9,477,682 | 13,392 | 395.5 |
| 6 | Slowdown | ppo1 | 17,210,605 | 17,856,404 | 17,648,306 | 1.0% | -8,872,433 | 13,415 | 402.7 |
| 6 | Slowdown | ppo2 | 16,819,362 | 17,463,007 | 17,211,647 | 1.0% | -8,108,312 | 13,142 | 220.3 |

## Worst five realized profits per policy and cell

| Size | Condition | Policy | Five worst mines, seed and realized profit |
|---:|---|---|---|
| 4 | Normal | rule | 8060 (-3,131,612) · 8030 (-1,809,055) · 8081 (2,097,164) · 8000 (2,878,394) · 8018 (3,092,157) |
| 4 | Normal | planner | 8030 (-2,185,892) · 8060 (-1,078,846) · 8081 (2,884,350) · 8018 (3,276,948) · 8000 (3,601,394) |
| 4 | Normal | ppo0 | 8060 (-3,131,612) · 8030 (-1,809,055) · 8081 (2,097,164) · 8000 (2,878,394) · 8018 (3,092,157) |
| 4 | Normal | ppo1 | 8060 (-3,131,612) · 8030 (-1,809,055) · 8081 (2,097,164) · 8000 (2,878,394) · 8018 (3,092,157) |
| 4 | Normal | ppo2 | 8060 (-3,010,829) · 8030 (-1,911,093) · 8081 (2,082,536) · 8018 (2,560,133) · 8000 (3,542,187) |
| 4 | Slowdown | rule | 8107 (1,787,803) · 8173 (1,988,647) · 8126 (4,409,951) · 8103 (4,751,983) · 8105 (5,615,816) |
| 4 | Slowdown | planner | 8173 (838,649) · 8107 (1,765,885) · 8103 (2,523,400) · 8141 (3,344,504) · 8126 (3,543,094) |
| 4 | Slowdown | ppo0 | 8107 (1,787,803) · 8173 (1,988,647) · 8126 (4,409,951) · 8103 (4,751,983) · 8105 (5,615,816) |
| 4 | Slowdown | ppo1 | 8107 (1,787,803) · 8173 (1,988,647) · 8126 (4,409,951) · 8103 (4,751,983) · 8105 (5,615,816) |
| 4 | Slowdown | ppo2 | 8173 (479,478) · 8107 (1,809,714) · 8103 (2,052,064) · 8126 (3,049,914) · 8105 (5,152,799) |
| 6 | Normal | rule | 8235 (-866,089) · 8255 (2,386,181) · 8245 (2,797,084) · 8250 (4,365,757) · 8216 (9,917,420) |
| 6 | Normal | planner | 8235 (93,178) · 8255 (3,010,736) · 8245 (3,020,087) · 8250 (9,011,136) · 8228 (10,196,823) |
| 6 | Normal | ppo0 | 8235 (-98,341) · 8245 (2,878,037) · 8255 (2,890,451) · 8250 (5,204,979) · 8228 (10,555,276) |
| 6 | Normal | ppo1 | 8235 (-244,705) · 8255 (2,393,953) · 8245 (2,703,471) · 8250 (5,094,570) · 8216 (9,917,420) |
| 6 | Normal | ppo2 | 8235 (-866,089) · 8255 (2,386,181) · 8245 (2,797,084) · 8250 (4,365,757) · 8216 (9,917,420) |
| 6 | Slowdown | rule | 8363 (-8,108,312) · 8333 (6,355,095) · 8380 (7,945,408) · 8342 (9,116,922) · 8358 (9,308,547) |
| 6 | Slowdown | planner | 8363 (-8,023,044) · 8380 (8,483,099) · 8333 (8,523,995) · 8342 (9,318,128) · 8358 (10,255,312) |
| 6 | Slowdown | ppo0 | 8363 (-9,477,682) · 8333 (5,273,794) · 8380 (7,902,362) · 8313 (8,832,017) · 8360 (9,883,581) |
| 6 | Slowdown | ppo1 | 8363 (-8,872,433) · 8333 (6,593,053) · 8380 (8,384,739) · 8342 (8,534,522) · 8358 (8,825,922) |
| 6 | Slowdown | ppo2 | 8363 (-8,108,312) · 8333 (6,355,095) · 8380 (7,945,408) · 8342 (9,116,922) · 8358 (9,308,547) |

## Worst five paired differences per cell

| Size | Condition | Seed | Mine | Deployed profit | Tuned rule profit | Difference |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Normal | 0 | 8000 | 2,878,394 | 2,878,394 | +0 |
| 4 | Normal | 0 | 8001 | 15,151,971 | 15,151,971 | +0 |
| 4 | Normal | 0 | 8002 | 13,772,012 | 13,772,012 | +0 |
| 4 | Normal | 0 | 8003 | 12,998,270 | 12,998,270 | +0 |
| 4 | Normal | 0 | 8004 | 6,583,776 | 6,583,776 | +0 |
| 4 | Normal | 1 | 8000 | 2,878,394 | 2,878,394 | +0 |
| 4 | Normal | 1 | 8001 | 15,151,971 | 15,151,971 | +0 |
| 4 | Normal | 1 | 8002 | 13,772,012 | 13,772,012 | +0 |
| 4 | Normal | 1 | 8003 | 12,998,270 | 12,998,270 | +0 |
| 4 | Normal | 1 | 8004 | 6,583,776 | 6,583,776 | +0 |
| 4 | Normal | 2 | 8020 | 10,352,749 | 12,662,453 | -2,309,703 |
| 4 | Normal | 2 | 8052 | 13,282,851 | 15,366,628 | -2,083,777 |
| 4 | Normal | 2 | 8096 | 6,801,004 | 8,866,200 | -2,065,196 |
| 4 | Normal | 2 | 8055 | 10,438,360 | 12,394,263 | -1,955,903 |
| 4 | Normal | 2 | 8048 | 7,311,028 | 9,054,047 | -1,743,019 |
| 4 | Slowdown | 0 | 8100 | 15,534,129 | 15,534,129 | +0 |
| 4 | Slowdown | 0 | 8101 | 11,397,875 | 11,397,875 | +0 |
| 4 | Slowdown | 0 | 8102 | 14,549,194 | 14,549,194 | +0 |
| 4 | Slowdown | 0 | 8103 | 4,751,983 | 4,751,983 | +0 |
| 4 | Slowdown | 0 | 8104 | 8,483,358 | 8,483,358 | +0 |
| 4 | Slowdown | 1 | 8100 | 15,534,129 | 15,534,129 | +0 |
| 4 | Slowdown | 1 | 8101 | 11,397,875 | 11,397,875 | +0 |
| 4 | Slowdown | 1 | 8102 | 14,549,194 | 14,549,194 | +0 |
| 4 | Slowdown | 1 | 8103 | 4,751,983 | 4,751,983 | +0 |
| 4 | Slowdown | 1 | 8104 | 8,483,358 | 8,483,358 | +0 |
| 4 | Slowdown | 2 | 8103 | 2,052,064 | 4,751,983 | -2,699,919 |
| 4 | Slowdown | 2 | 8140 | 8,496,196 | 11,136,118 | -2,639,922 |
| 4 | Slowdown | 2 | 8100 | 13,502,411 | 15,534,129 | -2,031,718 |
| 4 | Slowdown | 2 | 8109 | 12,726,568 | 14,579,308 | -1,852,740 |
| 4 | Slowdown | 2 | 8173 | 479,478 | 1,988,647 | -1,509,169 |
| 6 | Normal | 0 | 8284 | 12,787,618 | 15,030,384 | -2,242,765 |
| 6 | Normal | 0 | 8209 | 23,383,534 | 25,000,349 | -1,616,816 |
| 6 | Normal | 0 | 8253 | 15,261,439 | 16,671,295 | -1,409,857 |
| 6 | Normal | 0 | 8244 | 17,221,236 | 18,470,984 | -1,249,748 |
| 6 | Normal | 0 | 8276 | 17,474,388 | 18,722,620 | -1,248,232 |
| 6 | Normal | 1 | 8260 | 14,183,993 | 16,809,830 | -2,625,837 |
| 6 | Normal | 1 | 8244 | 17,172,644 | 18,470,984 | -1,298,340 |
| 6 | Normal | 1 | 8276 | 17,474,388 | 18,722,620 | -1,248,232 |
| 6 | Normal | 1 | 8206 | 15,619,733 | 16,464,392 | -844,659 |
| 6 | Normal | 1 | 8220 | 17,505,209 | 18,257,024 | -751,815 |
| 6 | Normal | 2 | 8200 | 17,643,877 | 17,643,877 | +0 |
| 6 | Normal | 2 | 8201 | 17,021,228 | 17,021,228 | +0 |
| 6 | Normal | 2 | 8202 | 22,653,127 | 22,653,127 | +0 |
| 6 | Normal | 2 | 8203 | 18,124,984 | 18,124,984 | +0 |
| 6 | Normal | 2 | 8204 | 20,858,884 | 20,858,884 | +0 |
| 6 | Slowdown | 0 | 8373 | 12,979,450 | 15,243,245 | -2,263,795 |
| 6 | Slowdown | 0 | 8351 | 19,023,456 | 20,762,395 | -1,738,939 |
| 6 | Slowdown | 0 | 8357 | 12,781,071 | 14,156,022 | -1,374,951 |
| 6 | Slowdown | 0 | 8363 | -9,477,682 | -8,108,312 | -1,369,370 |
| 6 | Slowdown | 0 | 8393 | 20,858,915 | 22,052,119 | -1,193,204 |
| 6 | Slowdown | 1 | 8369 | 14,980,784 | 18,197,706 | -3,216,923 |
| 6 | Slowdown | 1 | 8374 | 12,523,716 | 14,516,477 | -1,992,761 |
| 6 | Slowdown | 1 | 8318 | 20,158,756 | 21,962,837 | -1,804,081 |
| 6 | Slowdown | 1 | 8322 | 20,241,741 | 21,849,741 | -1,608,000 |
| 6 | Slowdown | 1 | 8398 | 17,655,991 | 19,140,295 | -1,484,304 |
| 6 | Slowdown | 2 | 8300 | 15,967,364 | 15,967,364 | +0 |
| 6 | Slowdown | 2 | 8301 | 18,458,565 | 18,458,565 | +0 |
| 6 | Slowdown | 2 | 8302 | 14,412,524 | 14,412,524 | +0 |
| 6 | Slowdown | 2 | 8303 | 17,965,851 | 17,965,851 | +0 |
| 6 | Slowdown | 2 | 8304 | 18,317,017 | 18,317,017 | +0 |

## Illustrative annual business values

These synthetic illustrations use 6,000 operating hours/year and 1 illustrative currency units per simulator currency unit. Edit the JSON assumptions and rerun the report generator to recalculate the table. [Editable assumptions](business_assumptions.json) · [Business data CSV](business_value.csv)

| Size | Condition | Policy | Measured change t/h | Measured profit change per 50 h | Illustrative change t/year | Illustrative change currency/year |
|---:|---|---|---:|---:|---:|---:|
| 4 | Normal | rule | +0.0 | +0 | +0 | +0 |
| 4 | Normal | planner | +160.3 | +340,915 | +961,901 | +40,909,822 |
| 4 | Normal | ppo0 | +0.0 | +0 | +0 | +0 |
| 4 | Normal | ppo1 | +0.0 | +0 | +0 | +0 |
| 4 | Normal | ppo2 | +25.0 | -96,521 | +149,725 | -11,582,507 |
| 4 | Slowdown | rule | +0.0 | +0 | +0 | +0 |
| 4 | Slowdown | planner | +109.0 | +151,714 | +654,247 | +18,205,703 |
| 4 | Slowdown | ppo0 | +0.0 | +0 | +0 | +0 |
| 4 | Slowdown | ppo1 | +0.0 | +0 | +0 | +0 |
| 4 | Slowdown | ppo2 | +13.3 | -19,622 | +79,851 | -2,354,648 |
| 6 | Normal | rule | +0.0 | +0 | +0 | +0 |
| 6 | Normal | planner | +301.1 | +763,871 | +1,806,369 | +91,664,502 |
| 6 | Normal | ppo0 | +184.4 | +254,790 | +1,106,299 | +30,574,824 |
| 6 | Normal | ppo1 | +208.7 | +273,613 | +1,252,084 | +32,833,572 |
| 6 | Normal | ppo2 | +0.0 | +0 | +0 | +0 |
| 6 | Slowdown | rule | +0.0 | +0 | +0 | +0 |
| 6 | Slowdown | planner | +220.2 | +652,821 | +1,320,965 | +78,338,503 |
| 6 | Slowdown | ppo0 | +249.9 | +452,034 | +1,499,290 | +54,244,123 |
| 6 | Slowdown | ppo1 | +272.8 | +391,243 | +1,636,833 | +46,949,139 |
| 6 | Slowdown | ppo2 | +0.0 | +0 | +0 | +0 |

Regenerate with `python scripts/report_dispatch_rl_fair_test.py`.

[Preregistration and chronology](../../docs/experiments/PREREGISTRATION_RL_FAIR_TEST.md) · [Final paired results](final.json) · [Frozen manifest](manifest.json)
