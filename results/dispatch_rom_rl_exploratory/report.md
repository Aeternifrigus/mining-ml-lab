# Post-closure exploratory ROM routing PPO

The Dispatch planner gate failed in d0f8301 and Dispatch was closed. This exploratory attempt used normal conditions only at four and six shovels. All six PPO runs started at the weighted rule with zero deterministic residual and learned from simulator returns. Checkpoint selection used fresh validation mines only.

## Frozen selection

| Shovels | Training seed | Routing steps | Selected update | Validation mean profit | Best rule |
|---:|---:|---:|---:|---:|---|
| 4 | 0 | 1,034,104 | 0 | 12,714,425 | rule [30, 5] |
| 4 | 1 | 1,007,654 | 0 | 12,714,425 | rule [30, 5] |
| 4 | 2 | 1,010,182 | 0 | 12,714,425 | rule [30, 5] |
| 6 | 0 | 1,015,044 | 0 | 19,155,587 | rule [30, 5] |
| 6 | 1 | 1,009,326 | 0 | 19,155,587 | rule [30, 5] |
| 6 | 2 | 1,015,130 | 0 | 19,155,587 | rule [30, 5] |

Validation selected update zero in all six runs. The frozen PPO policies therefore use the original weighted routing decisions.

## Final gate

Each cell uses the same 60 final mines at its size. Percentages are paired per-mine profit lifts versus the best rule selected on tuning. Brackets show 95% bootstrap intervals.

| Shovels | Training seed | Relative mean | Relative median | Mines lost | Lower mean bound vs idle | Result | Failed checks |
|---:|---:|---:|---:|---:|---:|---|---|
| 4 | 0 | Undefined | Undefined | 65.0% | +10,109,674 | FAIL | positive rule profit on every mine, mean exceeds 2%, positive mean lower bound, median exceeds 2%, positive median lower bound |
| | Nonpositive rule mines | [{'size': 4, 'seed': 7628, 'profit': -1383977.5032475055}] | | | | | |
| 4 | 1 | Undefined | Undefined | 65.0% | +10,109,674 | FAIL | positive rule profit on every mine, mean exceeds 2%, positive mean lower bound, median exceeds 2%, positive median lower bound |
| | Nonpositive rule mines | [{'size': 4, 'seed': 7628, 'profit': -1383977.5032475055}] | | | | | |
| 4 | 2 | Undefined | Undefined | 65.0% | +10,109,674 | FAIL | positive rule profit on every mine, mean exceeds 2%, positive mean lower bound, median exceeds 2%, positive median lower bound |
| | Nonpositive rule mines | [{'size': 4, 'seed': 7628, 'profit': -1383977.5032475055}] | | | | | |
| 6 | 0 | Undefined | Undefined | 48.3% | +16,149,063 | FAIL | positive rule profit on every mine, mean exceeds 2%, positive mean lower bound, median exceeds 2%, positive median lower bound |
| | Nonpositive rule mines | [{'size': 6, 'seed': 7628, 'profit': -1121148.346496816}] | | | | | |
| 6 | 1 | Undefined | Undefined | 48.3% | +16,149,063 | FAIL | positive rule profit on every mine, mean exceeds 2%, positive mean lower bound, median exceeds 2%, positive median lower bound |
| | Nonpositive rule mines | [{'size': 6, 'seed': 7628, 'profit': -1121148.346496816}] | | | | | |
| 6 | 2 | Undefined | Undefined | 48.3% | +16,149,063 | FAIL | positive rule profit on every mine, mean exceeds 2%, positive mean lower bound, median exceeds 2%, positive median lower bound |
| | Nonpositive rule mines | [{'size': 6, 'seed': 7628, 'profit': -1121148.346496816}] | | | | | |

**4 shovels FAIL.** Passing training seeds: [].

**6 shovels FAIL.** Passing training seeds: [].

### Raw paired profit differences against the tuned rule

The currency results include all final mines, including any nonpositive reference outcomes.

| Shovels | Training seed | Mean difference (95% CI) | Median difference (95% CI) |
|---:|---:|---:|---:|
| 4 | 0 | -587,058 [-939,150, -255,470] | -312,033 [-735,062, -31,919] |
| 4 | 1 | -587,058 [-939,150, -255,470] | -312,033 [-735,062, -31,919] |
| 4 | 2 | -587,058 [-939,150, -255,470] | -312,033 [-735,062, -31,919] |
| 6 | 0 | -236,426 [-687,117, +165,217] | +73,156 [-360,201, +297,864] |
| 6 | 1 | -236,426 [-687,117, +165,217] | +73,156 [-360,201, +297,864] |
| 6 | 2 | -236,426 [-687,117, +165,217] | +73,156 [-360,201, +297,864] |

## Final profit and routing latency

Decision timings include feature extraction and public state copying. Times are weighted by calls and reflect concurrent episode execution.

| Shovels | Policy | Mean profit | Worst profit | Mean routing µs | Ratio to planner |
|---:|---|---:|---:|---:|---:|
| 4 | idle | 0 | 0 | n/a | n/a |
| 4 | weighted | 11,103,072 | -1,193,955 | 99.2 | 0.17× |
| 4 | best_rule | 11,690,130 | -1,383,978 | 112.4 | 0.19× |
| 4 | planner | 12,003,772 | -880,364 | 594.3 | 1.00× |
| 4 | rl0 | 11,103,072 | -1,193,955 | 223.2 | 0.38× |
| 4 | rl1 | 11,103,072 | -1,193,955 | 177.5 | 0.30× |
| 4 | rl2 | 11,103,072 | -1,193,955 | 191.5 | 0.32× |
| 6 | idle | 0 | 0 | n/a | n/a |
| 6 | weighted | 17,396,689 | -1,481,299 | 133.0 | 0.17× |
| 6 | best_rule | 17,633,115 | -1,121,148 | 154.2 | 0.20× |
| 6 | planner | 18,368,532 | -441,479 | 778.0 | 1.00× |
| 6 | rl0 | 17,396,689 | -1,481,299 | 241.5 | 0.31× |
| 6 | rl1 | 17,396,689 | -1,481,299 | 225.8 | 0.29× |
| 6 | rl2 | 17,396,689 | -1,481,299 | 215.5 | 0.28× |

## Worst five paired differences per seed

| Shovels | Training seed | Mine | PPO profit | Best rule profit | Difference |
|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 7610 | 6,461,337 | 11,066,412 | -4,605,075 |
| 4 | 0 | 7639 | 7,315,578 | 11,679,559 | -4,363,980 |
| 4 | 0 | 7640 | 9,580,848 | 13,542,550 | -3,961,702 |
| 4 | 0 | 7608 | 6,676,295 | 10,405,105 | -3,728,810 |
| 4 | 0 | 7642 | 7,738,869 | 10,176,118 | -2,437,249 |
| 4 | 1 | 7610 | 6,461,337 | 11,066,412 | -4,605,075 |
| 4 | 1 | 7639 | 7,315,578 | 11,679,559 | -4,363,980 |
| 4 | 1 | 7640 | 9,580,848 | 13,542,550 | -3,961,702 |
| 4 | 1 | 7608 | 6,676,295 | 10,405,105 | -3,728,810 |
| 4 | 1 | 7642 | 7,738,869 | 10,176,118 | -2,437,249 |
| 4 | 2 | 7610 | 6,461,337 | 11,066,412 | -4,605,075 |
| 4 | 2 | 7639 | 7,315,578 | 11,679,559 | -4,363,980 |
| 4 | 2 | 7640 | 9,580,848 | 13,542,550 | -3,961,702 |
| 4 | 2 | 7608 | 6,676,295 | 10,405,105 | -3,728,810 |
| 4 | 2 | 7642 | 7,738,869 | 10,176,118 | -2,437,249 |
| 6 | 0 | 7608 | 9,117,595 | 16,824,807 | -7,707,212 |
| 6 | 0 | 7642 | 9,075,864 | 13,211,119 | -4,135,255 |
| 6 | 0 | 7620 | 9,347,519 | 13,128,150 | -3,780,630 |
| 6 | 0 | 7615 | 16,784,052 | 19,693,015 | -2,908,962 |
| 6 | 0 | 7610 | 16,222,580 | 18,650,078 | -2,427,498 |
| 6 | 1 | 7608 | 9,117,595 | 16,824,807 | -7,707,212 |
| 6 | 1 | 7642 | 9,075,864 | 13,211,119 | -4,135,255 |
| 6 | 1 | 7620 | 9,347,519 | 13,128,150 | -3,780,630 |
| 6 | 1 | 7615 | 16,784,052 | 19,693,015 | -2,908,962 |
| 6 | 1 | 7610 | 16,222,580 | 18,650,078 | -2,427,498 |
| 6 | 2 | 7608 | 9,117,595 | 16,824,807 | -7,707,212 |
| 6 | 2 | 7642 | 9,075,864 | 13,211,119 | -4,135,255 |
| 6 | 2 | 7620 | 9,347,519 | 13,128,150 | -3,780,630 |
| 6 | 2 | 7615 | 16,784,052 | 19,693,015 | -2,908,962 |
| 6 | 2 | 7610 | 16,222,580 | 18,650,078 | -2,427,498 |

[Preregistration](../../docs/experiments/PREREGISTRATION_ROM_RL_EXPLORATORY.md) · [Final paired results](final.json) · [Frozen manifest](manifest.json) · [Tuning](tuning.json)
