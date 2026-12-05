# Dispatch V2 ROM plausibility

Ran the frozen nearest-truck and ROM routing heuristic on 20 fresh tuning mines per size, in order 2, 4, 6, 1. This was an operational check. The observations do not establish which part of the layout change produced the differences because V2 uses different mine seeds and changes both direct receiving and ROM handling.

| Shovels | Nominal / completed cycle, min | Truck / shovel utilisation | Queue per shovel | Total dump queue | Crusher starvation | Processed t/h | ROM reclaimed per 50 h mine | Mines with a failure outage >6 h |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 24.2 / 40.8 | 85.2% / 47.8% | 0.32 | 0.15 | 43.3% | 3,207 | 3,733 t | 6/20 |
| 4 | 24.9 / 46.3 | 89.1% / 42.9% | 0.20 | 0.05 | 45.5% | 5,700 | 7,119 t | 11/20 |
| 6 | 24.9 / 47.1 | 90.1% / 42.4% | 0.16 | 0.30 | 39.0% | 8,450 | 13,246 t | 16/20 |
| 1 | 26.3 / 31.5 | 83.5% / 60.8% | 0.41 | 0.07 | 57.7% | 2,117 | 1,365 t | 2/20 |

At six shovels, the average dump queue fell from 4.46 in V1 to 0.30 in V2, and processed output increased from 6,789 to 8,450 t/h across the respective samples. Starvation fell from 50.0% to 39.0%. The six-shovel heuristic reclaimed about 3.1% of the processed tonnage from ROM and incurred about 33.1k in average rehandling costs per 50-hour mine. A same-world comparison with the ROM actions disabled would be needed to isolate their value.

The revised receiving layout alleviates the original queue, and supply to the crusher remains intermittent. Every simulated size still exceeds the 19.2% empty-hopper figure from a separate published mine study. Different capacity utilisation, feed schedules and time accounting limit that comparison. At one shovel, the inherited 5,000 t/h crusher floor remains materially above mean loaded supply of 2,140 t/h even before blending and dump delays. The results are preserved for review before any gate. [Vista Gold technical report](https://www.sec.gov/Archives/edgar/data/783324/000078332423000006/vgz-20211231xex96d1.htm)

The long-outage column counts failures that started in the episode and had repair durations greater than six hours. Those durations also exceeded six hours within the observation window in 5, 8, 14 and 2 mines respectively. The worst five mines at each size and every recorded outcome are retained.

No opponents were tuned, no ceiling or gate ran, and no PPO or final evaluation was run. V1 and V2 final seeds remain unopened.

[ROM preregistration](../../../docs/experiments/PREREGISTRATION_DISPATCH_V2_ROM.md) · [V1 plausibility](../../dispatch_v1/plausibility/report.md) · [Summary](plausibility_summary.csv) · [Per-mine results](plausibility_by_mine.csv) · [Worst five](worst_five_by_size.csv) · [Checkpoint](plausibility_checkpoint.json)
