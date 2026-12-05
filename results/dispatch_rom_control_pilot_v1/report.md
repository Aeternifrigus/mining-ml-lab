# Dispatch ROM control pilot results

**Gate PASS.** Six-shovel mines, 20 paired validation seeds per condition.

Tuning selected inventory settings [0.6, 30] (deposit fraction, reclaim minutes) and planner settings [40, 10] (horizon minutes, reserve minutes).

| Condition | Reference | Paired lift | 95% mean difference interval | Gate condition |
|---|---|---:|---:|---|
| Normal | weighted | +7.53% | [619,292, 2,168,006] | Pass |
| Normal | inventory | +7.35% | [606,116, 2,122,654] | Pass |
| Slowdown | weighted | +5.23% | [126,709, 1,787,361] | Pass |
| Slowdown | inventory | +6.08% | [339,728, 1,898,400] | Pass |

| Condition | Policy | Mean profit | Worst profit | Loss rate | Tonnes/h | ROM deposit t | ROM reclaim t | Wall seconds/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | weighted | 18,304,380 | 8,920,324 | 0% | 14,089 | 4,406 | 3,944 | 0.93 |
| Normal | inventory | 18,335,501 | 8,791,443 | 0% | 14,104 | 7,984 | 6,553 | 1.05 |
| Normal | planner | 19,683,053 | 11,200,212 | 0% | 14,069 | 3,769 | 3,548 | 1.45 |
| Slowdown | weighted | 18,651,923 | 9,905,122 | 0% | 13,940 | 6,004 | 4,266 | 0.91 |
| Slowdown | inventory | 18,502,435 | 9,789,309 | 0% | 13,871 | 12,123 | 8,510 | 0.94 |
| Slowdown | planner | 19,626,934 | 12,821,617 | 0% | 13,777 | 17,425 | 16,120 | 1.34 |

Episode wall times include world generation and concurrent worker execution.
The slowdown is synthetic and the pilot covers one mine size.
ROM mass and reclaim cost reconciled in every tuning and validation episode.

[Pilot protocol](../../docs/experiments/DISPATCH_ROM_CONTROL_PILOT.md) · [Tuning records](tuning.json) · [Validation records](validation.json)
