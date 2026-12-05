# Drift V1 Route 1 qualification

**Gate: FAIL.** Horizon 8 was chosen on 100 tuning mines. The planner matched or beat adaptive within 0.01 simulator currency units on all 40 validation mines. One comparison was negative before applying that numerical tolerance.

| Comparison | Gain | 95% paired interval | Relative to adaptive |
|---|---:|---:|---:|
| Mean | 75,158.79 | [52,506.52, 100,269.58] | 2.84% |
| Median | 45,933.87 | [26,574.42, 74,031.78] | 1.97% |

Both intervals excluded zero. Neither point estimate cleared 5%. Route 1 did not train PPO or open seeds 1200 to 1279.

The planner evaluates exact simulator steps with privileged regime information. It ranks local actions over the selected horizon and accepts a change only when its fully simulated continuation improves whole-episode profit. Thus the bound is relative to the incumbent policy and the searched actions.

The run was restarted after a performance-only change to state cloning and mining-plan caching. It retained the completed horizon-4 sweep. The optimized implementation reproduced the stored actions' resulting profits and accepted-change counts on four tuning mines checked against the original implementation. The interruption log is retained.

[Preregistration](../../../docs/experiments/PREREGISTRATION_DRIFT_ROUTE1.md) · [Validation data](validation.json) · [Run log](run.log)
