# Moderate 3 tail calibration v1 results

Profit and differences are in millions of simulator currency units.

The validation gate **passed**. The tuned rule's paired mean profit above idle was 3.052469 with a 95% interval of [2.432908, 3.679865]. It lost to idle on 5.0% of validation mines. The validation-selected constant draw was 0.35.

The per-step reclaim oracle averaged 0.083593 above the tuned rule with a paired 95% interval of [0.025503, 0.149356]. The median paired difference was 0.006349 with an interval of [-0.000914, 0.027660]. Its episode profit was below the tuned rule on 37.5% of mines. The oracle exhausts the preregistered one-pile grid each shift and maximizes exact immediate simulator profit.

## Final test, seeds 700 to 779

| Policy | Mean | Median | 10% trimmed mean | Worst seed | Worst profit | Loss rate |
|---|---:|---:|---:|---:|---:|---:|
| CMA-tuned rule | 3.261468 | 3.050861 | 3.180732 | 710 | -0.227055 | 1.25% |
| Constant draw 0.35 | 3.261126 | 3.038457 | 3.180747 | 710 | -0.227442 | 1.25% |
| Idle | 0.000000 | 0.000000 | 0.000000 | 700 | 0.000000 | 0.0% |
| PPO seed 0 | 3.261394 | 3.050901 | 3.180677 | 710 | -0.227163 | 1.25% |
| PPO seed 1 | 3.261409 | 3.051046 | 3.180670 | 710 | -0.226824 | 1.25% |
| PPO seed 2 | 3.261264 | 3.051098 | 3.180686 | 710 | -0.226998 | 1.25% |

| PPO seed | Reference | Paired mean | 95% mean interval | Paired median | 95% median interval | Below reference |
|---|---|---:|---:|---:|---:|---:|
| 0 | CMA-tuned rule | -0.000074 | [-0.000200, 0.000030] | 0.000033 | [-0.000013, 0.000087] | 42.5% |
| 0 | Constant draw 0.35 | 0.000268 | [-0.002932, 0.003352] | 0.001947 | [-0.001546, 0.003266] | 43.8% |
| 0 | Idle | 3.261394 | [2.908725, 3.623754] | 3.050901 | [2.587309, 3.531995] | 1.25% |
| 1 | CMA-tuned rule | -0.000059 | [-0.000207, 0.000062] | 0.000022 | [-0.000001, 0.000041] | 40.0% |
| 1 | Constant draw 0.35 | 0.000282 | [-0.002925, 0.003377] | 0.001777 | [-0.001615, 0.003390] | 42.5% |
| 1 | Idle | 3.261409 | [2.908792, 3.623792] | 3.051046 | [2.587347, 3.532050] | 1.25% |
| 2 | CMA-tuned rule | -0.000205 | [-0.000673, 0.000117] | 0.000075 | [0.000005, 0.000149] | 37.5% |
| 2 | Constant draw 0.35 | 0.000137 | [-0.003098, 0.003262] | 0.001827 | [-0.001600, 0.003522] | 42.5% |
| 2 | Idle | 3.261264 | [2.908495, 3.623789] | 3.051098 | [2.587441, 3.532458] | 1.25% |

**Final result: FAIL.** 0 of 3 PPO seeds passed all four interval tests.

- Seed 0 trained for 1,000,000 shifts. Validation selected update 40.
- Seed 1 trained for 1,000,000 shifts. Validation selected update 10.
- Seed 2 trained for 1,000,000 shifts. Validation selected update 50.

[Full final data](moderate3_tail_v1_final.json)

[Validation data](moderate3_tail_v1_validation.json) · [Headroom data](moderate3_tail_v1_headroom.json) · [Run log](moderate3_tail_v1_run.log)

## Reproduction

The run used Python 3.14.9, NumPy 2.5.5, SciPy 1.18.1, Torch 2.15.0 and CMA 4.6.0. In a separate checkout with a fresh results directory, run `python scripts/moderate3_tail_experiment.py --workers 8`. The final test guard rejects a second invocation against a results directory in which final seeds have been opened.
