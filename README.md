# mine-stockpile-ml

## Where does learning help in open-pit planning?

This project tests where machine learning adds value in open-pit mine planning, using synthetic mines and conventional baselines. It covers grade estimation and adaptive rules, learned congestion forecasting, and reinforcement learning for specific decisions such as drilling for geological information.

The later confirmatory studies compare against tuned conventional policies on fresh mine seeds with gates registered before evaluation. Earlier exploratory studies are also retained and labeled in the chronology below. All data are simulator-generated, not real mine records.

Author: Aeternifrigus. Plain-language background documents are in [`docs/`](docs).

## Key findings

- **Adaptive rule (Drift V1):** It raised validation mean profit by 2.11% over the static rule. This was a validation result, not a final test, and the overall information gate failed.
- **Learned congestion forecaster:** Queue-wait MAE fell 76% and route-arrival MAE fell 78% against deterministic projections. Replacing projections did not improve routing profits.
- **RL for drilling:** All three PPO seeds passed the registered gate against the tuned thresholded drilling rule on 200 fresh final mines. Their mean lifts were 2.88% to 4.38%, and median lifts were 5.34% to 5.50%. The simple no-drill policy was a near tie: one PPO seed had lower mean profit, and none established a 2% advantage over no-drill.

## Case study: learning when to drill

RL has a bounded operational role in this study. At each shift it chooses whether to drill for geological information and, if so, which face to sample. A frozen conventional policy continues to handle digging, stockpile assignment, and reclaim. The study was selected after earlier dispatch and PPO gates failed, and was registered as a separate exploratory test. The complete chronology and protocol remain in the history table below and in the [preregistration](PREREGISTRATION_ADAPTIVE_DRILLING_RL.md).

The model trained only on synthetic simulator episodes. It used 200 tuning mines, 200 validation mines for checkpoint selection, and 200 fresh final mines opened once. Three PPO seeds completed 300 updates each. Against the tuning-selected thresholded drilling rule, all three passed the registered gate:

| PPO seed | Mean lift | Median lift | 95% lower bounds, mean and median | Final mines lost |
|---:|---:|---:|---:|---:|
| 12026 | +3.77% | +5.50% | +1.34%, +2.24% | 7.0% |
| 12027 | +4.38% | +5.50% | +1.92%, +1.90% | 7.5% |
| 12028 | +2.88% | +5.34% | +0.57%, +1.35% | 14.0% |

The scope matters: a simple no-drill policy was nearly tied with the learned policy and had higher mean profit than one PPO seed. This supports a narrow win over the selected drilling rule, not a general claim that RL beats every baseline. The [full report](results/adaptive_drilling_rl/report.md) includes paired comparisons, losses, worst mines, and reference-policy results. All data are synthetic, not real mine records.

## Research history and case studies

The historical [RL Hero claim](RL_HERO_RESULTS.md) is withdrawn. The table keeps prior opportunities, failed gates, and held-out results visible. See the [Phase 5 chronology](PREREGISTRATION_RL_FAIR_TEST.md) and [adaptive drilling preregistration](PREREGISTRATION_ADAPTIVE_DRILLING_RL.md).

| World or attempt | Opponent | Gate or comparison | Result | Lesson |
|---|---|---|---|---|
| Stockpile V1 | Blend-aware rule | Held-out profit | Small low-uncertainty PPO gain and ties at higher uncertainty | The comparison used a rule designed after early results. |
| Stockpile V2 | Tuned rule | Preregistered PPO criteria | Failed all criteria | Hidden hardness and nonlinear processing were insufficient for PPO to beat the tuned rule. |
| Stockpile V3 | Per-parameter rules | Parameter information opportunity | Failed, −0.2% | Knowing the hidden parameters yielded little value in that setting. |
| Stockpile V4 | Tuned drilling and no-drilling rules | Information gates and final RL criteria | Opportunity gates passed, final criteria failed | Information was valuable, and the drilling rule was weak at low uncertainty. |
| Stockpile V5 | Frozen rules | Validation of learned grade correction | Selected zero correction | Better prediction error did not yield higher simulated profit. |
| Stockpile V5b | Corrected Bayesian rule | Held-out PPO uplift | Intervals included zero | Correcting the baseline recovered most of the available gain. |
| Multi-spec Moderate 3 original comparison | Untuned stockpile rule | Exploratory curriculum claim | RL Hero claim withdrawn | A weak reference inflated apparent headroom. |
| Moderate 3 checkpoint audit | Retuned rule, constant draw, idle | Paired profit | +0.361M versus retuned rule, failed constant-draw and idle checks | Multiple credible references changed the result. |
| Moderate 3 bounded costs | Transferred tuned rule versus idle | Loss size and per-mine idle | Loss size passed, idle gate failed | Bounding penalties still left negative mines. |
| Moderate 3 tail calibration | Tuned rule and constant draw | Validation and final RL | Validation passed, 0 of 3 final seeds passed | Small oracle gains offered little material margin. |
| Drift V1 oracle | Static rule | Relative mean and median | Failed, −33.45% and −33.54% | The oracle policy underperformed the baseline. |
| Drift V1 regime-informed amendment | Static rule | Relative mean and median | Failed, +2.65% and +1.85% | Extra regime information yielded limited profit. |
| Drift V1 Route 1 | Adaptive rule | Paired 5% opportunity | Failed, +2.84% mean and +1.97% median | Positive intervals alone left the gain below threshold. |
| Drift V2 Route 2 | Adaptive rule | Planner opportunity | Failed, +2.96% mean and +1.53% median | A longer-horizon planner yielded modest gains. |
| Dispatch V1 | Nearest-truck heuristic | Simulator plausibility | Receiving bottleneck identified | One dump slot throttled the crusher. |
| Dispatch V2 ROM | Nearest-truck heuristic | Simulator plausibility | Plausibility only | Extra receiving positions and ROM changed the simulated bottleneck. |
| Dispatch V3 | Nearest-truck heuristic | Simulator plausibility | Service-step defect identified | A five-minute integration step distorted dump service. |
| Dispatch V3.1 | Nearest-truck heuristic | Corrected plausibility | Plausibility only | One-minute events supported separate availability diagnostics. |
| Dispatch V3.2 | Tuned weighted rule | Adaptive opportunity | Failed at all sizes | The observed adaptive gains did not justify old-protocol PPO. |
| Dispatch ROM pilot | Weighted and inventory rules | Six-shovel exploratory opportunity | Passed | The pilot isolated a tractable routing and reclaim question. |
| Dispatch ROM confirmation | Tuning-selected weighted rule | Public planner mean and median | Normal passed, slowdown failed | Public replay matched exactly. Routing explained most of the pilot lift. |
| Dispatch routing V2 | Tuned forecast or weighted rule | Two conditions per size | Every size failed | Stronger forecast rules and slowdown tests narrowed apparent gains. |
| Dispatch exploratory PPO | Best tuned forecast rule | Final relative mean and median | 0 of 3 at each size, with update zero selected throughout | A million routing actions yielded only 19 to 29 updates. |
| [Dispatch Phase 5 fair test](results/dispatch_rl_fair_test/report.md) | Tuned forecast rule and public planner | Final Tier A profit and Tier B lift/latency | Both tiers failed at both sizes | After 300 updates, two six-shovel policies gained on mean in both conditions. Their median gains and decision times fell short of the gates. |
| [Phase 6 six-shovel replication](results/dispatch_phase6/report.md#part-a-six-shovel-replication) | Frozen tuned forecast rule and public planner | Frozen-policy Tier A and Tier B on 200 fresh mines per condition | Both tiers failed | Mean gains remained positive. All medians fell below 2%, and learned routing took 34.6% to 37.9% of planner time. |
| [Phase 6 eight-shovel gate](results/dispatch_phase6/report.md#part-b-eight-shovel-gate) | Tuning-selected forecast rule and weighted rule | Public planner or forecast rule above the 3% mean and median gate in both conditions | Failed. Eight-shovel RL stayed closed. | The planner lost on mean to the selected forecast rule in both conditions. |
| [Learned congestion forecaster, 4 shovels](results/learned_congestion_forecaster/report.md) | Frozen tuned rule | Forecast MAE gate passed; final mean and median lift above 2%, positive intervals, under 40% mines lost | Failed in normal and slowdown | MAE improved substantially, but the forecast-backed routing rule lost on 62.5% and 60.0% of mines. |
| [Learned congestion forecaster, 6 shovels](results/learned_congestion_forecaster/report.md) | Frozen tuned rule | Forecast MAE gate passed; final mean and median lift above 2%, positive intervals, under 40% mines lost | Failed in normal and slowdown | Better ETA predictions did not produce policy lift; the selected rule lost on 75.0% and 70.0% of mines. |
| [Learned congestion forecaster, 8 shovels](results/learned_congestion_forecaster/report.md) | Frozen weighted rule | Forecast MAE gate passed; final mean and median lift above 2%, positive intervals, under 40% mines lost | Failed in normal and slowdown | The forecast-backed routing rule lost on 65.8% and 67.5% of mines, while the planner integration did worse. |
| [Adaptive drilling RL](results/adaptive_drilling_rl/report.md) | Tuning-selected drill rule | More than 2% lift on mean and median, positive 95% lower bounds, under 40% mines lost | Registered gate passed on 3 of 3 PPO seeds against the tuned drill rule | RL learned a selective drilling role, but the no-drill reference was nearly tied or better. The result does not establish a general RL advantage. |

## What the results say (read this first)

* **The PPO agent ties a good hand-built rule; it does not beat it.** Over 100 unseen scenarios per
  uncertainty level, the 500k-step PPO earns +66k per scenario over the blend-aware rule at low grade
  uncertainty (paired s.e. 25k, about 2.6% better) and is statistically tied at medium and high
  uncertainty. A 250k-step PPO is clearly worse than the rule.
* **The rule was written after I saw early results**, so it is not a pre-registered baseline.
* **The rolling MILP is the most robust method, not the most profitable.** On 9 scenarios it never lost
  money (profit 0.15M to 3.2M) while the rules and PPO each lost between 1.7M and 3.3M in their worst draws, but it
  captured only about 28% to 34% of hindsight profit on average.
* **The hindsight "optimum" is best-found, not proven.** Its proven gap is 5% to 33% per scenario.
* **v2 (harder mine, pre-registered test): RL was not shown to be necessary.** With hidden ore hardness and a
  nonlinear plant, all three PPO seeds lost to a rule tuned for 48 seconds on the same simulator, by 10% to
  56% of its profit, and every pre-registered criterion failed. See the v2 section below.
* **v3 (hidden plant parameters): stopped by its own pre-registered gate.** Knowing the parameters was worth -0.2% of
  profit to a tuned rule, so no RL was trained and nothing is claimed. See the v3 section below.
* **v4 (grade-control drilling): the closest attempt, still not shown to be necessary.** PPO ended roughly level
  with the tuned rules at uncertainty 0.5 and 5% to 13% below the drilling rule at 0.8; every pre-registered
  criterion failed. All controllers capture only a small share of the value of information. See the v4 section.
* Everything runs on one pit (MineLib Newman1) with synthetic rain, prices, breakdowns and grade error.

## The problem

Four faces, each a stack of ten segments (about 24,000 t) that must be dug top to bottom, one segment
per face per shift. Material estimated at or above a cutoff grade goes to a stockpile with its true
(hidden until dug) grade, the rest is dumped. The plant reclaims a share of the perfectly mixed pile
each shift and earns money from the metal it processes. The pile is penalised when its grade leaves
the band the plant likes. Rain, fleet breakdowns and a drifting price make each scenario different.
Episodes are 60 shifts (30 days).

Per shift the controller chooses how much to dig at each face and how hard to run the plant
(one of six reclaim shares). It sees estimates, prices, rain forecasts and fleet status, never the
true grades.

## Methods compared

| Method | What it knows | Notes |
|---|---|---|
| `richest_first` | estimates | dig richest ore, strip waste only to reach ore, run plant at the limit |
| `blend_greedy` | estimates plus observed face bias | richest first with a pile-grade ceiling, run plant at the limit |
| `rolling_milp_bias` | estimates, price held constant, rain forecast | MILP over 8 shifts, execute one shift, re-plan |
| `ppo` / `ppo_500k` | the same observation vector (`src/minerl/env.py`) | Stable-Baselines3 PPO, 250k and 500k steps |
| `hindsight` | everything, in advance | MILP over all 60 shifts, 60 s limit, upper bound stored |

The MILP follows the structure of the literature: yes/no completion switches for sequencing
(Caccetta and Hill style), separate tonnes and metal ledgers for the stockpile (Moreno et al. style),
capacities and a grade band. The plant reclaims one of a fixed menu of pile shares, which makes the
product (share x pile content) exactly linearisable. See `src/minerl/milp.py`.

## Results

Seeds: test 0 to 99, PPO training 1000 to 1999, PPO validation 2000 to 2009 (model chosen on validation).

### 100 scenarios per level, raw profit (no MILP, [`results/cheap_summary.md`](results/cheap_summary.md))

| sigma | method | mean profit | s.e. | share with a loss | mean minus blend_greedy (paired s.e.) |
|---|---|---|---|---|---|
| 0.1 | richest_first | 2,031,243 | 74,838 | 0% | -502,201 (44,879) |
| 0.1 | blend_greedy | 2,533,444 | 86,208 | 0% | 0 |
| 0.1 | ppo (250k) | 2,118,434 | 67,458 | 0% | -415,009 (29,586) |
| 0.1 | ppo_500k | 2,599,686 | 90,765 | 0% | +66,242 (24,702) |
| 0.3 | richest_first | 1,620,212 | 160,182 | 21% | -869,314 (102,088) |
| 0.3 | blend_greedy | 2,489,526 | 183,686 | 12% | 0 |
| 0.3 | ppo (250k) | 1,754,120 | 149,339 | 15% | -735,406 (67,946) |
| 0.3 | ppo_500k | 2,484,291 | 184,162 | 12% | -5,235 (52,987) |
| 0.5 | richest_first | 940,635 | 242,350 | 35% | -1,121,942 (149,500) |
| 0.5 | blend_greedy | 2,062,577 | 266,519 | 23% | 0 |
| 0.5 | ppo (250k) | 1,307,693 | 234,777 | 27% | -754,883 (109,020) |
| 0.5 | ppo_500k | 2,051,932 | 254,292 | 25% | -10,645 (100,398) |

### 3 scenarios per level versus the hindsight MILP ([`results/summary.md`](results/summary.md))

Too few scenarios for conclusions, and seeds 0 to 2 happen to include hard draws. Hindsight profit
ranges from 1.2M to 5.5M across them, so percentages swing widely.

| sigma | richest_first | blend_greedy | rolling_milp_bias | ppo (250k) | ppo_500k |
|---|---|---|---|---|---|
| 0.1 | 64.2% | 66.1% | 33.9% | 53.6% | 65.9% |
| 0.3 | 29.5% | -2.0% | 28.9% | -11.6% | -6.8% |
| 0.5 | -28.3% | -71.6% | 27.8% | -106.6% | -82.3% |

Mean percentage of hindsight profit. Standard errors are 5 to 170 points; see the summary file.

![benchmark](results/benchmark.png)

## v2: a harder mine and a pre-registered test of whether RL is needed

v1 was a mine that rules and optimization handle well, so RL had little to add. v2 adds two things
that such methods describe badly, then asks the question properly. [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md)
was committed **before any v2 result existed** (commit `a140ef2`), with the hypotheses, baselines, tuning
budgets, seeds and a decision rule fixed in advance.

**What changed:** (1) hidden ore hardness slows the plant, and the operator sees only the capacity
ratio of the last shift and the share of the pile from each face; (2) recovery follows an S-curve of
feed grade and drops when the plant is run near its limit. The MILP and the rules keep believing in the
linear v1 revenue and nominal capacity. Parameters: `minerl.config.v2_params()`.

**Opponents:** `blend_greedy` (hand rule, untuned); `tuned_rule`, six knobs tuned by CMA-ES on the same
simulator (8,000 episodes, 48 s of compute, more simulator experience than one PPO run uses);
`ppo_s0/s1/s2`, three PPO training seeds with v1's untuned hyperparameters (300k steps each, best
checkpoint chosen on separate validation scenarios). All seeds are reported.

**Test:** 200 unseen scenarios per uncertainty level (seeds 0 to 199, never used for training, tuning
or checkpoint choice). Full output: [`results/v2/summary.md`](results/v2/summary.md).

| sigma | method | mean profit | s.e. | share with a loss | minus tuned_rule |
|---|---|---|---|---|---|
| 0.1 | blend_greedy | 2,116,263 | 63,377 | 0% | -85,846 |
| 0.1 | tuned_rule | 2,202,109 | 62,880 | 0% | +0 |
| 0.1 | ppo_s0 | 1,992,656 | 59,667 | 0% | -209,453 |
| 0.1 | ppo_s1 | 1,937,802 | 54,237 | 0% | -264,307 |
| 0.1 | ppo_s2 | 1,979,095 | 54,692 | 0% | -223,014 |
| 0.3 | blend_greedy | 1,991,728 | 143,077 | 16% | -224,552 |
| 0.3 | tuned_rule | 2,216,280 | 123,532 | 14% | +0 |
| 0.3 | ppo_s0 | 1,760,614 | 136,050 | 22% | -455,666 |
| 0.3 | ppo_s1 | 1,470,206 | 127,572 | 24% | -746,074 |
| 0.3 | ppo_s2 | 1,645,348 | 126,888 | 22% | -570,932 |
| 0.5 | blend_greedy | 1,581,740 | 201,826 | 30% | -635,540 |
| 0.5 | tuned_rule | 2,217,280 | 148,482 | 17% | +0 |
| 0.5 | ppo_s0 | 1,550,357 | 175,583 | 31% | -666,922 |
| 0.5 | ppo_s1 | 968,884 | 188,370 | 35% | -1,248,396 |
| 0.5 | ppo_s2 | 1,324,298 | 187,588 | 31% | -892,982 |

Paired 95% bootstrap intervals for every PPO seed against `tuned_rule` exclude zero at every level.

**Pre-registered decision rule: all three criteria FAIL.** Verdict: *RL not shown to be necessary in this
setting.* The tuned rule is also better than the untuned rule by 4% to 40%, which shows how much a cheap
search over rule parameters buys.

What else the runs show:
* PPO training is unstable: validation profit is noisy and the final checkpoint is often worse than
  the best one (seed 1: 1.46M at 220k steps, 0.86M at the end), and seeds differ by up to 25% in test profit.
* Zeroing the extra observation features at test time changed profit little, so there is no evidence
  that the policies use the plant-feedback and pile-composition signals. This is not a clean ablation,
  since the policies were trained with those features.
* Rolling MILP on the linear model, run in the true v2 simulator (seeds 0 to 14, sigma 0.3 only, slow):

| method (seeds 0-14, sigma 0.3) | mean profit | minus rolling_milp (paired s.e.) |
|---|---|---|
| rolling_milp | 1,412,546 | 0 |
| blend_greedy | 1,056,741 | -355,805 (498,417) |
| ppo_s0 | 1,054,550 | -357,996 (450,483) |
| ppo_s1 | 701,195 | -711,351 (500,415) |
| ppo_s2 | 1,163,652 | -248,894 (406,811) |
| tuned_rule | 1,795,932 | +383,387 (342,625) |

  With 15 scenarios the standard errors are 340k to 500k, so none of these differences from the rolling
  MILP is statistically meaningful. In 3 of the 15 scenarios the rolling MILP earned about nothing
  (it decided not to dig); I did not investigate why, but it fits the earlier suspicion that its 8-shift
  window under-values stripping waste to reach ore.
**How to read this:** it is a negative result for one pit, one tuning effort per method and a modest PPO
budget. It does not show that RL cannot win here. Longer or tuned training, a recurrent policy, or a setting
where hand-written rules are truly hard (many more faces or ore types) might change it. Since the test seeds
above have now been seen, any such follow-up must be a new pre-registered experiment on fresh seeds.
The tuned rule also has no online hardness estimator; one might widen its lead.

## v3: hidden plant parameters, stopped by a pre-registered gate

Goal: a setting where RL is necessary. [`EXPERIMENT_PLAN_V3.md`](EXPERIMENT_PLAN_V3.md) (committed before any
v3 code) draws three hidden plant parameters per episode (where the recovery curve bends, how steep it is,
how much running near capacity costs) that the controller can only infer from noisy feedback, and set a
**gate before any RL**: if rules tuned per parameter bin (as if the parameters were known) are not at
least 5% better than one rule tuned across all bins, adaptation has no value in this design and no RL is run.

**Result: the gate failed.** On 800 fresh scenarios (8 bins x 100) the per-bin rules earned 1,964,969 on average
against 1,969,321 for the single global rule, a gain of -0.2% (95% interval -1.4% to +1.0%). Bin by bin the
gains ranged from -2.8% to +4.1%. So no RL was trained for v3 and no claim of necessity is made.
Output: [`results/v3/headroom.log`](results/v3/headroom.log), `results/v3/headroom.json`.

What this does and does not show:
* With the six-knob rule class, knowing the plant parameters was worth nothing measurable. That is a statement
  about this rule class and this simulator, not a proof that no controller could profit from the information.
  The plan's wording that "no learner can be necessary" was too strong; the accurate reading is that the
  design shows no evidence that adaptation matters.
* Why the parameters matter so little for profit is untested. A plausible reason is that profit is driven
  mostly by which ore exists and when it can be reached, which hidden plant parameters do not change.
* The `AdaptiveRule` and the 8-shift feedback observation (`minerl.config.v3_params()`) are implemented and tested
  but were not used in an experiment.

## v4: grade-control drilling, a pre-registered test

[`EXPERIMENT_PLAN_V4.md`](EXPERIMENT_PLAN_V4.md) was committed before any v4 code (commit `f94b1f4`).

**Setting:** v1 mine and economics, but grade error is now spatially correlated (face-shared part 0.3, AR(1) along
the face with rho 0.7) at uncertainty 0.5 (base) and 0.8 (high). Each shift the controller may drill one segment
(the first undrilled or undug segment of a chosen face) for 8,000 money units, which reveals its exact grade
and routes it to the pile or the dump on that true grade. Digging also reveals a segment.

**Opponents:** `no_drill_rule` (nine knobs, drilling off), `drill_rule` (eleven knobs, drilling on), both tuned with
CMA-ES on 12,000 episodes; `ppo_s0/s1/s2` (500k steps each, three seeds, all reported). `info_oracle_rule` is a
reference only: the same rule in a world where every grade is known for free.

**Gates before any RL (100 scenarios, uncertainty 0.5):**
* A (information matters): the reference earned 22.9% more than `no_drill_rule` (needed 8%): **pass**.
* B (rules not saturating the value of information): `drill_rule` captured -14.4% of the gap (needed below 85%):
  **pass, but only because the tuned drilling rule earned less than the same rule without drilling**
  (2,768,425 against 2,862,770). That makes the non-RL drilling baseline weak at this level, and
  the pre-registered comparison against it is correspondingly easier for RL than it looks.

**Test (seeds 70000 to 70199 at each level), full output in [`results/v4/summary.md`](results/v4/summary.md):**

| sigma | method | mean profit | s.e. | share with a loss | segments drilled per episode |
|---|---|---|---|---|---|
| 0.5 | no_drill_rule | 2,995,562 | 145,871 | 6% | 0.0 |
| 0.5 | drill_rule | 2,831,334 | 129,903 | 6% | 17.5 |
| 0.5 | ppo_s0 | 3,071,617 | 138,641 | 4% | 22.3 |
| 0.5 | ppo_s1 | 2,863,608 | 142,421 | 6% | 22.3 |
| 0.5 | ppo_s2 | 2,877,709 | 141,354 | 6% | 24.1 |
| 0.5 | info_oracle_rule | 3,633,341 | 137,693 | 2% | 0.0 |
| 0.8 | no_drill_rule | 2,992,600 | 213,938 | 16% | 0.0 |
| 0.8 | drill_rule | 3,481,426 | 201,448 | 6% | 16.9 |
| 0.8 | ppo_s0 | 3,308,271 | 196,738 | 9% | 21.0 |
| 0.8 | ppo_s1 | 3,023,039 | 176,701 | 11% | 21.9 |
| 0.8 | ppo_s2 | 3,222,109 | 190,447 | 9% | 23.4 |
| 0.8 | info_oracle_rule | 4,402,912 | 212,320 | 2% | 0.0 |

PPO minus the best non-RL rule (positive means PPO earns more):

| sigma | best non-RL | seed | mean difference | 95% interval | % of that rule's mean profit |
|---|---|---|---|---|---|
| 0.5 | no_drill_rule | 0 | +76,055 | [-36,712, +190,268] | +2.5% |
| 0.5 | no_drill_rule | 1 | -131,954 | [-254,497, -8,856] | -4.4% |
| 0.5 | no_drill_rule | 2 | -117,854 | [-242,533, +6,186] | -3.9% |
| 0.8 | drill_rule | 0 | -173,155 | [-326,558, -21,333] | -5.0% |
| 0.8 | drill_rule | 1 | -458,387 | [-658,614, -276,857] | -13.2% |
| 0.8 | drill_rule | 2 | -259,316 | [-417,080, -101,209] | -7.4% |

## Pre-registered decision rule
1. Every seed's interval lower bound above 0 at uncertainty 0.5: **FAIL**
2. Every seed gains at least 3% at uncertainty 0.5: **FAIL**
3. At least 2 of 3 seeds positive at uncertainty 0.8: **FAIL**
Overall: **RL NOT shown to be necessary in this setting**

**What this says**
* Information is valuable: the free-information reference earns about 21% (uncertainty 0.5) and 47% (0.8) more than
  the best realistic controller. Every realistic controller, rules and PPO alike, captures little of that.
* At 0.5 PPO is roughly level with the rules (seed 0 is +2.5% with an interval that includes zero; seeds 1 and 2 are
  about 4% below). At 0.8 every seed is below the drilling rule, by 5% to 13%, with intervals excluding zero.
* PPO drills more than the rules (21 to 24 segments per episode against about 17).
* Seed-to-seed spread is large (about 7% of profit between PPO seeds at 0.5).

**Caveats**
* The "best non-RL" rule is chosen per level on the test set, as pre-registered. That slightly favours the baseline.
* The drilling rule's tuning looks weak at 0.5. A stronger baseline (proper Bayesian grade updating, or tuning
  started from the no-drilling solution) could move the comparison in either direction.
* Deviation from the plan: it described the rules' belief knobs as face-average weight, nearest-segment weight and
  decay. In the code the face-average weight is the v1 knob `bias_weight` inside the base six; the third added knob is
  a global grade scale. Knob counts (nine and eleven) are as planned.
* No MILP or rolling-horizon opponent here, and seeds 70000 to 70199 have now been seen, so any follow-up needs a
  new pre-registration on fresh seeds.

## Waste audit: where do resources leak?

[`scripts/waste_audit.py`](scripts/waste_audit.py) measures, in money, where the controllers built so far lose value
(100 fresh scenarios, seeds 80000 to 80099; an audit, not a hypothesis test). Money is in model units.

| channel | v4 s0.5 no_drill_rule | v4 s0.5 drill_rule | v4 s0.5 info_oracle_rule | v2 s0.3 tuned_rule |
|---|---|---|---|---|
| profit | 3,182,181 | 2,914,681 | 3,687,198 | 2,359,231 |
| good ore sent to dump | 267,249 | 45,638 | 10,918 | 561,959 |
| waste milled at a loss | 111,254 | 28,781 | 14,090 | 40,001 |
| share of tonnes misrouted | 11% | 4% | 3% | 21% |
| off-band penalty | 482,134 | 449,102 | 392,839 | 166,246 |
| drilling spend | 0 | 139,360 | 0 | 0 |
| revenue lost to recovery curve | 0 | 0 | 0 | 619,112 |
| revenue lost to near-capacity running | 0 | 0 | 0 | 99,736 |
| share of tonnes that is waste | 48% | 53% | 43% | 49% |
| cost of mining waste | 380,661 | 462,330 | 357,089 | 331,835 |
| haulage capacity unused | 28% | 22% | 27% | 38% |
| plant capacity unused | 22% | 25% | 15% | 36% |
| plant capacity lost to hard ore | 0% | 0% | 0% | 5% |

How to read it, and the caveats:
* **Information waste** (good ore sent to the dump, waste milled at a loss) is about 378k for the no-drilling rule
  (11% of tonnes misrouted) and falls to 74k plus 139k of drilling spend for the drilling rule. Yet the drilling rule
  earns less overall, because it mines more waste (53% of tonnes) and leaves the plant idle more often. Using
  information well for routing did not translate into better dig and stripping decisions.
* **Blending waste** (off-band penalty) is 390k to 480k even with perfect information, so it is a planning problem, not an
  information problem.
* **Stripping waste**: 43% to 53% of mined tonnes are waste, costing 360k to 460k. Part of it is unavoidable.
* **Idle capacity**: 22% to 28% of haulage and 15% to 25% of plant time unused in v4; 36% to 38% in v2.
* **Formula waste** (v2 only): 619k of revenue is lost to the recovery curve and 100k to near-capacity running,
  about 26% and 4% of profit. Part of that is unavoidable, since the ore's grade is what it is.
* The v2 column's "good ore sent to dump" (562k) is **overstated**: the routing judgement uses the linear revenue and
  ignores the recovery curve. Treat that number as unreliable.
* Several of these leaks look like planning problems that a better rolling-horizon optimizer (longer window, proper
  terminal value) could attack without any learning. The audit does not show that RL is needed for any of them.

## What was checked

`make test` runs 29 tests (including v2 to v4 checks on hidden hardness, plant parameters, drilling, spatial correlation and observation leakage): tonne and metal conservation, capacity limits, segment order, reproducible
and unbiased scenarios, no leakage of true grades into observations, and the key one: replaying a
MILP plan in the simulator reproduces the MILP objective (also verified on all 9 benchmark
hindsight plans). That test caught a real bug early (the MILP could dig more rock from a segment
than it contains).

## Data and what is real

| Item | Source | Status |
|---|---|---|
| Pit geometry, tonnage, grades, mining cost | MineLib instance `newman1`, public mirror, no login | downloaded and used |
| Revenue and processing cost per grade-tonne | fitted from Newman1 block values (metal-agnostic) | used |
| Rain | synthetic Markov model | default |
| Price | synthetic mean-reverting model | default |
| Breakdowns, grade error, haul cycles | synthetic | by design |
| Real rain (Open-Meteo) and prices (World Bank Pink Sheet) | `scripts/fetch_weather.py`, `fetch_prices.py`, `src/minerl/series.py` | **fetchers not tested against the live services** |

MineLib instance files are not committed (the mirror states no licence); `make data` downloads
`newman1`. Other instance names did not resolve in the mirror. Open-Meteo data is CC BY 4.0, free for
non-commercial use, attribution "Weather data by Open-Meteo.com".

## Simplifications and choices worth knowing

* Face-level precedence (segments top to bottom per face), not block-level cones. The working window of
  each face starts two segments above its first ore segment because Newman1 hides its ore deep.
* Perfectly mixed pile, reclaim from a fixed menu of shares, ore versus waste decided on the estimate.
* The band penalty was lowered from 16.19 to 3.0 per grade-tonne after I saw it dominated profit.
* The plant always runs as hard as allowed in the rules. Holding it when the pile is below break-even
  made both rules clearly worse in a trial (kept as a switch, off by default).
* The rolling MILP uses a constant price forecast and an 8-shift window with no terminal value for
  uncovering ore, so it probably under-invests in stripping. I did not test this explanation; a
  longer-horizon run was started but never completed.
* One PPO training seed per run. No hyperparameter search, no Optuna or MLflow yet.

## Run it

```
pip install -r requirements.txt
make data         # downloads newman1
make test
make train        # PPO, 250k steps
python scripts/run_benchmark.py --n 3 --hind-time 60      # MILP benchmark (slow, single scenario about 3 min)
python scripts/run_cheap_benchmark.py --n 100 --ppo ppo=results/ppo/best_model.zip ppo_500k=results/ppo_500k/best_model.zip

# v2 experiment (about 20 minutes)
sh scripts/run_v2.sh                      # tunes the rule, trains 3 PPO seeds
python scripts/v3_headroom.py             # v3 gate (about 6 minutes)
python scripts/v4_prepare.py && python scripts/v4_gate.py          # v4 rules and gates (about 5 minutes)
for s in 0 1 2; do python scripts/v4_train_ppo.py --seed $s; done  # v4 PPO, about 6 minutes each
python scripts/v4_evaluate.py             # v4 pre-registered evaluation
python scripts/eval_v2.py                 # pre-registered evaluation
python scripts/eval_v2_rolling.py         # slow rolling-MILP comparison on 15 seeds
```

Developed with Python 3.12, Pyomo 6.10 with HiGHS, Gymnasium 1.4, Stable-Baselines3 2.9, PyTorch 2.15.

## Layout

```
src/minerl/   config (v1 and v2 params), mine, scenario, sim (shared simulator), milp, planners, rules (tuned rule), env
scripts/      fetchers, PPO training, both benchmarks
tests/        simulator, MILP-simulator agreement, data loaders
results/      v1 tables, plot and models; results/v2 holds the pre-registered experiment
docs/         plain-language PDFs on the MILP models and the benchmark
EXPERIMENT_PLAN.md, _V3.md, _V4.md   the pre-registrations for v2, v3 and v4
```

## References

* Lerchs and Grossmann (1965); Picard (1976): ultimate pit by maximum closure.
* Caccetta and Hill (2003): MIP for open-pit block sequencing with branch and cut.
* Espinoza, Goycoolea, Moreno and Newman (2013), "MineLib: a library of open pit mining problems", Annals of Operations Research.
* Moreno, Rezakhah, Newman and Ferreira (2017), "Linear models for stockpiling in open-pit mine production scheduling problems", European Journal of Operational Research 260(1).
* Blom, Pearce and Stuckey: rolling-horizon heuristics for short-term open-pit scheduling.

## Licence

MIT, see `LICENSE`. MineLib data keeps its own terms.

## V5 — Data-driven residual optimization

See [protocol](EXPERIMENT_PLAN_V5.md), `src/minerl/residual.py`, and `results/v5/summary.json`.
Run `python scripts/v5_evaluate.py` and `PYTHONPATH=src pytest -q tests/test_residual.py`.
The frozen experiment used 6,828 training labels from 240 policy episodes and 2,489 held-out labels. Log-grade RMSE fell from 0.5784 to 0.4743 (18.0%). However, validation selected zero correction: neither nonzero correction improved either rule's validation mean. The selected policy is identical to baseline, so paired test profit differences are zero by construction, not evidence that all learned policies fail. Free-information reference remains higher but is not an achievable bound. The learned model is evaluated on selectively revealed grades, not all ore; the simulation is synthetic and exact revelations and pile assays are assumptions. No residual PPO was trained. Next: compare uncertainty-aware, cost-sensitive drilling and stockpile lookahead against the existing rules, then test residual PPO only if sequential headroom is demonstrated. Two new unit tests passed; the full legacy suite was not run because gymnasium is unavailable in the execution environment. Existing v1–v4 code and results are preserved.

### V5b — Residual PPO on Bayesian grade beliefs (Phase 5)

[`EXPERIMENT_PLAN_V5B.md`](EXPERIMENT_PLAN_V5B.md) pre-registered the protocol for Phase 5: build a stronger Bayesian + VOI + MILP baseline, then test residual PPO against it.

**Result: RL is not shown to be necessary.**

- **Rule fix** (using corrected Bayesian beliefs for waste stripping): +11.3% (σ=0.5), +5.7% (σ=0.8), both with 95% CI excluding zero. [Control script](scripts/v5b_control_corrected_rule.py).
- **RL over corrected rule**: +1.9% (σ=0.5, CI [-15k, 110k]), +0.4% (σ=0.8, CI [-24k, 57k]) — **not significant, CIs include zero**. [Honest test](scripts/test_model_residual_rl.py).
- **Headroom** (oracle bias corrections through same channel RL controls): total +13.7%/+7.1%, but only ~2.2%/+1.3% **additional** over the rule fix. [Headroom script](scripts/v5b_headroom_oracle_bias.py).

The bias-correction channel has very little headroom left; the rule fix captured most of it.

**Problems in earlier "RL wins" claim:**
1. Unfair baseline: RL used corrected rule, baseline used original rule.
2. Test leakage: validation seeds overlapped test seeds.
3. Training stopped early (~27k of 300k steps), entropy constant at ~10.1.
4. Selection bias from evaluating multiple RL variants on same test seeds.

**Honest status remains: "RL ties or loses to strong rules."** The one real finding: correcting the rule's inputs (waste-stripping beliefs) is worth 6-11% on its own.
