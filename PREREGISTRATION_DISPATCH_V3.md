# Dispatch V3: scalable multi-pit fleet coordination

## Purpose and claim

This is a new, independent study. Preserve all Moderate 3, Drift, Dispatch V1 and Dispatch V2 ROM code, results, and commits. The practical question is whether a learned dispatch coordinator increases realized mine operating profit over a strong, tuned conventional dispatcher when multiple pits, heterogeneous equipment, competing destinations, changing haul conditions, and delayed quality measurements interact. The study does not assume that RL or conventional optimization must win. A negative result is retained. A claim that RL is useful requires a held-out profit gain under the criteria below.

Build the simulator and references in phases: freeze this protocol; implement and check the world; tune conventional policies; verify the optimization reference; run the validation opportunity gate; train RL only if the gate passes; select checkpoints on validation; and open the final set once. Do not select or alter physical features because an RL result is disappointing. Any later world requires a separate protocol, new world identifier, and fresh seeds. Historical and development results must remain visible.

## Physical design and source rationale

The world represents a synthetic, medium-to-large open-pit operation, not a reconstruction of a named mine. Multiple active faces, a shared truck fleet, changing destinations, failures, maintenance, road conditions, and uncertain grade are included because they are established components of real fleet-management decisions. A review of mine fleet management identifies production and geological uncertainty, shovel and truck heterogeneity and failures, maintenance, traffic, road condition, crusher capacity, stockpile capacity, and blending as relevant decision features. It also distinguishes fixed assignment from flexible reassignment. [Hazrathosseini and Moradi Afrapoli, 2024](https://journals.sagepub.com/doi/10.1177/25726668231222998).

Use the following fixed active loading-unit counts, in this order: 4, 6, 8. The 8-unit case is a scale extension. Public technical reports document fleets of six loading units and 53 haul trucks at Sukari, eight loading units and 81 haul trucks at Peñasquito, and three shovels with 36 trucks at Ahafo South. These examples show that the fleet scale and equipment ratios are possible, not that they are universal or directly comparable. [Sukari technical report](https://www.sec.gov/Archives/edgar/data/1973832/000162828025017760/exhibit191511sukaris-k1300.pdf), [Newmont 2024 annual report](https://www.sec.gov/Archives/edgar/data/1164727/000110465925023965/tm252653d2_ars.pdf).

The simulator must contain three pit zones, heterogeneous shovels and trucks, a shared fleet, two independently capacity-limited crusher destinations, one ROM pad per crusher, and a waste destination. Trucks may be reassigned at operational decision points. Route choice depends on current road and ramp conditions. Crusher and ROM routing depends on public stockpile inventory, delayed assays, and contract grade bands. Shovel face grade estimates are noisy and block-correlated; reconciled parcel grade is released after dumping. Truck and shovel failures have asset-specific, heavy-tailed repair durations. Blast windows, planned relocations, shift/crew effects, and road disruptions are observable at onset but their future duration is not. Random innovations are keyed by physical source and exposure, so policy actions do not alter unrelated exogenous draws.

All numerical parameters not directly taken from a cited operation are synthetic modeling assumptions. Mark them as such in `DISPATCH_V3_SCENARIO.md`; include ranges, units, sampling distributions, and a rationale for each. Derive truck-to-loading-unit ratios, payload-to-shovel matching, nominal plant feed, and ROM capacity from a coherent fleet design. Do not retain an arbitrary minimum crusher rating that makes a small fleet structurally unable to supply the plant. A separate plausibility phase must check throughput, cycle time, equipment utilization, queues, starvation, outages, and route choice before any policy tuning. Compare metrics with published values as context, not universal pass/fail thresholds. Preserve failed plausibility checks and fix physical-model errors before tuning.

Profit accounting is per episode and includes product value after grade and recovery effects, truck and shovel operating cost, fuel or energy by route and load, rehandling, and any contract shortfall penalty. Do not charge a policy for actions it did not take. Idle earns zero. Calibrate only from documented cost and value ratios or clearly labeled synthetic assumptions. Report tonnes, product value, operating cost, penalty, and net profit separately so a policy cannot appear successful solely by avoiding an oversized penalty.

## Seeds and freeze

Use only new V3 seeds:

- Tuning: 5000-5099
- Validation: 5100-5139
- Final test: 5200-5279

Pair every policy on identical mine seeds and size. Generate each mine once from physical-source-indexed random streams. Final seeds stay closed until the validation gate passes, all selected policies and checkpoints are frozen, and the final-run script and success calculations are committed. Open the final seeds exactly once. Save resumable stage, seed, size, policy, and configuration-hash checkpoints. Do not shorten any budget after seeing a result.

## Opponents

Every adjustable opponent receives 12,000 episodes per loading-unit count on the 100 tuning seeds, using the same episode and search budget. Use a fixed CMA-ES implementation, random seed, search domains, and tie-breaking documented in code before tuning. Score candidates only on tuning data during search. Freeze the selected parameters before validation. Checkpoint every candidate episode and retain a reproducible candidate log.

Compare:

1. Nearest feasible truck to the most undersupplied open shovel, with tuned reserve and queue controls.
2. Weighted rule using estimated shovel productivity, travel time, live queues, plant demand, grade estimate, and stockpile space.
3. Adaptive weighted rule that updates production and grade estimates from realized trips, failures, and delayed assays.
4. Rolling assignment optimizer that jointly assigns available trucks and receiving destinations using current public information and a strict one-second decision-time budget. It must return a feasible incumbent before timeout. Record runtime and timeout rate. It may not read future random events or true grades.
5. Idle, with no adjustable parameters.

All policies receive the same legal observations and action interface. The true-regime ceiling is for diagnosis only and is not a competing deployable baseline. If a valid, feasible rolling-horizon implementation is added, label it a privileged ceiling and do not call it a proof of optimality.

## Validation gates

Run the simulator plausibility stage first on 20 tuning mines per size, in the fixed size order. Do not train or inspect final seeds at this stage. Tune all four active conventional policies with their full, equal budget. Evaluate the selected policies on all 40 validation mines and select the best conventional policy by highest paired validation mean profit, with table order as the tie-break.

The opportunity gate passes for a size only if:

- The best conventional policy has positive mean profit and beats idle with a paired 95% bootstrap lower bound above zero.
- At least one observable-information adaptive policy improves on the static nearest rule, establishing that the tested dynamics create a measurable decision opportunity.
- The best adaptive or rolling conventional policy has positive mean profit and the validation sample has fewer than 10% nonpositive-profit mines.

If the opportunity gate fails, do not train RL at that size. Record the failure and diagnose the physical or policy limitation. A new scenario is allowed only with a new preregistration, real-world justification, and fresh seeds; do not silently alter V3.

## RL phase

Train only at sizes that pass the opportunity gate. PPO receives current public state plus the last four completed observable decision windows. Use a shared policy across shovel counts only if the observation and action encoding is explicitly permutation-invariant; otherwise train separate policies by size. Initialize the policy to reproduce the selected adaptive rule. Use at least 1,000,000 environment steps, 16 complete mine episodes per PPO update, learned state-independent log standard deviation, and linearly annealed entropy. Use three independently initialized training seeds. Fix architecture, reward scale, optimizer, clipping, discount, GAE, minibatch size, entropy schedule, and action bounds before training. Checkpoint every fixed interval. Select the best deterministic checkpoint by validation mean profit only, breaking ties in favor of the earlier checkpoint. No final seed may be used for training, normalization, early stopping, or reward design.

If PPO cannot run on the available hardware, report that constraint. A different method may be run only under its correct label, with a registered training budget and the same frozen comparison protocol. Never label evolutionary policy search as PPO.

## Final report and success rule

For all frozen policies and each of the three RL seeds, report mean, median, 10% trimmed mean, worst mine, loss rate, tonnes, product value, operating cost, penalties, and runtime. Save per-mine outcomes. Use 20,000 paired bootstrap resamples over the 80 final mine seeds with a fixed, preregistered bootstrap seed. Report paired mean and median profit differences and 95% percentile intervals against idle, nearest rule, best static rule, best adaptive rule, and rolling optimizer.

RL passes only if at least two of three independently trained policies beat the best validation-selected conventional policy on both mean and median final profit, with both paired 95% interval lower bounds strictly above zero, and each winning policy has positive mean net profit. Report a pass or fail exactly as computed. Report all three seeds, including losses. Do not call RL necessary solely because it beats an untuned heuristic, idle, or a reference with a different information or compute budget.

Report the share of the best-conventional-to-ceiling validation gap closed where a valid diagnostic ceiling exists. Leave the fraction undefined if the gap is zero or negative. Keep all logs, parameters, source citations, scripts, checkpoints, and per-mine results. Do not edit historical results to make them align with V3.

## Stage record

At the start of each phase, record the world/configuration hash, code revision, environment, and run command. Stop at any failed preregistered gate. If RL fails, the result remains a valid negative result; a later practical scenario is a separate registered study rather than a retroactive repair of this test.
