# Dispatch V3 scenario specification

Status: implementation specification for the separately preregistered `dispatch_v3` world. The one-minute event-resolution correction is `dispatch_v3_1` and is documented in `PREREGISTRATION_DISPATCH_V3_AMENDMENT.md`.

## Real operation represented

This is a synthetic iron ore mine complex with three active pit zones, a shared truck fleet, multiple loading units, two crusher trains, and separate ROM pads. It represents the operational dispatch layer, not long-range mine planning, drilling design, geotechnics, or a full plant flowsheet. The intended decision is where to send each available truck, which loading unit should receive it, and which eligible processing or stockpile destination should receive each load.

The choice of multiple pits, heterogeneous equipment, road and traffic effects, failures, variable faces, crusher limits, ROM, blend requirements, and uncertain quality follows published descriptions of fleet-management decisions. These features are established operational concerns, but their values below are mostly synthetic. The 8-loading-unit scale is supported as a plausible scale by Peñasquito's published fleet of eight loading units and 81 haul trucks. Sukari reports six loading units and 53 trucks. These are scale references, not calibration data for this simulator. [Peñasquito fleet disclosure](https://www.sec.gov/Archives/edgar/data/1164727/000110465925023965/tm252653d2_ars.pdf), [Sukari technical report](https://www.sec.gov/Archives/edgar/data/1973832/000162828025017760/exhibit191511sukaris-k1300.pdf), [fleet-management feature review](https://journals.sagepub.com/doi/10.1177/25726668231222998).

## Fixed sizes and common episode

Use exactly 4, 6, and 8 active shovels, in that order. Each size has three pits, with faces assigned round-robin to pits. Each episode lasts 50 simulated hours and uses five-minute operational decision windows. These sizes are fixed for the study. All stochastic mine inputs are generated before policy execution from source-keyed streams.

## Synthetic modeling parameters

The simulator must expose these values in a machine-readable configuration file, with units and sampled value recorded per mine:

| Component | Frozen range or rule | Status and rationale |
|---|---|---|
| Trucks | 7 to 10 trucks per active shovel; each truck has 180 to 240 tonne payload | Synthetic ratio and payload. The ratio spans the reported 53/6 and 81/8 fleet examples. Payload is a compact-scale assumption, not a match to those ultra-class fleets. |
| Loading units | Loading time 2.5 to 5 minutes per payload, with per-unit productivity multiplier 0.8 to 1.2 | Synthetic compact-scale values. Heterogeneity is included because shovel fleet composition and productivity differ in practice. |
| Pits and routes | Three pits; nominal shovel-to-destination travel 5 to 20 minutes, with route-specific congestion and road-condition multipliers | Synthetic geometry. Generate and retain each mine's route matrix. |
| Shifts and crews | Two 12-hour crews per day; loading and spotting multipliers vary by crew with coefficient of variation 10% | Synthetic shift effect. Crew and shift identities are fixed per physical source stream. |
| Truck failures | Asset-specific Weibull uptime with mean 45 to 100 operating hours and shape 1.2 | Synthetic reliability distribution. The heavy tail represents variable repair exposure without claiming a particular fleet's failure curve. |
| Shovel failures | Asset-specific Weibull uptime with mean 30 to 75 operating hours and shape 1.2 | Synthetic reliability distribution. |
| Repairs | Lognormal duration, asset-specific median 0.75 to 3 hours and log-scale standard deviation 1.0 | Synthetic heavy-tailed repair assumption. Report both the sampled duration and episode-censored downtime. |
| Planned disruptions | Blast closures every 12 to 30 hours for 20 to 60 minutes; shovel relocations every 18 to 42 hours for 45 to 150 minutes | Synthetic schedules. Closure and relocation events use independently keyed random streams. |
| Roads | Route-state changes every 30 minutes; degraded-state probability 20%, with route travel multiplier 1.0 to 1.35 | Synthetic road and congestion assumptions. Keep true state hidden until observable travel reports or a closure notice. |
| Crusher trains | Compute truck design rate as the sum over trucks of payload times 60 divided by nominal full cycle minutes. Compute shovel design rate as the sum over faces of median fleet payload times 60 divided by nominal loading minutes. Set total plant rate to the lower of those rates times a mine-specific multiplier uniform on 0.85 to 1.15. Split capacity 55/45 between the two crushers. | Synthetic sizing rule intended to avoid the V2 fleet-to-plant mismatch. Do not impose a minimum rate independent of the available fleet. Preserve the derivation and per-mine rates. |
| ROM pads | One per crusher; capacity equal to two hours of its rated feed; rehandle rate 1,200 tonnes/hour; rehandle cost 2.5 normalized currency units/tonne | Synthetic scale assumptions, consistent with the V2 ROM concept. Report terminal inventory and rehandle explicitly. |
| Ore grade | True face means are sampled uniformly from 54 to 65 Fe and hidden. Public face estimates add independent 1.5 percentage point error. Block grade adds a spatially correlated deviation; parcel estimates add one percentage point noise. | Synthetic iron-ore grade model. Fe bands are not a claim about a named mine. |
| Assay delay | True parcel grade becomes observable 15 minutes after dumping | Synthetic sample turnaround delay, retained from the V2 design. |
| Blend contracts | Crusher 0 switches between 58 to 62 and 60 to 64 Fe; crusher 1 switches between 56 to 60 and 58 to 62 Fe. Switch intervals are uniform from 24 to 48 hours. | Synthetic contract bands and schedule. Draw the full schedule before policies run. |
| Economics | Value is 90 plus 1.5 times (processed grade minus 60) normalized currency units per tonne. Mining and processing costs are 40 and 15 per processed tonne. Loaded haul cost is 0.10 per tonne-minute. Off-spec penalty is 12 per tonne per Fe point outside the current acceptance band. ROM rehandle is 2.5 per tonne. | Synthetic normalized economics, not a quoted commodity price or site cost estimate. Idle has zero operating revenue and zero variable operating cost. |

The simulator implementation must publish the exact formula for fleet design throughput, crusher sizing, grade-to-revenue conversion, energy and haulage cost, blend penalty, and stockpile accounting. The rated plant capacity must be compatible with the simulated fleet's nominal productive capacity by construction. Report productive truck and shovel use divided by available time, plus calendar utilization as a separate measure. Exclude repair downtime from the available-time denominator, and exclude shovel blast and relocation closures from the shovel denominator. The plausibility stage must verify realized output and utilization. If those diagnostics reveal a model error, preserve the failed run and correct the implementation before opponent tuning.

## Observations and actions

Policies observe truck location, load state, capacity class, current queues, shovel operating and closure status, public nominal route estimates, crusher buffers, ROM inventories, current contract bands, and delayed assay results. They do not observe true future road states, breakdown schedules, repair durations, or unrevealed parcel grades.

At a dispatch decision, choose one feasible shovel for an idle truck. After loading, choose one feasible destination among the two crusher trains and their ROM pads, subject to public receiving-space and blending information. A waste or reject destination may be selected only if it exists in the coded economic model and its cost and recovery effects are reported. All reference policies and RL use the same legal action mask and receive the same observations.

## Source-keyed randomness

Random innovations are keyed by mine seed, source type, physical source ID, and exposure index. Separate streams are required for fleet layout, truck attributes, shovel attributes, route and time bucket, road condition, failures, repairs, blast, relocation, block grade, grade-estimation error, crew, shift, and destination sampling. Changing policy actions must not change any unrelated innovation. Save the stream-key scheme with each configuration hash.

## Versioning

World ID: `dispatch_v3`, corrected implementation subversions `dispatch_v3_1` and `dispatch_v3_2`. Scenario code, this document, the frozen preregistration, both amendments, and dependency versions define the world hash. Any change to physics, costs, action space, observations, seed generation, or parameter ranges creates a new registered version. Do not alter Dispatch V1, V2 ROM, or their result files.
