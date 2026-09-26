# Dispatch V1 simulator plausibility

The nearest-truck / most-needy-shovel rule used the preregistered midpoint controls on tuning seeds 3000 to 3019, in order 2, 4, 6, 1 shovels. Each row summarizes 20 mines. No tuning, validation gate, PPO training, or final evaluation was run.

| Shovels | Nominal cycle, min | Observed cycle, min | Truck utilisation | Shovel utilisation | Queue per shovel | Dump queue | Crusher starvation | Processed t/h | Rated t/h | Mines with a failure outage >6 h |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 24.7 | 41.8 | 82.0% | 49.8% | 0.40 | 0.19 | 40.0% | 3,205 | 5,333 | 7/20 |
| 4 | 24.9 | 49.5 | 86.0% | 43.5% | 0.19 | 1.08 | 45.1% | 5,524 | 10,106 | 10/20 |
| 6 | 24.7 | 59.5 | 81.3% | 35.0% | 0.10 | 4.46 | 50.0% | 6,789 | 13,623 | 12/20 |
| 1 | 22.5 | 29.2 | 77.4% | 70.7% | 0.69 | 0.03 | 52.0% | 2,398 | 5,000 | 3/20 |

Utilisation is productive time divided by scheduled equipment time. Queues are time-weighted and exclude trucks in service. Starvation includes time waiting for the restart inventory. More than six hours elapsed inside the observation window in 7, 9, 11 and 3 mines respectively. At least one repair was right-censored in 4, 8, 12 and 3 mines respectively. Scheduled durations of failures that actually started determine the long-outage column. Blast and relocation closures are excluded.

## Published comparisons

- The mean nominal cycle components are compatible in scale with the Peruvian mine case. The one-shovel mean completed cycle is inside its approximate 22 to 35 minute site range. The 2-, 4- and 6-shovel means are longer. These measures include the model's queues, travel degradation and outages, and completed-cycle means exclude cycles censored at the end of the run. [Peruvian fleet study, Fig. 10](https://mdpi-res.com/d_attachment/applsci/applsci-13-04093/article_deploy/applsci-13-04093.pdf#page=10)
- Mean scheduled shovel utilisation at all sizes falls within the Sungun bench means of 32.6% to 79.9%. Some individual simulated mines fall outside. Available-time truck utilisation averages 83.8%, 87.8%, 83.0% and 78.8%, respectively. The first three are on the scale of the published open-pit simulation trace and the one-shovel mean is below most of that trace. The source does not establish an interchangeable denominator or a universal truck utilisation range. [Sungun case, Table 3](https://hrcak.srce.hr/file/332034#page=7) · [Noriega et al., Fig. 9](https://sites.ualberta.ca/MOL/DataFiles/2023_Papers/203_Noriega_Truck%20Fleet%20Dispatching%20in%20Open-Pit%20Mines%20Using%20AI%20Methods.pdf#page=10)
- Mean shovel queues are below one waiting truck per shovel. The six-shovel dump queue is close to the roughly four trucks observed at Golegohar, while the other sizes are below that site figure. The Golegohar study identifies its crusher as a bottleneck and does not provide a general queue acceptance range. [Golegohar fleet study](https://scielo.org.za/pdf/jsaimm/v115n3/08.pdf#page=5)
- All four starvation means are numerically above the Vista Gold report's 19.2% empty-hopper figure. That comparison uses a different plant and accounting basis. First startup accounts for only 1.4% to 1.8% of scheduled crusher time on average in these runs. Loaded output per shovel averaged 1,619, 1,398, 1,148 and 2,418 t/h, respectively. Relative to the published simulated ore-shovel trace of roughly 1,600 to 2,400 t/h, the two-shovel mean is in range, the four- and six-shovel means are below, and the one-shovel mean is near the upper end. There is no directly comparable published plant throughput range for these sizes. [Vista Gold technical report](https://www.sec.gov/Archives/edgar/data/783324/000078332423000006/vgz-20211231xex96d1.htm) · [Noriega et al., Fig. 8](https://sites.ualberta.ca/MOL/DataFiles/2023_Papers/203_Noriega_Truck%20Fleet%20Dispatching%20in%20Open-Pit%20Mines%20Using%20AI%20Methods.pdf#page=10)

## Plausibility disposition

The check is preserved for review before any gate. The one-shovel case is constrained by mine supply against the 5,000 t/h crusher floor. At six shovels a growing dump queue coexists with crusher starvation. A single slot serving a 210-tonne load every 1.75 minutes has an illustrative capacity near 7,200 t/h even when continuously busy, well below the 13,623 t/h mean crusher rating. These mechanics explain why the model can produce lower sustained throughput than its crusher rating. They also flag the receiving-slot and crusher capacity assumptions for review before treating this as a calibrated dispatch world. No changes were made to the frozen inputs after these results.

[Summary table with means, medians and ranges](plausibility_summary.csv) · [Per-mine table](plausibility_by_mine.csv) · [Worst five by size](worst_five_by_size.csv) · [Resume checkpoint](plausibility_checkpoint.json)
