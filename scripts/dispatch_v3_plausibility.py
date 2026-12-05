"""Run only the preregistered Dispatch V3 simulator plausibility stage."""
from hashlib import sha256
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl.dispatch_v3 import (ACTION_INTERVAL, STEP, DispatchV3Sim, DispatchV3World,
                                NearestTruckRule, SIZES, WORLD)

OUT = ROOT / "results" / WORLD / "plausibility"
SEEDS = range(5000, 5020)
METRICS = (
    "nominal_cycle_min", "observed_cycle_min", "truck_utilisation", "shovel_utilisation",
    "truck_calendar_utilisation", "shovel_calendar_utilisation",
    "mean_shovel_queue", "dump_queue", "crusher_starvation_share", "tonnes_per_hour",
    "plant_capacity_tph", "rated_fraction", "rom_deposited", "rom_terminal",
    "rom_rehandle_cost", "mean_dispatch_seconds", "max_dispatch_seconds", "dispatch_timeout_rate",
    "truck_failures", "shovel_failures", "long_outage",
    "long_outage_observed", "repair_censored", "profit",
)


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fingerprint():
    names = ("docs/experiments/PREREGISTRATION_DISPATCH_V3.md", "docs/experiments/PREREGISTRATION_DISPATCH_V3_AMENDMENT.md",
             "docs/experiments/PREREGISTRATION_DISPATCH_V3_AMENDMENT2.md",
             "docs/experiments/DISPATCH_V3_SCENARIO.md",
             "src/minerl/dispatch_v3.py", "scripts/dispatch_v3_plausibility.py")
    files = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    return dict(files=files, seeds=list(SEEDS), sizes=list(SIZES), integration_step_minutes=STEP,
                action_interval_minutes=ACTION_INTERVAL,
                hours=50, availability_adjusted_metrics=True,
                nearest_policy={"queue_cap": 3, "reserve": .75, "rom_threshold": .6})


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    config = fingerprint()
    config_id = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint_path = OUT / "plausibility_checkpoint.json"
    if checkpoint_path.exists():
        state = json.loads(checkpoint_path.read_text())
        if (state["world"], state["stage"], state["configuration_id"]) != (
                WORLD, "plausibility", config_id):
            raise ValueError("Checkpoint configuration differs; preserve it and use a new directory")
    else:
        state = dict(world=WORLD, stage="plausibility", configuration=config,
                     configuration_id=config_id, rows=[])
        atomic_json(checkpoint_path, state)
    order = [(size, seed) for size in SIZES for seed in SEEDS]
    complete = [(row["shovels"], row["seed"]) for row in state["rows"]]
    if complete != order[:len(complete)]:
        raise ValueError("Checkpoint is not a prefix of the registered size and seed order")
    for size, seed in order[len(complete):]:
        row = DispatchV3Sim(DispatchV3World(seed, size)).run(NearestTruckRule())
        state["rows"].append(row)
        atomic_json(checkpoint_path, state)
        print(f"{WORLD} {size} shovels, seed {seed}: {row['tonnes_per_hour']:,.0f} t/h, "
              f"profit {row['profit']:,.0f}", flush=True)
    return state["rows"]


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    output = []
    for size in SIZES:
        group = [r for r in rows if r["shovels"] == size]
        for metric in METRICS:
            values = [float(r[metric]) for r in group if r[metric] is not None]
            output.append(dict(shovels=size, metric=metric, n=len(values), mean=mean(values),
                               median=median(values), minimum=min(values), maximum=max(values)))
    return output


def report(summary, rows):
    path = OUT / "report.md"
    selected = ("nominal_cycle_min", "observed_cycle_min", "truck_utilisation",
                "truck_calendar_utilisation", "shovel_utilisation", "shovel_calendar_utilisation",
                "mean_shovel_queue", "dump_queue",
                "crusher_starvation_share", "tonnes_per_hour", "plant_capacity_tph",
                "rated_fraction", "profit", "mean_dispatch_seconds", "max_dispatch_seconds",
                "dispatch_timeout_rate", "long_outage", "long_outage_observed")
    lookup = {(r["shovels"], r["metric"]): r for r in summary}
    lines = ["# Dispatch V3.2 plausibility with availability-adjusted utilization", "",
             "World `dispatch_v3_2`, one-minute event resolution with five-minute decisions and corrected ",
             "observation boundaries. ",
             "This report preserves the initial V3 failed timing check and the original V3.1 run at ",
             "`results/dispatch_v3/plausibility`, `results/dispatch_v3_1/plausibility`, and ",
             "`results/dispatch_v3_1/plausibility_accounting`. This rerun fixes policy-visible inputs.",
             "Policy: nearest truck / most undersupplied shovel. ",
             "This stage ran 20 tuning mines per fixed size in order 4, 6, 8. It did not tune opponents, ",
             "run a validation gate, train RL, or open final seeds.", "",
             "| Shovels | Metric | Mean | Median | Min | Max |", "|---:|---|---:|---:|---:|---:|"]
    for size in SIZES:
        for metric in selected:
            r = lookup[(size, metric)]
            if metric.endswith("utilisation") or metric.endswith("share") or metric == "rated_fraction":
                vals = [f"{r[k]:.1%}" for k in ("mean", "median", "minimum", "maximum")]
            else:
                vals = [f"{r[k]:,.2f}" for k in ("mean", "median", "minimum", "maximum")]
            lines.append(f"| {size} | {metric} | " + " | ".join(vals) + " |")
    lines += ["", "All ranges in the simulator configuration are synthetic unless the scenario document says otherwise. ",
              "The fleet scale is compared with public examples at Sukari and Peñasquito, and feature choices ",
              "with the published fleet-management review. Those sources are context, not universal utilization ",
              "thresholds: [Sukari technical report](https://www.sec.gov/Archives/edgar/data/1973832/000162828025017760/exhibit191511sukaris-k1300.pdf), ",
              "[Newmont 2024 annual report](https://www.sec.gov/Archives/edgar/data/1164727/000110465925023965/tm252653d2_ars.pdf), ",
              "[fleet-management review](https://journals.sagepub.com/doi/10.1177/25726668231222998).", "",
              "The worst five mines per size and every per-mine outcome are saved alongside the configuration-hashed checkpoint.", ""]
    path.write_text("\n".join(lines))


def main():
    rows = collect()
    summary = summarize(rows)
    write_csv(OUT / "plausibility_by_mine.csv", rows)
    write_csv(OUT / "plausibility_summary.csv", summary)
    worst = [row for size in SIZES for row in sorted(
        (r for r in rows if r["shovels"] == size), key=lambda r: (r["profit"], r["seed"]))[:5]]
    write_csv(OUT / "worst_five_by_size.csv", worst)
    report(summary, rows)


if __name__ == "__main__":
    main()
