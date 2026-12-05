"""Run only the preregistered, resumable nearest-truck plausibility checks."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl.dispatch import DispatchSim, DispatchWorld, NearestTruck, SIZES, WORLD

STAGE = "nearest_truck_plausibility"
SEEDS = range(3000, 3020)
METRICS = (
    "nominal_cycle_min", "observed_cycle_min", "truck_utilisation", "truck_available_utilisation",
    "shovel_utilisation", "shovel_available_utilisation", "mean_shovel_queue", "dump_queue",
    "starvation_share", "first_startup_share", "tonnes_per_hour", "crusher_rating", "rated_fraction",
    "shovel_tonnes_per_hour",
)


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def identity():
    files = ("docs/experiments/PREREGISTRATION_DISPATCH.md", "src/minerl/dispatch.py", "scripts/dispatch_plausibility.py")
    hashes = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    return dict(files=hashes, numpy=np.__version__, reserve_hours=.75, queue_cap=3, seeds=list(SEEDS),
                size_order=list(SIZES))


def collect(output):
    configuration = identity()
    fingerprint = sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    checkpoint = output / "plausibility_checkpoint.json"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["world"] != WORLD or state["stage"] != STAGE or state["configuration_id"] != fingerprint:
            raise ValueError("Checkpoint belongs to another configuration. Keep it and use a new output directory.")
    else:
        state = dict(world=WORLD, stage=STAGE, configuration=configuration,
                     configuration_id=fingerprint, rows=[])
        atomic_json(checkpoint, state)
    order = [(size, seed) for size in SIZES for seed in SEEDS]
    completed = [(row["shovels"], row["seed"]) for row in state["rows"]]
    if completed != order[:len(completed)]:
        raise ValueError("Checkpoint rows are not an ordered prefix of the preregistered checks")
    for size, seed in order[len(completed):]:
        result = DispatchSim(DispatchWorld(seed, size)).run(NearestTruck())
        state["rows"].append(result)
        atomic_json(checkpoint, state)
        print(f"{WORLD} {size} shovels, seed {seed}: {result['tonnes_per_hour']:,.0f} t/h", flush=True)
    return state["rows"]


def summarize(rows):
    summaries = []
    for size in SIZES:
        group = [row for row in rows if row["shovels"] == size]
        for metric in METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            summaries.append(dict(shovels=size, metric=metric, n=len(values),
                                  mean=mean(values), median=median(values),
                                  minimum=min(values), maximum=max(values)))
        for metric in ("long_outage", "long_outage_observed", "repair_censored"):
            values = [row[metric] for row in group]
            summaries.append(dict(shovels=size, metric=metric, n=len(values),
                                  mean=mean(values), median=median(values),
                                  minimum=int(min(values)), maximum=int(max(values))))
    return summaries


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / WORLD / "plausibility")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = collect(args.out)
    write_csv(args.out / "plausibility_by_mine.csv", rows)
    write_csv(args.out / "plausibility_summary.csv", summarize(rows))
    worst = [row for size in SIZES for row in sorted(
        (row for row in rows if row["shovels"] == size), key=lambda row: (row["profit"], row["seed"])
    )[:5]]
    write_csv(args.out / "worst_five_by_size.csv", worst)


if __name__ == "__main__":
    main()
