"""Resumable Dispatch V2 ROM plausibility only; no tuning or gate entry point."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from dispatch_plausibility import ROOT, METRICS, atomic_json, write_csv
from minerl.dispatch import DispatchWorld, SIZES
from minerl.dispatch_rom import ROMDispatchSim, ROMNearestTruck, WORLD
import numpy as np

OUT = ROOT / "results" / WORLD / "plausibility"
SEEDS = range(4000, 4020)
STAGE = "rom_plausibility"
ROM_METRICS = ("direct_dumped", "rom_deposited", "rom_reclaimed", "rehandle_cost",
               "rom_dump_queue", "rom_terminal", "in_reclaim_terminal",
               "long_outage", "long_outage_observed", "repair_censored")


def configuration():
    names = ("docs/experiments/PREREGISTRATION_DISPATCH.md", "docs/experiments/PREREGISTRATION_DISPATCH_V2_ROM.md",
             "src/minerl/dispatch.py", "src/minerl/dispatch_rom.py",
             "scripts/dispatch_plausibility.py", "scripts/dispatch_rom_plausibility.py")
    files = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    return dict(files=files, numpy=np.__version__, sizes=list(SIZES), seeds=list(SEEDS),
                policy={"reserve_hours": .75, "queue_cap": 3})


def collect(output):
    output.mkdir(parents=True, exist_ok=True)
    config = configuration()
    fingerprint = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    path = output / "plausibility_checkpoint.json"
    if path.exists():
        checkpoint = json.loads(path.read_text())
        if (checkpoint["world"], checkpoint["stage"], checkpoint["configuration_id"]) != (WORLD, STAGE, fingerprint):
            raise ValueError("Keep the existing checkpoint and use a new directory for changed configurations")
    else:
        checkpoint = dict(world=WORLD, stage=STAGE, configuration=config, configuration_id=fingerprint, rows=[])
        atomic_json(path, checkpoint)
    order = [(size, seed) for size in SIZES for seed in SEEDS]
    rows = checkpoint["rows"]
    if [(row["shovels"], row["seed"]) for row in rows] != order[:len(rows)]:
        raise ValueError("Checkpoint is not a prefix of the prescribed run order")
    for size, seed in order[len(rows):]:
        row = ROMDispatchSim(DispatchWorld(seed, size)).run(ROMNearestTruck())
        rows.append(row)
        atomic_json(path, checkpoint)
        print(f"{WORLD} {size} shovels, seed {seed}: {row['tonnes_per_hour']:,.0f} t/h", flush=True)
    return rows


def main():
    rows = collect(OUT)
    stats, worst = [], []
    for size in SIZES:
        group = [row for row in rows if row["shovels"] == size]
        worst.extend(sorted(group, key=lambda row: (row["profit"], row["seed"]))[:5])
        for metric in (*METRICS, *ROM_METRICS):
            values = [float(row[metric]) for row in group if row[metric] is not None]
            stats.append(dict(shovels=size, metric=metric, n=len(values),
                              mean=mean(values), median=median(values),
                              minimum=min(values), maximum=max(values)))
    write_csv(OUT / "plausibility_by_mine.csv", rows)
    write_csv(OUT / "plausibility_summary.csv", stats)
    write_csv(OUT / "worst_five_by_size.csv", worst)


if __name__ == "__main__":
    main()
