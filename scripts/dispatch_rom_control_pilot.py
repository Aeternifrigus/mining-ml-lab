"""Run the registered ROM control pilot and write paired results."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from os import cpu_count
from statistics import mean
from time import perf_counter

from evaluate_dispatch_v3_validation import ROOT, atomic_json, paired_bootstrap, selected_parameters
from minerl.dispatch_rom_control import InventoryRule, ROMControlSim, ROMPlanner
from minerl.dispatch_v3 import DispatchV3World
from tune_dispatch_v3 import make_policy


OUT = ROOT / "results" / "dispatch_rom_control_pilot_v1"
GRID = {
    "inventory": ((.2, 10), (.2, 30), (.6, 10), (.6, 30)),
    "planner": ((20, 10), (20, 30), (40, 10), (40, 30)),
}


def episode(task):
    name, config, stress, seed, weighted_params = task
    policy = make_policy("weighted", weighted_params)
    if name == "inventory":
        policy = InventoryRule(policy, *config)
    if name == "planner":
        policy = ROMPlanner(policy, *config)
    started = perf_counter()
    row = ROMControlSim(DispatchV3World(seed, 6), stress).run(policy)
    return dict(row, policy=name, config=config, stress=stress,
                elapsed_seconds=perf_counter() - started)


def run_stage(pool, candidates, seeds, weighted_params):
    tasks = [(name, config, stress, seed, weighted_params)
             for name, configs in candidates.items() for config in configs
             for stress in (False, True) for seed in seeds]
    rows = []
    for row in pool.map(episode, tasks):
        rows.append(row)
        print(row["policy"], row["config"], row["stress"], row["seed"],
              round(row["profit"]), flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    weighted_params, _ = selected_parameters(6, "weighted")
    files = ("docs/experiments/DISPATCH_ROM_CONTROL_PILOT.md", "src/minerl/dispatch_rom_control.py",
             "src/minerl/dispatch_v3.py", "scripts/dispatch_rom_control_pilot.py",
             "scripts/tune_dispatch_v3.py", "scripts/evaluate_dispatch_v3_validation.py")
    hashes = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    with ProcessPoolExecutor(max_workers=min(6, cpu_count() or 1)) as pool:
        tuning = run_stage(pool, GRID, range(6300, 6304), weighted_params)
        selected = {
            name: max(configs, key=lambda config: mean(
                row["profit"] for row in tuning if row["policy"] == name and row["config"] == config
            ))
            for name, configs in GRID.items()
        }
        atomic_json(OUT / "tuning.json", dict(rows=tuning, selected=selected,
                    weighted_parameters=weighted_params, files=hashes))
        candidates = {"weighted": ((),), **{name: (config,) for name, config in selected.items()}}
        validation = run_stage(pool, candidates, range(6400, 6420), weighted_params)
    comparisons = []
    for stress in (False, True):
        for reference in ("weighted", "inventory"):
            profits = {
                name: [row["profit"] for row in validation
                       if row["policy"] == name and row["stress"] == stress]
                for name in ("planner", reference)
            }
            stats = paired_bootstrap(profits["planner"], profits[reference])
            lift = stats["mean_difference"] / abs(mean(profits[reference]))
            passes = lift >= .02 and stats["mean_interval"][0] > 0 if stress else lift >= -.01
            comparisons.append(dict(stress=stress, reference=reference, relative_lift=lift,
                                    passes=passes, **stats))
    atomic_json(OUT / "validation.json", dict(rows=validation, comparisons=comparisons,
                gate=all(item["passes"] for item in comparisons), files=hashes))
    print(comparisons, flush=True)


if __name__ == "__main__":
    main()
