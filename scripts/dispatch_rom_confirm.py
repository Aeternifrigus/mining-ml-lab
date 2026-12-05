"""Run preregistered ROM tuning, information replay and confirmation."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from os import cpu_count
from statistics import mean

import numpy as np

from evaluate_dispatch_v3_validation import ROOT, atomic_json, selected_parameters
from minerl.dispatch_rom_confirm import make_controller
from minerl.dispatch_rom_control import ROMControlSim
from minerl.dispatch_v3 import DispatchV3World
from tune_dispatch_v3 import make_policy


OUT = ROOT / "results" / "dispatch_rom_confirm"
SIZES = (4, 6, 8)
CONDITIONS = (False, True)
GRID = {
    "weighted": [()],
    "rule": list(product((10, 30), (5, 15), (5, 15))),
    "planner": list(product((20, 30, 40, 50), (10, 30))),
}
VARIANTS = "weighted", "rule", "planner", "routing_only", "reclaim_only"


def episode(task):
    name, size, stress, seed, planner_config, rule_config, best, params = task
    policy = make_controller(make_policy("weighted", params), name, planner_config,
                             rule_config, best)
    row = ROMControlSim(DispatchV3World(seed, size), stress).run(policy)
    assert abs(row["rom_deposited"] - row["rom_terminal"] - row["reclaimed_tonnes"]) < 1e-5
    for action, times in policy.latencies.items():
        row[action + "_calls"] = len(times)
        row[action + "_ns"] = sum(times)
        row[action + "_p95_ns"] = float(np.percentile(times, 95)) if times else None
    return dict(row, policy=name, stress=stress, planner_config=planner_config,
                rule_config=rule_config, best=best)


def task(name, size, stress, seed, params, planner=(), rule=(), best="weighted"):
    return name, size, stress, seed, planner, rule, best, params[str(size)]


def stage(pool, name, tasks, fingerprint):
    path = OUT / (name + "_checkpoint.jsonl")
    rows = []
    if path.exists():
        with path.open() as stream:
            if json.loads(stream.readline()) != fingerprint:
                raise ValueError(f"{name} checkpoint configuration mismatch")
            rows = [json.loads(line) for line in stream]
    with path.open("a", buffering=1) as stream:
        if stream.tell() == 0:
            stream.write(json.dumps(fingerprint) + "\n")
        for row in pool.map(episode, tasks[len(rows):]):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 40 == 0:
                print(name, len(rows), "/", len(tasks), flush=True)
    return rows


def bootstrap(differences):
    values = np.asarray(differences)
    rng = np.random.default_rng(20261203)
    indices = rng.integers(0, len(values), size=(20_000, len(values)))
    draws = values[indices].reshape(20_000, -1)
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                mean_ci=np.percentile(draws.mean(axis=1), (2.5, 97.5)).tolist(),
                median_ci=np.percentile(np.median(draws, axis=1), (2.5, 97.5)).tolist())


def compare(rows, stress, names, sizes, relative):
    sides = []
    for side in range(2):
        groups = []
        for size in sizes:
            group = [r for r in rows if r["stress"] == stress and r["shovels"] == size
                     and r["policy"] == names[size][side]]
            groups.append(sorted(group, key=lambda row: row["seed"]))
        sides.append(groups)
    left, right = sides
    assert [[r["seed"] for r in group] for group in left] == [
        [r["seed"] for r in group] for group in right]
    a, b = [np.array([[r["profit"] for r in group] for group in side]).T for side in sides]
    result = {"currency": bootstrap(a - b), "nonpositive": [
        dict(size=r["shovels"], seed=r["seed"], profit=r["profit"])
        for group in right for r in group if r["profit"] <= 0
    ]}
    if relative and not result["nonpositive"]:
        result["relative"] = bootstrap((a - b) / b)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params = {str(size): selected_parameters(size, "weighted")[0] for size in SIZES}
    files = ("docs/experiments/PREREGISTRATION_ROM_CONFIRM.md", "scripts/dispatch_rom_confirm.py",
             "src/minerl/dispatch_rom_confirm.py", "src/minerl/dispatch_rom_control.py",
             "src/minerl/dispatch_v3.py", "scripts/tune_dispatch_v3.py",
             "scripts/evaluate_dispatch_v3_validation.py",
             "results/dispatch_rom_control_pilot_v1/validation.json")
    config = dict(weighted=params, files={path: sha256((ROOT / path).read_bytes()).hexdigest()
                                         for path in files})
    atomic_json(OUT / "config.json", config)
    fingerprint = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    with ProcessPoolExecutor(max_workers=min(8, cpu_count() or 1)) as pool:
        tuning = stage(pool, "tuning", [
            task(name, size, stress, seed, params,
                 planner=setting if name == "planner" else (),
                 rule=setting if name == "rule" else ())
            for size, name in product(SIZES, GRID) for setting in GRID[name]
            for stress, seed in product(CONDITIONS, range(6500, 6506))
        ], fingerprint)
        picks = {}
        for size in SIZES:
            def score(name, setting):
                key = "planner_config" if name == "planner" else "rule_config"
                return mean(r["profit"] for r in tuning if r["shovels"] == size
                            and r["policy"] == name and tuple(r[key]) == setting)

            selected = {name: max(GRID[name], key=lambda setting: score(name, setting))
                        for name in GRID}
            scores = {name: score(name, selected[name]) for name in GRID}
            selected["best"] = max(("weighted", "rule"), key=scores.get)
            picks[str(size)] = dict(selected, scores=scores)
        atomic_json(OUT / "selected.json", picks)
        replay = stage(pool, "replay", [
            task("planner", 6, stress, seed, params, planner=(40, 10))
            for stress, seed in product(CONDITIONS, range(6400, 6420))
        ], fingerprint)
        old = json.loads((ROOT / files[-1]).read_text())
        replay_summary = []
        for stress in CONDITIONS:
            new_rows = [r for r in replay if r["stress"] == stress]
            for reference in ("weighted", "inventory"):
                baseline = [r["profit"] for r in old["rows"] if r["policy"] == reference
                            and r["stress"] == stress]
                previous = [r["profit"] for r in old["rows"] if r["policy"] == "planner"
                            and r["stress"] == stress]
                current = [r["profit"] for r in new_rows]
                lift = mean(a - b for a, b in zip(current, baseline)) / abs(mean(baseline))
                replay_summary.append(dict(stress=stress, reference=reference, lift=lift,
                                           under_3pct=lift < .03, exact_parity=current == previous))
        atomic_json(OUT / "information_replay.json", replay_summary)
        rows = stage(pool, "confirmation", [
            task(name, size, stress, seed, params, planner=picks[str(size)]["planner"],
                 rule=picks[str(size)]["rule"], best=picks[str(size)]["best"])
            for name, size, stress, seed in product(VARIANTS, SIZES, CONDITIONS, range(6600, 6640))
        ], fingerprint)
    comparisons = []
    for stress in CONDITIONS:
        for policy in ("planner", "routing_only", "reclaim_only"):
            names = {size: (policy, picks[str(size)]["best"]) for size in SIZES}
            for sizes in (SIZES, *((size,) for size in SIZES)):
                result = compare(rows, stress, names, sizes, relative=True)
                relative = result.get("relative")
                checks = dict(positive_reference=not result["nonpositive"])
                for key in ("mean", "median"):
                    checks[key + "_over_3pct"] = relative is not None and relative[key] > .03
                    checks[key + "_lower_above_zero"] = relative is not None and relative[key + "_ci"][0] > 0
                comparisons.append(dict(policy=policy, stress=stress, sizes=sizes, checks=checks,
                                        passed=all(checks.values()), **result))
    primary = [r for r in comparisons if r["policy"] == "planner" and tuple(r["sizes"]) == SIZES]
    atomic_json(OUT / "confirmation.json", dict(gate=all(r["passed"] for r in primary),
                comparisons=comparisons, rows=rows))
    print("Primary gate", all(r["passed"] for r in primary), flush=True)


if __name__ == "__main__":
    main()
