"""Run the preregistered, resumable V3.2 CMA-ES opponent searches."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import pickle
import platform
import sys
import time

import cma
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl.dispatch_v3 import (AdaptiveDispatchRule, DispatchRule, DispatchV3Sim,
                                DispatchV3World, RollingAssignmentRule, WORLD)

OUT = ROOT / "results" / WORLD / "tuning"
TUNE_SEEDS = np.arange(5000, 5100)
POLICIES = ("nearest", "weighted", "adaptive", "rolling")
GENERATIONS = 100
POPULATION = 12
MINES_PER_CANDIDATE = 10


def domains(name):
    shared = [(1, 5), (.25, 1.25)]
    if name == "nearest":
        return shared + [(0, 1)]
    weights = [(0, 2), (0, 2), (0, 2), (0, 2), (0, 1)]
    if name == "adaptive":
        weights.append((.10, .85))
    return shared + weights


def decode(name, theta):
    bounds = domains(name)
    values = [low + float(x) * (high - low) for x, (low, high) in zip(theta, bounds)]
    queue_cap = int(np.clip(np.floor(values[0] + .5), 1, 5))
    reserve = values[1]
    if name == "nearest":
        return dict(queue_cap=queue_cap, reserve=reserve, rom_threshold=values[2])
    kwargs = dict(queue_cap=queue_cap, reserve=reserve,
                  distance_weight=values[2], need_weight=values[3],
                  queue_weight=values[4], grade_weight=values[5], rom_threshold=values[6])
    if name == "adaptive":
        kwargs.update(ewma=values[7], use_feedback=True)
    if name == "rolling":
        return kwargs
    return kwargs


def make_policy(name, params):
    if name == "nearest":
        from minerl.dispatch_v3 import NearestTruckRule
        return NearestTruckRule(**params)
    if name == "weighted":
        return DispatchRule(**params)
    if name == "adaptive":
        return AdaptiveDispatchRule(**params)
    if name == "rolling":
        return RollingAssignmentRule(**params)
    raise ValueError(name)


def config(size, name):
    files = ("docs/experiments/PREREGISTRATION_DISPATCH_V3.md", "docs/experiments/PREREGISTRATION_DISPATCH_V3_AMENDMENT.md",
             "docs/experiments/PREREGISTRATION_DISPATCH_V3_AMENDMENT2.md", "docs/experiments/PREREGISTRATION_DISPATCH_V3_AMENDMENT3.md",
             "docs/experiments/DISPATCH_V3_SCENARIO.md", "src/minerl/dispatch_v3.py", "scripts/tune_dispatch_v3.py")
    hashes = {path: __import__("hashlib").sha256((ROOT / path).read_bytes()).hexdigest()
              for path in files}
    return dict(world=WORLD, size=size, policy=name, tune_seeds=TUNE_SEEDS.tolist(),
                generations=GENERATIONS, population=POPULATION,
                mines_per_candidate=MINES_PER_CANDIDATE, cma_seed=1,
                normalized_bounds=[0, 1], x0=.5, sigma=.25,
                domains=domains(name), cma_version=cma.__version__,
                numpy_version=np.__version__, python=platform.python_version(),
                files=hashes)


def atomic_pickle(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_episode_log(path):
    output = {}
    if path.exists():
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                output[(row["generation"], row["candidate"], row["seed"])] = row
    return output


def append_jsonl(path, row):
    with path.open("a") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def evaluate(size, name, params, seed):
    started = time.perf_counter()
    result = DispatchV3Sim(DispatchV3World(int(seed), int(size))).run(make_policy(name, params))
    result["policy"] = name
    result["scenario_version"] = WORLD
    result["runtime_seconds"] = time.perf_counter() - started
    return result


def tune_one(size, name):
    directory = OUT / f"{size}_shovels" / name
    directory.mkdir(parents=True, exist_ok=True)
    config_value = config(size, name)
    config_id = __import__("hashlib").sha256(json.dumps(config_value, sort_keys=True).encode()).hexdigest()
    atomic_json(directory / "configuration.json", dict(configuration=config_value,
                                                       configuration_id=config_id))
    state_path = directory / "checkpoint.pkl"
    episode_path = directory / "mine_outcomes.jsonl"
    episode_rows = load_episode_log(episode_path)
    if state_path.exists():
        with state_path.open("rb") as handle:
            state = pickle.load(handle)
        if state["configuration_id"] != config_id:
            raise ValueError("Tuning checkpoint configuration changed; preserve it and use a new directory")
        es = state["es"]
        generation, candidate_index = state["generation"], state["candidate_index"]
        population, scores, best = state["population"], state["scores"], state["best"]
    else:
        es = cma.CMAEvolutionStrategy(
            np.full(len(domains(name)), .5), .25,
            {"bounds": [0, 1], "popsize": POPULATION, "seed": 1,
             "maxiter": GENERATIONS, "verbose": -9, "verb_disp": 0, "verb_log": 0})
        generation, candidate_index, population, scores, best = 0, 0, [], [], None
        state = dict(configuration_id=config_id, es=es, generation=generation,
                     candidate_index=candidate_index, population=population,
                     scores=scores, best=best)
        atomic_pickle(state_path, state)

    permutation = np.random.default_rng(1).permutation(TUNE_SEEDS)
    while generation < GENERATIONS:
        if not population:
            population = [np.asarray(row, dtype=float) for row in es.ask()]
            candidate_index, scores = 0, []
            state.update(es=es, generation=generation, candidate_index=candidate_index,
                         population=population, scores=scores, best=best)
            atomic_pickle(state_path, state)
        mines = [int(x) for x in permutation[(generation % 10) * MINES_PER_CANDIDATE:
                                               (generation % 10 + 1) * MINES_PER_CANDIDATE]]
        while candidate_index < POPULATION:
            theta = population[candidate_index]
            params = decode(name, theta)
            result_rows = []
            for seed in mines:
                key = (generation, candidate_index, seed)
                row = episode_rows.get(key)
                if row is None:
                    row = evaluate(size, name, params, seed)
                    row.update(generation=generation, candidate=candidate_index,
                               parameters=params, configuration_id=config_id)
                    append_jsonl(episode_path, row)
                    episode_rows[key] = row
                result_rows.append(row)
            score = float(np.mean([row["profit"] for row in result_rows]))
            candidate = dict(generation=generation, candidate=candidate_index, theta=theta.tolist(),
                             parameters=params, mean_profit=score,
                             seeds=[dict(seed=row["seed"], profit=row["profit"],
                                         tonnes_per_hour=row["tonnes_per_hour"],
                                         dispatch_timeout_rate=row["dispatch_timeout_rate"],
                                         runtime_seconds=row["runtime_seconds"])
                                    for row in result_rows])
            scores.append(-score)
            if best is None or score > best["mean_profit"]:
                best = candidate
            candidate_index += 1
            state.update(es=es, generation=generation, candidate_index=candidate_index,
                         population=population, scores=scores, best=best)
            atomic_pickle(state_path, state)
            print(f"{WORLD} size={size} policy={name} generation={generation + 1}/{GENERATIONS} "
                  f"candidate={candidate_index}/{POPULATION} mean={score:,.0f}", flush=True)
        es.tell(population, scores)
        generation += 1
        population, candidate_index, scores = [], 0, []
        state.update(es=es, generation=generation, candidate_index=candidate_index,
                     population=population, scores=scores, best=best)
        atomic_pickle(state_path, state)

    atomic_json(directory / "selected_policy.json", dict(world=WORLD, size=size, policy=name,
                                                        best=best, configuration_id=config_id))
    records_path = directory / "candidate_summary.jsonl"
    with records_path.open("w") as handle:
        groups = {}
        for row in episode_rows.values():
            key = row["generation"], row["candidate"]
            groups.setdefault(key, []).append(row)
        for (gen, candidate_id), rows in sorted(groups.items()):
            rows.sort(key=lambda r: r["seed"])
            record = dict(generation=gen, candidate=candidate_id,
                          parameters=rows[0]["parameters"],
                          mean_profit=float(np.mean([r["profit"] for r in rows])),
                          seeds=[dict(seed=r["seed"], profit=r["profit"]) for r in rows])
            handle.write(json.dumps(record, allow_nan=False) + "\n")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[4, 6, 8])
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    args = parser.parse_args()
    for size in args.sizes:
        if len(args.policies) == 1:
            name = args.policies[0]
            selected = tune_one(size, name)
            print(f"Selected {WORLD} size={size} policy={name}: {selected['mean_profit']:,.0f}", flush=True)
            continue
        with ProcessPoolExecutor(max_workers=min(4, len(args.policies))) as pool:
            futures = {pool.submit(tune_one, size, name): name for name in args.policies}
            for future in as_completed(futures):
                name = futures[future]
                selected = future.result()
                print(f"Selected {WORLD} size={size} policy={name}: {selected['mean_profit']:,.0f}", flush=True)


if __name__ == "__main__":
    main()
