"""Run Drift V2 only after the recorded failure of Drift V1 Route 1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path

import numpy as np

from drift_experiment import DIMENSIONS, Idle, fit_ppo, params, tune
from drift_routes import ROOT as ROUTE_1, final_test, qualify
from minerl.drift_planner import CachedDriftRule, CachedInformedRule, planned_episode
from minerl.drift_v2 import DriftV2Sim, v2_inputs
from minerl.multispec_rules import run_episode

ID = "drift_v2"
OUT = Path("results") / ID
TRAIN = np.arange(2000, 2100)
VALIDATION = list(range(2100, 2140))
FINAL = list(range(2200, 2280))


@lru_cache(maxsize=180)
def inputs(seed):
    return v2_inputs(seed, params())


def simulator(seed):
    return DriftV2Sim(*inputs(seed), params())


@lru_cache(maxsize=180)
def rule_caches(seed):
    return {}, {}


def episode(task):
    name, theta, seed = task
    p = params()
    if name in DIMENSIONS:
        rule = CachedDriftRule(p, name, theta)
    elif name == "informed":
        rule = CachedInformedRule(p, theta)
    elif name == "idle":
        rule = Idle()
    else:
        raise ValueError(f"Unknown policy: {name}")
    if name != "idle":
        rule.mining_cache, rule.dispatch_cache = rule_caches(seed)
    return run_episode(rule, simulator(seed))


def evaluate(pool, kind, theta, seeds):
    return list(pool.map(episode, [(kind, theta, seed) for seed in seeds], chunksize=4))


def rolling_task(task):
    seed, horizon, adaptive, informed = task
    return dict(seed=seed, horizon=horizon, **planned_episode(simulator(seed), adaptive, informed, horizon))


def make_agent(theta):
    from drift_ppo import make_agent as build

    return build(params(), theta, history_length=8)


def ppo_worker(task):
    return fit_ppo(*task, train=TRAIN, validation=VALIDATION, output=OUT, scenario=ID,
                   sim_factory=simulator, build_agent=make_agent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prior = json.loads((ROUTE_1 / "validation.json").read_text())
    if not prior["valid"] or prior["passed"]:
        raise SystemExit("Drift V2 requires a valid, failed Route 1 gate")
    if (OUT / "final_opened.json").exists():
        raise SystemExit("Drift V2 final seeds already opened")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tuned = OUT / f"{ID}_tuned.json"
        historical = json.loads(tuned.read_text())["policies"] if tuned.exists() else tune(
            pool, dimensions={**DIMENSIONS, "informed": 9}, training=TRAIN, validation_seeds=VALIDATION,
            task=episode, output=OUT, scenario=ID,
        )
        best = {kind: row["theta"] for kind, row in historical.items()}
        validation_file = OUT / "validation.json"
        if validation_file.exists():
            result = json.loads(validation_file.read_text())
        else:
            others = {name: historical[name]["profits"] for name in ("static", "constant")}
            others["idle"] = evaluate(pool, "idle", None, VALIDATION)
            result = qualify(pool, OUT, TRAIN, VALIDATION, best["adaptive"], best["informed"], ID,
                             known_adaptive=historical["adaptive"]["profits"], task=rolling_task,
                             other_profits=others)
        if not result["passed"]:
            print("Route 2 failed. No PPO training or final evaluation. No third world.", flush=True)
            return
        checkpoints = list(pool.map(ppo_worker, [(best["adaptive"], seed) for seed in range(3)]))
        final_test(pool, OUT, best, checkpoints, result["horizon"], FINAL, evaluate, rolling_task,
                   make_agent, simulator, ID)


if __name__ == "__main__":
    main()
