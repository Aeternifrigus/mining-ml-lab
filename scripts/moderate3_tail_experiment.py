"""Run the preregistered Moderate 3 experiment with an unopened final split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path

import numpy as np
from scipy.stats import trim_mean

from train_multispec_rl_v3 import create_moderate3_params, train_qualified_reclaim
from audit_moderate3 import ConstantDraw, Idle
from cmaes_tune_moderate3 import FixedReclaimOffsets, tune_reclaim_offsets
from minerl.multispec import MultiSpecSim, make_multispec_mine_and_scenario
from minerl.multispec_rules import run_episode
from minerl.rl_multispec import MultiSpecRLAgent, run_rl_episode

SCENARIO = "moderate3_tail_v1"
VALIDATION = list(range(100, 140))
FINAL = list(range(700, 780))
DRAWS = (0.20, 0.35, 0.50, 0.65)


def params():
    p = create_moderate3_params()
    p.band_penalty = 0.005
    return p


@lru_cache(maxsize=180)
def frozen_inputs(seed):
    mine, scenario = make_multispec_mine_and_scenario(seed, params())
    np.clip(scenario.true_specs[..., 0], 0, 100, out=scenario.true_specs[..., 0])
    return mine, scenario


def scenario_factory(seed, p):
    return frozen_inputs(seed)


class ReclaimOracle:
    """Search the preregistered one-pile neighborhood on the exact simulator."""

    def __init__(self, p, offsets):
        self.rule = FixedReclaimOffsets(p, offsets)
        self.levels = (*p.phi_levels, 1.0)

    def act(self, sim):
        dig, assignment, baseline, drill = self.rule.act(sim)

        def reward(phi):
            # Immutable episode inputs and historical logs need no deep copy.
            memo = {id(sim.mine): sim.mine, id(sim.scen): sim.scen, id(sim.p): sim.p,
                    id(sim.log): []}
            trial = deepcopy(sim, memo)
            return trial.step(dig, assignment, phi, drill)[0]

        best = baseline
        best_reward = reward(baseline)
        for pile in range(1, sim.p.n_stockpiles):
            for level in self.levels:
                if level == baseline[pile]:
                    continue
                candidate = baseline.copy()
                candidate[pile] = level
                value = reward(candidate)
                if value > best_reward:
                    best, best_reward = candidate, value
        return dig, assignment, best, drill


def rule_profit(task):
    name, argument, seed = task
    p = params()
    if name == "tuned":
        rule = FixedReclaimOffsets(p, argument)
    elif name == "constant":
        rule = ConstantDraw(p, argument)
    elif name == "oracle":
        rule = ReclaimOracle(p, argument)
    else:
        rule = Idle()
    return run_episode(rule, MultiSpecSim(*frozen_inputs(seed), p))


def paired(first, second):
    differences = np.asarray(first) - np.asarray(second)
    rng = np.random.default_rng(20261202)
    sample = differences[rng.integers(len(differences), size=(20_000, len(differences)))]
    return {
        "mean": float(differences.mean()),
        "median": float(np.median(differences)),
        "mean_ci95": np.percentile(sample.mean(axis=1), [2.5, 97.5]).tolist(),
        "median_ci95": np.percentile(np.median(sample, axis=1), [2.5, 97.5]).tolist(),
        "loss_rate": float(np.mean(differences < 0)),
    }


def summarize(values, seeds):
    worst = int(np.argmin(values))
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "trimmed_mean_10pct": float(trim_mean(values, 0.10)),
        "worst_seed": seeds[worst],
        "worst_profit": float(values[worst]),
        "loss_rate": float(np.mean(np.asarray(values) < 0)),
    }


def save(output, suffix, data, mode="w"):
    with (output / f"{SCENARIO}_{suffix}.json").open(mode) as file:
        json.dump({"scenario": SCENARIO, **data}, file, indent=2, allow_nan=False)
        file.write("\n")


def train_worker(task):
    offsets, output, seed = task
    return train_qualified_reclaim(params(), scenario_factory, offsets, output, SCENARIO, seed)


def final_test(pool, output, offsets, draw, checkpoints):
    import torch

    # Reserve the one-time test before opening any final seeds.
    save(output, "final_opened", {"seeds": FINAL, "selected_constant": draw,
                                  "checkpoints": [path.name for path in checkpoints]}, mode="x")
    p = params()
    profits = {}
    for name, argument in (("tuned", offsets), ("constant", draw), ("idle", None)):
        profits[name] = list(pool.map(rule_profit, [(name, argument, seed) for seed in FINAL]))
    torch.set_num_threads(1)
    for index, checkpoint in enumerate(checkpoints):
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        agent = MultiSpecRLAgent(p, state["config"])
        agent.net.load_state_dict(state["net"])
        profits[f"ppo_{index}"] = [
            run_rl_episode(agent, MultiSpecSim(*frozen_inputs(seed), p), deterministic=True, train=False)
            for seed in FINAL
        ]
    results = {}
    for index in range(3):
        comparisons = {
            name: paired(profits[f"ppo_{index}"], profits[name])
            for name in ("tuned", "constant", "idle")
        }
        passed = all(comparisons[name][metric][0] > 0
                     for name in ("tuned", "constant") for metric in ("mean_ci95", "median_ci95"))
        results[str(index)] = {"comparisons": comparisons, "passed": passed}
    save(output, "final", {
        "seeds": FINAL, "selected_constant": draw, "profits": profits,
        "summary": {name: summarize(values, FINAL) for name, values in profits.items()},
        "rl": results, "passed": sum(row["passed"] for row in results.values()) >= 2,
    }, mode="x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = Path("results/multispec") / SCENARIO
    output.mkdir(parents=True, exist_ok=True)
    if (output / f"{SCENARIO}_final_opened.json").exists():
        raise SystemExit("Final seeds were already opened")
    p = params()
    save(output, "parameters", {"parameters": p.to_dict(), "true_fe_clip": [0, 100]})
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        def evaluate(candidates, seeds):
            tasks = [("tuned", candidate, seed) for candidate in candidates for seed in seeds]
            return np.array(list(pool.map(rule_profit, tasks, chunksize=4))).reshape(len(candidates), len(seeds))

        def record(generation, seeds, candidates, profits, winner, validation):
            path = output / f"{SCENARIO}_cmaes.jsonl"
            with path.open("a") as file:
                file.write(json.dumps({
                    "scenario": SCENARIO, "generation": generation, "training_seeds": seeds,
                    "candidates": np.asarray(candidates).tolist(), "training_profits": profits.tolist(),
                    "winner": winner, "validation_profits": validation.tolist(),
                }) + "\n")
            print(f"CMA-ES generation {generation + 1}/100, validation profit {validation.mean():,.0f}", flush=True)

        validation_path = output / f"{SCENARIO}_validation.json"
        if validation_path.exists():
            record_data = json.loads(validation_path.read_text())
            offsets = np.asarray(record_data["offsets"])
            draw = record_data["selected_constant"]
            tuned = record_data["profits"]["tuned"]
            gate = record_data["gate"]
        else:
            offsets = tune_reclaim_offsets(p, evaluate, 1, record)
            tuned = evaluate([offsets], VALIDATION)[0].tolist()
            idle = list(pool.map(rule_profit, [("idle", None, seed) for seed in VALIDATION]))
            constants = {
                draw: list(pool.map(rule_profit, [("constant", draw, seed) for seed in VALIDATION]))
                for draw in DRAWS
            }
            draw = max(constants, key=lambda value: np.mean(constants[value]))
            gate = paired(tuned, idle)
            gate["passed"] = gate["mean_ci95"][0] > 0 and gate["loss_rate"] < 0.10
            save(output, "validation", {
                "seeds": VALIDATION, "offsets": offsets.tolist(), "selected_constant": draw,
                "profits": {"tuned": tuned, "idle": idle, "constants": constants}, "gate": gate,
            }, mode="x")
        print(f"Conventional validation gate: {gate}", flush=True)

        headroom_path = output / f"{SCENARIO}_headroom.json"
        if not headroom_path.exists():
            oracle = list(pool.map(rule_profit, [("oracle", offsets, seed) for seed in VALIDATION]))
            headroom = paired(oracle, tuned)
            save(output, "headroom", {"seeds": VALIDATION, "oracle_profits": oracle,
                                      "tuned_profits": tuned, "comparison": headroom}, mode="x")
            print(f"Reclaim headroom: {headroom}", flush=True)
        if not gate["passed"]:
            print("STOP: conventional validation gate failed. Final seeds remain unopened.", flush=True)
            return
        checkpoints = list(pool.map(train_worker, [(offsets, output, seed) for seed in range(3)]))
        final_test(pool, output, offsets, draw, checkpoints)


if __name__ == "__main__":
    main()
