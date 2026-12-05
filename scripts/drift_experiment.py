"""Run preregistered Drift V1 experiments without opening final seeds before the gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
from scipy.stats import trim_mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_multispec_rl_v3 import create_moderate3_params
from minerl.drift import DriftOracle, DriftRule, DriftSim, RegimeInformedRule, drift_inputs
from minerl.multispec_rules import run_episode

ID = "drift_v1"
TRAIN = np.arange(1000, 1100)
VALIDATION = list(range(1100, 1140))
FINAL = list(range(1200, 1280))
DIMENSIONS = {"static": 3, "adaptive": 4, "constant": 1}
OUT = Path("results") / ID


@lru_cache(maxsize=1)
def params():
    p = create_moderate3_params()
    p.band_penalty = 0.005
    return p


@lru_cache(maxsize=180)
def inputs(seed):
    return drift_inputs(seed, params())


def simulator(seed):
    return DriftSim(*inputs(seed), params())


class Idle:
    def act(self, sim):
        return np.zeros(sim.K), np.zeros(sim.K, dtype=int), 0.0, None


def episode(task):
    kind, theta, seed = task
    p = params()
    if kind in DIMENSIONS:
        rule = DriftRule(p, kind, theta)
    elif kind == "ceiling":
        rule = RegimeInformedRule(p, theta)
    elif kind in ("oracle", "blind"):
        rule = DriftOracle(p, theta, blind=kind == "blind")
    elif kind == "idle":
        rule = Idle()
    else:
        raise ValueError(f"Unknown policy: {kind}")
    return run_episode(rule, simulator(seed))


def evaluate(pool, kind, theta, seeds):
    return list(pool.map(episode, [(kind, theta, seed) for seed in seeds], chunksize=4))


def save(name, value, mode="x", output=OUT, scenario=ID):
    with (output / f"{scenario}_{name}.json").open(mode) as file:
        json.dump({"scenario": scenario, **value}, file, indent=2, allow_nan=False)
        file.write("\n")


def paired(first, second):
    difference = np.asarray(first) - np.asarray(second)
    rng = np.random.default_rng(20261203)
    sample = difference[rng.integers(len(difference), size=(20_000, len(difference)))]
    return dict(mean=float(difference.mean()), median=float(np.median(difference)),
                mean_ci95=np.percentile(sample.mean(axis=1), [2.5, 97.5]).tolist(),
                median_ci95=np.percentile(np.median(sample, axis=1), [2.5, 97.5]).tolist(),
                loss_rate=float(np.mean(difference < 0)))


def summary(profits, seeds):
    worst = int(np.argmin(profits))
    return dict(mean=float(np.mean(profits)), median=float(np.median(profits)),
                trimmed_mean_10pct=float(trim_mean(profits, 0.10)), worst_seed=seeds[worst],
                worst_profit=profits[worst], loss_rate=float(np.mean(np.asarray(profits) < 0)))


def tune(pool, *, dimensions=DIMENSIONS, training=TRAIN, validation_seeds=VALIDATION,
         task=episode, output=OUT, scenario=ID):
    import cma

    class OneDimensionalCMA(cma.CMAEvolutionStrategy):
        def _stds_into_limits(self, warn=False):
            # pycma 4.6 cannot set the sole diagonal scale through set_i.
            # In one dimension the global sigma controls the same scalar deviation.
            if self.N != 1:
                return super()._stds_into_limits(warn)
            deviation = self.stds[0]
            lower = float(np.asarray(self.opts["minstd"]).flat[0])
            upper = float(np.asarray(self.opts["maxstd"]).flat[0])
            tolerance = np.exp(1e-4) if self.countiter <= 2 else 1.0
            limit = lower if deviation < lower else upper if deviation > upper * tolerance else deviation
            if deviation > 0 and np.isfinite(limit):
                ratio = limit / deviation
                self.sigma *= ratio
                self.pc2[0] *= ratio

    strategies = {
        kind: OneDimensionalCMA(
            [0.5] * dimension, 0.25,
            {"bounds": [0.0, 1.0], "popsize": 12, "seed": 1, "verbose": -9},
        )
        for kind, dimension in dimensions.items()
    }
    order = np.random.default_rng(1).permutation(training).tolist()
    best = {}
    path = output / f"{scenario}_cmaes.jsonl"
    previous = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            previous[row["generation"], row["policy"]] = row
        if len(previous) % len(dimensions):
            raise RuntimeError("CMA log ends inside a generation")
    with path.open("a", buffering=1) as log:
        for generation in range(100):
            start = generation % 10 * 10
            mines = order[start:start + 10]
            candidates = {kind: strategy.ask() for kind, strategy in strategies.items()}
            replay = generation * len(dimensions) < len(previous)
            if replay:
                for kind, group in candidates.items():
                    np.testing.assert_array_equal(group, previous[generation, kind]["candidates"])
                outcomes = np.array([previous[generation, kind]["training_profits"] for kind in dimensions])
            else:
                tasks = [(kind, theta, seed) for kind, group in candidates.items()
                         for theta in group for seed in mines]
                outcomes = np.array(list(pool.map(task, tasks, chunksize=4))).reshape(len(dimensions), 12, 10)
            winners = {}
            for (kind, group), scores in zip(candidates.items(), outcomes):
                objectives = -scores.mean(axis=1)
                strategies[kind].tell(group, objectives.tolist())
                winners[kind] = int(np.argmin(objectives))
            if replay:
                validation = np.array([previous[generation, kind]["validation_profits"] for kind in dimensions])
            else:
                tasks = [(kind, candidates[kind][winner], seed)
                         for kind, winner in winners.items() for seed in validation_seeds]
                validation = np.array(list(pool.map(task, tasks, chunksize=4))).reshape(len(dimensions), len(validation_seeds))
            for (kind, winner), scores, values in zip(winners.items(), outcomes, validation):
                theta = candidates[kind][winner].tolist()
                if kind not in best or values.mean() > np.mean(best[kind]["profits"]):
                    best[kind] = dict(theta=theta, profits=values.tolist(), generation=generation)
                if not replay:
                    log.write(json.dumps(dict(scenario=scenario, generation=generation, policy=kind, seeds=mines,
                                              candidates=np.array(candidates[kind]).tolist(),
                                              training_profits=scores.tolist(), winner=winner,
                                              validation_profits=values.tolist())) + "\n")
            print(f"Generation {generation + 1}/100, validation best: "
                  + ", ".join(f"{kind} {np.mean(row['profits']):,.0f}" for kind, row in best.items()), flush=True)
    save("tuned", {"policies": best, "validation_seeds": validation_seeds}, output=output, scenario=scenario)
    return best


def gate(pool, best):
    static = best["static"]["profits"]
    theta = best["static"]["theta"]
    idle = evaluate(pool, "idle", None, VALIDATION)
    oracle = evaluate(pool, "oracle", theta, VALIDATION)
    blind = evaluate(pool, "blind", theta, VALIDATION)
    gap = paired(oracle, static)
    floor = paired(static, idle)
    mean_base, median_base = float(np.mean(static)), float(np.median(static))
    mean_gain = gap["mean"] / mean_base if mean_base > 0 else None
    median_gain = gap["median"] / median_base if median_base > 0 else None
    passed = (mean_gain is not None and median_gain is not None
              and mean_gain > 0.05 and median_gain > 0.05
              and gap["mean_ci95"][0] > 0 and gap["median_ci95"][0] > 0
              and floor["mean_ci95"][0] > 0)
    profits = {kind: row["profits"] for kind, row in best.items()}
    profits.update(idle=idle, oracle=oracle, blind=blind)
    result = dict(seeds=VALIDATION, profits=profits, summaries={
        kind: summary(values, VALIDATION) for kind, values in profits.items()
    }, oracle_minus_static=gap, static_minus_idle=floor, oracle_minus_blind=paired(oracle, blind),
        adaptive_minus_static=paired(profits["adaptive"], static), mean_gain=mean_gain,
        median_gain=median_gain, passed=passed)
    save("gate", result)
    print(f"Validation gate: {passed}. Oracle vs static: {gap}. Relative gain: {mean_gain}, {median_gain}", flush=True)
    return result


def make_agent(theta):
    # Import Torch only in processes that perform policy training or evaluation.
    from drift_ppo import make_agent as build

    return build(params(), theta)


def fit_ppo(theta, seed, *, train, validation, output, scenario, sim_factory, build_agent):
    import torch

    from minerl.rl_multispec import run_rl_episode

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    agent = build_agent(theta)
    checkpoint = output / f"{scenario}_ppo_seed_{seed}.pt"
    best = -np.inf
    with (output / f"{scenario}_ppo_seed_{seed}.jsonl").open("x", buffering=1) as log:
        for update in range(626):
            if update % 10 == 0 or update == 625:
                scores = [run_rl_episode(agent, sim_factory(mine), deterministic=True, train=False)
                          for mine in validation]
                log.write(json.dumps(dict(scenario=scenario, training_seed=seed, update=update,
                                          validation_profits=scores)) + "\n")
                value = np.mean(scores)
                print(f"PPO seed {seed}, update {update}/625, validation mean {value:,.0f}", flush=True)
                if value > best:
                    best = value
                    torch.save({"net": agent.net.state_dict(), "update": update}, checkpoint)
            if update == 625:
                break
            agent.config.entropy_coef = 0.01 * (1 - update / 624)
            for mine in rng.choice(train, 16, replace=False):
                run_rl_episode(agent, sim_factory(int(mine)), train=True)
    return str(checkpoint)


def ppo_worker(task):
    return fit_ppo(*task, train=TRAIN, validation=VALIDATION, output=OUT, scenario=ID,
                   sim_factory=simulator, build_agent=make_agent)


def final_test(pool, best, checkpoints):
    import torch

    from minerl.rl_multispec import run_rl_episode

    save("final_opened", {"seeds": FINAL, "checkpoints": checkpoints})
    profits = {kind: evaluate(pool, kind, row["theta"], FINAL) for kind, row in best.items()}
    reference = "ceiling" if "ceiling" in best else "oracle"
    if reference == "oracle":
        profits["oracle"] = evaluate(pool, "oracle", best["static"]["theta"], FINAL)
    profits["idle"] = evaluate(pool, "idle", None, FINAL)
    torch.set_num_threads(1)
    for seed, checkpoint in enumerate(checkpoints):
        agent = make_agent(best["adaptive"]["theta"])
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        agent.net.load_state_dict(state["net"])
        profits[f"ppo_{seed}"] = [
            run_rl_episode(agent, simulator(mine), deterministic=True, train=False) for mine in FINAL
        ]
    results = {kind: summary(values, FINAL) for kind, values in profits.items()}
    gap = results[reference]["mean"] - results["static"]["mean"]
    for row in results.values():
        row[f"fraction_{reference}_gap_closed"] = (row["mean"] - results["static"]["mean"]) / gap if gap > 0 else None
    comparisons = {f"ppo_{seed}": {reference: paired(profits[f"ppo_{seed}"], profits[reference])
                   for reference in ("static", "adaptive", "constant", "idle")} for seed in range(3)}
    tiers = {name: {
        seed: row[reference]["mean_ci95"][0] > 0 and row[reference]["median_ci95"][0] > 0
        for seed, row in comparisons.items()
    } for name, reference in (("A", "static"), ("B", "adaptive"))}
    save("final", dict(seeds=FINAL, profits=profits, summaries=results, comparisons=comparisons,
                       tier_seeds=tiers, tier_pass={name: sum(row.values()) >= 2 for name, row in tiers.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / f"{ID}_final_opened.json").exists():
        raise SystemExit("Final seeds already opened")
    if not (OUT / f"{ID}_parameters.json").exists():
        save("parameters", {"base_parameters": params().to_dict(), "scenario_document": "docs/experiments/DRIFT_V1_SCENARIO.md"})
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tuned = OUT / f"{ID}_tuned.json"
        best = json.loads(tuned.read_text())["policies"] if tuned.exists() else tune(pool)
        gate_file = OUT / f"{ID}_gate.json"
        result = json.loads(gate_file.read_text()) if gate_file.exists() else gate(pool, best)
        if not result["passed"]:
            print("STOP: validation gate failed. PPO and final evaluation did not run.", flush=True)
            return
        checkpoints = list(pool.map(ppo_worker, [(best["adaptive"]["theta"], seed) for seed in range(3)]))
        final_test(pool, best, checkpoints)


if __name__ == "__main__":
    main()
