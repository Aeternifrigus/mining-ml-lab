"""Qualify the preregistered regime-informed reference for Drift V1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

import numpy as np

from drift_experiment import (
    FINAL, ID, OUT, TRAIN, VALIDATION, episode, evaluate, final_test, paired, ppo_worker, save, summary,
)

AMENDMENT = "regime_informed"


def tune_ceiling(pool):
    import cma

    strategy = cma.CMAEvolutionStrategy(
        [0.5] * 9, 0.25, {"bounds": [0.0, 1.0], "popsize": 12, "seed": 1, "verbose": -9},
    )
    order = np.random.default_rng(1).permutation(TRAIN).tolist()
    best = None
    path = OUT / f"{ID}_amendment_cmaes.jsonl"
    previous = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    with path.open("a", buffering=1) as log:
        for generation in range(100):
            start = generation % 10 * 10
            seeds = order[start:start + 10]
            candidates = strategy.ask()
            replay = generation < len(previous)
            if replay:
                row = previous[generation]
                np.testing.assert_array_equal(candidates, row["candidates"])
                assert row["generation"] == generation and row["seeds"] == seeds
                profits = np.asarray(row["training_profits"])
            else:
                tasks = [("ceiling", theta, seed) for theta in candidates for seed in seeds]
                profits = np.asarray(list(pool.map(episode, tasks, chunksize=4))).reshape(12, 10)
            objectives = -profits.mean(axis=1)
            strategy.tell(candidates, objectives.tolist())
            winner = int(np.argmin(objectives))
            theta = np.asarray(candidates[winner]).tolist()
            if replay:
                assert row["winner"] == winner
                validation = row["validation_profits"]
            else:
                validation = evaluate(pool, "ceiling", theta, VALIDATION)
                log.write(json.dumps(dict(scenario=ID, amendment=AMENDMENT, generation=generation,
                                          seeds=seeds, candidates=np.asarray(candidates).tolist(),
                                          training_profits=profits.tolist(), winner=winner,
                                          validation_profits=validation)) + "\n")
            if best is None or np.mean(validation) > np.mean(best["profits"]):
                best = dict(theta=theta, profits=validation, generation=generation)
            print(f"Ceiling generation {generation + 1}/100, best validation "
                  f"{np.mean(best['profits']):,.0f}", flush=True)
    save("amendment_tuned", dict(amendment=AMENDMENT, validation_seeds=VALIDATION, ceiling=best))
    return best


def amended_gate(best, original_gate):
    profits = {kind: row["profits"] for kind, row in best.items()}
    profits["idle"] = original_gate["profits"]["idle"]
    static = profits["static"]
    gap = paired(profits["ceiling"], static)
    floor = paired(static, profits["idle"])
    mean_base = float(np.mean(static))
    median_base = float(np.median(static))
    mean_gain = gap["mean"] / mean_base if mean_base > 0 else None
    median_gain = gap["median"] / median_base if median_base > 0 else None
    passed = (mean_gain is not None and median_gain is not None
              and mean_gain > 0.05 and median_gain > 0.05
              and gap["mean_ci95"][0] > 0 and gap["median_ci95"][0] > 0
              and floor["mean_ci95"][0] > 0)
    result = dict(amendment=AMENDMENT, seeds=VALIDATION, profits=profits,
                  summaries={kind: summary(values, VALIDATION) for kind, values in profits.items()},
                  ceiling_minus_static=gap, static_minus_idle=floor,
                  ceiling_minus_adaptive=paired(profits["ceiling"], profits["adaptive"]),
                  adaptive_minus_static=paired(profits["adaptive"], static),
                  mean_gain=mean_gain, median_gain=median_gain, passed=passed)
    save("amendment_gate", result)
    print(f"Amended validation gate: {passed}. Ceiling versus static: {gap}. "
          f"Relative gain: {mean_gain}, {median_gain}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if (OUT / f"{ID}_final_opened.json").exists():
        raise SystemExit("Final seeds already opened")
    old_tuning = json.loads((OUT / f"{ID}_tuned.json").read_text())
    old_gate = json.loads((OUT / f"{ID}_gate.json").read_text())
    if old_tuning["validation_seeds"] != VALIDATION or old_gate["seeds"] != VALIDATION:
        raise ValueError("Existing validation seeds do not match preregistration")
    best = old_tuning["policies"]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tuned = OUT / f"{ID}_amendment_tuned.json"
        best["ceiling"] = json.loads(tuned.read_text())["ceiling"] if tuned.exists() else tune_ceiling(pool)
        gate_file = OUT / f"{ID}_amendment_gate.json"
        result = json.loads(gate_file.read_text()) if gate_file.exists() else amended_gate(best, old_gate)
        if not result["passed"]:
            print("STOP: amended validation gate failed. PPO did not run and final seeds remain unopened.", flush=True)
            return
        checkpoints = list(pool.map(ppo_worker, [(best["adaptive"]["theta"], seed) for seed in range(3)]))
        if set(VALIDATION) & set(FINAL):
            raise ValueError("Validation and final partitions overlap")
        final_test(pool, best, checkpoints)


if __name__ == "__main__":
    main()
