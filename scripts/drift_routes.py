"""Run the preregistered guarded rolling-horizon Drift V1 qualification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

from drift_experiment import FINAL, TRAIN, VALIDATION, OUT, evaluate, make_agent, paired, ppo_worker, simulator, summary
from minerl.drift_planner import TOLERANCE, planned_episode

ROOT = OUT / "route1"


def rolling_task(task):
    seed, horizon, adaptive, informed = task
    return dict(seed=seed, horizon=horizon, **planned_episode(simulator(seed), adaptive, informed, horizon))


def save(root, name, data):
    with (root / f"{name}.json").open("x") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def qualify(pool, root, train, validation, adaptive, informed, scenario, known_adaptive=None,
            task=rolling_task, other_profits=None):
    rows = []
    for horizon in range(4, 9):
        path = root / f"horizon_{horizon}_tuning.json"
        if path.exists():
            outcomes = json.loads(path.read_text())["episodes"]
        else:
            outcomes = list(pool.map(task, [(int(seed), horizon, adaptive, informed) for seed in train]))
            save(root, f"horizon_{horizon}_tuning", {"scenario": scenario, "episodes": outcomes})
        rows.append((horizon, float(np.mean([row["planner"] for row in outcomes]))))
        print(f"Planner H={horizon}, tuning profit {rows[-1][1]:,.0f}", flush=True)
    horizon = max(rows, key=lambda row: row[1])[0]
    outcomes = list(pool.map(task, [(seed, horizon, adaptive, informed) for seed in validation]))
    reference = [row["adaptive"] for row in outcomes]
    if known_adaptive is not None:
        np.testing.assert_allclose(reference, known_adaptive, atol=TOLERANCE, rtol=0)
    profits = [row["planner"] for row in outcomes]
    valid = all(profit + TOLERANCE >= base for profit, base in zip(profits, reference))
    gap = paired(profits, reference)
    mean_base, median_base = float(np.mean(reference)), float(np.median(reference))
    relative_mean = gap["mean"] / mean_base if mean_base > 0 else None
    relative_median = gap["median"] / median_base if median_base > 0 else None
    passed = (valid and relative_mean is not None and relative_median is not None
              and relative_mean > 0.05 and relative_median > 0.05
              and gap["mean_ci95"][0] > 0 and gap["median_ci95"][0] > 0)
    strongest = "adaptive"
    strongest_gap = gap
    if other_profits:
        references = {"adaptive": reference, **other_profits}
        strongest = max(references, key=lambda name: np.mean(references[name]))
        strongest_gap = paired(profits, references[strongest])
        if strongest != "adaptive":
            baseline = references[strongest]
            passed = (passed and np.mean(baseline) > 0 and np.median(baseline) > 0
                      and strongest_gap["mean"] > 0.05 * np.mean(baseline)
                      and strongest_gap["median"] > 0.05 * np.median(baseline)
                      and strongest_gap["mean_ci95"][0] > 0 and strongest_gap["median_ci95"][0] > 0)
    result = dict(scenario=scenario, seeds=validation, horizon=horizon, tuning_means=rows,
                  valid=valid, passed=passed, relative_mean=relative_mean, relative_median=relative_median,
                  planner_minus_adaptive=gap, strongest_rule=strongest, planner_minus_strongest=strongest_gap,
                  planner=summary(profits, validation),
                  adaptive=summary(reference, validation), episodes=outcomes)
    save(root, "validation", result)
    print(f"Validation gate: {passed}, valid: {valid}, horizon: {horizon}, paired: {gap}", flush=True)
    if not valid:
        raise RuntimeError("Planner invalid on validation. Repair the implementation before applying the gate.")
    return result


def final_test(pool, root, best, checkpoints, horizon, final, evaluate_rule, rolling, build_agent, sim_factory,
               scenario):
    import torch

    from minerl.rl_multispec import run_rl_episode

    save(root, "final_opened", dict(scenario=scenario, seeds=final, checkpoints=checkpoints))
    profits = {kind: evaluate_rule(pool, kind, theta, final) for kind, theta in best.items()
               if kind in ("static", "adaptive", "constant")}
    profits["idle"] = evaluate_rule(pool, "idle", None, final)
    planner = list(pool.map(rolling, [(seed, horizon, best["adaptive"], best["informed"]) for seed in final]))
    profits["planner"] = [row["planner"] for row in planner]
    torch.set_num_threads(1)
    for seed, checkpoint in enumerate(checkpoints):
        agent = build_agent(best["adaptive"])
        agent.net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["net"])
        profits[f"ppo_{seed}"] = [
            run_rl_episode(agent, sim_factory(mine), deterministic=True, train=False) for mine in final
        ]
    summaries = {kind: summary(values, final) for kind, values in profits.items()}
    static = summaries["static"]["mean"]
    gap = summaries["planner"]["mean"] - static
    for row in summaries.values():
        row["fraction_planner_gap_closed"] = (row["mean"] - static) / gap if gap > 0 else None
    comparisons = {f"ppo_{seed}": {reference: paired(profits[f"ppo_{seed}"], profits[reference])
                   for reference in ("static", "adaptive", "constant", "idle")} for seed in range(3)}
    tiers = {name: {
        seed: row[reference]["mean_ci95"][0] > 0 and row[reference]["median_ci95"][0] > 0
        for seed, row in comparisons.items()
    } for name, reference in (("A", "static"), ("B", "adaptive"))}
    save(root, "final", dict(scenario=scenario, seeds=final, profits=profits, summaries=summaries,
                            ppo_comparisons=comparisons, tier_seeds=tiers,
                            tier_pass={name: sum(row.values()) >= 2 for name, row in tiers.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "final_opened.json").exists() or (OUT / "drift_v1_final_opened.json").exists():
        raise SystemExit("Drift V1 final seeds already opened")
    historical = json.loads((OUT / "drift_v1_tuned.json").read_text())["policies"]
    best = {kind: row["theta"] for kind, row in historical.items()}
    best["informed"] = json.loads((OUT / "drift_v1_amendment_tuned.json").read_text())["ceiling"]["theta"]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        validation_file = ROOT / "validation.json"
        result = json.loads(validation_file.read_text()) if validation_file.exists() else qualify(
            pool, ROOT, TRAIN, VALIDATION, best["adaptive"], best["informed"], "drift_v1",
            known_adaptive=historical["adaptive"]["profits"],
        )
        if result["passed"]:
            checkpoints = list(pool.map(ppo_worker, [(best["adaptive"], seed) for seed in range(3)]))
            final_test(pool, ROOT, best, checkpoints, result["horizon"], FINAL, evaluate, rolling_task,
                       make_agent, simulator, "drift_v1")
        else:
            print("Route 1 failed. Final seeds 1200 to 1279 remain unopened.", flush=True)


if __name__ == "__main__":
    main()
