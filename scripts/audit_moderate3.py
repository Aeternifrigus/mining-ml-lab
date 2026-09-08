"""Evaluate saved Moderate 3 policies on paired, previously unused mine seeds."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import trim_mean
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cmaes_tune_moderate3 import TunableSOR
from train_multispec_rl_v3 import create_moderate3_params
from minerl.multispec import MultiSpecSim, make_multispec_mine_and_scenario
from minerl.multispec_rules import StockpileOptimizingRule, run_episode
from minerl.rl_multispec import MultiSpecRLAgent, MultiSpecRLConfig, run_rl_episode


class Idle:
    def act(self, sim):
        return np.zeros(sim.K), np.zeros(sim.K, dtype=int), 0.0, None


class ConstantDraw(StockpileOptimizingRule):
    def __init__(self, p, draw):
        super().__init__(p)
        self.draw = draw

    def act(self, sim):
        dig, assignment, _, drill = super().act(sim)
        phi = np.full(self.p.n_stockpiles, self.draw)
        phi[0] = 0.0
        return dig, assignment, phi, drill


def summarize(values):
    return {
        "mean": np.mean(values),
        "median": np.median(values),
        "trimmed_mean_10pct": trim_mean(values, 0.10),
        "minimum": np.min(values),
        "maximum": np.max(values),
        "loss_rate": float(np.mean(values < 0)),
    }


def bounded_loss_limit(p):
    """Conservative cost bound for the synthetic mine with physical Fe grades."""
    # Dispatch rounds each face's plan up to whole truckloads. Its queue may
    # retain stale entries, so use the planned-tonnage bound and count every
    # possible return event when bounding queue charges.
    tonnes = p.T * (p.haul_cap + p.K * p.truck_capacity)
    queue_entries = p.n_trucks * p.T * (p.T + 1) / 2
    # Incoming ore must be at least 80% of band_lo, and Fe is at most 100%.
    deviation = max(0.2 * p.band_lo, 100.0 - p.band_hi)
    return (
        p.T * p.band_penalty * deviation * tonnes
        + (1.05 + p.proc_cost * (1 + p.salvage_factor)) * tonnes
        + p.T * p.drill_cost + queue_entries * p.queue_penalty
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bounded-calibration", action="store_true",
                        help="Check conventional policies on a separate bounded-cost scenario")
    args = parser.parse_args()
    torch.set_num_threads(1)
    p = create_moderate3_params()
    theta_path = ROOT / "best_theta_moderate3.npy"
    weights_path = ROOT / "best_model_moderate3_tuned.pt"
    theta = np.load(theta_path, allow_pickle=False)
    bounded = args.bounded_calibration
    if bounded:
        p.band_penalty = 0.005
        if bounded_loss_limit(p) >= 100_000_000:
            raise ValueError("The calibration must bound episode losses below 100 million")
    policies = {
        "idle": Idle(),
        "untuned": StockpileOptimizingRule(p),
        **{f"constant_{draw:.2f}": ConstantDraw(p, draw) for draw in (0.20, 0.35, 0.50, 0.65)},
        "tuned": TunableSOR(p, theta),
    }
    agent = None
    if not bounded:
        agent = MultiSpecRLAgent(
            p, MultiSpecRLConfig(residual_scale=0.2, hidden_dim=128, num_layers=2),
            baseline_rule=TunableSOR(p, theta),
        )
        agent.net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        agent.net.eval()
        policies["rl"] = None

    seeds = range(600, 640) if bounded else range(500, 600)
    rows = []
    for seed in seeds:
        outcomes = {}
        for name, rule in policies.items():
            mine, scenario = make_multispec_mine_and_scenario(seed, p)
            if bounded:
                scenario.true_specs[..., 0] = np.clip(scenario.true_specs[..., 0], 0, 100)
            sim = MultiSpecSim(mine, scenario, p)
            if rule is None:
                profit = run_rl_episode(agent, sim, deterministic=True, train=False)
            else:
                profit = run_episode(rule, sim)
            outcomes[name] = {
                "profit": profit,
                **{key: float(sum(shift[key] for shift in sim.log))
                   for key in ("penalty", "revenue", "proc", "mining", "drill", "queue_penalty")},
            }
        rows.append({"seed": seed, "policies": outcomes})
        if (seed + 1) % 10 == 0:
            print(f"Finished through seed {seed}", flush=True)

    profits = {name: np.array([row["policies"][name]["profit"] for row in rows]) for name in policies}
    indices = np.random.default_rng(20261202).integers(0, len(rows), size=(20_000, len(rows)))
    comparisons = {}
    pairs = [("tuned", "idle"), ("tuned", "untuned")]
    pairs += [("tuned", name) for name in policies if name.startswith("constant_")]
    if not bounded:
        pairs += [("rl", name) for name in policies if name not in ("rl", "untuned")]
    for first, second in pairs:
        difference = profits[first] - profits[second]
        comparisons[f"{first}_minus_{second}"] = {
            **summarize(difference),
            "mean_ci95": np.percentile(difference[indices].mean(axis=1), [2.5, 97.5]).tolist(),
            "win_rate": float(np.mean(difference > 0)),
        }
    result = {
        "scenario": p.to_dict(),
        "residual_scale": None if agent is None else agent.config.residual_scale,
        "bounded_calibration": bounded,
        "maximum_episode_loss_bound": bounded_loss_limit(p) if bounded else None,
        "artifacts": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in ((theta_path,) if bounded else (theta_path, weights_path))},
        "theta": theta.tolist(),
        "summary": {name: summarize(values) for name, values in profits.items()},
        "comparisons": comparisons,
        "episodes": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
