"""Honest evaluation: Model-Residual RL vs Corrected Rule (no RL) on test seeds.
Baseline is now the corrected rule WITHOUT RL corrections."""
import sys, json, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.rules import BayesianDrillRule
from minerl.rules_corrected import CorrectedBayesianDrillRule
from minerl.rl_model_residual import ModelResidualRLAgent, ModelResidualConfig, run_model_residual_episode
from minerl.planners import run_episode

OUT = ROOT / "results/v5b"

def load_corrected_rule():
    """Load corrected rule WITHOUT RL corrections."""
    theta = json.load(open(OUT / "bayesian_drill_rule.json"))["theta"]
    return CorrectedBayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")

def load_rl_agent(model_path):
    """Load trained RL agent (wraps corrected rule)."""
    theta = json.load(open(OUT / "bayesian_drill_rule.json"))["theta"]
    base_rule = CorrectedBayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")
    config = ModelResidualConfig(hidden_dim=512, num_layers=4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = ModelResidualRLAgent(base_rule, config, device)
    agent.load(model_path)
    agent.actor.eval()
    agent.critic.eval()
    return agent

def evaluate_on_seeds(agent_or_rule, p, mine, seeds, use_rl=True, deterministic=True):
    """Evaluate agent/rule on a list of seeds."""
    results = []
    for seed in seeds:
        sigma = 0.5 if (seed - 83000) % 2 == 0 else 0.8
        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        sim = MineSim(mine, sc, p)

        if use_rl:
            profit, info = run_model_residual_episode(agent_or_rule, sim, deterministic=deterministic)
        else:
            profit = run_episode(agent_or_rule, sim)
            info = {"steps": sim.t, "drill_count": sim.drill_total / p.drill_cost}

        results.append((profit, sigma, info))
    return results

def paired_bootstrap(profits_a, profits_b, n_bootstrap=10000, alpha=0.05):
    """Paired bootstrap confidence interval for difference A - B."""
    n = len(profits_a)
    diffs = np.array(profits_a) - np.array(profits_b)
    bootstrap_diffs = []

    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        bootstrap_diffs.append(np.mean(diffs[idx]))

    bootstrap_diffs = np.array(bootstrap_diffs)
    lower = np.percentile(bootstrap_diffs, 100 * alpha / 2)
    upper = np.percentile(bootstrap_diffs, 100 * (1 - alpha / 2))
    mean_diff = np.mean(diffs)

    return mean_diff, lower, upper

def main():
    # Test seeds: 83000-83079 (80 scenarios, 40 per sigma)
    test_seeds = list(range(83000, 83080))

    p = v4_params()
    mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)

    # Load models: corrected rule (no RL) vs RL agent
    corrected_rule = load_corrected_rule()
    rl_agent = load_rl_agent(str(OUT / "rl_model_residual" / "best_model.pt"))

    print("=" * 70)
    print("HONEST TEST: RL vs Corrected Rule (no RL) on seeds 83000-83079")
    print("=" * 70)

    # Evaluate corrected rule (no RL)
    print("\nEvaluating corrected rule (no RL corrections)...")
    corrected_results = evaluate_on_seeds(corrected_rule, p, mine, test_seeds, use_rl=False)

    # Evaluate RL
    print("Evaluating model-residual RL agent...")
    rl_results = evaluate_on_seeds(rl_agent, p, mine, test_seeds, use_rl=True)

    # Separate by sigma
    corr_05 = [r[0] for r in corrected_results if r[1] == 0.5]
    corr_08 = [r[0] for r in corrected_results if r[1] == 0.8]
    rl_05 = [r[0] for r in rl_results if r[1] == 0.5]
    rl_08 = [r[0] for r in rl_results if r[1] == 0.8]

    # Print summary
    print(f"\n{'='*70}")
    print("RESULTS: RL vs Corrected Rule (no RL)")
    print(f"{'='*70}")

    for sigma, corr_profits, rl_profits in [(0.5, corr_05, rl_05), (0.8, corr_08, rl_08)]:
        corr_mean = np.mean(corr_profits)
        corr_std = np.std(corr_profits)
        rl_mean = np.mean(rl_profits)
        rl_std = np.std(rl_profits)
        diff = rl_mean - corr_mean
        pct = 100 * diff / corr_mean

        print(f"\nSigma = {sigma}:")
        print(f"  Corrected (no RL): {corr_mean:,.0f} ± {corr_std:,.0f} (n={len(corr_profits)})")
        print(f"  RL:                {rl_mean:,.0f} ± {rl_std:,.0f} (n={len(rl_profits)})")
        print(f"  Diff (RL - Corr):  {diff:+,.0f} ({pct:+.1f}%)")

    # Paired bootstrap
    print(f"\n{'='*70}")
    print("PAIRED BOOTSTRAP (10000 resamples, 95% CI)")
    print(f"{'='*70}")

    for sigma, corr_profits, rl_profits in [(0.5, corr_05, rl_05), (0.8, corr_08, rl_08)]:
        mean_diff, lower, upper = paired_bootstrap(rl_profits, corr_profits, n_bootstrap=10000)
        print(f"\nSigma = {sigma}:")
        print(f"  Mean diff (RL - Corrected): {mean_diff:,.0f}")
        print(f"  95% CI: [{lower:,.0f}, {upper:,.0f}]")
        print(f"  CI excludes 0: {lower > 0 or upper < 0}")
        print(f"  Improvement > 3%: {mean_diff / np.mean(corr_profits) > 0.03}")

    # Also report vs original baseline for reference
    print(f"\n{'='*70}")
    print("REFERENCE: Corrected Rule vs Original Baseline (rule fix gain)")
    print(f"{'='*70}")
    theta = json.load(open(OUT / "bayesian_drill_rule.json"))["theta"]
    original = BayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")
    orig_results = evaluate_on_seeds(original, p, mine, test_seeds, use_rl=False)
    orig_05 = [r[0] for r in orig_results if r[1] == 0.5]
    orig_08 = [r[0] for r in orig_results if r[1] == 0.8]

    for sigma, orig_profits, corr_profits in [(0.5, orig_05, corr_05), (0.8, orig_08, corr_08)]:
        mean_diff, lower, upper = paired_bootstrap(corr_profits, orig_profits, n_bootstrap=10000)
        pct = 100 * mean_diff / np.mean(orig_profits)
        print(f"\nSigma = {sigma}:")
        print(f"  Original: {np.mean(orig_profits):,.0f} ± {np.std(orig_profits):,.0f}")
        print(f"  Corrected: {np.mean(corr_profits):,.0f} ± {np.std(corr_profits):,.0f}")
        print(f"  Rule fix gain: {mean_diff:+,.0f} ({pct:+.1f}%)")
        print(f"  95% CI: [{lower:,.0f}, {upper:,.0f}]")

    # Save results
    results = {
        "test_seeds": test_seeds,
        "comparison": "RL vs Corrected Rule (no RL)",
        "sigma_0.5": {
            "corrected_mean": float(np.mean(corr_05)),
            "corrected_std": float(np.std(corr_05)),
            "rl_mean": float(np.mean(rl_05)),
            "rl_std": float(np.std(rl_05)),
            "diff": float(np.mean(rl_05) - np.mean(corr_05)),
            "diff_pct": float(100 * (np.mean(rl_05) - np.mean(corr_05)) / np.mean(corr_05)),
            "bootstrap_mean_diff": float(mean_diff_05) if 'mean_diff_05' in dir() else None,
            "bootstrap_ci_lower": float(lower_05) if 'lower_05' in dir() else None,
            "bootstrap_ci_upper": float(upper_05) if 'upper_05' in dir() else None,
        },
        "sigma_0.8": {
            "corrected_mean": float(np.mean(corr_08)),
            "corrected_std": float(np.std(corr_08)),
            "rl_mean": float(np.mean(rl_08)),
            "rl_std": float(np.std(rl_08)),
            "diff": float(np.mean(rl_08) - np.mean(corr_08)),
            "diff_pct": float(100 * (np.mean(rl_08) - np.mean(corr_08)) / np.mean(corr_08)),
        },
        "rule_fix_gain_0.5": {
            "mean": float(np.mean(corr_05) - np.mean(orig_05)),
            "pct": float(100 * (np.mean(corr_05) - np.mean(orig_05)) / np.mean(orig_05)),
        },
        "rule_fix_gain_0.8": {
            "mean": float(np.mean(corr_08) - np.mean(orig_08)),
            "pct": float(100 * (np.mean(corr_08) - np.mean(orig_08)) / np.mean(orig_08)),
        },
    }

    with open(OUT / "rl_vs_corrected_rule_test.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {OUT / 'rl_vs_corrected_rule_test.json'}")

if __name__ == "__main__":
    main()