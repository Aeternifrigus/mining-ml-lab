"""Final evaluation of RL vs enhanced baseline on test seeds with paired bootstrap."""
import sys, json, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.rules import BayesianDrillRule
from minerl.rl_residual import ResidualRLAgent, ResidualRLConfig, run_residual_episode

OUT = ROOT / "results/v5b"

def load_baseline():
    """Load enhanced baseline (BayesianDrillRule with chance-constrained VOI)."""
    theta = json.load(open(OUT / "bayesian_drill_rule.json"))["theta"]
    return BayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")

def load_rl_agent(model_path):
    """Load trained RL agent."""
    theta = json.load(open(OUT / "bayesian_drill_rule.json"))["theta"]
    base_rule = BayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")
    # Match training config: hidden_dim=512, num_layers=4, dig_std=0.3
    config = ResidualRLConfig(hidden_dim=512, num_layers=4, dig_std=0.3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = ResidualRLAgent(base_rule, config, device)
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
            profit, info = run_residual_episode(agent_or_rule, sim, deterministic=deterministic)
        else:
            from minerl.planners import run_episode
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

    # Load models
    baseline = load_baseline()
    rl_agent = load_rl_agent(str(OUT / "rl_residual" / "best_model.pt"))

    print("=" * 70)
    print("FINAL TEST EVALUATION (seeds 83000-83079)")
    print("=" * 70)

    # Evaluate baseline
    print("\nEvaluating enhanced baseline (BayesianDrillRule + chance-constrained VOI)...")
    baseline_results = evaluate_on_seeds(baseline, p, mine, test_seeds, use_rl=False)

    # Evaluate RL
    print("Evaluating residual RL agent...")
    rl_results = evaluate_on_seeds(rl_agent, p, mine, test_seeds, use_rl=True)

    # Separate by sigma
    baseline_05 = [r[0] for r in baseline_results if r[1] == 0.5]
    baseline_08 = [r[0] for r in baseline_results if r[1] == 0.8]
    rl_05 = [r[0] for r in rl_results if r[1] == 0.5]
    rl_08 = [r[0] for r in rl_results if r[1] == 0.8]

    # Print summary
    print(f"\n{'='*70}")
    print("RESULTS SUMMARY")
    print(f"{'='*70}")

    for sigma, base_profits, rl_profits in [(0.5, baseline_05, rl_05), (0.8, baseline_08, rl_08)]:
        base_mean = np.mean(base_profits)
        base_std = np.std(base_profits)
        rl_mean = np.mean(rl_profits)
        rl_std = np.std(rl_profits)
        diff = rl_mean - base_mean
        pct = 100 * diff / base_mean

        print(f"\nSigma = {sigma}:")
        print(f"  Baseline: {base_mean:,.0f} ± {base_std:,.0f} (n={len(base_profits)})")
        print(f"  RL:       {rl_mean:,.0f} ± {rl_std:,.0f} (n={len(rl_profits)})")
        print(f"  Diff:     {diff:+,.0f} ({pct:+.1f}%)")

    # Paired bootstrap
    print(f"\n{'='*70}")
    print("PAIRED BOOTSTRAP (10000 resamples, 95% CI)")
    print(f"{'='*70}")

    for sigma, base_profits, rl_profits in [(0.5, baseline_05, rl_05), (0.8, baseline_08, rl_08)]:
        mean_diff, lower, upper = paired_bootstrap(rl_profits, base_profits, n_bootstrap=10000)
        print(f"\nSigma = {sigma}:")
        print(f"  Mean diff (RL - Baseline): {mean_diff:,.0f}")
        print(f"  95% CI: [{lower:,.0f}, {upper:,.0f}]")
        print(f"  CI lower > 0: {lower > 0}")
        print(f"  Improvement > 3%: {mean_diff / np.mean(base_profits) > 0.03}")

    # Info gap calculation
    print(f"\n{'='*70}")
    print("INFO GAP ANALYSIS")
    print(f"{'='*70}")

    # Load info oracle test results
    import pandas as pd
    df = pd.read_csv(OUT / "test_profits_fast.csv")
    oracle = df[df["method"] == "info_oracle_rule"]
    oracle_05 = oracle[oracle["sigma"] == 0.5]["profit"].values
    oracle_08 = oracle[oracle["sigma"] == 0.8]["profit"].values

    # Best conventional = enhanced baseline (our BayesianDrillRule)
    oracle_mean_05 = np.mean(oracle_05)
    oracle_mean_08 = np.mean(oracle_08)
    base_mean_05 = np.mean(baseline_05)
    base_mean_08 = np.mean(baseline_08)
    rl_mean_05 = np.mean(rl_05)
    rl_mean_08 = np.mean(rl_08)

    # Info gap = oracle - baseline
    gap_05 = oracle_mean_05 - base_mean_05
    gap_08 = oracle_mean_08 - base_mean_08

    # RL capture = (RL - baseline) / gap
    capture_05 = (rl_mean_05 - base_mean_05) / gap_05 if gap_05 > 0 else 0
    capture_08 = (rl_mean_08 - base_mean_08) / gap_08 if gap_08 > 0 else 0

    print(f"Sigma 0.5:")
    print(f"  Oracle mean:    {oracle_mean_05:,.0f}")
    print(f"  Baseline mean:  {base_mean_05:,.0f}")
    print(f"  RL mean:        {rl_mean_05:,.0f}")
    print(f"  Info gap:       {gap_05:,.0f}")
    print(f"  RL capture:     {capture_05*100:.1f}%")
    print(f"  >15% capture:   {capture_05 > 0.15}")

    print(f"\nSigma 0.8:")
    print(f"  Oracle mean:    {oracle_mean_08:,.0f}")
    print(f"  Baseline mean:  {base_mean_08:,.0f}")
    print(f"  RL mean:        {rl_mean_08:,.0f}")
    print(f"  Info gap:       {gap_08:,.0f}")
    print(f"  RL capture:     {capture_08*100:.1f}%")
    print(f"  >15% capture:   {capture_08 > 0.15}")

    # Gate criteria
    print(f"\n{'='*70}")
    print("GATE CRITERIA (V5 pre-registered)")
    print(f"{'='*70}")

    gate1_05 = capture_05 > 0.15
    gate1_08 = capture_08 > 0.15
    gate1 = gate1_05 and gate1_08

    gate2_05 = (rl_mean_05 - base_mean_05) / base_mean_05 > 0.03
    gate2_08 = (rl_mean_08 - base_mean_08) / base_mean_08 > 0.03
    gate2 = gate2_05 and gate2_08

    mean_diff_05, lower_05, upper_05 = paired_bootstrap(rl_05, baseline_05)
    mean_diff_08, lower_08, upper_08 = paired_bootstrap(rl_08, baseline_08)
    gate3_05 = lower_05 > 0
    gate3_08 = lower_08 > 0
    gate3 = gate3_05 and gate3_08

    print(f"Gate 1 - >15% info gap capture:     σ=0.5: {gate1_05}, σ=0.8: {gate1_08} → {'PASS' if gate1 else 'FAIL'}")
    print(f"Gate 2 - >3% profit improvement:    σ=0.5: {gate2_05}, σ=0.8: {gate2_08} → {'PASS' if gate2 else 'FAIL'}")
    print(f"Gate 3 - CI lower bound > 0:        σ=0.5: {gate3_05}, σ=0.8: {gate3_08} → {'PASS' if gate3 else 'FAIL'}")

    all_gates = gate1 and gate2 and gate3
    print(f"\n{'='*70}")
    print(f"OVERALL: {'ALL GATES PASSED - RL JUSTIFIED' if all_gates else 'GATES FAILED - RL NOT JUSTIFIED'}")
    print(f"{'='*70}")

    # Save detailed results
    results = {
        "test_seeds": test_seeds,
        "sigma_0.5": {
            "oracle_mean": float(oracle_mean_05),
            "baseline_mean": float(base_mean_05),
            "rl_mean": float(rl_mean_05),
            "baseline_std": float(np.std(baseline_05)),
            "rl_std": float(np.std(rl_05)),
            "info_gap": float(gap_05),
            "capture_pct": float(capture_05 * 100),
            "profit_improvement_pct": float((rl_mean_05 - base_mean_05) / base_mean_05 * 100),
            "bootstrap_mean_diff": float(mean_diff_05),
            "bootstrap_ci_lower": float(lower_05),
            "bootstrap_ci_upper": float(upper_05),
            "gate1_capture": bool(gate1_05),
            "gate2_improvement": bool(gate2_05),
            "gate3_ci": bool(gate3_05),
        },
        "sigma_0.8": {
            "oracle_mean": float(oracle_mean_08),
            "baseline_mean": float(base_mean_08),
            "rl_mean": float(rl_mean_08),
            "baseline_std": float(np.std(baseline_08)),
            "rl_std": float(np.std(rl_08)),
            "info_gap": float(gap_08),
            "capture_pct": float(capture_08 * 100),
            "profit_improvement_pct": float((rl_mean_08 - base_mean_08) / base_mean_08 * 100),
            "bootstrap_mean_diff": float(mean_diff_08),
            "bootstrap_ci_lower": float(lower_08),
            "bootstrap_ci_upper": float(upper_08),
            "gate1_capture": bool(gate1_08),
            "gate2_improvement": bool(gate2_08),
            "gate3_ci": bool(gate3_08),
        },
        "all_gates_passed": bool(all_gates),
    }

    with open(OUT / "rl_vs_baseline_test.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {OUT / 'rl_vs_baseline_test.json'}")

if __name__ == "__main__":
    main()