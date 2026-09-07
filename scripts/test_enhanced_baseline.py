"""Test the enhanced conventional baseline: Bayesian + chance-constrained VOI + Enhanced MILP."""
import sys, time
from pathlib import Path
import numpy as np
import json as json_module

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.planners import run_episode
from minerl.rules import BayesianDrillRule, BayesianMILPRule, theta_bayesian_from_unit
from minerl.milp_enhanced import RollingMILPEnhanced

OUT = ROOT / "results/v5b"

def load_rule(name, drilling, voi_mode="chance_constrained"):
    d = json.load(open(OUT / f"{name}.json"))
    if "bayesian" in name:
        if "milp" in name:
            return BayesianMILPRule(d["theta"], drilling, voi_mode)
        return BayesianDrillRule(d["theta"], drilling, voi_mode)
    else:
        from minerl.rules import DrillRule
        return DrillRule(d["theta"], drilling)

def test_config(p, mine, theta, name, config, seeds, sigma, verbose=False):
    """Test a specific configuration."""
    profits = []
    drill_counts = []

    for seed in seeds:
        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        sim = MineSim(mine, sc, p)

        if "milp" in name.lower():
            rule = BayesianMILPRule(theta, True, config.get("voi_mode", "chance_constrained"),
                                   config.get("milp_horizon", 15), config.get("milp_bins", 4))
        else:
            rule = BayesianDrillRule(theta, True, config.get("voi_mode", "chance_constrained"))

        profit = run_episode(rule, sim)
        drilled = sim.drill_total / p.drill_cost
        profits.append(profit)
        drill_counts.append(drilled)

        if verbose:
            print(f"  Seed {seed}: profit={profit:,.0f}, drilled={drilled:.1f}")

    return np.mean(profits), np.std(profits), np.mean(drill_counts)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = v4_params()
    mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)

    # Load tuned parameters
    theta_bayesian_drill = json_module.load(open(OUT / "bayesian_drill_rule.json"))["theta"]

    # Test seeds: 40 validation seeds per sigma (83000-83039)
    seeds = list(range(83000, 83040))

    print("=" * 70)
    print("ENHANCED CONVENTIONAL BASELINE TEST")
    print("=" * 70)

    configs = [
        # BayesianDrillRule with different VOI modes
        ("bayesian_analytical", {"voi_mode": "analytical"}),
        ("bayesian_chance_constrained", {"voi_mode": "chance_constrained"}),
        # BayesianMILPRule with different settings
        ("bayesian_milp_H15_B4", {"voi_mode": "chance_constrained", "milp_horizon": 15, "milp_bins": 4}),
        ("bayesian_milp_H15_B6", {"voi_mode": "chance_constrained", "milp_horizon": 15, "milp_bins": 6}),
        ("bayesian_milp_H20_B4", {"voi_mode": "chance_constrained", "milp_horizon": 20, "milp_bins": 4}),
    ]

    results = {}

    for sigma in [0.5, 0.8]:
        print(f"\n{'='*70}")
        print(f"SIGMA = {sigma}")
        print(f"{'='*70}")
        results[sigma] = {}

        # Baseline: original drill_rule
        print("\nBaseline: drill_rule (original)")
        baseline_profits = []
        for seed in seeds:
            sc = make_scenario(mine, p, seed, grade_sigma=sigma)
            sim = MineSim(mine, sc, p)
            # Load original drill_rule
            theta_drill = json_module.load(open(OUT / "drill_rule.json"))["theta"]
            from minerl.rules import DrillRule
            rule = DrillRule(theta_drill, drilling=True)
            profit = run_episode(rule, sim)
            baseline_profits.append(profit)
        baseline_mean = np.mean(baseline_profits)
        baseline_std = np.std(baseline_profits)
        print(f"  Mean: {baseline_mean:,.0f}, Std: {baseline_std:,.0f}")
        results[sigma]["drill_rule"] = {"mean": baseline_mean, "std": baseline_std}

        # Baseline: bayesian_no_drill_rule
        print("\nBaseline: bayesian_no_drill_rule")
        bnd_profits = []
        for seed in seeds:
            sc = make_scenario(mine, p, seed, grade_sigma=sigma)
            sim = MineSim(mine, sc, p)
            rule = BayesianDrillRule(theta_bayesian_drill, drilling=False)
            profit = run_episode(rule, sim)
            bnd_profits.append(profit)
        bnd_mean = np.mean(bnd_profits)
        bnd_std = np.std(bnd_profits)
        print(f"  Mean: {bnd_mean:,.0f}, Std: {bnd_std:,.0f}")
        results[sigma]["bayesian_no_drill"] = {"mean": bnd_mean, "std": bnd_std}

        # Test enhanced configs
        for name, config in configs:
            print(f"\nTesting: {name} {config}")
            try:
                mean_p, std_p, mean_d = test_config(p, mine, theta_bayesian_drill, name, config, seeds, sigma)
                diff = mean_p - baseline_mean
                pct = 100 * diff / baseline_mean
                print(f"  Mean: {mean_p:,.0f}, Std: {std_p:,.0f}, Drilled: {mean_d:.1f}")
                print(f"  Diff vs baseline: {diff:+,.0f} ({pct:+.1f}%)")
                results[sigma][name] = {"mean": mean_p, "std": std_p, "drilled": mean_d, "diff": diff, "pct": pct}
            except Exception as e:
                print(f"  ERROR: {e}")
                results[sigma][name] = {"error": str(e)}

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"{'Method':<30} {'σ=0.5 Mean':>12} {'σ=0.5 Diff%':>10} {'σ=0.8 Mean':>12} {'σ=0.8 Diff%':>10}")
    print("-" * 70)

    for name in ["drill_rule", "bayesian_no_drill"] + [c[0] for c in configs]:
        row = f"{name:<30}"
        for sigma in [0.5, 0.8]:
            if name in results[sigma]:
                r = results[sigma][name]
                if "error" in r:
                    row += f" {'ERROR':>12} {'N/A':>10}"
                else:
                    diff_pct = r.get("pct", 0)
                    row += f" {r['mean']:>12,.0f} {diff_pct:>+9.1f}%"
            else:
                row += f" {'N/A':>12} {'N/A':>10}"
        print(row)

    # Save results
    json_module.dump(results, open(OUT / "enhanced_baseline_test.json", "w"), indent=2, default=str)
    print(f"\nResults saved to {OUT / 'enhanced_baseline_test.json'}")

if __name__ == "__main__":
    main()