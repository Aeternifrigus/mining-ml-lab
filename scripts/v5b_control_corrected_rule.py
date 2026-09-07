"""Control: Corrected rule (no RL) vs original baseline on test seeds.
Shows how much gain comes from the rule fix alone."""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.rules import BayesianDrillRule
from minerl.rules_corrected import CorrectedBayesianDrillRule
from minerl.planners import run_episode

OUT = ROOT / "results/v5b"

def main():
    test_seeds = list(range(83000, 83080))  # 80 seeds, 40 per sigma

    p = v4_params()
    mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)
    theta = json.load(open(OUT / "bayesian_drill_rule.json"))["theta"]

    original = BayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")
    corrected = CorrectedBayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")

    results = {"0.5": {"orig": [], "corr": []}, "0.8": {"orig": [], "corr": []}}

    for seed in test_seeds:
        sigma = 0.5 if (seed - 83000) % 2 == 0 else 0.8
        key = str(sigma)

        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        sim = MineSim(mine, sc, p)
        results[key]["orig"].append(run_episode(original, sim))

        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        sim = MineSim(mine, sc, p)
        results[key]["corr"].append(run_episode(corrected, sim))

    print("=" * 60)
    print("CONTROL: Corrected rule (no RL) vs Original baseline")
    print("Seeds 83000-83079 (80 scenarios)")
    print("=" * 60)

    for s in ["0.5", "0.8"]:
        o = np.array(results[s]["orig"])
        c = np.array(results[s]["corr"])
        diff = c - o
        mean_diff = np.mean(diff)
        pct = 100 * mean_diff / np.mean(o)

        # Paired bootstrap
        boot = []
        for _ in range(10000):
            idx = np.random.choice(len(diff), len(diff), replace=True)
            boot.append(np.mean(diff[idx]))
        boot = np.array(boot)
        lo, hi = np.percentile(boot, [2.5, 97.5])

        print(f"\nSigma {s}:")
        print(f"  Original:  {np.mean(o):,.0f} ± {np.std(o):,.0f}")
        print(f"  Corrected: {np.mean(c):,.0f} ± {np.std(c):,.0f}")
        print(f"  Diff:      {mean_diff:+,.0f} ({pct:+.1f}%)")
        print(f"  95% CI:    [{lo:,.0f}, {hi:,.0f}]")
        print(f"  CI excludes 0: {lo > 0 or hi < 0}")

if __name__ == "__main__":
    main()