"""Headroom test: Corrected rule with PERFECT bias corrections (oracle) vs baseline.
Shows maximum possible gain from the bias-correction channel."""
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
from minerl.bayes import posterior_belief

OUT = ROOT / "results/v5b"

def main():
    test_seeds = list(range(83000, 83080))  # 80 seeds

    p = v4_params()
    mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)
    theta = json.load(open(OUT / "bayesian_drill_rule.json"))["theta"]

    original = BayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")

    results = {"0.5": {"orig": [], "oracle": []}, "0.8": {"orig": [], "oracle": []}}

    for seed in test_seeds:
        sigma = 0.5 if (seed - 83000) % 2 == 0 else 0.8
        key = str(sigma)

        # Original baseline
        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        sim = MineSim(mine, sc, p)
        results[key]["orig"].append(run_episode(original, sim))

        # Oracle bias: perfect knowledge of true grades
        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        sim = MineSim(mine, sc, p)

        # Build perfect bias correction for each face/segment
        K, N = 4, 10
        bias_corr = np.zeros((K, N))
        for f in range(K):
            for s in range(N):
                est = sim.mine.est_grade[f, s]
                true_g = sim.scen.true_grade[f, s]
                if est > 0:
                    bias_corr[f, s] = np.log(true_g / est)

        oracle_rule = CorrectedBayesianDrillRule(
            theta, drilling=True, voi_mode="chance_constrained",
            bias_correction=bias_corr
        )
        results[key]["oracle"].append(run_episode(oracle_rule, sim))

    print("=" * 60)
    print("HEADROOM: Oracle bias corrections vs Original baseline")
    print("Seeds 83000-83079 (80 scenarios)")
    print("=" * 60)

    for s in ["0.5", "0.8"]:
        o = np.array(results[s]["orig"])
        r = np.array(results[s]["oracle"])
        diff = r - o
        mean_diff = np.mean(diff)
        pct = 100 * mean_diff / np.mean(o)

        boot = []
        for _ in range(10000):
            idx = np.random.choice(len(diff), len(diff), replace=True)
            boot.append(np.mean(diff[idx]))
        boot = np.array(boot)
        lo, hi = np.percentile(boot, [2.5, 97.5])

        print(f"\nSigma {s}:")
        print(f"  Original: {np.mean(o):,.0f} ± {np.std(o):,.0f}")
        print(f"  Oracle:   {np.mean(r):,.0f} ± {np.std(r):,.0f}")
        print(f"  Diff:     {mean_diff:+,.0f} ({pct:+.1f}%)")
        print(f"  95% CI:   [{lo:,.0f}, {hi:,.0f}]")
        print(f"  CI excludes 0: {lo > 0 or hi < 0}")

if __name__ == "__main__":
    main()