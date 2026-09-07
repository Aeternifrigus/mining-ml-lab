"""Quick test: MILP-based VOI vs analytical VOI on 5 seeds."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.planners import run_episode
from minerl.rules import BayesianDrillRule
from minerl.voi import voi_drill_candidate_milp, voi_drill_candidate, select_drill_voi

OUT = ROOT / "results/v5b"

def load_rule(name, drilling):
    d = json.load(open(OUT / f"{name}.json"))
    if "bayesian" in name:
        return BayesianDrillRule(d["theta"], drilling)
    else:
        return DrillRule(d["theta"], drilling)

p = v4_params()
mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)
theta = json.load(open(OUT / "bayesian_drill_rule.json"))["theta"]

# Test 5 seeds per sigma
seeds = range(83000, 83005)
sigmas = (0.5, 0.8)

print("Testing MILP VOI vs Analytical VOI (5 seeds per sigma)")
print("=" * 60)

for sigma in sigmas:
    print(f"\nSigma = {sigma}")
    results = {"analytical": [], "milp_voi": []}
    
    for seed in seeds:
        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        
        # Analytical VOI (current)
        sim = MineSim(mine, sc, p)
        rule_analytical = BayesianDrillRule(theta, drilling=True)
        profit_analytical = run_episode(rule_analytical, sim)
        drilled_analytical = sim.drill_total / p.drill_cost
        results["analytical"].append((profit_analytical, drilled_analytical))
        
        # MILP VOI - monkey patch the VOI function
        import minerl.voi as voi_module
        original_voi = voi_module.voi_drill_candidate
        voi_module.voi_drill_candidate = lambda sim, rule, f, s, vt=0, da=0: voi_drill_candidate_milp(sim, f, s, n_samples=3)
        
        sim = MineSim(mine, sc, p)
        rule_milp = BayesianDrillRule(theta, drilling=True)
        profit_milp = run_episode(rule_milp, sim)
        drilled_milp = sim.drill_total / p.drill_cost
        results["milp_voi"].append((profit_milp, drilled_milp))
        
        # Restore
        voi_module.voi_drill_candidate = original_voi
        
        print(f"  Seed {seed}: Analytical={profit_analytical:,.0f} ({drilled_analytical:.1f} drilled), MILP={profit_milp:,.0f} ({drilled_milp:.1f} drilled)")
    
    for name, vals in results.items():
        profits = [v[0] for v in vals]
        drilled = [v[1] for v in vals]
        print(f"  {name}: mean profit={np.mean(profits):,.0f}, mean drilled={np.mean(drilled):.1f}")

print("\nDone!")
