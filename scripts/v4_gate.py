"""Pre-registered v4 gates (100 scenarios, seeds 60000-60099, uncertainty 0.5)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.planners import run_episode
from minerl.rules import DrillRule

OUT = ROOT / "results/v4"


def load(name):
    d = json.load(open(OUT / f"{name}.json"))
    return DrillRule(d["theta"], d["drilling"])


def main():
    p = v4_params(); po = v4_params(drill=False, info_oracle=True)
    mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)
    nd, dr, orc = load("no_drill_rule"), load("drill_rule"), load("info_oracle_rule")
    res = {"no_drill_rule": [], "drill_rule": [], "info_oracle_rule": []}; drills = []
    for seed in range(60000, 60100):
        sc = make_scenario(mine, p, seed, grade_sigma=0.5)
        res["no_drill_rule"].append(run_episode(nd, MineSim(mine, sc, p)))
        s2 = MineSim(mine, sc, p); res["drill_rule"].append(run_episode(dr, s2)); drills.append(s2.drill_total / p.drill_cost)
        res["info_oracle_rule"].append(run_episode(orc, MineSim(mine, sc, po)))
    m = {k: float(np.mean(v)) for k, v in res.items()}
    gapA = (m["info_oracle_rule"] - m["no_drill_rule"]) / m["no_drill_rule"]
    capB = (m["drill_rule"] - m["no_drill_rule"]) / (m["info_oracle_rule"] - m["no_drill_rule"])
    for k, v in m.items():
        print(f"{k:18s} mean profit {v:12,.0f}")
    print(f"drill_rule drills {np.mean(drills):.1f} segments per episode on average")
    print(f"\nGate A (information matters): info oracle beats no_drill by {100*gapA:.1f}% of no_drill profit; needs >= 8%: {'PASS' if gapA >= 0.08 else 'FAIL'}")
    print(f"Gate B (rules not saturating): drill_rule captures {100*capB:.1f}% of the info gap; needs < 85%: {'PASS' if capB < 0.85 else 'FAIL'}")
    ok = gapA >= 0.08 and capB < 0.85
    print("RL training:", "ALLOWED" if ok else "NOT ALLOWED, stop")
    json.dump(dict(means=m, gateA_gap=gapA, gateB_capture=capB, passed=bool(ok)), open(OUT / "gate.json", "w"), indent=1)


if __name__ == "__main__":
    main()
