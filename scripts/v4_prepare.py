"""Tune the three v4 rules (no drilling, drilling, free-information reference) with CMA-ES on 12,000 episodes each."""
import json, sys, time
from pathlib import Path
import numpy as np
import cma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.planners import run_episode
from minerl.rules import DrillRule, theta_drill_from_unit, KNOBS_DRILL, KNOBS_DRILL_BASE

OUT = ROOT / "results/v4"
BLOCKS = str(ROOT / "data/minelib/newman1/newman1.blocks")


def sims(p, mine):
    return [MineSim(mine, make_scenario(mine, p, 1000 + i, grade_sigma=(0.5, 0.8)[i % 2]), p) for i in range(40)]


def tune(name, p, mine, drilling, seed, iters=25, pop=12):
    tr = sims(p, mine)
    n = len(KNOBS_DRILL) if drilling else len(KNOBS_DRILL_BASE)
    def f(u):
        r = DrillRule(theta_drill_from_unit(u, drilling), drilling)
        return -float(np.mean([run_episode(r, s) for s in tr]))
    es = cma.CMAEvolutionStrategy(n * [0.5], 0.25, {"bounds": [0, 1], "popsize": pop, "seed": seed, "verbose": -9})
    t0 = time.time()
    for it in range(iters):
        xs = es.ask(); es.tell(xs, [f(x) for x in xs])
        if it % 5 == 4:
            print(f"{name} iter {it+1} best train mean profit {-es.best.f:,.0f} [{time.time()-t0:.0f}s]", flush=True)
    th = theta_drill_from_unit(es.best.x, drilling)
    json.dump(dict(theta=th.tolist(), drilling=drilling, train_mean_profit=-es.best.f, episodes=iters * pop * 40,
                   seconds=time.time() - t0), open(OUT / f"{name}.json", "w"), indent=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = v4_params(); mine = load_minelib_mine(BLOCKS, p)
    tune("no_drill_rule", p, mine, drilling=False, seed=1)
    tune("drill_rule", p, mine, drilling=True, seed=2)
    po = v4_params(drill=False, info_oracle=True)
    tune("info_oracle_rule", po, mine, drilling=False, seed=3)
    print("prepared", flush=True)


if __name__ == "__main__":
    main()
