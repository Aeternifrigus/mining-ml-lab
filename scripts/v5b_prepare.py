"""Tune the V5b Bayesian rules with CMA-ES on 12,000 episodes each."""
import json, sys, time
from pathlib import Path
import numpy as np
import cma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.planners import run_episode
from minerl.rules import BayesianDrillRule, theta_bayesian_from_unit, KNOBS_BAYESIAN_DRILL, KNOBS_BAYESIAN_DRILL_BASE

OUT = ROOT / "results/v5b"
BLOCKS = str(ROOT / "data/minelib/newman1/newman1.blocks")


def sims(p, mine):
    """40 training scenarios, alternating sigma 0.5/0.8."""
    return [MineSim(mine, make_scenario(mine, p, 1000 + i, grade_sigma=(0.5, 0.8)[i % 2]), p) for i in range(40)]


def tune(name, p, mine, drilling, seed, iters=15, pop=8):
    tr = sims(p, mine)
    knobs = KNOBS_BAYESIAN_DRILL if drilling else KNOBS_BAYESIAN_DRILL_BASE
    n = len(knobs)

    def f(u):
        r = BayesianDrillRule(theta_bayesian_from_unit(u, drilling), drilling)
        return -float(np.mean([run_episode(r, s) for s in tr]))

    es = cma.CMAEvolutionStrategy(n * [0.5], 0.25, {"bounds": [0, 1], "popsize": pop, "seed": seed, "verbose": -9})
    t0 = time.time()
    for it in range(iters):
        xs = es.ask()
        es.tell(xs, [f(x) for x in xs])
        if it % 3 == 2:
            print(f"{name} iter {it+1} best train mean profit {-es.best.f:,.0f} [{time.time()-t0:.0f}s]", flush=True)

    th = theta_bayesian_from_unit(es.best.x, drilling)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(
        theta=th.tolist(),
        drilling=drilling,
        knobs=[k[0] for k in knobs],
        train_mean_profit=-es.best.f,
        episodes=iters * pop * 40,
        seconds=time.time() - t0
    ), open(OUT / f"{name}.json", "w"), indent=1)
    print(f"{name}: {dict(zip([k[0] for k in knobs], np.round(th, 3)))}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = v4_params()
    mine = load_minelib_mine(BLOCKS, p)

    # Bayesian no-drill rule (9 knobs)
    tune("bayesian_no_drill_rule", p, mine, drilling=False, seed=1)

    # Bayesian drill rule (10 knobs)
    tune("bayesian_drill_rule", p, mine, drilling=True, seed=2)

    # Info oracle reference (same as V4)
    po = v4_params(drill=False, info_oracle=True)
    tune("info_oracle_rule", po, mine, drilling=False, seed=3)

    print("V5b preparation complete", flush=True)


if __name__ == "__main__":
    main()