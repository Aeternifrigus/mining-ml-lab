"""Tune the six rule knobs with CMA-ES on training scenarios of the v2 mine (common random numbers)."""
import argparse, json, time
from pathlib import Path
import numpy as np
import cma

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v2_params
from minerl.planners import run_episode
from minerl.rules import TunedRule, theta_from_unit, KNOBS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default=str(ROOT / "data/minelib/newman1/newman1.blocks"))
    ap.add_argument("--scenarios", type=int, default=40)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "results/v2/tuned_rule.json"))
    a = ap.parse_args()
    p = v2_params(); mine = load_minelib_mine(a.blocks, p)
    sigmas = (0.1, 0.3, 0.5)
    sims = [MineSim(mine, make_scenario(mine, p, 1000 + i, grade_sigma=sigmas[i % 3]), p) for i in range(a.scenarios)]
    calls = [0]

    def f(u):
        rule = TunedRule(theta_from_unit(u))
        calls[0] += a.scenarios
        return -float(np.mean([run_episode(rule, s) for s in sims]))

    es = cma.CMAEvolutionStrategy(6 * [0.5], 0.25, {"bounds": [0, 1], "popsize": a.popsize, "seed": 1, "verbose": -9})
    t0 = time.time()
    for it in range(a.iters):
        xs = es.ask(); es.tell(xs, [f(x) for x in xs])
        print(f"iter {it:2d}  best mean profit {-es.best.f:,.0f}  episodes {calls[0]}", flush=True)
    theta = theta_from_unit(es.best.x)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(theta=theta.tolist(), knobs=[k[0] for k in KNOBS], train_mean_profit=-es.best.f,
                   episodes=calls[0], seconds=time.time() - t0), open(a.out, "w"), indent=1)
    print(dict(zip([k[0] for k in KNOBS], np.round(theta, 3))))


if __name__ == "__main__":
    main()
