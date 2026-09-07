"""Gate for the v3 experiment: is knowing the hidden plant parameters worth anything?

Tunes the six-knob rule per parameter bin (as if the parameters were known) and once across all bins,
then compares them on fresh scenarios. Gate: per-bin rules must be at least 5% better on average.
"""
import itertools, json, time
from pathlib import Path
import numpy as np
import cma

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v3_params
from minerl.planners import run_episode
from minerl.rules import TunedRule, theta_from_unit, KNOBS

OUT = ROOT / "results/v3"
RANGES = {"g_mid": ((0.9, 1.25), (1.25, 1.6)), "util_pen": ((0.0, 0.75), (0.75, 1.5)), "g_scale": ((0.15, 0.25), (0.25, 0.35))}
SIGMAS = (0.1, 0.3, 0.5)


def tune(sims, seed, iters=20, popsize=10):
    def f(u):
        rule = TunedRule(theta_from_unit(u))
        return -float(np.mean([run_episode(rule, s) for s in sims]))
    es = cma.CMAEvolutionStrategy(6 * [0.5], 0.25, {"bounds": [0, 1], "popsize": popsize, "seed": seed, "verbose": -9})
    for _ in range(iters):
        xs = es.ask(); es.tell(xs, [f(x) for x in xs])
    return theta_from_unit(es.best.x), -es.best.f, iters * popsize * len(sims)


def bin_sims(mine, p, bin_idx, seeds, rng_seed):
    lo_hi = [RANGES[k][b] for k, b in zip(("g_mid", "g_scale", "util_pen"), bin_idx)]
    rng = np.random.default_rng(rng_seed)
    sims = []
    for i, s in enumerate(seeds):
        plant = [rng.uniform(*lo_hi[0]), rng.uniform(*lo_hi[1]), rng.uniform(*lo_hi[2])]
        sims.append(MineSim(mine, make_scenario(mine, p, s, grade_sigma=SIGMAS[i % 3], plant_override=plant), p))
    return sims


def main():
    p = v3_params(); mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)
    t0 = time.time()
    # global rule: tuned across the full parameter distribution
    gsims = [MineSim(mine, make_scenario(mine, p, 1000 + i, grade_sigma=SIGMAS[i % 3]), p) for i in range(40)]
    gtheta, gtrain, gep = tune(gsims, seed=1)
    json.dump(dict(theta=gtheta.tolist(), knobs=[k[0] for k in KNOBS], train_mean_profit=gtrain, episodes=gep),
              open(OUT / "global_rule.json", "w"), indent=1)
    print(f"global rule tuned: train mean profit {gtrain:,.0f} ({gep} episodes, {time.time()-t0:.0f}s)", flush=True)
    glob = TunedRule(gtheta)

    rows = []
    for bi, b in enumerate(itertools.product((0, 1), repeat=3)):   # (g_mid, g_scale, util_pen) high/low flags
        tr = bin_sims(mine, p, b, [1000 + i for i in range(30)], rng_seed=100 + bi)
        th, trp, ep = tune(tr, seed=2 + bi, iters=20, popsize=10)
        te = bin_sims(mine, p, b, [40000 + i for i in range(100)], rng_seed=900 + bi)
        pb = np.array([run_episode(TunedRule(th), s) for s in te])
        pg = np.array([run_episode(glob, s) for s in te])
        rows.append(dict(bin=b, per_bin=pb.tolist(), global_=pg.tolist(), theta=th.tolist()))
        print(f"bin g_mid/g_scale/util_pen={b}: per-bin {pb.mean():,.0f}  global {pg.mean():,.0f}  gain {100*(pb.mean()-pg.mean())/pg.mean():+.1f}%  [{time.time()-t0:.0f}s]", flush=True)

    pb = np.concatenate([r["per_bin"] for r in rows]); pg = np.concatenate([r["global_"] for r in rows])
    diff = pb - pg
    rng = np.random.default_rng(0)
    ci = np.percentile(rng.choice(diff, (10_000, len(diff)), replace=True).mean(axis=1), [2.5, 97.5])
    rel = 100 * diff.mean() / pg.mean()
    gate = rel >= 5.0
    res = dict(mean_per_bin=float(pb.mean()), mean_global=float(pg.mean()), gain_pct=float(rel),
               ci_gain_pct=[float(100 * ci[0] / pg.mean()), float(100 * ci[1] / pg.mean())], gate_passed=bool(gate), bins=rows)
    json.dump(res, open(OUT / "headroom.json", "w"))
    print(f"\nPOOLED over 800 fresh scenarios: per-bin rules {pb.mean():,.0f}, global rule {pg.mean():,.0f}, gain {rel:+.1f}% "
          f"(95% interval {res['ci_gain_pct'][0]:+.1f}% to {res['ci_gain_pct'][1]:+.1f}%)")
    print("GATE (>= 5%):", "PASSED" if gate else "FAILED, adaptation has no value in this design, stop")


if __name__ == "__main__":
    main()
