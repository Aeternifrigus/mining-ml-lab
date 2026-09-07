"""Where do resources leak? Money lost per channel for the controllers built so far (not a hypothesis test)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v2_params, v4_params
from minerl.planners import run_episode
from minerl.rules import DrillRule, TunedRule

BLOCKS = str(ROOT / "data/minelib/newman1/newman1.blocks")


def routing_waste(sim):
    """Money lost because material went to the wrong place, judged on true grades."""
    p, sc = sim.p, sim.scen
    loss_ore_dumped = loss_waste_milled = tonnes_wrong = tonnes = 0.0
    for l in sim.log:
        for f in range(p.K):
            d = l["dug"][f]
            if d <= 0:
                continue
            s = l["seg0"][f]
            ideal = d * (sc.true_grade[f, s] * p.rev_per_gt * l["price"] - p.proc_cost)   # value of milling it
            tonnes += d
            if l["ore"][f] and ideal < 0:
                loss_waste_milled += -ideal; tonnes_wrong += d
            elif (not l["ore"][f]) and ideal > 0:
                loss_ore_dumped += ideal; tonnes_wrong += d
    return loss_ore_dumped, loss_waste_milled, tonnes_wrong / max(tonnes, 1)


def common(sim):
    p, L = sim.p, sim.log
    dug = sum(l["dug"].sum() for l in L); cap = sum(l["cap"] for l in L)
    fed = sum(l["out_T"] for l in L)
    waste_mined = sum(l["dug"][f] for l in L for f in range(p.K) if l["dug"][f] > 0 and not l["ore"][f])
    waste_cost = sum(l["dug"][f] * sim.mine.c_mine[f, l["seg0"][f]] for l in L for f in range(p.K) if l["dug"][f] > 0 and not l["ore"][f])
    rec_curve_loss = sum(p.rev_per_gt * l["price"] * l["out_M"] * (1 - l["rec_curve"]) for l in L)
    util_loss = sum(p.rev_per_gt * l["price"] * l["out_M"] * (l["rec_curve"] - l["rec"]) for l in L)
    return dict(profit=sim.profit, haul_idle=1 - dug / cap, plant_idle=1 - fed / (p.T * p.plant_cap),
                waste_share=waste_mined / dug, waste_cost=waste_cost,
                band_penalty=sum(l["penalty"] for l in L), drill_spend=sum(l["drill"] for l in L),
                rec_curve_loss=rec_curve_loss, util_loss=util_loss,
                hardness_idle=sum(max(0.0, p.plant_cap - l["cap_eff"]) for l in L) / (p.T * p.plant_cap))


def mean_dicts(ds):
    return {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}


def main():
    out = {}
    p4 = v4_params(); po = v4_params(drill=False, info_oracle=True)
    mine = load_minelib_mine(BLOCKS, p4)
    def rule(name):
        d = json.load(open(ROOT / f"results/v4/{name}.json")); return DrillRule(d["theta"], d["drilling"])
    for name, p, r in (("no_drill_rule", p4, rule("no_drill_rule")), ("drill_rule", p4, rule("drill_rule")),
                       ("info_oracle_rule", po, rule("info_oracle_rule"))):
        rows = []
        for seed in range(80000, 80100):
            sim = MineSim(mine, make_scenario(mine, p4, seed, grade_sigma=0.5), p)
            run_episode(r, sim)
            c = common(sim); a, b, w = routing_waste(sim)
            c.update(ore_dumped_loss=a, waste_milled_loss=b, misrouted_share=w); rows.append(c)
        out[f"v4 s0.5 {name}"] = mean_dicts(rows)
    p2 = v2_params(); mine2 = load_minelib_mine(BLOCKS, p2)
    th = json.load(open(ROOT / "results/v2/tuned_rule.json"))["theta"]
    rows = []
    for seed in range(80000, 80100):
        sim = MineSim(mine2, make_scenario(mine2, p2, seed, grade_sigma=0.3), p2)
        run_episode(TunedRule(th), sim); c = common(sim); a, b, w = routing_waste(sim)
        c.update(ore_dumped_loss=a, waste_milled_loss=b, misrouted_share=w); rows.append(c)
    out["v2 s0.3 tuned_rule"] = mean_dicts(rows)
    json.dump(out, open(ROOT / "results/audit/waste_audit.json", "w"), indent=1)
    keys = [("profit", "profit"), ("ore_dumped_loss", "good ore sent to dump"), ("waste_milled_loss", "waste milled at a loss"),
            ("misrouted_share", "share of tonnes misrouted"), ("band_penalty", "off-band penalty"), ("drill_spend", "drilling spend"),
            ("rec_curve_loss", "revenue lost to recovery curve"), ("util_loss", "revenue lost to near-capacity running"),
            ("waste_share", "share of tonnes that is waste"), ("waste_cost", "cost of mining waste"),
            ("haul_idle", "haulage capacity unused"), ("plant_idle", "plant capacity unused"), ("hardness_idle", "plant capacity lost to hard ore")]
    cols = list(out)
    lines = ["| channel | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, label in keys:
        vals = [(f"{100*out[c][k]:.0f}%" if ("share" in k or "idle" in k) else f"{out[c][k]:,.0f}") for c in cols]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    text = "\n".join(lines) + "\n"
    (ROOT / "results/audit/waste_audit.md").write_text(text); print(text)


if __name__ == "__main__":
    main()
