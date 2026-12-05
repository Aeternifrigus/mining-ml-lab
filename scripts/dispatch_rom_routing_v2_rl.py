"""Train and finalize routing-only RL at the sizes allowed by the routing gate."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from os import cpu_count
from statistics import mean

import numpy as np
import torch

from dispatch_rom_confirm_rl import ActorCritic, LearningPolicy, RoutingAgent, imitate, ppo_update
from dispatch_rom_routing_v2 import (
    CONDITIONS, OUT, ROOT, AccountingSim, compare, controller, differences, episode, outcome, stage,
)
from evaluate_dispatch_v3_validation import atomic_json
from minerl.dispatch_rom_confirm import MatchedPolicy
from minerl.dispatch_v3 import DispatchV3World
from tune_dispatch_v3 import make_policy


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def learning_episode(size, stress, mine, params, agent, learning=False):
    weighted = make_policy("weighted", params[str(size)])
    policy = LearningPolicy(weighted, agent) if learning else MatchedPolicy(weighted, agent, weighted)
    sim = AccountingSim(DispatchV3World(mine, size), stress)
    return policy, outcome(sim, policy, "rl", (), stress)


def train_one(args):
    size, seed, params, horizon = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    mines = list(product(CONDITIONS, range(7100, 7106)))
    samples = []
    for stress, mine in mines:
        weighted = make_policy("weighted", params[str(size)])
        teacher = controller(weighted, "planner", horizon).routing
        agent = RoutingAgent(teacher=teacher)
        learning_episode(size, stress, mine, params, agent)
        samples.extend(agent.samples)
    losses = imitate(model, optimizer, samples, rng)
    log = dict(size=size, seed=seed, demonstrations=len(samples), imitation_losses=losses,
               validation=[], updates=[])
    best = -float("inf")
    artifact = OUT / f"routing_rl_{size}_seed{seed}.pt"

    def validate(update):
        nonlocal best
        model.eval()
        rows = [learning_episode(size, stress, mine, params, RoutingAgent(network=model))[1]
                for stress, mine in product(CONDITIONS, range(7200, 7208))]
        score = mean(row["profit"] for row in rows)
        log["validation"].append(dict(update=update, profit=score, rows=rows))
        if score > best:
            best = score
            log["selected_update"] = update
            temp = artifact.with_suffix(".tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(artifact)
        print("validation", size, seed, update, round(score), flush=True)

    validate(0)
    order = [int(i) for _ in range(2) for i in rng.permutation(len(mines))]
    for update, i in enumerate(order, 1):
        stress, mine = mines[i]
        model.train()
        agent = RoutingAgent(network=model, training=True)
        policy, row = learning_episode(size, stress, mine, params, agent, learning=True)
        loss = ppo_update(model, optimizer, agent.samples, policy.clock, row["profit"], rng)
        log["updates"].append(dict(update=update, mine=mine, stress=stress, profit=row["profit"],
                                   calls=len(agent.samples), loss=loss))
        if update % 8 == 0:
            validate(update)
    log.update(checkpoint=artifact.name, sha256=sha256(artifact.read_bytes()).hexdigest())
    return log


def final_episode(args):
    name, size, stress, mine, params, picks = args
    selection = picks[str(size)]
    if name in ("planner", "reference"):
        policy = "planner" if name == "planner" else selection["best"]
        row = episode((policy, size, stress, mine, selection["settings"][policy], params))
        return dict(row, policy=name)
    torch.set_num_threads(1)
    network = ActorCritic()
    network.load_state_dict(torch.load(OUT / f"routing_rl_{size}_seed{name[-1]}.pt", weights_only=True))
    network.eval()
    _, row = learning_episode(size, stress, mine, params, RoutingAgent(network=network))
    return dict(row, policy=name)


def config():
    gate = read("gate")
    passing = gate["passing"]
    if not passing:
        raise RuntimeError("The routing gate closed every size")
    return dict(
        passing=passing, params=read("config")["weighted"], picks=read("selected"), torch=torch.__version__,
        source={path: sha256((ROOT / path).read_bytes()).hexdigest() for path in
                ("scripts/dispatch_rom_confirm_rl.py", "scripts/dispatch_rom_routing_v2_rl.py",
                 "scripts/dispatch_rom_routing_v2.py", "src/minerl/dispatch_rom_routing_v2.py",
                 "docs/experiments/PREREGISTRATION_ROM_ROUTING_V2.md", "results/dispatch_rom_routing_v2/gate.json")},
    )


def train():
    frozen = config()
    with ProcessPoolExecutor(max_workers=min(6, cpu_count() or 1)) as pool:
        logs = list(pool.map(train_one, [(size, seed, frozen["params"],
                                          frozen["picks"][str(size)]["settings"]["planner"])
                                         for size, seed in product(frozen["passing"], range(3))]))
    atomic_json(OUT / "rl_manifest.json", dict(config=frozen, policies=logs))


def final():
    manifest = read("rl_manifest")
    frozen = config()
    assert manifest["config"] == frozen
    for policy in manifest["policies"]:
        assert sha256((OUT / policy["checkpoint"]).read_bytes()).hexdigest() == policy["sha256"]
    manifest_hash = sha256((OUT / "rl_manifest.json").read_bytes()).hexdigest()
    tasks = [(name, size, stress, mine, frozen["params"], frozen["picks"])
             for name, size, stress, mine in product(("reference", "planner", "rl0", "rl1", "rl2"),
                                                      frozen["passing"], CONDITIONS, range(7300, 7360))]
    with ProcessPoolExecutor(max_workers=min(8, cpu_count() or 1)) as pool:
        rows = stage(pool, final_episode, "final", tasks, manifest_hash)
    cells = []
    for size, seed, stress in product(frozen["passing"], range(3), CONDITIONS):
        name = f"rl{seed}"
        result = compare(rows, stress, {size: (name, "reference")}, (size,), relative=False)
        stats = result["currency"]
        checks = {}
        for key in ("mean", "median"):
            checks[key + "_positive"] = stats[key] > 0
            checks[key + "_lower_above_zero"] = stats[key + "_ci"][0] > 0
        pairs = differences(rows, size, stress, name, "reference")
        cells.append(dict(size=size, seed=seed, stress=stress, checks=checks,
                          passed=all(checks.values()), loss_share=mean(r["delta"] < 0 for r in pairs),
                          worst=sorted(pairs, key=lambda r: (r["delta"], r["seed"]))[:5], **result))
    winners = {str(size): [seed for seed in range(3)
                           if all(r["passed"] for r in cells if r["size"] == size and r["seed"] == seed)]
               for size in frozen["passing"]}
    atomic_json(OUT / "final.json", dict(rows=rows, cells=cells, winners=winners,
                success={size: len(seeds) >= 2 for size, seeds in winners.items()}))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "final"))
    args = parser.parse_args()
    (train if args.stage == "train" else final)()
