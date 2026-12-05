"""Post-closure routing PPO with frozen opponents and an unopened final split."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from dispatch_rom_confirm import bootstrap, compare
from dispatch_rom_routing_v2 import (
    ROOT, AccountingSim, controller, differences, episode, outcome,
)
from evaluate_dispatch_v3_validation import atomic_json, selected_parameters
from minerl.dispatch_rom_confirm import PublicROMState
from minerl.dispatch_v3 import DispatchV3World, IdlePolicy, STEPS
from tune_dispatch_v3 import make_policy


OUT = ROOT / "results" / "dispatch_rom_rl_exploratory"
SIZES = (4, 6)
TRAIN_SEEDS = (0, 1, 2)
GRID = [(), *product((10, 30), (5, 15))]
TARGET = 1_000_000
VALIDATION = range(7500, 7520)
FINAL = range(7600, 7660)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(94, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, 4)
        self.value = nn.Linear(64, 1)
        self.log_std = nn.Parameter(torch.full((4,), -.5))
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, features):
        hidden = self.body(features)
        return self.actor(hidden), self.value(hidden).squeeze(-1)


def yard_features(state):
    values = []
    yards = []
    for plant in range(2):
        yard = state.yard(plant)
        yards.append(yard)
        low, high = yard["band"]
        values.extend((
            yard["buffer"] / yard["capacity"], yard["rom"] / yard["rom_capacity"],
            (state.estimated_buffer_grade[plant] - 60) / 10 if yard["buffer"] else 0,
            (state.estimated_rom_grade[plant] - 60) / 10 if yard["rom"] else 0,
            (low - 60) / 10, (high - 60) / 10, yard["rate"] / 300,
            yard["direct_committed"] / yard["capacity"], yard["rom_committed"] / yard["rom_capacity"],
        ))
    return values, yards


class ResidualPolicy:
    def __init__(self, weighted, network, rng=None):
        self.weighted = weighted
        self.routing = self
        self.history = deque([[0.0] * 18 for _ in range(4)], maxlen=4)
        self.rng = rng
        self.samples = []
        self.latencies = {"routing": [], "reclaim": []}
        self.layers = [(layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
                       for layer in (network.body[0], network.body[2], network.actor, network.value)]
        self.log_std = network.log_std.detach().numpy().copy()
        self.std = np.exp(self.log_std)

    def assignments(self, sim):
        features, _ = yard_features(PublicROMState(sim))
        self.history.append(features)
        return self.weighted.assignments(sim)

    def reclaim(self, sim, plant):
        return self.weighted.reclaim(sim, plant)

    def destination(self, sim, index):
        from time import perf_counter_ns

        started = perf_counter_ns()
        state = PublicROMState(sim)
        current, yards = yard_features(state)
        truck = state.trucks[index]
        current.extend((truck.payload / 240, (truck.estimate - 60) / 10,
                        *(state.world.nominal_route(index, truck.face, p) / 30 for p in range(2))))
        features = np.asarray(current + self.history[0] + self.history[1]
                              + self.history[2] + self.history[3], dtype=np.float32)
        hidden = features
        for weights, bias in self.layers[:2]:
            hidden = np.tanh(hidden @ weights + bias)
        weights, bias = self.layers[2]
        mu = hidden @ weights + bias
        latent = mu.copy()
        if self.rng is not None:
            noise = self.rng.standard_normal(4, dtype=np.float32)
            latent += self.std * noise
            log_prob = float(-.5 * (noise @ noise + 4 * np.log(2 * np.pi)) - self.log_std.sum())
            weights, bias = self.layers[3]
            value = float((hidden @ weights + bias)[0])
            self.samples.append((features, latent.copy(), log_prob, value, sim.minute, float(sim.profit)))
        scores = latent
        scores[self.weighted.destination(state, index)] += 1
        for plant, yard in enumerate(yards):
            if yard["rom"] + yard["rom_committed"] + truck.payload > yard["rom_capacity"]:
                scores[plant + 2] = -np.inf
        action = int(np.argmax(scores))
        self.latencies["routing"].append(perf_counter_ns() - started)
        return action


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def training_config():
    params = {str(size): selected_parameters(size, "weighted")[0] for size in SIZES}
    files = ("docs/experiments/PREREGISTRATION_ROM_RL_EXPLORATORY.md", "scripts/dispatch_rom_rl_exploratory.py",
             "src/minerl/dispatch_v3.py", "src/minerl/dispatch_rom_confirm.py",
             "src/minerl/dispatch_rom_control.py", "src/minerl/dispatch_rom_routing_v2.py",
             "scripts/dispatch_rom_routing_v2.py", "scripts/dispatch_rom_confirm.py",
             "scripts/tune_dispatch_v3.py", "scripts/evaluate_dispatch_v3_validation.py",
             "results/dispatch_rom_routing_v2/selected.json")
    return dict(params=params, torch=torch.__version__, numpy=np.__version__,
                files={path: file_hash(ROOT / path) for path in files})


def save_model(path, data):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def ppo_data(samples, terminal_profit):
    features, latent, old_log, values, minutes, profits = zip(*samples)
    minute = np.asarray((*minutes, STEPS))
    value = np.asarray((*values, 0.0))
    rewards = np.diff(np.asarray((*profits, terminal_profit))) / 100_000
    discount = .99 ** np.diff(minute)
    deltas = rewards + discount * value[1:] - value[:-1]
    advantage = np.empty(len(samples), dtype=np.float32)
    carry = 0.0
    for i in reversed(range(len(samples))):
        carry = deltas[i] + discount[i] * .95 * carry
        advantage[i] = carry
    returns = advantage + value[:-1].astype(np.float32)
    return np.stack(features), np.stack(latent), np.asarray(old_log, dtype=np.float32), advantage, returns


def update_model(network, optimizer, batch, rng, entropy):
    features, residuals, old_logs, adv, targets = [
        torch.from_numpy(np.concatenate(arrays)) for arrays in zip(*batch)
    ]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    losses = []
    for _ in range(4):
        order = rng.permutation(len(features))
        for start in range(0, len(features), 256):
            idx = order[start:start + 256]
            mu, value = network(features[idx])
            distribution = Normal(mu, network.log_std.exp())
            ratio = (distribution.log_prob(residuals[idx]).sum(-1) - old_logs[idx]).exp()
            loss = -torch.minimum(ratio * adv[idx], ratio.clamp(.8, 1.2) * adv[idx]).mean()
            loss += .5 * nn.functional.mse_loss(value, targets[idx])
            loss -= entropy * distribution.entropy().sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), .5)
            optimizer.step()
            losses.append(float(loss.detach()))
    return mean(losses)


def residual_episode(size, mine, params, model, rng=None):
    policy = ResidualPolicy(make_policy("weighted", params[str(size)]), model, rng)
    sim = AccountingSim(DispatchV3World(mine, size), False)
    return policy, outcome(sim, policy, "rl", (), False)


def train_one(args):
    size, seed, config = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    network = Network()
    optimizer = torch.optim.Adam(network.parameters(), lr=.0003)
    params = config["params"]
    name = f"size{size}_seed{seed}"
    state_path = OUT / (name + "_resume.pt")
    selected = OUT / (name + "_selected.pt")
    log = dict(size=size, seed=seed, updates=[], validation=[], best=None, selected_update=None)
    update = steps = 0
    if state_path.exists():
        state = torch.load(state_path, weights_only=False)
        if state["config"] != config:
            raise ValueError(f"{name} checkpoint configuration mismatch")
        network.load_state_dict(state["network"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        log, update, steps = state["log"], state["update"], state["steps"]

    def validate():
        rows = [residual_episode(size, mine, params, network)[1] for mine in VALIDATION]
        profit = mean(r["profit"] for r in rows)
        log["validation"].append(dict(update=update, steps=steps, profit=profit, rows=rows))
        if log["best"] is None or profit > log["best"]:
            log["best"], log["selected_update"] = profit, update
            save_model(selected, network.state_dict())
        print(name, "validation", update, steps, round(profit), flush=True)

    def checkpoint():
        save_model(state_path, dict(config=config, network=network.state_dict(),
                                   optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                                   update=update, steps=steps, log=log))
        atomic_json(OUT / (name + "_log.json"), log)

    if not log["validation"]:
        validate()
        checkpoint()
    while steps < TARGET:
        update += 1
        batch, profits = [], []
        mines = rng.choice(np.arange(7400, 7500), size=16, replace=False).tolist()
        for mine in mines:
            policy, row = residual_episode(size, mine, params, network, rng)
            if policy.samples:
                batch.append(ppo_data(policy.samples, row["profit"]))
            profits.append(row["profit"])
        entropy = .01 * max(0.0, 1 - steps / TARGET)
        loss = update_model(network, optimizer, batch, rng, entropy)
        steps += sum(len(arrays[0]) for arrays in batch)
        log["updates"].append(dict(update=update, steps=steps, mines=mines,
                                   mean_profit=mean(profits), loss=loss, entropy=entropy,
                                   log_std=network.log_std.detach().tolist()))
        if update % 10 == 0 or steps >= TARGET:
            validate()
        checkpoint()
        print(name, "update", update, "steps", steps, flush=True)
    return dict(size=size, seed=seed, steps=steps, selected_update=log["selected_update"],
                validation_profit=log["best"], path=selected.name, sha256=file_hash(selected))


def tune(pool, config):
    tasks = [("weighted" if not setting else "rule", size, False, mine, setting, config["params"])
             for size, setting, mine in product(SIZES, GRID, range(7400, 7412))]
    rows = list(pool.map(episode, tasks))
    picks = {}
    for size in SIZES:
        scores = [mean(r["profit"] for r in rows if r["shovels"] == size and tuple(r["setting"]) == s)
                  for s in GRID]
        best = GRID[max(range(len(GRID)), key=scores.__getitem__)]
        picks[str(size)] = dict(best="rule" if best else "weighted", setting=list(best), scores=scores)
    atomic_json(OUT / "tuning.json", dict(rows=rows, selected=picks))
    return picks


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    config = training_config()
    path = OUT / "config.json"
    if path.exists() and read("config") != config:
        raise ValueError("Frozen experiment configuration changed")
    atomic_json(path, config)
    with ProcessPoolExecutor(max_workers=6) as pool:
        picks = read("tuning")["selected"] if (OUT / "tuning.json").exists() else tune(pool, config)
        horizons = json.loads((ROOT / "results/dispatch_rom_routing_v2/selected.json").read_text())
        policies = list(pool.map(train_one, [(size, seed, config) for size, seed in product(SIZES, TRAIN_SEEDS)]))
    atomic_json(OUT / "manifest.json", dict(config=config, selected=picks, policies=policies,
                                           horizons={s: horizons[s]["settings"]["planner"] for s in picks}))


def final_episode(args):
    name, size, mine, manifest = args
    config = manifest["config"]
    params = config["params"]
    pick = manifest["selected"][str(size)]
    if name == "idle":
        row = AccountingSim(DispatchV3World(mine, size), False).run(IdlePolicy())
        return dict(row, policy=name, stress=False)
    if name in ("weighted", "best_rule", "planner"):
        matches = {"weighted": ("weighted", ()), "best_rule": (pick["best"], pick["setting"]),
                   "planner": ("planner", manifest["horizons"][str(size)])}
        policy, setting = matches[name]
        return dict(episode((policy, size, False, mine, setting, params)), policy=name)
    torch.set_num_threads(1)
    model = Network()
    model.load_state_dict(torch.load(OUT / f"size{size}_seed{name[-1]}_selected.pt", weights_only=True))
    return dict(residual_episode(size, mine, params, model)[1], policy=name)


def final():
    manifest = read("manifest")
    if manifest["config"] != training_config():
        raise ValueError("Final inputs differ from frozen training configuration")
    manifest_path = OUT / "manifest.json"
    committed = [manifest_path, *(OUT / row["path"] for row in manifest["policies"])]
    for path in committed:
        blob = subprocess.check_output(["git", "show", f"HEAD:{path.relative_to(ROOT)}"], cwd=ROOT)
        if blob != path.read_bytes():
            raise ValueError(f"Uncommitted final input: {path.name}")
    for row in manifest["policies"]:
        assert row["steps"] >= TARGET and file_hash(OUT / row["path"]) == row["sha256"]
    if (OUT / "final.json").exists():
        raise RuntimeError("The final split already finished")
    path = OUT / "final_checkpoint.jsonl"
    signature = file_hash(manifest_path)
    rows = []
    if path.exists():
        with path.open() as stream:
            assert json.loads(stream.readline()) == signature
            rows = [json.loads(line) for line in stream]
    tasks = [(name, size, mine, manifest)
             for name, size, mine in product(("idle", "weighted", "best_rule", "planner", "rl0", "rl1", "rl2"),
                                              SIZES, FINAL)]
    with ProcessPoolExecutor(max_workers=6) as pool, path.open("a", buffering=1) as stream:
        if stream.tell() == 0:
            stream.write(json.dumps(signature) + "\n")
        for row in pool.map(final_episode, tasks[len(rows):]):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 40 == 0:
                print("final", len(rows), "/", len(tasks), flush=True)
    cells = []
    for size, seed in product(SIZES, TRAIN_SEEDS):
        name = f"rl{seed}"
        result = compare(rows, False, {size: (name, "best_rule")}, (size,), relative=True)
        idle = compare(rows, False, {size: (name, "idle")}, (size,), relative=False)["currency"]
        ratios = result.get("relative", {})
        ours = [r["profit"] for r in rows if r["shovels"] == size and r["policy"] == name]
        checks = dict(positive_reference=not result["nonpositive"], positive_profit=mean(ours) > 0,
                      idle_mean_lower_above_zero=idle["mean_ci"][0] > 0)
        for key in ("mean", "median"):
            checks[key + "_over_2pct"] = key in ratios and ratios[key] > .02
            checks[key + "_lower_above_zero"] = key + "_ci" in ratios and ratios[key + "_ci"][0] > 0
        pairs = differences(rows, size, False, name, "best_rule")
        cells.append(dict(size=size, seed=seed, checks=checks, passed=all(checks.values()),
                          loss_share=mean(r["delta"] < 0 for r in pairs),
                          worst=sorted(pairs, key=lambda r: (r["delta"], r["seed"]))[:5],
                          idle=idle, **result))
    winners = {str(size): [r["seed"] for r in cells if r["size"] == size and r["passed"]] for size in SIZES}
    atomic_json(OUT / "final.json", dict(rows=rows, cells=cells, winners=winners,
                                        success={s: len(seeds) >= 2 for s, seeds in winners.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "final"))
    args = parser.parse_args()
    (train if args.stage == "train" else final)()
