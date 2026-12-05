"""Run Phase 5 imitation, shielded PPO, validation and one-time finals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from statistics import mean, stdev
import subprocess
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from dispatch_rl_fair_sim import FairSim
from dispatch_rom_confirm import bootstrap
from dispatch_rom_rl_exploratory import yard_features
from dispatch_rom_routing_v2 import ROOT, AccountingSim, controller, differences, episode, outcome, stage
from evaluate_dispatch_v3_validation import atomic_json, selected_parameters
from minerl.dispatch_rom_confirm import PublicROMState
from minerl.dispatch_v3 import DispatchV3World, STEPS
from tune_dispatch_v3 import make_policy


OUT = ROOT / "results" / "dispatch_rl_fair_test"
CELLS = list(product((4, 6), (False, True)))
GRID = [(), *product((10, 30), (5, 15))]
SEEDS = (0, 1, 2)


def cells(split):
    start, count = (7900, 25) if split == "validation" else (8000, 100)
    for i, (size, stress) in enumerate(CELLS):
        for mine in range(start + i * count, start + (i + 1) * count):
            yield size, stress, mine


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def config():
    files = ("docs/experiments/PREREGISTRATION_RL_FAIR_TEST.md", "scripts/dispatch_rl_fair_test.py",
             "scripts/dispatch_rl_fair_sim.py", "src/minerl/dispatch_v3.py",
             "src/minerl/dispatch_rom_control.py", "src/minerl/dispatch_rom_confirm.py",
             "src/minerl/dispatch_rom_routing_v2.py", "scripts/dispatch_rom_routing_v2.py",
             "scripts/dispatch_rom_rl_exploratory.py", "scripts/dispatch_rom_confirm.py",
             "scripts/tune_dispatch_v3.py")
    return dict(params={str(s): selected_parameters(s, "weighted")[0] for s in (4, 6)},
                files={p: digest(ROOT / p) for p in files}, torch=torch.__version__, numpy=np.__version__)


def save(path, data):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(26, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                   nn.Linear(64, 4))
        self.critic = nn.Sequential(nn.Linear(18, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                    nn.Linear(64, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def logits(self, features, mask):
        return (self.actor(features) + 2 * features[..., -4:]).masked_fill(~mask, -torch.inf)


def numpy_layers(network):
    return [(layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
            for layer in network if isinstance(layer, nn.Linear)]


def forward(layers, features):
    for weights, bias in layers[:-1]:
        features = np.tanh(features @ weights + bias)
    weights, bias = layers[-1]
    return features @ weights + bias


class Policy:
    def __init__(self, control, model, rng=None, teacher=None):
        self.control = control
        self.routing = self
        self.actor = numpy_layers(model.actor)
        self.critic = numpy_layers(model.critic)
        self.rng = rng
        self.teacher = teacher
        self.samples = []
        self.latencies = {"routing": [], "reclaim": []}
        self.overrides = 0

    def assignments(self, sim):
        return self.control.assignments(sim)

    def reclaim(self, sim, plant):
        return self.control.weighted.reclaim(sim, plant)

    def destination(self, sim, index):
        start = perf_counter_ns()
        state = PublicROMState(sim)
        current, yards = yard_features(state)
        truck = state.trucks[index]
        fallback = self.control.routing.destination(state, index)
        current.extend((truck.payload / 240, (truck.estimate - 60) / 10,
                        *(state.world.nominal_route(index, truck.face, p) / 30 for p in range(2))))
        features = np.asarray(current + [float(lane == fallback) for lane in range(4)], dtype=np.float32)
        mask = np.array([True, True, *(y["rom"] + y["rom_committed"] + truck.payload
                                      <= y["rom_capacity"] for y in yards)])
        if self.teacher is not None:
            action = self.teacher.destination(state, index)
        else:
            logits = forward(self.actor, features) + 2 * features[-4:]
            logits[~mask] = -np.inf
            if self.rng is None:
                action = int(np.argmax(logits))
            else:
                log_probs = logits - np.logaddexp.reduce(logits)
                action = int(np.argmax(log_probs + self.rng.gumbel(size=4)))
                value = float(forward(self.critic, features[:18])[0])
                self.samples.append((features, mask, action, float(log_probs[action]),
                                     value, sim.minute, float(sim.profit)))
        chosen = action
        if not mask[action] or (action >= 2 and
                               yards[action - 2]["buffer"] + yards[action - 2]["direct_committed"]
                               < 10 * yards[action - 2]["rate"]):
            chosen = fallback
            self.overrides += int(chosen != action)
        if self.teacher is not None:
            self.samples.append((features, mask, chosen))
        self.latencies["routing"].append(perf_counter_ns() - start)
        return chosen


def incumbent(size, manifest):
    choice = manifest["selected"][str(size)]
    weighted = make_policy("weighted", manifest["config"]["params"][str(size)])
    return controller(weighted, choice["name"], choice["setting"])


def benchmark(task):
    name, size, stress, mine, manifest = task
    choice = manifest["selected"][str(size)]
    baseline, setting = (choice["name"], choice["setting"]) if name == "rule" else ("planner", (40,))
    row = episode((baseline, size, stress, mine, setting, manifest["config"]["params"]))
    return dict(row, policy=name)


def learn_episode(size, stress, mine, manifest, model, teacher=False):
    control = incumbent(size, manifest)
    plan = controller(control.weighted, "planner", (40,)).routing if teacher else None
    policy = Policy(control, model, teacher=plan)
    row = outcome(AccountingSim(DispatchV3World(mine, size), stress), policy, "ppo", (), stress)
    return policy, dict(row, overrides=policy.overrides)


def shuffled(count, rng, epochs):
    for _ in range(epochs):
        order = rng.permutation(count)
        for start in range(0, count, 256):
            yield order[start:start + 256]


def imitation(model, optimizer, manifest, rng):
    examples = []
    for (size, stress), mine in product(CELLS, range(7810, 7814)):
        policy, _ = learn_episode(size, stress, mine, manifest, model, teacher=True)
        examples.extend(policy.samples)
    states, masks, lanes = zip(*examples)
    x, mask, y = torch.from_numpy(np.stack(states)), torch.from_numpy(np.stack(masks)), torch.tensor(lanes)
    for idx in shuffled(len(y), rng, 5):
        loss = nn.functional.cross_entropy(model.logits(x[idx], mask[idx]), y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return len(y)


def trajectory(sim, policy, terminal):
    if not policy.samples:
        return None
    states, masks, actions, log_probs, values, minutes, profits = zip(*policy.samples)
    boundary = 0.0
    if not terminal:
        public, _ = yard_features(PublicROMState(sim))
        boundary = float(forward(policy.critic, np.asarray(public, dtype=np.float32))[0])
    timeline = np.asarray((*minutes, sim.next_step))
    reward = np.diff(np.asarray((*profits, sim.profit))) / 100_000
    values = np.asarray((*values, boundary))
    discount = .99 ** np.diff(timeline)
    delta = reward + discount * values[1:] - values[:-1]
    advantage = np.empty(len(delta), dtype=np.float32)
    carry = 0.0
    for i in reversed(range(len(delta))):
        carry = delta[i] + discount[i] * .95 * carry
        advantage[i] = carry
    return (np.stack(states), np.stack(masks), np.asarray(actions), np.asarray(log_probs, dtype=np.float32),
            advantage, advantage + values[:-1].astype(np.float32))


def ppo(model, optimizer, pack, rng, coefficient):
    x, mask, y, old, advantage, target = [
        torch.from_numpy(np.concatenate(parts)) for parts in zip(*pack)
    ]
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    losses = []
    for idx in shuffled(len(y), rng, 4):
        distribution = Categorical(logits=model.logits(x[idx], mask[idx]))
        ratio = (distribution.log_prob(y[idx]) - old[idx]).exp()
        surrogate = torch.minimum(ratio * advantage[idx], ratio.clamp(.8, 1.2) * advantage[idx])
        loss = -surrogate.mean() - coefficient * distribution.entropy().mean()
        loss += .5 * nn.functional.mse_loss(model.critic(x[idx, :18]).squeeze(-1), target[idx])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), .5)
        optimizer.step()
        losses.append(float(loss.detach()))
    return mean(losses)


def validate(model, manifest, reference, seed, update, best):
    rows = [learn_episode(size, stress, mine, manifest, model)[1]
            for size, stress, mine in cells("validation")]
    for size in (4, 6):
        group = [r for r in rows if r["shovels"] == size]
        paired = [r["profit"] - reference[r["seed"]] for r in group]
        gain, se = mean(paired), stdev(paired) / np.sqrt(len(paired))
        if str(size) not in best or gain > best[str(size)]["gain"]:
            path = OUT / f"seed{seed}_size{size}.pt"
            save(path, model.state_dict())
            best[str(size)] = dict(update=update, gain=gain, se=float(se), fallback=bool(gain <= se),
                                   path=path.name, sha256=digest(path))
        print("validation", seed, size, update, round(gain), round(se), flush=True)
    return rows


def train_seed(args):
    seed, manifest, references = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Network()
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    path = OUT / f"seed{seed}_resume.pt"
    incumbent_policies = [incumbent(size, manifest) for size, _ in CELLS]
    if path.exists():
        saved = torch.load(path, weights_only=False)
        assert saved["manifest"] == manifest
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        best, log, sims = saved["best"], saved["log"], saved["sims"]
        first = saved["update"] + 1
    else:
        samples = imitation(model, optimizer, manifest, rng)
        best = {}
        log = dict(imitation_samples=samples, updates=[], validation={})
        sims = [None] * len(CELLS)
        first = 1
        log["validation"]["0"] = validate(model, manifest, references, seed, 0, best)
    for update in range(first, 301):
        pack, paths = [], []
        for i, (size, stress) in enumerate(CELLS):
            if sims[i] is None:
                sims[i] = FairSim(DispatchV3World(int(rng.integers(7800, 7900)), size), stress)
            sim = sims[i]
            start = sim.next_step
            policy = Policy(incumbent_policies[i], model, rng)
            terminal = sim.advance(policy, 125)
            data = trajectory(sim, policy, terminal)
            if data is not None:
                pack.append(data)
            paths.append(dict(seed=sim.world.seed, size=size, stress=stress, start=start,
                              stop=sim.next_step, terminal=terminal, actions=len(policy.samples),
                              overrides=policy.overrides))
            sim.policy = None
            if terminal:
                sims[i] = None
        coefficient = .01 * (300 - update) / 299
        loss = ppo(model, optimizer, pack, rng, coefficient) if pack else None
        log["updates"].append(dict(update=update, entropy=coefficient, loss=loss, paths=paths))
        if update % 100 == 0:
            log["validation"][str(update)] = validate(model, manifest, references, seed, update, best)
        if update % 10 == 0:
            atomic_json(OUT / f"seed{seed}_log.json", log)
            save(path, dict(manifest=manifest, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            rng=rng.bit_generator.state, best=best, log=log, sims=sims, update=update))
            print("trained", seed, update, flush=True)
    return dict(seed=seed, sizes=best, updates=len(log["updates"]))


def tune(pool, frozen):
    tasks = [("rule" if setting else "weighted", size, stress, mine, setting, frozen["params"])
             for size, setting, stress, mine in product((4, 6), GRID, (False, True), range(7800, 7806))]
    rows = list(pool.map(episode, tasks))
    selected = {}
    for size in (4, 6):
        scores = [mean(r["profit"] for r in rows if r["shovels"] == size and tuple(r["setting"]) == setting)
                  for setting in GRID]
        setting = GRID[max(range(len(GRID)), key=scores.__getitem__)]
        selected[str(size)] = dict(name="rule" if setting else "weighted", setting=list(setting), scores=scores)
    atomic_json(OUT / "tuning.json", dict(rows=rows, selected=selected))
    return selected


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = config()
    if (OUT / "config.json").exists() and read("config") != frozen:
        raise ValueError("Frozen experiment configuration changed")
    atomic_json(OUT / "config.json", frozen)
    with ProcessPoolExecutor(max_workers=8) as pool:
        selected = read("tuning")["selected"] if (OUT / "tuning.json").exists() else tune(pool, frozen)
        manifest = dict(config=frozen, selected=selected)
        if (OUT / "validation_rule.json").exists():
            validation = read("validation_rule")["rows"]
        else:
            validation = list(pool.map(benchmark, [("rule", s, stress, mine, manifest)
                                                   for s, stress, mine in cells("validation")]))
            atomic_json(OUT / "validation_rule.json", dict(rows=validation))
    references = {r["seed"]: r["profit"] for r in validation}
    with ProcessPoolExecutor(max_workers=3) as pool:
        policies = list(pool.map(train_seed, [(seed, manifest, references) for seed in SEEDS]))
    atomic_json(OUT / "manifest.json", dict(manifest, policies=policies))


def episode_final(args):
    name, size, stress, mine, manifest = args
    if name in ("rule", "planner"):
        return benchmark(args)
    seed = int(name[-1])
    selected = manifest["policies"][seed]["sizes"][str(size)]
    if selected["fallback"]:
        row = benchmark(("rule", size, stress, mine, manifest))
        return dict(row, policy=name, fallback=True)
    torch.set_num_threads(1)
    model = Network()
    model.load_state_dict(torch.load(OUT / selected["path"], weights_only=True))
    _, row = learn_episode(size, stress, mine, manifest, model)
    return dict(row, policy=name, fallback=False)


def latency(rows):
    calls = sum(r["routing_calls"] for r in rows)
    return sum(r["routing_ns"] for r in rows) / calls / 1000


def gate(rows, manifest):
    records = []
    for (size, stress), seed in product(CELLS, SEEDS):
        def group(name):
            return [r for r in rows if r["shovels"] == size and r["stress"] == stress and r["policy"] == name]

        name = f"ppo{seed}"
        rule, planner, rl = (group(n) for n in ("rule", "planner", name))
        paired = differences(rows, size, stress, name, "rule")
        raw = np.asarray([pair["delta"] for pair in paired])
        ref = np.asarray([pair["reference"] for pair in paired])
        ratio = bootstrap(raw / abs(ref)) if np.all(ref != 0) else None
        losses = float(np.mean(raw < 0))
        a_checks = dict(nonzero_reference=ratio is not None, loss_share_under_40pct=losses < .40)
        for key in ("mean", "median"):
            a_checks[key + "_over_2pct"] = ratio is not None and ratio[key] > .02
            a_checks[key + "_lower_above_zero"] = ratio is not None and ratio[key + "_ci"][0] > 0
        planner_gain = mean(r["profit"] for r in planner) - mean(r["profit"] for r in rule)
        captured = raw.mean() / planner_gain if planner_gain > 0 else None
        relative_time = latency(rl) / latency(planner)
        b_checks = dict(positive_planner_gain=planner_gain > 0, fraction_at_least_60pct=bool(
            captured is not None and captured >= .60), latency_under_10pct=relative_time < .10)
        records.append(dict(size=size, stress=stress, seed=seed, ratio=ratio, currency=bootstrap(raw),
                            loss_share=losses, capture=captured, latency_ratio=relative_time,
                            planner_gain=planner_gain, tier_a=all(a_checks.values()), tier_b=all(b_checks.values()),
                            a_checks=a_checks, b_checks=b_checks,
                            fallback=manifest["policies"][seed]["sizes"][str(size)]["fallback"],
                            worst=sorted(paired, key=lambda r: (r["delta"], r["seed"]))[:5]))
    passing = {str(size): {tier: [seed for seed in SEEDS if all(
        r[tier] for r in records if r["size"] == size and r["seed"] == seed)]
        for tier in ("tier_a", "tier_b")} for size in (4, 6)}
    return dict(rows=rows, records=records, passing=passing,
                success={s: {k: len(v) >= 2 for k, v in tiers.items()} for s, tiers in passing.items()})


def final():
    manifest = read("manifest")
    assert manifest["config"] == config()
    for path in (OUT / "manifest.json", *(OUT / c["path"] for p in manifest["policies"]
                                         for c in p["sizes"].values())):
        blob = subprocess.check_output(["git", "show", f"HEAD:{path.relative_to(ROOT)}"], cwd=ROOT)
        assert blob == path.read_bytes()
    if (OUT / "final.json").exists():
        raise RuntimeError("The one-time final test is already complete")
    fingerprint = digest(OUT / "manifest.json")
    tasks = [(name, size, stress, mine, manifest)
             for name, (size, stress, mine) in product(("rule", "planner", "ppo0", "ppo1", "ppo2"), cells("final"))]
    path = OUT / "final_checkpoint.jsonl"
    rows = []
    if path.exists():
        with path.open() as stream:
            assert json.loads(stream.readline()) == fingerprint
            rows = [json.loads(line) for line in stream]
    with ProcessPoolExecutor(max_workers=8) as pool, path.open("a", buffering=1) as stream:
        if stream.tell() == 0:
            stream.write(json.dumps(fingerprint) + "\n")
        for row in pool.map(episode_final, tasks[len(rows):]):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 40 == 0:
                print("final", len(rows), "/", len(tasks), flush=True)
    atomic_json(OUT / "final.json", gate(rows, manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "final"))
    args = parser.parse_args()
    (train if args.stage == "train" else final)()
