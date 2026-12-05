"""Exploratory eight-shovel PPO initialized from the tuned rule."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from statistics import mean
import subprocess

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from dispatch_rl_fair_sim import FairSim
from dispatch_rom_confirm import bootstrap
from dispatch_rom_joint_synthetic import GRID
from dispatch_rom_rl_exploratory import yard_features
from dispatch_rom_routing_v2 import ROOT, differences, outcome
from evaluate_dispatch_v3_validation import atomic_json, selected_parameters
from minerl.dispatch_v3 import DispatchV3World, STEPS
from minerl.rom_joint_synthetic import RegimeSim, RegimeWorld, ReportingState, PublicJointPolicy, BlendRule, controller
from tune_dispatch_v3 import make_policy


OUT = ROOT / "results" / "rom_joint_rl8_v2"
CONDITIONS = (False, True)
SEEDS = (0, 1, 2)
FEATURES = 32


class EightShovelWorld(RegimeWorld):
    """Retain the six-shovel regime generator exactly, with an eight-shovel base fleet."""

    def __init__(self, seed, severe):
        DispatchV3World.__init__(self, seed, 8)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 48119]))
        independent = rng.random((STEPS // 5, 3)) < .06
        states = np.logical_xor.accumulate(independent, axis=0) ^ rng.integers(0, 2, size=3).astype(bool)
        self.rates = self.plant_rate * (1 - (.45 if severe else .15) * states[:, :2])
        delay = np.maximum(0, np.arange(len(states)) - 2)
        reports = self.rates[delay] / self.plant_rate + rng.normal(0, .08, (len(states), 2))
        self.reports = self.plant_rate * np.clip(reports, .40, 1.15)
        self.ore_offsets = np.where(states[:, 2], 1, -1) * (2.25 if severe else .75)
        self.window = 0


class SegmentedRegimeSim(RegimeSim):
    advance = FairSim.advance

    def __init__(self, world):
        super().__init__(world)
        self.next_step = 0


def observation(state, index=None, plant=None):
    """Encode the current public state, action context, and four unprocessed reports."""
    values, yards = yard_features(state)
    if index is not None:
        truck = state.trucks[index]
        values.extend((truck.payload / 240, (truck.estimate - 60) / 10,
                       *(state.world.nominal_route(index, truck.face, p) / 30 for p in range(2))))
        mask = (True, True, *(y["rom"] + y["rom_committed"] + truck.payload
                              <= y["rom_capacity"] for y in yards))
    else:
        values.extend((0.0, 0.0, 0.0, 0.0))
        possible = plant is not None and yards[plant]["rom"] > 0 and yards[plant]["buffer"] < yards[plant]["capacity"]
        mask = (True, possible, False, False)
    values.extend((float(plant is not None), 0.0 if plant is None else 2.0 * plant - 1))
    values.extend([0.0] * (2 * (4 - len(state.report_history))))
    values.extend(rate / 300 for report in state.report_history for rate in report)
    return np.asarray(values, dtype=np.float32), np.asarray(mask, dtype=bool)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.route = nn.Linear(64, 4)
        self.reclaim = nn.Linear(64, 2)
        self.value = nn.Linear(64, 1)

    def forward(self, features, mask):
        hidden = self.body(features)
        route = self.route(hidden)
        reclaim = nn.functional.pad(self.reclaim(hidden), (0, 2))
        logits = torch.where(features[..., 22:23] > 0, reclaim, route)
        return logits.masked_fill(~mask, -torch.inf), self.value(hidden).squeeze(-1)


def layer(module):
    return module.weight.detach().numpy().T.copy(), module.bias.detach().numpy().copy()


class Agent:
    def __init__(self, model, rng=None, teacher=None, fallback=None):
        self.features = [layer(model.body[0]), layer(model.body[2])]
        self.heads = [layer(model.route), layer(model.reclaim)]
        self.value = layer(model.value)
        self.teacher = teacher
        self.rng = rng
        self.samples = []
        self.fallback = fallback
        self.shield_calls = 0
        self.shield_fallbacks = 0

    def hidden(self, x):
        for weights, bias in self.features:
            x = np.tanh(x @ weights + bias)
        return x

    def value_of(self, x):
        weights, bias = self.value
        return float((self.hidden(x) @ weights + bias)[0])

    def act(self, state, index=None, plant=None):
        x, mask = observation(state, index, plant)
        if self.teacher is not None:
            action = self.teacher.destination(state, index) if index is not None else int(
                self.teacher.reclaim(state, plant)
            )
            assert mask[action], (action, mask)
            self.samples.append((x, mask, action))
            return action
        hidden = self.hidden(x)
        weights, bias = self.heads[plant is not None]
        logits = hidden @ weights + bias
        allowed = mask[:len(logits)]
        logits[~allowed] = -np.inf
        if self.rng is None:
            probabilities = np.exp(logits - np.logaddexp.reduce(logits))
            action = int(np.argmax(probabilities))
            if self.fallback is not None:
                self.shield_calls += 1
                if probabilities[action] < .60:
                    self.shield_fallbacks += 1
                    return int(self.fallback.destination(state, index) if index is not None
                               else self.fallback.reclaim(state, plant))
            return action
        log_probs = logits - np.logaddexp.reduce(logits)
        action = int(np.argmax(log_probs + self.rng.gumbel(size=len(logits))))
        w, b = self.value
        self.samples.append((x, mask, action, float(log_probs[action]), float((hidden @ w + b)[0])))
        return action

    def destination(self, state, index):
        return self.act(state, index=index)

    def reclaim(self, state, plant):
        return bool(self.act(state, plant=plant))


class TrainingPolicy(PublicJointPolicy):
    def __init__(self, weighted, agent):
        super().__init__(weighted, agent, agent)
        self.clock = []

    def destination(self, sim, index):
        self.clock.append((sim.minute, float(sim.profit)))
        return super().destination(sim, index)

    def reclaim(self, sim, plant):
        self.clock.append((sim.minute, float(sim.profit)))
        return super().reclaim(sim, plant)


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def config():
    files = ("docs/experiments/PREREGISTRATION_ROM_JOINT_RL8_V2.md", "docs/experiments/PREREGISTRATION_ROM_JOINT_RL8_V2_AMENDMENT.md",
             "scripts/dispatch_rom_joint_rl8_v2.py",
             "src/minerl/rom_joint_synthetic.py", "src/minerl/dispatch_v3.py",
             "src/minerl/dispatch_rom_control.py", "src/minerl/dispatch_rom_confirm.py",
             "scripts/dispatch_rl_fair_sim.py", "scripts/dispatch_rom_rl_exploratory.py",
             "scripts/dispatch_rom_joint_synthetic.py", "scripts/dispatch_rom_routing_v2.py",
             "scripts/dispatch_rom_confirm.py", "scripts/tune_dispatch_v3.py")
    parent = ROOT / "results" / "rom_joint_rl8" / "manifest.json"
    return dict(params=selected_parameters(8, "weighted")[0], numpy=np.__version__, torch=torch.__version__,
                parent_manifest_sha256=sha(parent), files={p: sha(ROOT / p) for p in files})


def save(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def baseline(task):
    name, severe, mine, setting, params = task
    policy = controller(make_policy("weighted", params), name, setting)
    row = outcome(RegimeSim(EightShovelWorld(mine, severe)), policy, name, setting, severe)
    assert abs(row["rom_deposited"] - row["rom_terminal"] - row["reclaimed_tonnes"]) < 1e-5
    return row


def streams(split):
    start, count = (11100, 50) if split == "validation" else (11200, 100)
    for severe in CONDITIONS:
        yield from ((severe, mine) for mine in range(start + count * severe, start + count * (1 + severe)))


def tune(pool, frozen):
    tasks = [(name, severe, mine, setting, frozen["params"])
             for name in GRID for setting in GRID[name]
             for severe, mine in product(CONDITIONS, range(10000, 10008))]
    rows = list(pool.map(baseline, tasks))
    scores = {
        name: [mean(r["profit"] for r in rows if r["policy"] == name and tuple(r["setting"]) == setting)
               for setting in settings]
        for name, settings in GRID.items()
    }
    settings = {name: list(options[max(range(len(options)), key=scores[name].__getitem__)])
                for name, options in GRID.items()}
    settings["routing"] = settings["joint"]
    strongest = max(("weighted", "rule"), key=lambda name: max(scores[name]))
    selected = dict(settings=settings, strongest=strongest, scores=scores)
    atomic_json(OUT / "tuning.json", dict(rows=rows, selected=selected))
    return selected


def use_model(severe, mine, params, model, teacher=None):
    old = json.loads((ROOT / "results" / "rom_joint_rl8" / "manifest.json").read_text())
    lookahead, reserve = old["selected"]["settings"]["rule"]
    weighted = make_policy("weighted", params)
    fallback = None if teacher is not None else BlendRule(weighted, reserve, 5, lookahead)
    agent = Agent(model, teacher=teacher, fallback=fallback)
    policy = PublicJointPolicy(make_policy("weighted", params), agent, agent)
    row = outcome(RegimeSim(EightShovelWorld(mine, severe)), policy, "ppo", (), severe)
    assert abs(row["rom_deposited"] - row["rom_terminal"] - row["reclaimed_tonnes"]) < 1e-5
    row["shield_calls"] = agent.shield_calls
    row["shield_fallbacks"] = agent.shield_fallbacks
    return agent, row


def minibatches(length, rng, epochs):
    for _ in range(epochs):
        order = rng.permutation(length)
        for start in range(0, length, 256):
            yield order[start:start + 256]


def imitate(model, optimizer, params, hyper, rng):
    samples = []
    for severe, mine in product(CONDITIONS, range(11000, 11008)):
        teacher = controller(make_policy("weighted", params), "rule", hyper["rule"]).routing
        agent, _ = use_model(severe, mine, params, model, teacher)
        samples.extend(agent.samples)
    states, masks, lanes = zip(*samples)
    x = torch.from_numpy(np.stack(states))
    mask = torch.from_numpy(np.stack(masks))
    actions = torch.tensor(lanes)
    for idx in minibatches(len(samples), rng, 5):
        logits, _ = model(x[idx], mask[idx])
        loss = nn.functional.cross_entropy(logits, actions[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return len(samples)


def trajectory(sim, policy, agent, terminal):
    if not agent.samples:
        return None
    x, mask, action, old, values = zip(*agent.samples)
    timeline = policy.clock + [(sim.next_step, float(sim.profit))]
    minutes, profits = map(np.asarray, zip(*timeline))
    endpoint = 0.0 if terminal else agent.value_of(observation(ReportingState(sim))[0])
    values = np.asarray((*values, endpoint))
    discount = .99 ** np.diff(minutes)
    rewards = np.diff(profits) / 100_000
    delta = rewards + discount * values[1:] - values[:-1]
    advantage = np.empty(len(delta), dtype=np.float32)
    carry = 0.0
    for i in reversed(range(len(delta))):
        carry = delta[i] + discount[i] * .95 * carry
        advantage[i] = carry
    return (np.stack(x), np.stack(mask), np.asarray(action), np.asarray(old, dtype=np.float32),
            advantage, advantage + values[:-1].astype(np.float32))


def ppo(model, optimizer, pack, rng, coefficient):
    x, mask, y, old, advantage, target = [
        torch.from_numpy(np.concatenate(parts)) for parts in zip(*pack)
    ]
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    losses = []
    for idx in minibatches(len(y), rng, 4):
        logits, value = model(x[idx], mask[idx])
        distribution = Categorical(logits=logits)
        ratio = (distribution.log_prob(y[idx]) - old[idx]).exp()
        surrogate = torch.minimum(ratio * advantage[idx], ratio.clamp(.8, 1.2) * advantage[idx])
        loss = -surrogate.mean() - coefficient * distribution.entropy().mean()
        loss += .5 * nn.functional.mse_loss(value, target[idx])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), .5)
        optimizer.step()
        losses.append(float(loss.detach()))
    return mean(losses)


def train_seed(args):
    seed, setup, reference = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = setup["config"]["params"]
    model = Network()
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    path = OUT / f"seed{seed}_resume.pt"
    selected = OUT / f"seed{seed}_selected.pt"
    states = [None] * 4
    log = dict(seed=seed, validation=[], updates=[])
    best = None
    first = 1

    def validate(update):
        nonlocal best
        rows = [use_model(severe, mine, params, model)[1] for severe, mine in streams("validation")]
        gain = mean(r["profit"] - reference[r["seed"]] for r in rows)
        log["validation"].append(dict(update=update, gain=gain, rows=rows))
        if best is None or gain > best["gain"]:
            save(selected, model.state_dict())
            best = dict(seed=seed, update=update, gain=gain, path=selected.name, sha256=sha(selected))
        print("validation", seed, update, round(gain), flush=True)

    def checkpoint(update):
        save(path, dict(setup=setup, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        rng=rng.bit_generator.state, states=states, log=log, best=best, update=update))
        atomic_json(OUT / f"seed{seed}_log.json", log)

    if path.exists():
        saved = torch.load(path, weights_only=False)
        assert saved["setup"] == setup
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        states, log, best = saved["states"], saved["log"], saved["best"]
        first = saved["update"] + 1
    else:
        log["demonstrations"] = imitate(model, optimizer, params, setup["selected"]["settings"], rng)
        validate(0)
        checkpoint(0)
    for update in range(first, 301):
        pack, paths = [], []
        for i, severe in enumerate((False, False, True, True)):
            if states[i] is None:
                mine = int(rng.integers(11000, 11100))
                states[i] = SegmentedRegimeSim(EightShovelWorld(mine, severe))
            sim = states[i]
            start = sim.next_step
            agent = Agent(model, rng=rng)
            policy = TrainingPolicy(make_policy("weighted", params), agent)
            terminal = sim.advance(policy, 125)
            data = trajectory(sim, policy, agent, terminal)
            if data is not None:
                pack.append(data)
            paths.append(dict(seed=sim.world.seed, severe=severe, start=start, stop=sim.next_step,
                              terminal=terminal, decisions=len(agent.samples)))
            sim.policy = None
            if terminal:
                states[i] = None
        coefficient = .01 * (300 - update) / 299
        loss = ppo(model, optimizer, pack, rng, coefficient) if pack else None
        log["updates"].append(dict(update=update, entropy=coefficient, loss=loss, paths=paths))
        if update % 100 == 0:
            validate(update)
        if update % 10 == 0:
            checkpoint(update)
            print("trained", seed, update, flush=True)
    return best


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = config()
    if (OUT / "config.json").exists() and read("config") != frozen:
        started = any(OUT.glob("seed*_resume.pt")) or any(OUT.glob("seed*_selected.pt"))
        if started or (OUT / "final.json").exists():
            raise ValueError("Frozen experiment configuration changed after training started")
    atomic_json(OUT / "config.json", frozen)
    with ProcessPoolExecutor(max_workers=8) as pool:
        previous = json.loads((ROOT / "results" / "rom_joint_rl8" / "manifest.json").read_text())
        selected = previous["selected"]
        setup = dict(config=frozen, selected=selected)
        name = selected["strongest"]
        if (OUT / "validation_rule.json").exists():
            validation = read("validation_rule")["rows"]
        else:
            validation = list(pool.map(baseline, [(name, severe, mine, selected["settings"][name], frozen["params"])
                                                  for severe, mine in streams("validation")]))
            atomic_json(OUT / "validation_rule.json", dict(rows=validation))
    reference = {r["seed"]: r["profit"] for r in validation}
    with ProcessPoolExecutor(max_workers=3) as pool:
        selected_models = list(pool.map(train_seed, [(seed, setup, reference) for seed in SEEDS]))
    atomic_json(OUT / "manifest.json", dict(setup, policies=selected_models))


def final_episode(task):
    name, severe, mine, setup = task
    params = setup["config"]["params"]
    if not name.startswith("ppo"):
        return baseline((name, severe, mine, setup["selected"]["settings"][name], params))
    torch.set_num_threads(1)
    model = Network()
    selected = setup["policies"][int(name[-1])]
    model.load_state_dict(torch.load(OUT / selected["path"], weights_only=True))
    _, row = use_model(severe, mine, params, model)
    return dict(row, policy=name)


def final_results(rows, setup):
    strongest = setup["selected"]["strongest"]
    comparisons = []
    for seed, severe, ref in product(SEEDS, CONDITIONS, (strongest, "joint")):
        paired = differences(rows, 8, severe, f"ppo{seed}", ref)
        delta = np.asarray([p["delta"] for p in paired])
        ref_values = np.asarray([p["reference"] for p in paired])
        stats = bootstrap(delta / abs(ref_values)) if np.all(ref_values != 0) else None
        loss = float(np.mean(delta < 0))
        checks = {"nonzero_reference": stats is not None}
        if severe:
            checks["loss_share_under_40pct"] = loss < .4
            for key in ("mean", "median"):
                checks[key + "_over_2pct"] = stats is not None and stats[key] > .02
                checks[key + "_lower_above_zero"] = stats is not None and stats[key + "_ci"][0] > 0
        else:
            checks["mean_at_least_minus_1pct"] = stats is not None and stats["mean"] >= -.01
        comparisons.append(dict(seed=seed, severe=severe, reference=ref, relative=stats,
                                currency=bootstrap(delta), checks=checks, passed=all(checks.values()),
                                loss_share=loss, worst=sorted(paired, key=lambda p: (p["delta"], p["seed"]))[:5],
                                zero_reference=[p["seed"] for p in paired if p["reference"] == 0]))
    winners = [seed for seed in SEEDS if all(r["passed"] for r in comparisons if r["seed"] == seed)]
    return dict(rows=rows, comparisons=comparisons, winners=winners, passed=len(winners) >= 2)


def final():
    manifest = read("manifest")
    assert manifest["config"] == config()
    for path in (OUT / "manifest.json", *(OUT / c["path"] for c in manifest["policies"])):
        blob = subprocess.check_output(["git", "show", f"HEAD:{path.relative_to(ROOT)}"], cwd=ROOT)
        assert blob == path.read_bytes()
    for policy in manifest["policies"]:
        assert sha(OUT / policy["path"]) == policy["sha256"]
    if (OUT / "final.json").exists():
        raise RuntimeError("The fixed final split already finished")
    fingerprint = sha(OUT / "manifest.json")
    tasks = [(name, severe, mine, manifest) for name, (severe, mine) in
             product(("weighted", "rule", "joint", "routing", "ppo0", "ppo1", "ppo2"), streams("final"))]
    path = OUT / "final_checkpoint.jsonl"
    rows = []
    if path.exists():
        with path.open() as stream:
            assert json.loads(stream.readline()) == fingerprint
            rows = [json.loads(line) for line in stream]
    with ProcessPoolExecutor(max_workers=8) as pool, path.open("a", buffering=1) as stream:
        if stream.tell() == 0:
            stream.write(json.dumps(fingerprint) + "\n")
        for row in pool.map(final_episode, tasks[len(rows):]):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 40 == 0:
                print("final", len(rows), "/", len(tasks), flush=True)
    atomic_json(OUT / "final.json", final_results(rows, manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "final"))
    args = parser.parse_args()
    (train if args.stage == "train" else final)()
