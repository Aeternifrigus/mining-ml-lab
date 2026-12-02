"""Preregistered RL study where the learned component chooses drilling actions only."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from minerl.multispec import MultiSpecSim, make_multispec_mine_and_scenario
from minerl.multispec_rules import StockpileOptimizingRule
from minerl.rl_drilling import (DrillActorCritic, DrillPPOConfig,
                                drill_action_mask, masked_distribution,
                                public_drill_observation)
from moderate3_tail_experiment import params as make_params
from cmaes_tune_moderate3 import FixedReclaimOffsets

OUT = ROOT / "results" / "adaptive_drilling_rl"
TUNE = tuple(range(900000, 900200))
VALIDATION = tuple(range(901000, 901200))
FINAL = tuple(range(902000, 902200))
PPO_SEEDS = (12026, 12027, 12028)
LOOKAHEADS = (1, 2, 3, 5)
VALUE_MULTIPLIERS = (0.5, 0.75, 1.0, 1.25, 1.5)
BOOTSTRAPS = 20000
BOOTSTRAP_SEED = 20261205
EPISODES_PER_UPDATE = 16
UPDATES = 300
DEVICE = torch.device("cpu")


def load_frozen_offsets():
    record = json.loads((ROOT / "results/multispec/moderate3_tail_v1/moderate3_tail_v1_validation.json").read_text())
    return np.asarray(record["offsets"], dtype=np.float32)


def make_world(seed):
    p = make_params()
    mine, scenario = make_multispec_mine_and_scenario(int(seed), p)
    np.clip(scenario.true_specs[..., 0], 0, 100, out=scenario.true_specs[..., 0])
    return p, mine, scenario


class DrillThresholdRule:
    def __init__(self, base, lookahead=8, value_multiplier=1.0, enabled=True):
        self.base = base
        self.lookahead = int(lookahead)
        self.value_multiplier = float(value_multiplier)
        self.enabled = bool(enabled)

    def __getattr__(self, key):
        return getattr(self.base, key)

    def drill_choice(self, sim):
        if not self.enabled or not sim.p.drill:
            return None
        candidates = []
        for face in range(sim.K):
            seg = int(sim.seg[face])
            if seg >= sim.N or sim.revealed[face, seg]:
                continue
            voi = 0.0
            for offset in range(self.lookahead):
                index = seg + offset
                if index >= sim.N:
                    break
                if not sim.revealed[face, index]:
                    shortfall = max(0.0, sim.p.band_lo - self.base.belief_fe(sim, face, index))
                    voi += shortfall * sim.max_dig(face) / (offset + 1)
            if self.value_multiplier * voi > sim.p.drill_cost:
                candidates.append((voi, -face, face))
        return max(candidates)[2] if candidates else None

    def act(self, sim):
        dig, assignment, phi, _ = self.base.act(sim)
        return dig, assignment, phi, self.drill_choice(sim)


class PublicFeatureEncoder:
    def __init__(self, p):
        self.p = p
        self.dim = p.K * (3 + 4 * 7) + 10

    def __call__(self, sim):
        return public_drill_observation(sim)


class DrillPolicy:
    def __init__(self, p, offsets, lookahead=8, value_multiplier=1.0, net=None):
        self.p = p
        self.base = FixedReclaimOffsets(p, offsets)
        self.rule = DrillThresholdRule(self.base, lookahead, value_multiplier)
        self.encoder = PublicFeatureEncoder(p)
        config = DrillPPOConfig(self.encoder.dim, p.K)
        self.net = net or DrillActorCritic(config).to(DEVICE)
        self.net.eval()

    @torch.no_grad()
    def choose(self, sim, deterministic=True):
        obs = self.encoder(sim)
        logits, _ = self.net(torch.as_tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0))
        mask = drill_action_mask(sim)
        distribution = masked_distribution(logits[0], mask)
        action = int(torch.argmax(distribution.logits).item()) if deterministic else int(distribution.sample().item())
        return None if action == 0 else action - 1

    def act(self, sim, deterministic=True, storage=None):
        dig, assignment, phi, fallback = self.rule.act(sim)
        obs = self.encoder(sim)
        mask = drill_action_mask(sim)
        logits, value = self.net(torch.as_tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0))
        distribution = masked_distribution(logits[0], mask)
        if deterministic:
            action = int(torch.argmax(distribution.logits).item())
            logp = None
        else:
            sample = distribution.sample()
            action = int(sample.item())
            logp = float(distribution.log_prob(sample).item())
        drill = None if action == 0 else action - 1
        if drill is not None and not mask[drill + 1]:
            drill = fallback
        if storage is not None:
            storage["obs"].append(obs)
            storage["mask"].append(mask)
            storage["action"].append(action)
            storage["logp"].append(logp)
            storage["value"].append(float(value.item()))
        return dig, assignment, phi, drill


class IdlePolicy:
    def __init__(self, p):
        self.p = p

    def act(self, sim):
        return (np.zeros(sim.K), np.zeros(sim.K, dtype=int),
                np.zeros(self.p.n_stockpiles), None)


def episode(policy, seed, deterministic=True, collect=False):
    p, mine, scenario = make_world(seed)
    sim = MultiSpecSim(mine, scenario, p)
    sim.reset()
    trajectory = {"obs": [], "mask": [], "action": [], "logp": [], "value": [], "reward": []} if collect else None
    total = 0.0
    while True:
        if isinstance(policy, DrillPolicy):
            dig, assignment, phi, drill = policy.act(sim, deterministic, trajectory)
        else:
            dig, assignment, phi, drill = policy.act(sim)
        reward, done = sim.step(dig, assignment, phi, drill)
        total += reward
        if collect:
            trajectory["reward"].append(float(reward) / 100000.0)
        if done:
            break
    return total, trajectory


def evaluate_rule(args):
    seed, lookahead, multiplier, disabled = args
    p, _, _ = make_world(seed)
    base = FixedReclaimOffsets(p, load_frozen_offsets())
    rule = DrillThresholdRule(base, lookahead, multiplier, enabled=not disabled)
    value, _ = episode(rule, seed)
    return dict(seed=seed, lookahead=lookahead, multiplier=multiplier,
                disabled=disabled, profit=value)


def tune_rules():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(seed, horizon, multiplier, False)
             for horizon in LOOKAHEADS for multiplier in VALUE_MULTIPLIERS for seed in TUNE]
    tasks += [(seed, 8, 1.0, True) for seed in TUNE]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(evaluate_rule, tasks, chunksize=4))
    score = {}
    for horizon in LOOKAHEADS:
        for multiplier in VALUE_MULTIPLIERS:
            vals = [r["profit"] for r in rows if r["lookahead"] == horizon
                    and r["multiplier"] == multiplier and not r["disabled"]]
            score[(horizon, multiplier)] = float(np.mean(vals))
    selected = max(score, key=lambda x: (score[x], -x[0], -x[1]))
    payload = dict(tuning_seeds=[TUNE[0], TUNE[-1]], selected_lookahead=selected[0],
                   selected_multiplier=selected[1], score={f"{a}:{b}": v for (a, b), v in score.items()},
                   rows=rows)
    (OUT / "rule_tuning.json").write_text(json.dumps(payload, indent=2))
    return selected


def frozen_rule(p, offsets, setting):
    return DrillThresholdRule(FixedReclaimOffsets(p, offsets), setting[0], setting[1])


def bc_warm_start(policy, setting):
    rows = {"obs": [], "mask": [], "target": []}
    p = make_params()
    rule = frozen_rule(p, load_frozen_offsets(), setting)
    for seed in TUNE:
        _, mine, scenario = make_world(seed)
        sim = MultiSpecSim(mine, scenario, p)
        sim.reset()
        while True:
            rows["obs"].append(public_drill_observation(sim))
            rows["mask"].append(drill_action_mask(sim))
            dig, assignment, phi, drill = rule.act(sim)
            rows["target"].append(0 if drill is None else drill + 1)
            _, done = sim.step(dig, assignment, phi, drill)
            if done:
                break
    obs = torch.as_tensor(np.asarray(rows["obs"]), dtype=torch.float32)
    masks = torch.as_tensor(np.asarray(rows["mask"]), dtype=torch.bool)
    targets = torch.as_tensor(rows["target"], dtype=torch.long)
    optimizer = torch.optim.Adam(policy.net.parameters(), lr=3e-4)
    for _ in range(20):
        for start in range(0, len(obs), 512):
            idx = torch.randperm(len(obs))[start:start + 512]
            logits, _ = policy.net(obs[idx])
            logits = logits.masked_fill(~masks[idx], -1e9)
            loss = nn.functional.cross_entropy(logits, targets[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def collect_update(policy, optimizer, seeds, entropy_coef):
    trajectories = []
    for seed in seeds:
        _, trajectory = episode(policy, int(seed), deterministic=False, collect=True)
        trajectories.append(trajectory)
    obs, masks, actions, logps, returns, advantages = [], [], [], [], [], []
    config = policy.net
    del config
    gamma, lam = 0.99, 0.95
    for tr in trajectories:
        rewards = np.asarray(tr["reward"], dtype=np.float32)
        values = np.asarray(tr["value"], dtype=np.float32)
        adv = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            nxt = values[t + 1] if t + 1 < len(values) else 0.0
            delta = rewards[t] + gamma * nxt - values[t]
            gae = delta + gamma * lam * gae
            adv[t] = gae
        ret = adv + values
        obs.extend(tr["obs"])
        masks.extend(tr["mask"])
        actions.extend(tr["action"])
        logps.extend(tr["logp"])
        returns.extend(ret.tolist())
        advantages.extend(adv.tolist())
    obs = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    masks = torch.as_tensor(np.asarray(masks), dtype=torch.bool)
    actions = torch.as_tensor(actions, dtype=torch.long)
    old_logps = torch.as_tensor(logps, dtype=torch.float32)
    returns = torch.as_tensor(returns, dtype=torch.float32)
    advantages = torch.as_tensor(advantages, dtype=torch.float32)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    for _ in range(4):
        order = torch.randperm(len(obs))
        for start in range(0, len(obs), 64):
            idx = order[start:start + 64]
            logits, values = policy.net(obs[idx])
            logits = logits.masked_fill(~masks[idx], -1e9)
            dist = Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(actions[idx]) - old_logps[idx])
            surrogate = torch.minimum(ratio * advantages[idx],
                                      ratio.clamp(0.8, 1.2) * advantages[idx])
            value_loss = (values - returns[idx]).square().mean()
            loss = -surrogate.mean() + 0.5 * value_loss - entropy_coef * dist.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.net.parameters(), 0.5)
            optimizer.step()


def train_one(training_seed, setting, offsets):
    torch.manual_seed(training_seed)
    np.random.seed(training_seed)
    p = make_params()
    encoder = PublicFeatureEncoder(p)
    config = DrillPPOConfig(encoder.dim, p.K)
    policy = DrillPolicy(p, offsets, *setting, net=DrillActorCritic(config).to(DEVICE))
    bc_warm_start(policy, setting)
    optimizer = torch.optim.Adam(policy.net.parameters(), lr=3e-4)
    rng = np.random.default_rng(training_seed)
    out = OUT / f"seed_{training_seed}"
    out.mkdir(parents=True, exist_ok=True)
    best = -np.inf
    with (out / "validation.jsonl").open("w") as log:
        for update in range(UPDATES + 1):
            if update % 10 == 0 or update == UPDATES:
                profits = [episode(policy, seed)[0] for seed in VALIDATION]
                mean = float(np.mean(profits))
                log.write(json.dumps(dict(update=update, mean=mean, profits=profits)) + "\n")
                log.flush()
                if mean > best:
                    best = mean
                    torch.save(policy.net.state_dict(), out / "selected.pt")
            if update == UPDATES:
                break
            entropy = 0.01 * (1.0 - update / UPDATES)
            sampled = rng.choice(TUNE, size=EPISODES_PER_UPDATE, replace=False)
            collect_update(policy, optimizer, sampled, entropy)
    return out / "selected.pt"


def final_eval():
    out = OUT / "final.json"
    if out.exists():
        raise RuntimeError("Final seed range has already been opened")
    tuning = json.loads((OUT / "rule_tuning.json").read_text())
    setting = (tuning["selected_lookahead"], tuning["selected_multiplier"])
    offsets = load_frozen_offsets()
    rows = []
    p = make_params()
    base = frozen_rule(p, offsets, setting)
    no_drill = frozen_rule(p, offsets, setting)
    no_drill.enabled = False
    original = FixedReclaimOffsets(p, offsets)
    idle = IdlePolicy(p)
    policies = {}
    for training_seed in PPO_SEEDS:
        config = DrillPPOConfig(PublicFeatureEncoder(p).dim, p.K)
        net = DrillActorCritic(config).to(DEVICE)
        path = OUT / f"seed_{training_seed}" / "selected.pt"
        net.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        policies[training_seed] = DrillPolicy(p, offsets, *setting, net=net)
    for seed in FINAL:
        references = {
            "best_tuned_drill_rule": episode(base, seed)[0],
            "no_drill": episode(no_drill, seed)[0],
            "original_drill_rule": episode(original, seed)[0],
            "idle": episode(idle, seed)[0],
        }
        for training_seed in PPO_SEEDS:
            policy = policies[training_seed]
            profit = episode(policy, seed)[0]
            rows.append(dict(seed=seed, training_seed=training_seed, profit=profit,
                             references=references))
    out.write_text(json.dumps(dict(setting=setting, rows=rows), indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("tune", "train", "final"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "tune":
        selected = tune_rules()
        print("Selected rule setting", selected, flush=True)
    elif args.stage == "train":
        tuning = json.loads((OUT / "rule_tuning.json").read_text())
        setting = (tuning["selected_lookahead"], tuning["selected_multiplier"])
        for seed in PPO_SEEDS:
            print("Training seed", seed, flush=True)
            train_one(seed, setting, load_frozen_offsets())
    else:
        final_eval()
        print("Final range evaluated once", flush=True)


if __name__ == "__main__":
    main()
