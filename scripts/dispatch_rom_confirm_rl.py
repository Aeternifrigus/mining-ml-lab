"""Rebuilt ROM imitation and PPO engine, with the historical gate left closed."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from minerl.dispatch_rom_confirm import MatchedPolicy
from minerl.dispatch_v3 import STEPS


def routing_features(state, index):
    truck = state.trucks[index]
    values = []
    rom_mask = []
    for plant in range(2):
        yard = state.yard(plant)
        low, high = yard["band"]
        values.extend((
            yard["buffer"] / yard["capacity"], yard["rom"] / yard["rom_capacity"],
            (state.estimated_buffer_grade[plant] - 60) / 10 if yard["buffer"] else 0,
            (state.estimated_rom_grade[plant] - 60) / 10 if yard["rom"] else 0,
            (low - 60) / 10, (high - 60) / 10, yard["rate"] / 300,
            yard["direct_committed"] / yard["capacity"], yard["rom_committed"] / yard["rom_capacity"],
        ))
        rom_mask.append(yard["rom"] + yard["rom_committed"] + truck.payload <= yard["rom_capacity"])
    values.extend((truck.payload / 240, (truck.estimate - 60) / 10,
                   *(state.world.nominal_route(index, truck.face, p) / 30 for p in range(2))))
    return np.asarray(values, dtype=np.float32), np.asarray((True, True, *rom_mask), dtype=bool)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(22, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, 4)
        self.critic = nn.Linear(64, 1)

    def forward(self, features, mask):
        hidden = self.body(features)
        return self.actor(hidden).masked_fill(~mask, -torch.inf), self.critic(hidden).squeeze(-1)


@dataclass
class Sample:
    features: np.ndarray
    mask: np.ndarray
    action: int
    log_prob: float = 0.0
    value: float = 0.0


class RoutingAgent:
    def __init__(self, network=None, teacher=None, training=False):
        self.network = network
        self.teacher = teacher
        self.training = training
        self.samples = []

    def destination(self, state, index):
        features, mask = routing_features(state, index)
        if self.teacher is not None:
            action = self.teacher.destination(state, index)
            assert mask[action]
            self.samples.append(Sample(features, mask, action))
            return action
        with torch.no_grad():
            logits, value = self.network(torch.from_numpy(features), torch.from_numpy(mask))
            if not self.training:
                return int(logits.argmax())
            distribution = Categorical(logits=logits)
            action = distribution.sample()
            self.samples.append(Sample(features, mask, int(action),
                                       float(distribution.log_prob(action)), float(value)))
            return int(action)


class LearningPolicy(MatchedPolicy):
    def __init__(self, weighted, agent):
        super().__init__(weighted, agent, weighted)
        self.clock = []

    def destination(self, sim, index):
        self.clock.append((sim.minute, float(sim.profit)))
        return super().destination(sim, index)


def tensors(samples):
    return (torch.from_numpy(np.stack([s.features for s in samples])),
            torch.from_numpy(np.stack([s.mask for s in samples])),
            torch.tensor([s.action for s in samples]))


def minibatches(count, rng, epochs):
    for _ in range(epochs):
        order = rng.permutation(count)
        for start in range(0, count, 256):
            yield order[start:start + 256]


def imitate(network, optimizer, samples, rng):
    features, masks, actions = tensors(samples)
    losses = []
    for batch in minibatches(len(samples), rng, 5):
        logits, _ = network(features[batch], masks[batch])
        loss = nn.functional.cross_entropy(logits, actions[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def ppo_update(network, optimizer, samples, clock, terminal_profit, rng):
    if not samples:
        return None
    features, masks, actions = tensors(samples)
    sequence = clock + [(STEPS, terminal_profit)]
    values = np.asarray([sample.value for sample in samples] + [0.0])
    old_log = torch.tensor([sample.log_prob for sample in samples])
    estimates = np.empty(len(samples), dtype=np.float32)
    carry = 0.0
    for i in reversed(range(len(samples))):
        minute, profit = sequence[i]
        next_minute, next_profit = sequence[i + 1]
        discount = .99 ** (next_minute - minute)
        reward = (next_profit - profit) / 100_000
        delta = reward + discount * values[i + 1] - values[i]
        carry = delta + discount * .95 * carry
        estimates[i] = carry
    advantages = torch.from_numpy(estimates)
    returns = torch.from_numpy(estimates + values[:-1].astype(np.float32))
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    losses = []
    for batch in minibatches(len(samples), rng, 4):
        logits, values = network(features[batch], masks[batch])
        dist = Categorical(logits=logits)
        ratio = (dist.log_prob(actions[batch]) - old_log[batch]).exp()
        surrogate = torch.minimum(ratio * advantages[batch], ratio.clamp(.8, 1.2) * advantages[batch])
        loss = -surrogate.mean() + .5 * nn.functional.mse_loss(values, returns[batch])
        loss -= .01 * dist.entropy().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), .5)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


if __name__ == "__main__":
    raise SystemExit("The historical ROM confirmation gate failed. Use dispatch_rom_routing_v2_rl.py for the new routing study.")
