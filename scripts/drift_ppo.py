"""History-conditioned residual PPO for Drift V1."""
import numpy as np
import torch

from minerl.drift import DriftRule
from minerl.rl_multispec import MultiSpecActorCritic, MultiSpecRLAgent, MultiSpecRLConfig


class DriftAgent(MultiSpecRLAgent):
    def __init__(self, p, config, baseline, history_length=4):
        super().__init__(p, config, baseline)
        self.history_length = history_length
        self.obs_dim = 4 + p.K + history_length * 6
        self.net = MultiSpecActorCritic(self.obs_dim, self.action_dim, config).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=config.lr)

    def _get_obs(self, sim):
        now = min(sim.t, self.p.T - 1)
        layers = sim.pile_layers[1]
        age_days = sum((sim.t - row["deposited"]) * row["tonnes"] for row in layers)
        age_days /= 2 * max(sim.pile_T[1], 1)
        current = [sim.price[now], sim.pile_T[1] / self.p.pile_cap,
                   age_days / 14, (self.p.T - sim.t) / self.p.T]
        for face, segment in enumerate(sim.seg):
            current.append(sim.mine.est_specs[face, segment, 0] / 65 if segment < self.p.N else 0)
        history = np.zeros((self.history_length, 6), dtype=np.float32)
        labs = {row[1]: row for row in sim.labs}
        recent = sim.feedback[-self.history_length:]
        for index, (shift, feed, recovery) in enumerate(recent, start=self.history_length - len(recent)):
            history[index, :3] = ((sim.t - shift) / 40, feed / 1750, recovery)
            if shift in labs:
                _, _, hardness, partings = labs[shift]
                history[index, 3:] = (1, hardness, partings / 0.16)
        return np.concatenate((np.asarray(current, dtype=np.float32), history.ravel()))


def make_agent(p, theta, history_length=4):
    config = MultiSpecRLConfig(
        episodes_per_update=16, reward_scale=100_000.0, initial_log_std=-2.0,
        start_at_baseline=True, bounded_exploration=True, residual_scale=0.2,
    )
    return DriftAgent(p, config, DriftRule(p, "adaptive", theta), history_length)
