"""Discrete PPO controller for simulator-only geological information acquisition."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


@dataclass
class DrillPPOConfig:
    obs_dim: int
    n_faces: int
    hidden_dim: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 64
    reward_scale: float = 100000.0
    entropy_coef: float = 0.01


class DrillActorCritic(nn.Module):
    """Actions are no drill, or drill one of K faces."""

    def __init__(self, config: DrillPPOConfig):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(config.obs_dim, config.hidden_dim), nn.Tanh(),
            nn.Linear(config.hidden_dim, config.hidden_dim), nn.Tanh(),
        )
        self.actor = nn.Linear(config.hidden_dim, config.n_faces + 1)
        self.critic = nn.Linear(config.hidden_dim, 1)

    def forward(self, obs):
        hidden = self.trunk(obs)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


def public_drill_observation(sim):
    """Fixed-width state using public estimates and only already revealed truth."""
    p = sim.p
    scale = np.asarray([65.0, 15.0, 10.0, 0.2, 0.1, 15.0], dtype=np.float32)
    values = []
    for face in range(p.K):
        seg = int(sim.seg[face])
        values.extend([seg / max(1, p.N), float(seg < p.N and sim.revealed[face, seg]),
                       sim.max_dig(face) / max(1.0, p.face_cap)])
        for offset in range(4):
            index = seg + offset
            if index < p.N:
                if sim.revealed[face, index]:
                    specs = sim.scen.true_specs[face, index]
                else:
                    specs = sim.mine.est_specs[face, index]
                values.extend((specs / scale).tolist())
                values.append(1.0 if sim.revealed[face, index] else 0.0)
            else:
                values.extend([0.0] * (len(scale) + 1))
    values.extend([
        sim.pile_T.sum() / max(1.0, p.pile_cap * p.n_stockpiles),
        sim.pile_specs[:, 0].sum() / max(1.0, sim.pile_T.sum()) / 100.0,
        sim.pile_H.sum() / max(1.0, sim.pile_T.sum()),
        sim.capacity(sim.t) / max(1.0, p.haul_cap),
        sim.scen.price[sim.t] / 2.0,
        (p.T - sim.t) / p.T,
        sim.last_rec,
        float(sim.scen.avail[sim.t]),
        p.grade_sigma,
        p.drill_cost / 20000.0,
    ])
    return np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=5.0, neginf=-5.0)


def drill_action_mask(sim):
    """No-op is always legal; a face is legal only if an unrevealed segment remains."""
    mask = np.zeros(sim.K + 1, dtype=bool)
    mask[0] = True
    for face in range(sim.K):
        seg = int(sim.seg[face])
        mask[face + 1] = bool(seg < sim.N and np.any(~sim.revealed[face, seg:]))
    return mask


def masked_distribution(logits, mask):
    mask = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    return Categorical(logits=logits.masked_fill(~mask, -1e9))
