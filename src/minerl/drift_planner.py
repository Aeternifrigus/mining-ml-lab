"""Regime-aware, incumbent-guarded reclaim planning through exact simulator steps."""
from copy import copy
from dataclasses import dataclass

import numpy as np

from .drift import DriftRule, RegimeInformedRule

GRID = (0.0, 0.25, 0.50, 0.75, 1.0)
TOLERANCE = 0.01


@dataclass
class Transition:
    action: tuple
    reward: float
    liquidation: float


def clone_simulator(sim):
    # Copy mutable state while sharing fixed episode inputs and assay data in
    # FIFO layers. Layers only mutate their remaining-tonnage entry.
    trial = copy(sim)
    for name, value in vars(sim).items():
        if isinstance(value, np.ndarray):
            setattr(trial, name, value.copy())
        elif name == "pile_layers":
            trial.pile_layers = [[layer.copy() for layer in pile] for pile in value]
        elif name in ("face_queue", "bias_obs", "rev_log"):
            setattr(trial, name, [item.copy() for item in value])
        elif name == "log":
            trial.log = []
        elif isinstance(value, list):
            setattr(trial, name, value.copy())
    return trial


class CachedMiningPlan:
    """Reuse exact decisions across reclaim branches with identical mining state."""

    def plan_mining(self, sim):
        if np.any(sim.pile_T[2:] > 0):
            return super().plan_mining(sim)
        # With other blending piles empty, routing defaults to pile 1 and
        # can never select an empty alternative. Reclaim cannot alter dig or drill.
        key = (sim.t, sim.seg.tobytes(), sim.dug.tobytes(), sim.revealed.tobytes())
        if key not in self.mining_cache:
            self.mining_cache[key] = super().plan_mining(sim)
        return self.mining_cache[key]


    def _incoming_blending_tonnes(self, sim, dig, assignment):
        key = (sim.t, sim.seg.tobytes(), sim.dug.tobytes(), dig.tobytes(), assignment.tobytes(),
               sim.truck_state.tobytes(), sim.truck_timer.tobytes(), sim.truck_locations.tobytes(),
               tuple(map(tuple, sim.face_queue)))
        if key not in self.dispatch_cache:
            self.dispatch_cache[key] = super()._incoming_blending_tonnes(sim, dig, assignment)
        return self.dispatch_cache[key]


class CachedDriftRule(CachedMiningPlan, DriftRule):
    pass


class CachedInformedRule(CachedMiningPlan, RegimeInformedRule):
    pass


def clone_rule(rule):
    other = copy(rule)
    other.weights = rule.weights.copy()
    return other


def liquidation(sim):
    if sim.t == sim.p.T:
        return 0.0
    gross = sum(
        sim._salvage_payable(pile, sim.pile_specs[pile] / tonnes) * tonnes
        for pile, tonnes in enumerate(sim.pile_T) if tonnes > 0
    )
    return sim.p.salvage_factor * (gross * sim.price[sim.t - 1] - sim.p.proc_cost * sim.pile_T.sum())


def transition(sim, action):
    reward, _ = sim.step(*action)
    return Transition(action, float(reward), liquidation(sim))


def extend(sim, rule, stop):
    trajectory = []
    while sim.t < stop:
        trajectory.append(transition(sim, rule.act(sim)))
    return trajectory


def horizon_value(path):
    return sum(row.reward for row in path) + path[-1].liquidation


def planned_episode(sim, adaptive, informed, horizon):
    """Return exact adaptive and plan profits and the number of accepted proposals."""
    sim.reset()
    rule = CachedDriftRule(sim.p, "adaptive", adaptive)
    lookahead_rule = CachedInformedRule(sim.p, informed)
    rule.mining_cache = lookahead_rule.mining_cache = {}
    rule.dispatch_cache = lookahead_rule.dispatch_cache = {}
    incumbent = extend(clone_simulator(sim), clone_rule(rule), sim.p.T)
    baseline = sum(row.reward for row in incumbent)
    changes = 0
    for _ in range(sim.p.T):
        stop = min(sim.t + horizon, sim.p.T)
        window = stop - sim.t
        adaptive_action = rule.act(sim)
        dig, assignment, standard, drill = adaptive_action
        incoming = rule._incoming_blending_tonnes(sim, dig, assignment)
        # With no extant or incoming blending material, these controls
        # produce the exact same transition. The waste pile remains untouched.
        if sim.pile_T[1] + incoming > 0:
            informed_phi = lookahead_rule.act(sim)[2][1]
            tested = {incumbent[0].action[2][1]}
            best_value = horizon_value(incumbent[:window])
            proposal = None
            for level in (*GRID, informed_phi):
                if level in tested:
                    continue
                tested.add(level)
                phi = standard.copy()
                phi[1] = level
                trial, continuation = clone_simulator(sim), clone_rule(rule)
                path = [transition(trial, (dig, assignment, phi, drill))]
                path += extend(trial, continuation, stop)
                value = horizon_value(path)
                if value > best_value + TOLERANCE:
                    best_value = value
                    proposal = path, trial, continuation
            if proposal is not None:
                path, trial, continuation = proposal
                path += extend(trial, continuation, sim.p.T)
                if sum(row.reward for row in path) > sum(row.reward for row in incumbent) + TOLERANCE:
                    incumbent = path
                    changes += 1
        expected = incumbent.pop(0)
        actual, _ = sim.step(*expected.action)
        if abs(actual - expected.reward) > TOLERANCE:
            raise RuntimeError(f"Exact planner replay diverged at shift {sim.t}")
    return {"adaptive": baseline, "planner": float(sim.profit), "accepted_changes": changes}
