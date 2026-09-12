"""Drift V1 plant, delayed observations and reclaim policies."""
from copy import copy, deepcopy
from dataclasses import dataclass

import numpy as np

from .multispec import MultiSpecSim, make_multispec_mine_and_scenario
from .multispec_rules import StockpileOptimizingRule

KNEES = (650.0, 1100.0, 1750.0)
PEAKS = (0.82, 0.88, 0.92)
PRICE_LEVELS = (0.90, 1.00, 1.10)
RECOVERY_NOISE = 0.025
ORACLE_LEVELS = tuple(np.linspace(0, 1, 21))


@dataclass(frozen=True)
class DriftInputs:
    regime: np.ndarray
    partings: np.ndarray
    recovery_noise: np.ndarray
    lab_delay: np.ndarray


def regime_path(rng, shifts, low, high):
    path = np.empty(shifts, dtype=int)
    start = 0
    state = int(rng.integers(3))
    while start < shifts:
        stop = start + int(rng.integers(low, high + 1))
        path[start:stop] = state
        start = stop
        state = (state + int(rng.integers(1, 3))) % 3
    return path


def drift_inputs(seed, p):
    mine, scenario = make_multispec_mine_and_scenario(seed, p)
    np.clip(scenario.true_specs[..., 0], 0, 100, out=scenario.true_specs[..., 0])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4713]))
    regime = regime_path(rng, p.T, 20, 40)
    scenario.price = np.asarray(PRICE_LEVELS)[regime_path(rng, p.T, 42, 56)]
    drift = DriftInputs(
        regime,
        np.clip(rng.normal(0.06, 0.025, size=(p.K, p.N)), 0.01, 0.16),
        rng.normal(0.0, RECOVERY_NOISE, size=p.T),
        rng.integers(1, 3, size=p.T),
    )
    return mine, scenario, drift


def recoveries(feed, hardness, partings):
    """Fraction of base payable recovered at each of the three regimes."""
    quality = 0.06 * (hardness - 1.0) + 0.35 * (partings - 0.06)
    overload = np.maximum(0, feed / np.asarray(KNEES) - 1.0)
    return np.clip(np.asarray(PEAKS) - 0.25 * overload - quality, 0.25, 0.97)


class DriftSim(MultiSpecSim):
    def __init__(self, mine, scenario, drift, p):
        self._drift = drift
        super().__init__(mine, scenario, p)

    def reset(self):
        super().reset()
        self.feedback = []
        self._lab_pending = []
        self.labs = []
        self.sales_factor = 1.0

    def _ore_layer(self, tonnes, specs, hardness, face):
        layer = super()._ore_layer(tonnes, specs, hardness, face)
        layer["deposited"] = self.t
        layer["partings"] = self._drift.partings[face, self.seg[face]]
        return layer

    def pad_factor(self, deposited):
        return 1.0 - min(0.04, 0.001 * (self.t - deposited) / 2)

    def _plant_recovery(self, feed, hardness, partings, mean_age_days):
        return recoveries(feed, hardness, partings)[self._drift.regime[self.t]]

    def _reclaim(self, fractions):
        feed = 0.0
        specs = np.zeros(self.S)
        hardness = partings = aged = age_days = 0.0
        capacity = min(self.p.crusher_cap, self.p.mill_cap)
        for pile, fraction in enumerate(fractions):
            requested = min(fraction * self.pile_T[pile], max(0.0, capacity - feed))
            remaining = requested
            if remaining <= 0:
                continue
            for layer in self.pile_layers[pile]:
                if remaining <= 0:
                    break
                tonnes = min(remaining, layer["tonnes"])
                layer["tonnes"] -= tonnes
                remaining -= tonnes
                feed += tonnes
                hardness += tonnes * layer["hardness"]
                partings += tonnes * layer["partings"]
                aged += tonnes * self.pad_factor(layer["deposited"])
                age_days += tonnes * (self.t - layer["deposited"]) / 2
                contribution = tonnes * layer["specs"]
                specs += contribution
                self.pile_T[pile] -= tonnes
                self.pile_specs[pile] -= contribution
                self.pile_H[pile] -= tonnes * layer["hardness"]
                self.pile_face[pile, layer["face"]] -= tonnes
            self.pile_layers[pile] = [layer for layer in self.pile_layers[pile] if layer["tonnes"] > 0]
        if feed > 0:
            hard, waste = hardness / feed, partings / feed
            recovery = self._plant_recovery(feed, hard, waste, age_days / feed)
            self.sales_factor = recovery * aged / feed
            noisy = np.clip(recovery + self._drift.recovery_noise[self.t], 0, 1)
            self.feedback.append((self.t, feed, float(noisy)))
            available = self.t + int(self._drift.lab_delay[self.t])
            self._lab_pending.append((available, self.t, hard, waste))
        return feed, specs, hardness

    def _sales_payable(self, feed_specs):
        return super()._sales_payable(feed_specs) * self.sales_factor

    def _salvage_payable(self, stockpile, feed_specs):
        layers = self.pile_layers[stockpile]
        adjusted = sum(layer["tonnes"] * self.pad_factor(layer["deposited"]) for layer in layers)
        return super()._salvage_payable(stockpile, feed_specs) * adjusted / self.pile_T[stockpile]

    def step(self, dig_frac, stockpile_assign, phi_level, drill=None):
        reward, terminal = super().step(dig_frac, stockpile_assign, phi_level, drill)
        self.labs.extend(row for row in self._lab_pending if row[0] <= self.t)
        self._lab_pending = [row for row in self._lab_pending if row[0] > self.t]
        return reward, terminal


class DriftRule(StockpileOptimizingRule):
    """Same mining plan for each opponent, with different reclaim policies."""

    def __init__(self, p, kind, theta):
        super().__init__(p)
        self.kind = kind
        self.theta = np.asarray(theta)
        self.weights = np.full(3, 1 / 3)
        self.seen = 0

    def _incoming_blending_tonnes(self, sim, dig, assignment):
        planned = np.array([fraction * sim.max_dig(face) for face, fraction in enumerate(dig)])
        if planned.sum() > sim.capacity():
            planned *= sim.capacity() / planned.sum()
        # The dispatch transition uses no hidden grade or processing input.
        forecast = copy(sim)
        for name in ("truck_state", "truck_timer", "truck_locations", "truck_target_sp",
                     "shovel_busy"):
            setattr(forecast, name, getattr(sim, name).copy())
        forecast.face_queue = [queue.copy() for queue in sim.face_queue]
        incoming = forecast._dispatch_trucks(planned, assignment)
        return float(incoming[assignment > 0].sum())

    def _estimate(self, sim):
        if self.kind != "adaptive":
            return float(np.mean(KNEES))
        if sim.t == 0:
            self.weights.fill(1 / 3)
            self.seen = 0
        alpha = 0.10 + 0.75 * self.theta[3]
        for shift, feed, measured in sim.feedback[self.seen:]:
            available = [row for row in sim.labs if row[0] <= shift + 1]
            _, _, hard, waste = max(available, key=lambda row: row[1]) if available else (0, 0, 1.0, 0.06)
            error = (recoveries(feed, hard, waste) - measured) / RECOVERY_NOISE
            log_likelihood = -0.5 * error**2
            likelihood = np.exp(log_likelihood - log_likelihood.max())
            self.weights = (1 - alpha) * self.weights + alpha * likelihood / likelihood.sum()
        self.seen = len(sim.feedback)
        return float(self.weights @ np.asarray(KNEES))

    def _load_parameters(self, sim):
        return self._estimate(sim), self.theta[:3]

    def act(self, sim):
        dig, assignment, drill = self.plan_mining(sim)
        phi = np.zeros(self.p.n_stockpiles)
        if self.kind == "constant":
            phi[1:] = 0.02 + 0.93 * self.theta[0]
        else:
            knee, (load, pressure, price_response) = self._load_parameters(sim)
            inventory = sim.pile_T[1:].sum()
            target = knee * (0.50 + 1.30 * load)
            target += 0.50 * pressure * max(0, inventory - 2 * knee)
            target += 1.50 * price_response * knee * (sim.price[sim.t] - 1)
            incoming = self._incoming_blending_tonnes(sim, dig, assignment)
            if inventory + incoming > 0:
                phi[1:] = np.clip(target / (inventory + incoming), 0.0, 1.0)
        return dig, assignment, phi, drill


class RegimeInformedRule(DriftRule):
    """Use the true regime with its own load-target parameters."""

    def __init__(self, p, theta):
        super().__init__(p, "informed", theta)
        self.theta = self.theta.reshape(len(KNEES), 3)

    def _load_parameters(self, sim):
        regime = sim._drift.regime[sim.t]
        return KNEES[regime], self.theta[regime]


class DriftOracle:
    def __init__(self, p, theta, blind=False):
        self.rule = DriftRule(p, "static", theta)
        self.blind = blind

    def act(self, sim):
        dig, assignment, fallback, drill = self.rule.act(sim)

        def score(phi):
            memo = {id(sim.mine): sim.mine, id(sim.scen): sim.scen, id(sim.p): sim.p,
                    id(sim.log): [], id(sim._drift): sim._drift}
            trial = deepcopy(sim, memo)
            if not self.blind:
                return trial.step(dig, assignment, phi, drill)[0]
            # Regime changes only sales recovery. All other shift accounting is identical.
            before = len(trial.feedback)
            reward = trial.step(dig, assignment, phi, drill)[0]
            if len(trial.feedback) == before:
                return reward
            # Reuse the exact processed composite, even when the lab is still pending.
            measurement = (*trial.labs, *trial._lab_pending)
            _, _, hard, waste = next(row for row in measurement if row[1] == sim.t)
            _, feed, _ = trial.feedback[-1]
            factors = recoveries(feed, hard, waste)
            actual = factors[sim._drift.regime[sim.t]]
            return reward + trial.log[-1]["revenue"] * (factors.mean() / actual - 1)

        best = fallback
        top = score(best)
        for level in ORACLE_LEVELS:
            phi = fallback.copy()
            phi[1] = level
            value = score(phi)
            if value > top:
                best, top = phi, value
        return dig, assignment, best, drill
