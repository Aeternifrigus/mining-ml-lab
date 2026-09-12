"""Drift V2 extends the frozen V1 plant with private calibration and wear."""
from dataclasses import dataclass

import numpy as np

from .drift import DriftInputs, DriftSim, KNEES, PEAKS, drift_inputs, regime_path


@dataclass(frozen=True)
class DriftV2Inputs(DriftInputs):
    knee_scale: float
    peak_offset: float
    overload_scale: float
    wear_rate: float
    initial_wear: float
    dwell_scale: float


def v2_inputs(seed, p):
    mine, scenario, original = drift_inputs(seed, p)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7469]))
    knee_scale = rng.uniform(0.80, 1.20)
    peak_offset = rng.uniform(-0.035, 0.035)
    overload_scale = rng.uniform(0.80, 1.20)
    wear_rate = rng.uniform(0.06, 0.18)
    initial_wear = rng.uniform(0.02, 0.09)
    dwell_scale = rng.uniform(0.80, 1.20)
    regime = regime_path(rng, p.T, round(20 * dwell_scale), round(40 * dwell_scale))
    drift = DriftV2Inputs(
        regime, original.partings, original.recovery_noise, rng.integers(3, 6, size=p.T),
        knee_scale, peak_offset, overload_scale, wear_rate, initial_wear, dwell_scale,
    )
    return mine, scenario, drift


class DriftV2Sim(DriftSim):
    def reset(self):
        super().reset()
        self._wear = self._drift.initial_wear

    def _plant_recovery(self, feed, hardness, partings, mean_age_days):
        state = self._drift
        regime = state.regime[self.t]
        age_exposure = min(1.0, max(0.0, mean_age_days / 14))
        factor = (0.75, 1.0, 1.30)[regime] * (1.0 + 0.5 * age_exposure)
        effective_wear = self._wear * factor
        knee = KNEES[regime] * state.knee_scale * (1.0 - min(0.30, effective_wear))
        quality = 0.06 * (hardness - 1.0) + 0.35 * (partings - 0.06)
        overload = 0.25 * state.overload_scale * max(0.0, feed / knee - 1.0)
        recovery = PEAKS[regime] + state.peak_offset - 0.06 * effective_wear - quality - overload
        self._wear = min(0.35, self._wear + feed * state.wear_rate * factor / 100_000)
        return min(0.97, max(0.25, recovery))
