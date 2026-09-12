import numpy as np

from minerl.drift_v2 import DriftV2Sim, v2_inputs
from minerl.multispec_config import MultiSpecParams


def test_v2_wear_interacts_with_regime_and_fifo_age():
    p = MultiSpecParams(T=10, K=2, N=2)
    mine, scenario, drift = v2_inputs(2000, p)
    young = DriftV2Sim(mine, scenario, drift, p)
    old = DriftV2Sim(mine, scenario, drift, p)
    assert np.all((drift.lab_delay >= 3) & (drift.lab_delay <= 5))
    assert young._plant_recovery(1000, 1.0, 0.06, 0) > old._plant_recovery(1000, 1.0, 0.06, 14)
    assert young._wear < old._wear
    assert young._wear > drift.initial_wear
    other = v2_inputs(2001, p)[2]
    assert drift.knee_scale != other.knee_scale
    assert drift.wear_rate != other.wear_rate
