import numpy as np
import pytest

from minerl.drift import DriftInputs, DriftSim, drift_inputs, recoveries
from minerl.multispec_config import MultiSpecParams


def test_regime_paths_have_expected_duration_and_are_reproducible():
    p = MultiSpecParams(T=100, K=2, N=2)
    _, scenario, drift = drift_inputs(1000, p)
    _, again, repeat = drift_inputs(1000, p)
    np.testing.assert_array_equal(scenario.price, again.price)
    np.testing.assert_array_equal(drift.regime, repeat.regime)
    for path, lower, upper in [(drift.regime, 20, 40), (scenario.price, 42, 56)]:
        starts = np.r_[0, np.flatnonzero(np.diff(path)) + 1]
        assert np.all((np.diff(starts) >= lower) & (np.diff(starts) <= upper))
        assert len(starts) >= 2


def test_drift_reclaim_caps_withdrawal_and_defers_quality():
    p = MultiSpecParams(T=3, K=2, N=2, crusher_cap=500, mill_cap=500)
    mine, scenario, drift = drift_inputs(1000, p)
    drift = DriftInputs(np.zeros(p.T, dtype=int), drift.partings, np.zeros(p.T), np.full(p.T, 2))
    sim = DriftSim(mine, scenario, drift, p)
    spec = np.array([63.0, 3.0, 1.0, 0.06, 0.02, 5.0])
    sim.pile_layers[1].append(sim._ore_layer(600, spec, 1.0, 0))
    sim.pile_T[1], sim.pile_specs[1], sim.pile_H[1], sim.pile_face[1, 0] = 600, 600 * spec, 600, 600
    draw = np.zeros(p.n_stockpiles)
    draw[1] = 1.0
    sim.step(np.zeros(p.K), np.zeros(p.K, dtype=int), draw)
    assert sim.pile_T[1] == pytest.approx(100)
    assert sim.feedback[0][1] == 500
    assert sim.labs == []
    sim.step(np.zeros(p.K), np.zeros(p.K, dtype=int), 0.0)
    assert sim.labs == [(2, 0, 1.0, drift.partings[0, 0])]
    assert sim.pad_factor(0) == pytest.approx(0.999)
    assert recoveries(1800, 1.0, 0.06)[0] < recoveries(600, 1.0, 0.06)[0]


def test_load_target_responds_to_knob_when_trucks_deliver_more_than_one_load():
    from minerl.drift import DriftRule

    p = MultiSpecParams(T=3, K=2, N=2, n_trucks=8)
    sim = DriftSim(*drift_inputs(1000, p), p)
    sim.face_queue[0] = list(range(8))
    dig, assigned = np.array([1.0, 0.0]), np.array([1, 0])
    low = DriftRule(p, "static", [0.0, 0.0, 0.0])
    high = DriftRule(p, "static", [1.0, 0.0, 0.0])
    low.plan_mining = high.plan_mining = lambda state: (dig, assigned, None)
    assert low.act(sim)[2][1] < high.act(sim)[2][1]
    assert sim.face_queue[0] == list(range(8))
    assert not sim.truck_state.any()


def test_informed_reclaim_uses_true_regime_and_its_own_knobs():
    from minerl.drift import RegimeInformedRule

    p = MultiSpecParams(T=3, K=2, N=2, n_trucks=8)
    mine, scenario, drift = drift_inputs(1000, p)
    drift = DriftInputs(np.arange(3), drift.partings, drift.recovery_noise, drift.lab_delay)
    sim = DriftSim(mine, scenario, drift, p)
    rule = RegimeInformedRule(p, [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])
    rule.plan_mining = lambda state: (np.zeros(p.K), np.zeros(p.K, dtype=int), None)
    sim.pile_T[1] = 3000
    draws = []
    for shift in range(p.T):
        sim.t = shift
        draws.append(rule.act(sim)[2][1])
    np.testing.assert_allclose(draws, [
        650 * 0.5 / 3000, 1100 * (0.5 + 1.3 * 0.25) / 3000, 1750 * (0.5 + 1.3 * 0.5) / 3000,
    ])
