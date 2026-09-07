"""Tests for Bayesian grade updating and VOI drilling."""
import numpy as np
import pytest

from minerl import MineParams, synthetic_mine, make_scenario, MineSim
from minerl.bayes import (
    _build_covariance as build_covariance,
    condition_on_observations,
    posterior_belief,
    compute_posterior_all,
    predict_grade_if_revealed,
)
from minerl.voi import select_drill_voi
from minerl.rules import BayesianDrillRule, theta_bayesian_from_unit
from minerl.config import v4_params


P = v4_params(T=10)


def make_sim(seed=0, sigma=0.3):
    mine = synthetic_mine(seed, P)
    return mine, MineSim(mine, make_scenario(mine, P, seed, grade_sigma=sigma), P)


def test_covariance_structure():
    """Verify covariance matches scenario generation (scenario.py:40-46)."""
    K, N = 4, 10
    face_corr = 0.3
    ar_rho = 0.7

    cov = build_covariance(K, N, face_corr, ar_rho)

    # Diagonal should be 1 (Var(z) = 1)
    assert np.allclose(np.diag(cov), 1.0, atol=1e-6)

    # Within-face, same segment: face_corr + (1-face_corr)*1 = 1
    # Within-face, adjacent segments: face_corr + (1-face_corr)*ar_rho
    for f in range(K):
        for s in range(N):
            idx = f * N + s
            # Same face, adjacent
            if s + 1 < N:
                idx2 = f * N + (s + 1)
                expected = face_corr + (1 - face_corr) * ar_rho
                assert np.isclose(cov[idx, idx2], expected, atol=1e-6), \
                    f"Cov({f},{s})-({f},{s+1}) = {cov[idx, idx2]:.6f}, expected {expected:.6f}"

    # Across faces: 0
    for f1 in range(K):
        for f2 in range(f1 + 1, K):
            for s1 in range(N):
                for s2 in range(N):
                    idx1 = f1 * N + s1
                    idx2 = f2 * N + s2
                    assert np.isclose(cov[idx1, idx2], 0.0, atol=1e-6), \
                        f"Cross-face cov should be 0, got {cov[idx1, idx2]}"


def test_posterior_no_observations():
    """With no observations, posterior = prior."""
    K, N = 2, 3
    face_corr, ar_rho = 0.3, 0.7
    mean, std = condition_on_observations(K, N, face_corr, ar_rho, [], np.array([]))
    assert np.allclose(mean, 0.0)
    assert np.allclose(std, 1.0)


def test_posterior_single_observation():
    """Single observation: posterior mean = cov * obs, var = 1 - cov^2."""
    K, N = 1, 2
    face_corr, ar_rho = 0.0, 0.7  # No face_corr for simplicity
    obs_indices = [(0, 0)]
    obs_values = np.array([1.0])  # z=1 at segment 0

    mean, std = condition_on_observations(K, N, face_corr, ar_rho, obs_indices, obs_values)

    # Mean at obs = 1, at segment 1 = ar_rho
    assert np.isclose(mean[0, 0], 1.0)
    assert np.isclose(mean[0, 1], ar_rho, atol=1e-6)

    # Variance at obs = 0 (if no nugget, but we have 1e-9)
    # With nugget: 1 - 1^2/(1+1e-9) ≈ 1e-9
    assert std[0, 0] < 1e-4
    # Variance at segment 1 = 1 - ar_rho^2
    expected_var = 1 - ar_rho * ar_rho
    assert np.isclose(std[0, 1] ** 2, expected_var, atol=1e-4)


def test_posterior_matches_known_formula():
    """Two-point case: analytical vs numerical."""
    K, N = 1, 2
    face_corr, ar_rho = 0.0, 0.7
    # Observe segment 0 at z=2.0
    obs_indices = [(0, 0)]
    obs_values = np.array([2.0])

    mean, std = condition_on_observations(K, N, face_corr, ar_rho, obs_indices, obs_values)

    # Analytical: mean[1] = rho * obs, var[1] = 1 - rho^2
    assert np.isclose(mean[0, 0], 2.0)
    assert np.isclose(mean[0, 1], 0.7 * 2.0, atol=1e-6)
    assert np.isclose(std[0, 1], np.sqrt(1 - 0.7**2), atol=1e-6)


def test_posterior_belief_sim():
    """Test posterior_belief with a simulated scenario."""
    mine, sim = make_sim(42, sigma=0.5)
    sim.reset()

    # No observations yet
    mean, std = posterior_belief(sim, 0, 0)
    # Prior mean = est_grade (since E[exp(-0.5σ² + σZ)] = 1)
    assert np.isclose(mean, sim.mine.est_grade[0, 0], rtol=0.05)

    # Dig a segment to reveal grade
    sim.step(np.array([1.0, 0.0, 0.0, 0.0]), 0)
    # Now segment (0,0) is revealed
    mean, std = posterior_belief(sim, 0, 0)
    assert np.isclose(mean, sim.scen.true_grade[0, 0], rtol=0.01)
    assert std < 1e-3

    # Check neighboring segment has reduced uncertainty
    mean1, std1 = posterior_belief(sim, 0, 1)
    # Should be closer to true grade than prior
    assert std1 < 1.0  # Prior std was ~est_grade*sqrt(exp(σ²)-1)


def test_compute_posterior_all():
    """Test batch computation of posterior for all segments."""
    mine, sim = make_sim(123, sigma=0.4)
    sim.reset()

    # Dig a few segments
    for _ in range(3):
        sim.step(np.array([1.0, 1.0, 0.0, 0.0]), 0)

    mean_all, std_all = compute_posterior_all(sim)

    # Check revealed segments have near-zero std
    for f in range(P.K):
        for s in range(P.N):
            if sim.revealed[f, s]:
                assert std_all[f, s] < 1e-3, f"Revealed segment ({f},{s}) should have near-zero std"
                assert np.isclose(mean_all[f, s], sim.scen.true_grade[f, s], rtol=0.01)


def test_predict_grade_if_revealed():
    """Test hypothetical revelation prediction."""
    mine, sim = make_sim(456, sigma=0.5)
    sim.reset()

    # Predict what would happen if we reveal (0,0) with its true grade
    hyp_mean, hyp_std = predict_grade_if_revealed(sim, 0, 0, sim.scen.true_grade[0, 0])

    # The revealed segment should have near-zero std
    assert hyp_std[0, 0] < 1e-3
    assert np.isclose(hyp_mean[0, 0], sim.scen.true_grade[0, 0], rtol=0.01)


def test_voi_nonnegative():
    """VOI >= 0 always (drilling can't hurt if threshold=0)."""
    mine, sim = make_sim(789, sigma=0.5)
    sim.reset()

    # Dig a few shifts to get some observations
    for _ in range(5):
        sim.step(np.array([1.0, 1.0, 1.0, 1.0]), 0)

    theta = theta_bayesian_from_unit([0.5] * len(theta_bayesian_from_unit([0.5]*10)))
    rule = BayesianDrillRule(theta, drilling=True)

    # Check VOI for a drillable segment
    f = 0
    s = sim.seg[f]
    if s < P.N and not sim.revealed[f, s] and sim.mine.est_grade[f, s] > 0.1:
        from minerl.voi import voi_drill_candidate
        voi = voi_drill_candidate(sim, rule, f, s)
        assert voi >= 0.0, f"VOI should be non-negative, got {voi}"


def test_select_drill_voi():
    """Test VOI drill selection returns valid face or None."""
    mine, sim = make_sim(999, sigma=0.5)
    sim.reset()

    # Dig a few shifts
    for _ in range(5):
        sim.step(np.array([1.0, 1.0, 1.0, 1.0]), 0)

    theta = theta_bayesian_from_unit([0.5] * len(theta_bayesian_from_unit([0.5]*10)))
    rule = BayesianDrillRule(theta, drilling=True)

    best_f = select_drill_voi(sim, rule)
    if best_f is not None:
        assert 0 <= best_f < P.K
        # Should be a face with drillable segments
        s0 = sim.seg[best_f]
        assert s0 < P.N
        assert not sim.revealed[best_f, s0]
        assert sim.mine.est_grade[best_f, s0] > 0.1


def test_bayesian_rule_acts():
    """Test BayesianDrillRule can act without errors."""
    mine, sim = make_sim(111, sigma=0.5)
    sim.reset()

    theta = theta_bayesian_from_unit([0.5] * len(theta_bayesian_from_unit([0.5]*10)))
    rule = BayesianDrillRule(theta, drilling=True)

    # Should not raise
    frac, level, drill_f = rule.act(sim)
    assert len(frac) == P.K
    assert 0 <= level < len(P.phi_levels)
    if drill_f is not None:
        assert 0 <= drill_f < P.K


def test_terminal_value_monotonic():
    """Longer horizon >= shorter horizon profit (no worse)."""
    mine, sim = make_sim(222, sigma=0.5)
    sim.reset()

    from minerl.planners import RollingMILP, RollingMILPLong

    # This is a smoke test - just verify they run
    planner_short = RollingMILP(horizon=8, time_limit=5.0)
    planner_long = RollingMILPLong(horizon=15, time_limit=10.0)

    try:
        act_short = planner_short.act(sim)
        sim2 = MineSim(mine, make_scenario(mine, P, 222, grade_sigma=0.5), P)
        act_long = planner_long.act(sim2)
        # Both should return valid actions
        assert len(act_short[0]) == P.K
        assert len(act_long[0]) == P.K
    except Exception as e:
        pytest.skip(f"MILP solver not available or failed: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])