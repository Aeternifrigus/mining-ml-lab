"""Corrected BayesianDrillRule that accepts externally provided posterior corrections.

This is used by Model-Residual RL to inject bias corrections into the Bayesian posterior.
"""
import numpy as np
from typing import Optional, Tuple

from .sim import MineSim
from .bayes import posterior_belief, compute_posterior_all
from .rules import BayesianDrillRule, KNOBS_BAYESIAN_DRILL, theta_bayesian_from_unit
from .voi import select_drill_voi
from .milp_enhanced import select_drill_chance_constrained


class CorrectedBayesianDrillRule(BayesianDrillRule):
    """
    BayesianDrillRule that can use externally corrected posterior beliefs.

    The corrections are:
    - bias_correction: (K, max_seg) additive log-grade corrections
    - buffer_correction: (K,) adjustments to chance constraint epsilon
    - pile_correction: (3,) adjustments to future pile grade predictions
    """

    def __init__(
        self,
        theta,
        drilling=True,
        voi_mode="chance_constrained",
        bias_correction: Optional[np.ndarray] = None,
        buffer_correction: Optional[np.ndarray] = None,
        pile_correction: Optional[np.ndarray] = None
    ):
        super().__init__(theta, drilling, voi_mode)
        self.name = "corrected_bayesian_drill_rule"
        self.external_bias = bias_correction
        self.external_buffer = buffer_correction
        self.external_pile = pile_correction
        self.K = 4
        self.N = 10

    def set_corrections(
        self,
        bias_correction: Optional[np.ndarray] = None,
        buffer_correction: Optional[np.ndarray] = None,
        pile_correction: Optional[np.ndarray] = None
    ):
        """Update the external corrections."""
        if bias_correction is not None:
            self.external_bias = bias_correction
        if buffer_correction is not None:
            self.external_buffer = buffer_correction
        if pile_correction is not None:
            self.external_pile = pile_correction

    def belief(self, sim: MineSim, f: int, s: int) -> float:
        """Posterior mean grade with optional external bias correction."""
        if sim.revealed[f, s]:
            return float(sim.scen.true_grade[f, s])

        mean_grade, _ = posterior_belief(sim, f, s)

        # Apply external bias correction if available
        if self.external_bias is not None:
            s0 = sim.seg[f]
            max_seg = self.external_bias.shape[1]
            if s0 <= s < s0 + max_seg:
                idx = s - s0
                if 0 <= idx < max_seg:
                    log_correction = self.external_bias[f, idx]
                    mean_grade = mean_grade * np.exp(log_correction)

        return float(mean_grade)

    def belief_std(self, sim: MineSim, f: int, s: int) -> float:
        """Posterior std of grade (unchanged by bias correction)."""
        if sim.revealed[f, s]:
            return 0.0
        _, std_grade = posterior_belief(sim, f, s)
        return float(std_grade)

    def get_buffer_epsilon(self, f: int) -> float:
        """Get chance constraint epsilon for face f, with external correction."""
        base_eps = 0.1  # Default 10% violation probability
        if self.external_buffer is not None and f < len(self.external_buffer):
            # buffer_correction is in [-max_buffer, +max_buffer]
            # Add to base epsilon, clamp to valid range
            eps = base_eps + self.external_buffer[f]
            return float(np.clip(eps, 0.01, 0.5))
        return base_eps

    def get_pile_trajectory(self) -> np.ndarray:
        """Get predicted pile grade trajectory with external correction."""
        # Base trajectory would be estimated from current pile
        # For now, return the correction which will be added to base
        if self.external_pile is not None:
            return self.external_pile.copy()
        return np.zeros(3)

    def act(self, sim: MineSim) -> Tuple[np.ndarray, int, Optional[int]]:
        """Act using corrected beliefs."""
        p, m = sim.p, sim.mine
        margin, _, strip_spare, fill, util, floor = self.th[:6]
        budget = sim.capacity()
        T, M = sim.pile_T, sim.pile_M
        room = max(0.0, fill * p.pile_cap - T)
        used = np.zeros(p.K)
        believed, ore_faces, waste_faces = {}, [], []

        for f in range(p.K):
            s = sim.seg[f]
            if s >= p.N:
                continue
            g = self.belief(sim, f, s)
            if sim.ore[f, s] and g >= floor:
                ore_faces.append(f)
                believed[f] = g
            elif (not sim.ore[f, s]) and any(sim.ore[f, j] for j in range(s + 1, p.N)):
                waste_faces.append(f)

        for _ in range(p.K):
            best, best_score, best_amt = None, -np.inf, 0.0
            for f in ore_faces:
                amt = min(sim.max_dig(f) - used[f], budget, room)
                if amt <= 1.0:
                    continue
                proj = (M + amt * believed[f]) / (T + amt)
                score = believed[f] - 10.0 * max(0.0, proj - (p.band_hi - margin))
                if score > best_score:
                    best, best_score, best_amt = f, score, amt
            if best is None:
                break
            used[best] += best_amt
            budget -= best_amt
            room -= best_amt
            T += best_amt
            M += best_amt * believed[best]

        if budget >= strip_spare * p.haul_cap:
            for f in sorted(waste_faces, key=lambda f: -self.belief(sim, f, min(p.N - 1, sim.seg[f] + 1))):
                amt = min(sim.max_dig(f) - used[f], budget)
                if amt > 1.0:
                    used[f] += amt
                    budget -= amt

        frac = np.array([0.0 if sim.max_dig(f) <= 1e-9 else min(1.0, used[f] / sim.max_dig(f)) for f in range(p.K)])
        cap_seen = util * p.plant_cap
        level = sim.feasible_level(T, len(p.phi_levels) - 1, cap=cap_seen)

        if not (self.drilling and p.drill):
            return frac, level

        # VOI-based drilling with corrected beliefs
        if self.voi_mode == "chance_constrained":
            # Use chance-constrained VOI with corrected buffer epsilon
            best_f = self._select_drill_cc_with_corrections(sim)
        else:
            best_f = select_drill_voi(sim, self)
        return frac, level, best_f

    def _select_drill_cc_with_corrections(self, sim: MineSim) -> Optional[int]:
        """Chance-constrained VOI drilling with external buffer corrections."""
        p = sim.p
        if not (p.drill and sim.t < p.T - 3):
            return None

        # Get corrected buffer epsilons
        buffer_eps = [self.get_buffer_epsilon(f) for f in range(p.K)]

        # For each face, compute VOI with corrected epsilon
        best_f, best_voi = None, self.voi_threshold
        voi_threshold = max(self.voi_threshold, p.drill_cost)

        from .milp_enhanced import select_drill_chance_constrained
        # We need to use the corrected buffer in the VOI calculation
        # This is a simplified version - full integration would pass buffer_eps to select_drill_cc

        # For now, just use the standard function
        # The buffer correction would be used inside the MILP when evaluating blend risk
        best_f = select_drill_chance_constrained(sim, self)

        return best_f


class CorrectedBayesianMILPRule(CorrectedBayesianDrillRule):
    """
    Bayesian beliefs + Rolling MILP (Enhanced) with external corrections.
    """

    def __init__(
        self,
        theta,
        drilling=True,
        voi_mode="chance_constrained",
        milp_horizon=15,
        milp_bins=4,
        bias_correction: Optional[np.ndarray] = None,
        buffer_correction: Optional[np.ndarray] = None,
        pile_correction: Optional[np.ndarray] = None
    ):
        self.theta = theta
        super().__init__(theta, drilling, voi_mode, bias_correction, buffer_correction, pile_correction)
        self.name = "corrected_bayesian_milp_rule"
        self.milp_planner = None
        self.milp_horizon = milp_horizon
        self.milp_bins = milp_bins
        self._init_milp()

    def _init_milp(self):
        from .milp_enhanced import RollingMILPEnhanced
        self.milp_planner = RollingMILPEnhanced(
            horizon=self.milp_horizon,
            num_bins=self.milp_bins,
            bias_correction=True,
            time_limit=20.0,
            rel_gap=0.02,
            use_exposed_value=True,
            use_degradation=True,
            use_stockpile_bins=True
        )

    def act(self, sim: MineSim) -> Tuple[np.ndarray, int, Optional[int]]:
        p, m = sim.p, sim.mine

        # Use MILP planner for digging decisions with corrected beliefs
        if self.milp_planner is None:
            self._init_milp()

        original_build = self.milp_planner.build_spec

        def patched_build(sim_state):
            spec = original_build(sim_state)
            # Override grades with corrected Bayesian posterior means
            for f in range(p.K):
                for s_idx in range(len(spec.grade[f])):
                    s_abs = sim_state.seg[f] + s_idx
                    if s_abs < p.N:
                        spec.grade[f][s_idx] = self.belief(sim_state, f, s_abs)
                        spec.is_ore[f][s_idx] = spec.grade[f][s_idx] >= self.th[5]
            return spec

        self.milp_planner.build_spec = patched_build
        try:
            frac, level = self.milp_planner.act(sim)
        finally:
            self.milp_planner.build_spec = original_build

        # VOI-based drilling
        if not (self.drilling and p.drill):
            return frac, level

        if self.voi_mode == "chance_constrained":
            best_f = self._select_drill_cc_with_corrections(sim)
        else:
            best_f = select_drill_voi(sim, self)
        return frac, level, best_f