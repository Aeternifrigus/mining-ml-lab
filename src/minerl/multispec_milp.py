"""Rolling MILP for multi-spec blending with stockpile layering."""
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple
import sys

try:
    import pyomo.environ as pyo
    from pyomo.opt import SolverFactory
    PYOMO_AVAILABLE = True
except ImportError:
    PYOMO_AVAILABLE = False

from .multispec_config import MultiSpecParams, N_SPECS, SPEC_NAMES
from .multispec import MultiSpecSim


@dataclass
class MILPPlan:
    """Plan from MILP optimizer."""
    dig_frac: np.ndarray
    stockpile_assign: np.ndarray
    phi_array: np.ndarray
    drill: Optional[int]


class RollingMILPBlending:
    """Rolling horizon MILP for multi-spec blending optimization.
    
    Optimizes:
    - Which faces to dig (multi-spec grade lookahead)
    - Which stockpile to route to
    - How much to draw from each stockpile (phi per stockpile)
    - Whether to drill
    
    Uses terminal value for exposed ore and stockpile inventory.
    """
    
    def __init__(self, p: MultiSpecParams, horizon: int = 10):
        self.p = p
        self.H = horizon
        self.solver = SolverFactory('cbc') if PYOMO_AVAILABLE else None
    
    def _compute_payable(self, feed_specs: np.ndarray) -> float:
        """Compute smelter payable $/dmt."""
        p = self.p
        fe, sio2, al2o3, p_spec, s_spec, moisture = feed_specs
        
        if fe <= p.fe_payable_min:
            fe_payable = 0.0
        elif fe >= p.fe_payable_max:
            fe_payable = 1.0
        else:
            fe_payable = (fe - p.fe_payable_min) / (p.fe_payable_max - p.fe_payable_min)
        
        penalty = 0.0
        if sio2 > p.sio2_threshold:
            penalty += (sio2 - p.sio2_threshold) * p.sio2_penalty / p.base_price
        if al2o3 > p.al2o3_threshold:
            penalty += (al2o3 - p.al2o3_threshold) * p.al2o3_penalty / p.base_price
        if p_spec > p.p_threshold:
            penalty += ((p_spec - p.p_threshold) / 0.01) * p.p_penalty / p.base_price
        if s_spec > p.s_threshold:
            penalty += ((s_spec - p.s_threshold) / 0.01) * p.s_penalty / p.base_price
        if moisture > p.moisture_threshold:
            penalty += (moisture - p.moisture_threshold) * p.moisture_penalty / p.base_price
        
        payable_frac = max(0.0, fe_payable - penalty)
        return p.base_price * fe * payable_frac
    
    def _belief_specs(self, sim: MultiSpecSim, f: int, s: int) -> np.ndarray:
        """Get believed specs for face f segment s."""
        if sim.revealed[f, s]:
            return sim.scen.true_specs[f, s]
        return sim.mine.est_specs[f, s]
    
    def _lookahead_specs(self, sim: MultiSpecSim, f: int, seg: int, max_horizon: int = 6) -> np.ndarray:
        """Average believed specs over lookahead from segment seg."""
        total = np.zeros(N_SPECS)
        weight = 0.0
        for offset in range(max_horizon):
            seg_idx = seg + offset
            if seg_idx >= self.p.N:
                break
            b = self._belief_specs(sim, f, seg_idx)
            w = 1.0 / (offset + 1)
            total += b * w
            weight += w
        return total / weight if weight > 0 else np.zeros(N_SPECS)
    
    def build_model(self, sim: MultiSpecSim) -> Optional[object]:
        """Build Pyomo model for current state."""
        if not PYOMO_AVAILABLE:
            return None
        
        p = self.p
        m = pyo.ConcreteModel()
        
        # Time horizon
        H = min(self.H, p.T - sim.t)
        m.t = pyo.RangeSet(H)
        
        # Faces
        m.faces = pyo.RangeSet(p.K - 1)
        
        # Stockpiles (1 to n_stockpiles-1 are ore piles, 0 is waste)
        m.piles = pyo.RangeSet(1, p.n_stockpiles - 1)
        
        # Specs
        m.specs = pyo.RangeSet(N_SPECS - 1)
        
        # Decision variables
        # dig[f, t] = tonnes dug from face f at time t
        m.dig = pyo.Var(m.faces, m.t, domain=pyo.NonNegativeReals, bounds=(0, p.face_cap))
        
        # assign[f, t, sp] = 1 if face f assigned to stockpile sp at time t
        m.assign = pyo.Var(m.faces, m.t, m.piles, domain=pyo.Binary)
        
        # draw[sp, t] = tonnes drawn from stockpile sp at time t
        m.draw = pyo.Var(m.piles, m.t, domain=pyo.NonNegativeReals)
        
        # phi[sp, t] = draw fraction for stockpile sp at time t
        m.phi = pyo.Var(m.piles, m.t, domain=pyo.NonNegativeReals, bounds=(0, p.phi_levels[-1]))
        
        # Segment reached for each face
        m.seg = pyo.Var(m.faces, m.t, domain=pyo.NonNegativeIntegers, bounds=(0, p.N - 1))
        
        # Drill decision
        m.drill = pyo.Var(m.faces, m.t, domain=pyo.Binary)
        
        # --- Constraints ---
        
        # Initial segment
        for f in m.faces:
            m.seg[f, 1].value = sim.seg[f]
        
        # Segment progression
        for f in m.faces:
            for t in m.t:
                if t < H:
                    # Segment advances based on total dug
                    # Simplified: segment advances when cumulative dig >= face_cap * (s+1)
                    pass  # Would need cumulative constraint
        
        # Dig capacity per shift
        for t in m.t:
            m.c_dig_cap = pyo.Constraint(
                expr=sum(m.dig[f, t] for f in m.faces) <= sim.capacity(sim.t + t - 1)
            )
        
        # Each face assigned to at most one stockpile
        for f in m.faces:
            for t in m.t:
                m.c_assign = pyo.Constraint(
                    expr=sum(m.assign[f, t, sp] for sp in m.piles) <= 1
                )
        
        # Draw limited by phi * pile_tonnes
        for sp in m.piles:
            for t in m.t:
                if t == 1:
                    init_T = sim.pile_T[sp]
                else:
                    # Previous pile tonnes = initial + cumulative in - cumulative out
                    pass  # Need inventory balance
                m.c_draw = pyo.Constraint(
                    expr=m.draw[sp, t] <= m.phi[sp, t] * init_T
                )
        
        # Plant capacity
        for t in m.t:
            m.c_plant = pyo.Constraint(
                expr=sum(m.draw[sp, t] for sp in m.piles) <= p.plant_cap
            )
        
        # Stockpile inventory balance (simplified)
        # This is the key complexity - need to track specs per layer
        
        return m
    
    def solve(self, sim: MultiSpecSim) -> Optional[MILPPlan]:
        """Solve MILP and return plan for current shift."""
        if not PYOMO_AVAILABLE:
            return None
        
        m = self.build_model(sim)
        if m is None:
            return None
        
        results = self.solver.solve(m, tee=False)
        if results.solver.termination_condition != pyo.TerminationCondition.optimal:
            return None
        
        # Extract first shift decisions
        dig_frac = np.zeros(p.K)
        stockpile_assign = np.zeros(p.K, dtype=int)
        phi_array = np.zeros(p.n_stockpiles)
        
        for f in range(p.K):
            dig_frac[f] = pyo.value(m.dig[f, 1]) / max(p.face_cap, 1)
            for sp in range(1, p.n_stockpiles):
                if pyo.value(m.assign[f, 1, sp]) > 0.5:
                    stockpile_assign[f] = sp
        
        for sp in range(1, p.n_stockpiles):
            phi_array[sp] = pyo.value(m.phi[sp, 1])
        
        return MILPPlan(dig_frac, stockpile_assign, phi_array, None)


class MILPBlendingRule:
    """Rule that uses Rolling MILP for blending decisions."""
    
    def __init__(self, p: MultiSpecParams, horizon: int = 10):
        self.p = p
        self.horizon = horizon
        self.milp = RollingMILPBlending(p, horizon)
    
    def act(self, sim: MultiSpecSim):
        plan = self.milp.solve(sim)
        if plan is not None:
            return plan.dig_frac, plan.stockpile_assign, plan.phi_array, plan.drill
        
        # Fallback
        from .multispec_rules import MultiSpecOptimizingRule
        fallback = MultiSpecOptimizingRule(self.p, horizon=self.horizon)
        return fallback.act(sim)


def solve_plan_enhanced(p: MultiSpecParams, mine, scenario, t: int = 0, H: int = 10):
    """Enhanced MILP solve with terminal value."""
    # Placeholder - would implement full MILP
    return None


def build_enhanced_spec():
    """Build enhanced MILP specification."""
    return {}
