"""Oracle planner for multi-spec blending with perfect foresight."""
import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass

from .multispec_config import MultiSpecParams, N_SPECS, SPEC_NAMES
from .multispec import MultiSpecSim, MultiSpecScenario
from .multispec_rules import MultiSpecRule, StockpileOptimizingRule


@dataclass
class OraclePlan:
    """Plan from Oracle with perfect foresight."""
    dig_frac: np.ndarray
    stockpile_assign: np.ndarray
    phi_array: np.ndarray
    drill: Optional[int]


class MultiSpecOracleRule(MultiSpecRule):
    """Oracle rule that uses the StockpileOptimizingRule's logic but with TRUE grades.
    
    This provides a valid upper bound: same decision logic, perfect information.
    Headroom = 0% means believed grades are already accurate enough for myopic decisions.
    """
    
    def __init__(self, p: MultiSpecParams):
        super().__init__(p)
        # Use StockpileOptimizingRule's logic internally
        self.base_rule = StockpileOptimizingRule(p)
    
    def belief(self, sim: MultiSpecSim, f: int, s: int) -> np.ndarray:
        """Override to use TRUE grades."""
        return sim.scen.true_specs[f, s]
    
    def belief_fe(self, sim: MultiSpecSim, f: int, s: int) -> float:
        """Override to use TRUE Fe grade."""
        return sim.scen.true_specs[f, s, 0]
    
    def act(self, sim: MultiSpecSim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        """Use StockpileOptimizingRule's logic with true grades."""
        return self.base_rule.act(sim)
