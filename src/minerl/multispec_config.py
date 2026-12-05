"""Configuration for multi-spec blending scenarios."""
from dataclasses import dataclass, field
import numpy as np
from typing import Tuple, Optional


SPEC_NAMES = ["Fe", "SiO2", "Al2O3", "P", "S", "moisture"]
N_SPECS = len(SPEC_NAMES)


@dataclass
class MultiSpecParams:
    """Extended parameters for multi-spec blending."""
    # Horizon and layout
    T: int = 80                    # shifts per episode
    K: int = 10                    # faces
    N: int = 12                    # segments per face
    
    # Capacities (tonnes per shift)
    haul_cap: float = 30_000.0
    face_cap: float = 12_000.0
    plant_cap: float = 12_000.0
    pile_cap: float = 80_000.0
    phi_levels: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    
    # Economics
    base_price: float = 100.0      # Base price per dry tonne Fe
    proc_cost: float = 5.0         # Processing cost per tonne fed
    
    # Smelter payable function parameters
    fe_payable_min: float = 55.0   # Lowered to allow more ore
    fe_payable_max: float = 65.0   # Maximum Fe payable
    
    # Impurity penalties
    sio2_threshold: float = 4.5
    sio2_penalty: float = 2.0
    al2o3_threshold: float = 2.0
    al2o3_penalty: float = 2.5
    p_threshold: float = 0.075
    p_penalty: float = 15.0
    s_threshold: float = 0.02
    s_penalty: float = 8.0
    moisture_threshold: float = 8.0
    moisture_penalty: float = 0.5
    
    # Grade band constraints (on Fe)
    band_lo: float = 59.0
    band_hi: float = 64.0
    band_penalty: float = 20.0
    
    # Multiple stockpiles for blending
    n_stockpiles: int = 8
    stockpile_caps: Tuple[float, ...] = (20_000.0,) * 8
    
    # Crusher-mill circuit
    hardness_sigma: float = 0.25
    crusher_cap: float = 15_000.0
    mill_cap: float = 12_000.0
    
    # Truck-shovel dispatch
    n_trucks: int = 10
    truck_capacity: float = 240.0
    shovel_cycle: float = 0.5
    queue_penalty: float = 150.0
    
    # Drilling
    drill: bool = True
    drill_cost: float = 10_000.0
    info_oracle: bool = False
    
    # Learning
    plant_unknown: bool = True
    history: int = 8
    fb_noise: float = 0.05
    
    # Scenario generator
    grade_sigma: float = 0.12      # Reduced for more accurate estimates
    spec_corr: Optional[np.ndarray] = None
    face_corr: float = 0.3
    grade_ar_rho: float = 0.7
    price_sigma: float = 0.025
    price_kappa: float = 0.015
    
    # Rain
    rain_wet_given_dry: float = 0.25
    rain_wet_given_wet: float = 0.60
    rain_mean_mm: float = 15.0
    rain_r0: float = 10.0
    rain_r1: float = 50.0
    rain_min_factor: float = 0.30
    rain_clim_factor: float = 0.85
    
    # Fleet
    p_down: float = 0.04
    p_up: float = 0.25
    avail_down: float = 0.40
    
    # Salvage
    salvage_factor: float = 0.90
    
    # Market regime
    regime_sigma: float = 0.1
    regime_kappa: float = 0.01
    
    # Equipment degradation
    equip_degradation: float = 0.001
    
    def __post_init__(self):
        if self.spec_corr is None:
            self.spec_corr = np.array([
                [1.00, -0.45, -0.35, -0.25, -0.20, -0.15],
                [-0.45, 1.00, 0.60, 0.30, 0.25, 0.20],
                [-0.35, 0.60, 1.00, 0.25, 0.20, 0.15],
                [-0.25, 0.30, 0.25, 1.00, 0.15, 0.10],
                [-0.20, 0.25, 0.20, 0.15, 1.00, 0.05],
                [-0.15, 0.20, 0.15, 0.10, 0.05, 1.00],
            ])
        
        # Individual spec sigmas
        self.spec_sigmas = np.array([
            self.grade_sigma,      # Fe
            0.18,                  # SiO2
            0.15,                  # Al2O3
            0.22,                  # P
            0.28,                  # S
            0.12,                  # moisture
        ])
        
        # Ensure stockpile_caps matches n_stockpiles
        if len(self.stockpile_caps) != self.n_stockpiles:
            self.stockpile_caps = tuple([20_000.0] * self.n_stockpiles)
    
    def to_dict(self):
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
            elif isinstance(v, tuple):
                d[k] = list(v)
            else:
                d[k] = v
        return d


def multispec_params(**overrides) -> MultiSpecParams:
    """Default multi-spec params with optional overrides."""
    return MultiSpecParams(**overrides)


def multispec_hard(**overrides) -> MultiSpecParams:
    """Harder multi-spec scenario: more faces, tighter bands, unknown plant."""
    base = dict(
        K=12,
        N=15,
        T=100,
        band_lo=61.0,
        band_hi=63.0,
        band_penalty=30.0,
        hardness_sigma=0.3,
        plant_unknown=True,
        history=8,
        fb_noise=0.05,
        grade_sigma=0.15,
        drill_cost=15_000.0,
        n_stockpiles=10,
        n_trucks=12,
        phi_levels=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
        sio2_penalty=3.0,
        al2o3_penalty=4.0,
        p_penalty=20.0,
    )
    base.update(overrides)
    return MultiSpecParams(**base)


def multispec_truck_shovel(**overrides) -> MultiSpecParams:
    """Scenario emphasizing truck-shovel dispatch."""
    base = dict(
        K=10,
        n_trucks=8,
        truck_capacity=200.0,
        shovel_cycle=0.6,
        queue_penalty=200.0,
        haul_cap=20_000.0,
        face_cap=10_000.0,
    )
    base.update(overrides)
    return MultiSpecParams(**base)


def multispec_high_uncertainty(**overrides) -> MultiSpecParams:
    """Multi-spec blending scenario with uncertain grades, payable penalties, and 12 stockpiles by default."""
    base = dict(
        T=100,
        K=12,
        N=15,
        n_stockpiles=12,
        n_trucks=14,
        phi_levels=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35),
        grade_sigma=0.15,
        hardness_sigma=0.3,
        band_lo=60.0,
        band_hi=63.5,
        band_penalty=25.0,
        sio2_penalty=3.0,
        al2o3_penalty=3.5,
        p_penalty=20.0,
        plant_unknown=True,
        fb_noise=0.05,
        price_sigma=0.03,
        regime_sigma=0.15,
        equip_degradation=0.002,
        drill_cost=12_000.0,
    )
    base.update(overrides)
    return MultiSpecParams(**base)
