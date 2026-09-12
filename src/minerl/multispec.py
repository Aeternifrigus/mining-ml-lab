"""Multi-specification blending extension for the mine simulator.

This module extends the single-spec (grade) simulator to handle multiple 
chemical specifications (Fe, SiO2, Al2O3, P, S, moisture) with a 
non-linear smelter payable function, enabling scenarios where RL can 
genuinely outperform conventional optimization.
"""
from dataclasses import dataclass
import numpy as np
from typing import Optional, List, Dict, Tuple

from .config import MineParams
from .mine import Mine
from .scenario import Scenario
from .multispec_config import MultiSpecParams, SPEC_NAMES, N_SPECS


@dataclass
class MultiSpecMine:
    """Mine with multiple chemical specifications per segment."""
    est_specs: np.ndarray    # (K, N, S) estimated specs for each segment
    tonn: np.ndarray         # (K, N) tonnes in each segment
    c_mine: np.ndarray       # (K, N) mining cost per tonne
    name: str = "multispec_mine"


@dataclass 
class MultiSpecScenario:
    """Scenario with true specs for all segments."""
    true_specs: np.ndarray       # (K, N, S) true specs
    price: np.ndarray            # (T,) price index per shift
    rain_factor: np.ndarray      # (T,) haulage multiplier
    rain_fcst: np.ndarray        # (T, T) rain forecasts
    avail: np.ndarray            # (T,) fleet availability
    sigma: float                 # grade uncertainty
    true_hardness: np.ndarray    # (K, N) hidden ore hardness
    plant: Optional[np.ndarray]  # (3,) hidden plant params
    fb_noise_draws: Optional[np.ndarray]  # (T,) recovery noise
    
    # New: Market regime
    price_regime: Optional[np.ndarray] = None  # (T,) market regime state
    
    # New: Equipment state
    equip_state: Optional[np.ndarray] = None  # (T,) equipment availability factor


class MultiSpecSim:
    """Multi-specification mine simulator with blending, crusher-mill, and truck-shovel dispatch."""
    
    def __init__(self, mine: MultiSpecMine, scen: MultiSpecScenario, p: MultiSpecParams):
        self.mine, self.scen, self.p = mine, scen, p
        self.K, self.N, self.S = p.K, p.N, N_SPECS
        self.reset()
    
    def reset(self):
        p = self.p
        self.t = 0
        
        # Multiple stockpiles with layering (FIFO queues per stockpile)
        self.pile_T = np.zeros(p.n_stockpiles)          
        self.pile_specs = np.zeros((p.n_stockpiles, self.S))
        self.pile_H = np.zeros(p.n_stockpiles)
        self.pile_face = np.zeros((p.n_stockpiles, p.K))
        
        # Stockpile layers for FIFO tracking (list of (tonnes, specs, hardness, face))
        self.pile_layers = [[] for _ in range(p.n_stockpiles)]
        
        # Crusher-mill state
        self.crusher_queue = 0.0
        self.mill_queue = 0.0
        
        # Truck-shovel dispatch state
        self.n_trucks = p.n_trucks
        self.truck_locations = np.zeros(p.n_trucks, dtype=int)
        self.truck_state = np.zeros(p.n_trucks, dtype=int)      # 0=idle, 1=loading, 2=hauling, 3=dumping, 4=returning
        self.truck_timer = np.zeros(p.n_trucks)
        self.truck_target_sp = np.full(p.n_trucks, -1, dtype=int)
        self.shovel_busy = np.zeros(p.K, dtype=bool)
        self.shovel_timer = np.zeros(p.K)
        self.face_queue = [[] for _ in range(p.K)]
        
        # Learning
        self.last_rec = 1.0
        self.hist = []
        
        # Segment tracking
        self.seg = np.zeros(p.K, dtype=int)
        self.dug = np.zeros(p.K)
        self.revealed = np.zeros((p.K, p.N), dtype=bool)
        self.rev_log = [dict() for _ in range(p.K)]
        self.drill_total = 0.0
        
        if p.info_oracle:
            self.revealed[:] = True
        
        self.profit = 0.0
        self.bias_obs = [[] for _ in range(p.K)]
        self._counted = np.full(p.K, -1)
        self.log = []
    
    @property
    def price(self):
        return self.scen.price
    
    def capacity(self, t=None):
        t = self.t if t is None else t
        # Include equipment degradation
        equip_factor = 1.0 - self.p.equip_degradation * t if self.p.equip_degradation > 0 else 1.0
        if self.scen.equip_state is not None:
            equip_factor *= self.scen.equip_state[t]
        return self.p.haul_cap * self.scen.avail[t] * self.scen.rain_factor[t] * equip_factor
    
    def remaining(self, f):
        s = self.seg[f]
        return 0.0 if s >= self.p.N else self.mine.tonn[f, s] - self.dug[f]
    
    def max_dig(self, f):
        return min(self.p.face_cap, self.remaining(f))
    
    def _reveal(self, f, s):
        """True specs of segment (f, s) become known."""
        p, m, sc = self.p, self.mine, self.scen
        self.revealed[f, s] = True
        if m.est_specs[f, s, 0] > 0.1:
            for spec_idx in range(self.S):
                est = m.est_specs[f, s, spec_idx]
                true_val = sc.true_specs[f, s, spec_idx]
                if est > 0:
                    self.rev_log[f][(s, spec_idx)] = float(np.log(max(true_val, 1e-6) / est))
    
    def _compute_smelter_payable(self, feed_specs: np.ndarray) -> float:
        """Compute smelter payable $/dmt based on feed specs."""
        p = self.p
        fe = feed_specs[0]
        sio2 = feed_specs[1]
        al2o3 = feed_specs[2]
        p_spec = feed_specs[3]
        s_spec = feed_specs[4]
        moisture = feed_specs[5]
        
        # Base Fe payable (linear between min and max)
        if fe <= p.fe_payable_min:
            fe_payable = 0.0
        elif fe >= p.fe_payable_max:
            fe_payable = 1.0
        else:
            fe_payable = (fe - p.fe_payable_min) / (p.fe_payable_max - p.fe_payable_min)
        
        # Impurity penalties (reduce Fe payable)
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
        # Fe is in percent, convert to fraction for revenue calculation
        fe_frac = fe / 100.0
        return p.base_price * fe_frac * payable_frac
    
    def _crush_mill_step(self, ore_T: float, ore_H: float) -> Tuple[float, float]:
        """Process ore through crusher and mill. Returns (processed_T, processed_H)."""
        p = self.p
        
        # Crusher step
        crusher_in = self.crusher_queue + ore_T
        crusher_out = min(p.crusher_cap, crusher_in)
        self.crusher_queue = crusher_in - crusher_out
        
        # Mill step (hardness-adjusted)
        mill_in = self.mill_queue + crusher_out
        effective_mill_cap = p.mill_cap / max(ore_H / ore_T if ore_T > 0 else 1.0, 0.5)
        mill_out = min(effective_mill_cap, mill_in)
        self.mill_queue = mill_in - mill_out
        
        # Hardness carries through proportionally
        out_H = mill_out * (ore_H / ore_T) if ore_T > 0 else 0.0
        
        return mill_out, out_H
    
    def _dispatch_trucks(self, dig_plan: np.ndarray, stockpile_plan: np.ndarray) -> np.ndarray:
        """Truck-shovel dispatch simulation. Returns actual dug tonnes per face."""
        p = self.p
        K = p.K
        
        actual_dug = np.zeros(K)
        
        # Advance truck timers and state transitions
        for i in range(self.n_trucks):
            if self.truck_timer[i] > 0:
                self.truck_timer[i] -= 1
                if self.truck_timer[i] <= 0:
                    # State transitions
                    if self.truck_state[i] == 1:  # Loading -> Hauling
                        self.truck_state[i] = 2
                        self.truck_timer[i] = 1  # Haul time (1 shift)
                        # Free up shovel
                        f = self.truck_locations[i]
                        self.shovel_busy[f] = False
                    elif self.truck_state[i] == 2:  # Hauling -> Dumping
                        self.truck_state[i] = 3
                        self.truck_timer[i] = 0.25
                    elif self.truck_state[i] == 3:  # Dumping -> Returning
                        self.truck_state[i] = 4
                        self.truck_timer[i] = 1  # Return time
                    elif self.truck_state[i] == 4:  # Returning -> Idle at face
                        self.truck_state[i] = 0
                        f = self.truck_locations[i]
                        # Add to face queue
                        self.face_queue[f].append(i)
        
        # Assign trucks to faces based on dig_plan
        for f in range(K):
            if dig_plan[f] <= 0:
                continue
            
            max_dig = self.max_dig(f)
            target_tonnes = dig_plan[f]
            trucks_needed = int(np.ceil(target_tonnes / p.truck_capacity))
            
            # Get available trucks at this face
            available = [t for t in self.face_queue[f] if self.truck_state[t] == 0]
            
            # If not enough, pull from idle trucks elsewhere
            if len(available) < trucks_needed:
                idle_elsewhere = [t for t in range(self.n_trucks) 
                                 if self.truck_state[t] == 0 and self.truck_locations[t] != f]
                # Move trucks to this face (takes 1 shift to return)
                for t in idle_elsewhere[:trucks_needed - len(available)]:
                    self.truck_state[t] = 4  # Returning
                    self.truck_timer[t] = 1
                    self.truck_locations[t] = f
                # They'll be available next shift
            
            # Actually load trucks this shift
            available = [t for t in self.face_queue[f] if self.truck_state[t] == 0]
            trucks_to_load = min(len(available), trucks_needed)
            actual_tonnes = trucks_to_load * p.truck_capacity
            
            for t in available[:trucks_to_load]:
                self.truck_state[t] = 1  # Loading
                self.truck_timer[t] = p.shovel_cycle
                self.truck_target_sp[t] = stockpile_plan[f]
                self.shovel_busy[f] = True
                self.face_queue[f].remove(t)
            
            actual_dug[f] = actual_tonnes
        
        return actual_dug
    
    def _reclaim(self, phi_array):
        p, S = self.p, self.S
        total_ore_T = 0.0
        total_ore_specs = np.zeros(S)
        total_ore_H = 0.0

        for sp in range(p.n_stockpiles):
            Tp = self.pile_T[sp]
            if Tp > 1.0:
                phi = phi_array[sp] if sp < len(phi_array) else 0.0
                process_T = phi * Tp

                # Draw from layers FIFO
                remaining = process_T
                drawn_specs = np.zeros(S)
                drawn_H = 0.0

                for layer in self.pile_layers[sp]:
                    if remaining <= 0:
                        break
                    take = min(layer['tonnes'], remaining)
                    if layer['tonnes'] > 1e-6:
                        drawn_specs += (take / layer['tonnes']) * layer['specs'] * layer['tonnes']
                        drawn_H += take * layer['hardness']
                    layer['tonnes'] -= take
                    remaining -= take

                # Remove empty layers
                self.pile_layers[sp] = [l for l in self.pile_layers[sp] if l['tonnes'] > 0.1]

                if process_T > 0:
                    # Process through crusher-mill
                    proc_T, proc_H = self._crush_mill_step(process_T, drawn_H)

                    if proc_T > 0:
                        total_ore_T += proc_T
                        total_ore_specs += drawn_specs * (proc_T / process_T)
                        total_ore_H += proc_H

                    # Update stockpile totals
                    self.pile_T[sp] -= process_T
                    self.pile_specs[sp] -= drawn_specs
                    self.pile_H[sp] -= drawn_H
                    self.pile_face[sp] *= (1 - phi)
        return total_ore_T, total_ore_specs, total_ore_H

    def _ore_layer(self, tonnes, specs, hardness, face):
        return dict(tonnes=tonnes, specs=specs.copy(), hardness=hardness, face=face)

    def _sales_payable(self, feed_specs):
        return self._compute_smelter_payable(feed_specs)

    def _salvage_payable(self, stockpile, feed_specs):
        return self._compute_smelter_payable(feed_specs)

    def step(self, 
             dig_frac: np.ndarray,           # (K,) fraction of max to dig per face
             stockpile_assign: np.ndarray,   # (K,) which stockpile to send ore to (0..n_stockpiles-1)
             phi_level,                      # Plant reclaim level: float (uniform) or array (per stockpile)
             drill: Optional[int] = None) -> Tuple[float, bool]:
        """Execute one shift."""
        p, m, sc = self.p, self.mine, self.scen
        K, S = self.K, self.S
        
        # Drilling
        drill_cost = 0.0
        if p.drill and drill is not None and 0 <= drill < K:
            f0 = drill
            cand = [s for s in range(self.seg[f0], p.N) if not self.revealed[f0, s]]
            if cand:
                self._reveal(f0, cand[0])
                drill_cost = p.drill_cost
                self.drill_total += drill_cost
        
        # Planned digging
        planned_dig = np.zeros(K)
        for f in range(K):
            planned_dig[f] = float(np.clip(dig_frac[f], 0.0, 1.0)) * self.max_dig(f)
        
        # Total haulage capacity
        cap = self.capacity(self.t)
        if planned_dig.sum() > cap:
            planned_dig *= cap / planned_dig.sum()
        
        # Truck-shovel dispatch
        actual_dug = self._dispatch_trucks(planned_dig, stockpile_assign)
        
        # Queue penalty
        waiting_trucks = sum(len(q) for q in self.face_queue)
        queue_penalty = p.queue_penalty * waiting_trucks
        
        # Route to stockpiles (with layering)
        in_T = np.zeros(p.n_stockpiles)
        in_specs = np.zeros((p.n_stockpiles, S))
        in_H = np.zeros(p.n_stockpiles)
        in_face = np.zeros((p.n_stockpiles, K))
        mining_cost = 0.0
        
        for f in range(K):
            if actual_dug[f] <= 0:
                continue
            s = self.seg[f]
            
            true_specs = sc.true_specs[f, s]
            true_hardness = sc.true_hardness[f, s]
            
            mining_cost += actual_dug[f] * m.c_mine[f, s]
            
            if m.est_specs[f, s, 0] > 0.1 and self._counted[f] != s:
                self.bias_obs[f].append(float(np.log(max(true_specs[0], 1e-6) / m.est_specs[f, s, 0])))
                self._counted[f] = s
            
            if (p.drill or p.info_oracle) and not self.revealed[f, s]:
                self._reveal(f, s)
            
            # Only process if ore
            if true_specs[0] >= p.band_lo * 0.8:
                sp = int(np.clip(stockpile_assign[f], 0, p.n_stockpiles - 1))
                in_T[sp] += actual_dug[f]
                in_specs[sp] += actual_dug[f] * true_specs
                in_H[sp] += actual_dug[f] * true_hardness
                in_face[sp, f] += actual_dug[f]
                
                # Add layer to stockpile (FIFO)
                self.pile_layers[sp].append(
                    self._ore_layer(actual_dug[f], true_specs, true_hardness, f)
                )
            
            self.dug[f] += actual_dug[f]
            if m.tonn[f, s] - self.dug[f] <= 0.5:
                self.seg[f] += 1
                self.dug[f] = 0.0
        
        # Stockpile blending and grade band check
        total_dev = 0.0
        for sp in range(p.n_stockpiles):
            Tp = self.pile_T[sp] + in_T[sp]
            if Tp > 1.0:
                feed_specs = (self.pile_specs[sp] + in_specs[sp]) / Tp
                fe_grade = feed_specs[0]
                dev = max(0.0, p.band_lo - fe_grade) + max(0.0, fe_grade - p.band_hi)
                total_dev += dev * Tp
        
        penalty = p.band_penalty * total_dev
        
        # Update stockpiles
        self.pile_T += in_T
        self.pile_specs += in_specs
        self.pile_H += in_H
        self.pile_face += in_face
        
        # Plant processing with per-stockpile phi control
        # phi_level can be float (uniform) or array (per stockpile)
        if np.isscalar(phi_level):
            phi_array = np.full(p.n_stockpiles, float(phi_level))
        else:
            phi_array = np.asarray(phi_level, dtype=float)
            phi_array = np.clip(phi_array, 0.0, 1.0)
        
        total_ore_T, total_ore_specs, total_ore_H = self._reclaim(phi_array)
        
        # Revenue from smelter payable
        if total_ore_T > 0:
            feed_specs = total_ore_specs / total_ore_T
            payable = self._sales_payable(feed_specs)
            revenue = payable * total_ore_T * sc.price[self.t]
        else:
            revenue = 0.0
        
        proc_cost = p.proc_cost * total_ore_T
        
        reward = revenue - proc_cost - mining_cost - penalty - drill_cost - queue_penalty
        
        terminal = self.t == p.T - 1
        if terminal:
            # Salvage value
            salvage_value = 0.0
            for sp in range(p.n_stockpiles):
                if self.pile_T[sp] > 0:
                    feed_specs = self.pile_specs[sp] / self.pile_T[sp]
                    payable = self._salvage_payable(sp, feed_specs)
                    salvage_value += payable * self.pile_T[sp] * sc.price[self.t]
            reward += p.salvage_factor * (salvage_value - p.proc_cost * self.pile_T.sum())
        
        self.profit += reward
        
        self.log.append(dict(
            t=self.t, dug=actual_dug.copy(), in_T=in_T.copy(), in_specs=in_specs.copy(),
            pile_T=self.pile_T.copy(), pile_specs=self.pile_specs.copy(),
            dev=total_dev, penalty=penalty, revenue=revenue, proc=proc_cost,
            mining=mining_cost, reward=reward, level=phi_array, cap=cap,
            drill=drill_cost, queue_penalty=queue_penalty, price=float(sc.price[self.t])
        ))
        
        self.t += 1
        return reward, terminal


def make_multispec_mine(seed: int = 0, p: MultiSpecParams = None) -> MultiSpecMine:
    """Generate synthetic multi-spec mine with realistic iron ore specs."""
    if p is None:
        p = MultiSpecParams()
    rng = np.random.default_rng(seed)
    K, N, S = p.K, p.N, N_SPECS
    
    est_specs = np.zeros((K, N, S))
    tonn = rng.uniform(21_000, 27_000, (K, N))
    cm = np.full((K, N), 1.05)
    
    for f in range(K):
        # Variable waste cap per face: 0-2 segments
        if f < K // 2:
            strip = rng.integers(0, 2)
        else:
            strip = rng.integers(1, 3)
        
        base_fe = rng.uniform(60, 65)
        
        for s in range(N):
            if s < strip:
                est_specs[f, s, 0] = rng.uniform(30, 50)
                est_specs[f, s, 1] = rng.uniform(10, 25)
                est_specs[f, s, 2] = rng.uniform(4, 10)
                est_specs[f, s, 3] = rng.uniform(0.05, 0.2)
                est_specs[f, s, 4] = rng.uniform(0.01, 0.1)
                est_specs[f, s, 5] = rng.uniform(5, 12)
            else:
                z = rng.multivariate_normal(np.zeros(S), p.spec_corr)
                
                fe = base_fe * np.exp(p.spec_sigmas[0] * z[0])
                fe = np.clip(fe, 55, 68)
                
                sio2 = 5.0 * np.exp(p.spec_sigmas[1] * z[1])
                sio2 = np.clip(sio2, 1.0, 12.0)
                
                al2o3 = 2.0 * np.exp(p.spec_sigmas[2] * z[2])
                al2o3 = np.clip(al2o3, 0.5, 6.0)
                
                p_spec = 0.06 * np.exp(p.spec_sigmas[3] * z[3])
                p_spec = np.clip(p_spec, 0.02, 0.15)
                
                s_spec = 0.02 * np.exp(p.spec_sigmas[4] * z[4])
                s_spec = np.clip(s_spec, 0.005, 0.08)
                
                moisture = 6.0 * np.exp(p.spec_sigmas[5] * z[5])
                moisture = np.clip(moisture, 2.0, 12.0)
                
                est_specs[f, s] = [fe, sio2, al2o3, p_spec, s_spec, moisture]
                
                if rng.random() < 0.1:
                    est_specs[f, s, 0] = rng.uniform(45, 55)
                    est_specs[f, s, 1] = rng.uniform(8, 15)
    
    return MultiSpecMine(est_specs=est_specs, tonn=tonn, c_mine=cm, name=f"multispec_synthetic{seed}")


def make_multispec_scenario(mine: MultiSpecMine, p: MultiSpecParams, seed: int) -> MultiSpecScenario:
    """Generate multi-spec scenario with correlated true specs."""
    rng = np.random.default_rng(seed)
    K, N, S = p.K, p.N, N_SPECS
    T = p.T
    
    true_specs = np.zeros((K, N, S))
    
    for spec_idx in range(S):
        sig = p.spec_sigmas[spec_idx]
        
        ef = rng.standard_normal(K)
        es = rng.standard_normal((K, N))
        if p.grade_ar_rho > 0:
            u = es.copy()
            for j in range(1, N):
                u[:, j] = p.grade_ar_rho * u[:, j - 1] + np.sqrt(1 - p.grade_ar_rho ** 2) * es[:, j]
            es = u
        
        z = np.sqrt(p.face_corr) * ef[:, None] + np.sqrt(1 - p.face_corr) * es
        true_specs[:, :, spec_idx] = mine.est_specs[:, :, spec_idx] * np.exp(sig * z - 0.5 * sig ** 2)
    
    true_specs = np.maximum(true_specs, 1e-6)
    
    # Price with market regime (mean-reverting, stable)
    lp = np.zeros(T)
    regime = np.zeros(T)
    regime_state = 0.0
    for t in range(1, T):
        # Market regime follows mean-reverting process
        regime_state = regime_state - p.regime_kappa * regime_state + p.regime_sigma * rng.standard_normal()
        regime[t] = regime_state
        # Price mean-reverts to 1.0 with regime as temporary shift
        lp[t] = lp[t - 1] - p.price_kappa * (lp[t - 1] - 0.5 * regime_state) + p.price_sigma * rng.standard_normal()
    price = np.exp(lp)
    
    days = T // 2 + 1
    rain_day = np.zeros(days)
    wet = False
    for d in range(days):
        wet = rng.random() < (p.rain_wet_given_wet if wet else p.rain_wet_given_dry)
        rain_day[d] = rng.exponential(p.rain_mean_mm) if wet else 0.0
    
    def rain_to_factor(r_mm):
        frac = np.clip((r_mm - p.rain_r0) / (p.rain_r1 - p.rain_r0), 0.0, 1.0)
        return 1.0 - (1.0 - p.rain_min_factor) * frac
    
    rain_factor = rain_to_factor(rain_day[np.arange(T) // 2])
    
    fc = np.zeros((T, T))
    for tau in range(T):
        for t in range(tau, T):
            lead = t - tau
            if lead == 0:
                fc[tau, t] = rain_factor[t]
            elif lead <= 6:
                fc[tau, t] = np.clip(rain_factor[t] + rng.normal(0, 0.04 * lead), p.rain_min_factor, 1.0)
            else:
                fc[tau, t] = p.rain_clim_factor
    
    avail = np.ones(T)
    up = True
    for t in range(T):
        if up and rng.random() < p.p_down:
            up = False
        elif (not up) and rng.random() < p.p_up:
            up = True
        avail[t] = 1.0 if up else p.avail_down
    
    if p.hardness_sigma > 0:
        hf = rng.standard_normal(K)
        hs = rng.standard_normal((K, N))
        hz = np.sqrt(p.face_corr) * hf[:, None] + np.sqrt(1 - p.face_corr) * hs
        hardness = np.exp(p.hardness_sigma * hz - 0.5 * p.hardness_sigma ** 2)
    else:
        hardness = np.ones((K, N))
    
    plant = None
    fb = None
    if p.plant_unknown:
        plant = np.array([rng.uniform(0.9, 1.6), rng.uniform(0.15, 0.35), rng.uniform(0.0, 1.5)])
        fb = rng.standard_normal(T)
    
    # Equipment degradation
    equip_state = 1.0 - p.equip_degradation * np.arange(T) if p.equip_degradation > 0 else None
    
    return MultiSpecScenario(
        true_specs=true_specs,
        price=price,
        rain_factor=rain_factor,
        rain_fcst=fc,
        avail=avail,
        sigma=p.grade_sigma,
        true_hardness=hardness,
        plant=plant,
        fb_noise_draws=fb,
        price_regime=regime if p.regime_sigma > 0 else None,
        equip_state=equip_state
    )


def make_multispec_mine_and_scenario(seed: int, p: MultiSpecParams = None):
    """Convenience function to create mine and scenario together."""
    mine = make_multispec_mine(seed, p)
    scen = make_multispec_scenario(mine, p, seed)
    return mine, scen
