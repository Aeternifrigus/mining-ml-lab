"""Baseline rules for multi-spec blending scenarios."""
from dataclasses import dataclass
import numpy as np
from typing import Optional, Tuple, List, Union, Dict

from .multispec_config import MultiSpecParams, N_SPECS, SPEC_NAMES
from .multispec import MultiSpecMine, MultiSpecScenario, MultiSpecSim


@dataclass
class MultiSpecRule:
    """Base class for multi-spec rules."""
    p: MultiSpecParams
    theta: Optional[np.ndarray] = None
    
    def act(self, sim: MultiSpecSim) -> Tuple[np.ndarray, np.ndarray, Union[float, np.ndarray], Optional[int]]:
        raise NotImplementedError
    
    def belief(self, sim: MultiSpecSim, f: int, s: int) -> np.ndarray:
        if sim.revealed[f, s]:
            return sim.scen.true_specs[f, s]
        return sim.mine.est_specs[f, s]
    
    def belief_fe(self, sim: MultiSpecSim, f: int, s: int) -> float:
        return self.belief(sim, f, s)[0]
    
    def _compute_payable(self, feed_specs: np.ndarray) -> float:
        """Compute smelter payable $/dmt - same as simulator."""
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
        # Fe is in percent, convert to fraction for revenue calculation
        fe_frac = fe / 100.0
        return p.base_price * fe_frac * payable_frac


class SimpleBlendingRule(MultiSpecRule):
    """Simple heuristic: dig highest Fe, route to stockpile to meet band."""
    
    def __init__(self, p: MultiSpecParams, theta: Optional[np.ndarray] = None):
        super().__init__(p, theta)
        self.dig_threshold = theta[0] if theta is not None else 0.5
        self.stockpile_target_fe = theta[1] if theta is not None else 62.0
        self.phi_target = theta[2] if theta is not None else 0.15
    
    def act(self, sim: MultiSpecSim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        K, N = self.p.K, self.p.N
        dig_frac = np.zeros(K)
        stockpile_assign = np.zeros(K, dtype=int)
        
        sp_fe = np.zeros(self.p.n_stockpiles)
        sp_T = sim.pile_T.copy()
        for sp in range(self.p.n_stockpiles):
            if sp_T[sp] > 1.0:
                sp_fe[sp] = sim.pile_specs[sp, 0] / sp_T[sp]
            else:
                sp_fe[sp] = self.stockpile_target_fe
        
        scores = np.zeros(K)
        for f in range(K):
            s = sim.seg[f]
            if s >= N:
                scores[f] = -1
                continue
            
            total_fe = 0.0
            total_tonnes = 0.0
            for offset in range(3):
                seg_idx = s + offset
                if seg_idx >= N:
                    break
                fe = self.belief_fe(sim, f, seg_idx)
                tonnes = self.p.face_cap
                weight = 1.0 / (offset + 1)
                total_fe += fe * tonnes * weight
                total_tonnes += tonnes * weight
            
            avg_fe = total_fe / total_tonnes if total_tonnes > 0 else 0
            scores[f] = avg_fe if avg_fe >= self.p.band_lo * 0.9 else -0.5
        
        order = np.argsort(-scores)
        cap = sim.capacity(sim.t)
        remaining = cap
        
        for f in order:
            if scores[f] <= 0 or remaining <= 0:
                break
            max_dig = sim.max_dig(f)
            if max_dig <= 0:
                continue
            dig_amt = min(max_dig, remaining)
            dig_frac[f] = dig_amt / max_dig
            remaining -= dig_amt
            
            s = sim.seg[f]
            fe = self.belief_fe(sim, f, s)
            
            if fe >= self.p.band_lo * 0.9:
                best_sp = 1
                best_score = -1
                for sp in range(1, self.p.n_stockpiles):
                    if sp_fe[sp] < self.stockpile_target_fe:
                        score = self.stockpile_target_fe - sp_fe[sp]
                    else:
                        score = -abs(sp_fe[sp] - self.stockpile_target_fe)
                    if score > best_score:
                        best_score = score
                        best_sp = sp
                stockpile_assign[f] = best_sp
                if sp_T[best_sp] + max_dig > 0:
                    sp_fe[best_sp] = (sp_fe[best_sp] * sp_T[best_sp] + fe * max_dig) / (sp_T[best_sp] + max_dig)
                    sp_T[best_sp] += max_dig
            else:
                stockpile_assign[f] = 0
        
        # Per-stockpile phi
        phi_array = np.full(self.p.n_stockpiles, self.phi_target)
        for sp in range(1, self.p.n_stockpiles):
            if sp_fe[sp] > self.p.band_lo:
                phi_array[sp] = self.phi_target * 1.5
            else:
                phi_array[sp] = self.phi_target * 0.5
        
        drill = None
        if self.p.drill:
            best_voi = -1
            for f in range(K):
                s = sim.seg[f]
                if s < N and not sim.revealed[f, s]:
                    voi = sum(max(0, self.p.band_lo - self.belief_fe(sim, f, s + o)) * sim.max_dig(f) / (o + 1)
                              for o in range(3) if s + o < N and not sim.revealed[f, s + o])
                    if voi > best_voi:
                        best_voi = voi
                        drill = f
        
        return dig_frac, stockpile_assign, phi_array, drill


class GreedyBlendingRule(MultiSpecRule):
    """Greedy rule: optimize immediate shift reward with myopic blending."""
    
    def __init__(self, p: MultiSpecParams, theta: Optional[np.ndarray] = None):
        super().__init__(p, theta)
        self.phi_levels = list(p.phi_levels)
        self.lookahead = 3
    
    def _eval_action(self, sim: MultiSpecSim, dig_frac: np.ndarray, 
                     stockpile_assign: np.ndarray, phi_array: np.ndarray) -> float:
        p = self.p
        
        in_T = np.zeros(p.n_stockpiles)
        in_specs = np.zeros((p.n_stockpiles, N_SPECS))
        
        for f in range(p.K):
            if dig_frac[f] <= 0:
                continue
            s = sim.seg[f]
            if s >= p.N:
                continue
            max_dig = sim.max_dig(f)
            dig_amt = dig_frac[f] * max_dig
            believed = self.belief(sim, f, s)
            fe = believed[0]
            if fe >= p.band_lo * 0.9:
                sp = stockpile_assign[f]
                in_T[sp] += dig_amt
                in_specs[sp] += dig_amt * believed
        
        total_penalty = 0.0
        for sp in range(p.n_stockpiles):
            Tp = sim.pile_T[sp] + in_T[sp]
            if Tp > 1.0:
                fe_grade = (sim.pile_specs[sp, 0] + in_specs[sp, 0]) / Tp
                dev = max(0.0, p.band_lo - fe_grade) + max(0.0, fe_grade - p.band_hi)
                total_penalty += dev * Tp
        
        total_ore = in_T.sum()
        if total_ore > 0:
            blend_specs = in_specs.sum(axis=0) / total_ore
            revenue = self._compute_payable(blend_specs) * total_ore * sim.scen.price[sim.t]
        else:
            revenue = 0
        
        mining_cost = sum(dig_frac[f] * sim.max_dig(f) * sim.mine.c_mine[f, sim.seg[f]]
                          for f in range(p.K) if dig_frac[f] > 0 and sim.seg[f] < p.N)
        
        proc_cost = p.proc_cost * min(total_ore, phi_array.sum() * sim.pile_T.sum() / p.n_stockpiles)
        
        return revenue - proc_cost - mining_cost - p.band_penalty * total_penalty
    
    def act(self, sim: MultiSpecSim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        K, N = self.p.K, self.p.N
        best_reward = -np.inf
        best_dig = np.zeros(K)
        best_assign = np.zeros(K, dtype=int)
        best_phi = np.full(self.p.n_stockpiles, self.phi_levels[3])
        
        for phi_idx in [2, 3, 4]:
            base_phi = self.phi_levels[phi_idx]
            dig_frac = np.zeros(K)
            assign = np.zeros(K, dtype=int)
            
            for f in range(K):
                s = sim.seg[f]
                if s >= N:
                    continue
                max_dig = sim.max_dig(f)
                if max_dig <= 0:
                    continue
                
                total_fe = sum(self.belief_fe(sim, f, s + o) / (o + 1)
                               for o in range(self.lookahead) if s + o < N)
                total_w = sum(1.0 / (o + 1) for o in range(self.lookahead) if s + o < N)
                avg_fe = total_fe / total_w if total_w > 0 else 0
                
                if avg_fe >= self.p.band_lo * 0.9:
                    dig_frac[f] = 1.0
                    best_sp = 1
                    best_sp_reward = -np.inf
                    for sp in range(1, self.p.n_stockpiles):
                        test_dig = dig_frac.copy()
                        test_assign = assign.copy()
                        test_assign[f] = sp
                        r = self._eval_action(sim, test_dig, test_assign, 
                                             np.full(self.p.n_stockpiles, base_phi))
                        if r > best_sp_reward:
                            best_sp_reward = r
                            best_sp = sp
                    assign[f] = best_sp
            
            total_dig = sum(dig_frac[f] * sim.max_dig(f) for f in range(K))
            cap = sim.capacity(sim.t)
            if total_dig > cap:
                dig_frac *= cap / total_dig
            
            phi_array = np.full(self.p.n_stockpiles, base_phi)
            r = self._eval_action(sim, dig_frac, assign, phi_array)
            if r > best_reward:
                best_reward = r
                best_dig = dig_frac.copy()
                best_assign = assign.copy()
                best_phi = phi_array
        
        drill = None
        if self.p.drill:
            best_voi = -1
            for f in range(K):
                s = sim.seg[f]
                if s < N and not sim.revealed[f, s]:
                    voi = sum(abs(self.belief_fe(sim, f, s + o) - self.p.band_lo) * sim.max_dig(f) / (o + 1)
                              for o in range(self.lookahead) if s + o < N and not sim.revealed[f, s + o])
                    if voi > best_voi:
                        best_voi = voi
                        drill = f
        
        return best_dig, best_assign, best_phi, drill


class LookaheadBlendingRule(MultiSpecRule):
    """Lookahead rule: considers future segments for dig decisions."""
    
    def __init__(self, p: MultiSpecParams, theta: Optional[np.ndarray] = None, horizon: int = 6):
        super().__init__(p, theta)
        self.horizon = horizon
        self.phi_levels = list(p.phi_levels)
    
    def _lookahead_fe(self, sim: MultiSpecSim, f: int) -> float:
        """Average Fe over lookahead horizon."""
        s = sim.seg[f]
        if s >= self.p.N:
            return 0.0
        total = 0.0
        weight = 0.0
        for offset in range(self.horizon):
            seg_idx = s + offset
            if seg_idx >= self.p.N:
                break
            fe = self.belief_fe(sim, f, seg_idx)
            w = 1.0 / (offset + 1)
            total += fe * w
            weight += w
        return total / weight if weight > 0 else 0.0
    
    def _eval_action(self, sim: MultiSpecSim, dig_frac: np.ndarray, 
                     stockpile_assign: np.ndarray, phi_array: np.ndarray) -> float:
        p = self.p
        
        in_T = np.zeros(p.n_stockpiles)
        in_specs = np.zeros((p.n_stockpiles, N_SPECS))
        
        for f in range(p.K):
            if dig_frac[f] <= 0:
                continue
            s = sim.seg[f]
            if s >= p.N:
                continue
            max_dig = sim.max_dig(f)
            dig_amt = dig_frac[f] * max_dig
            believed = self.belief(sim, f, s)
            fe = believed[0]
            if fe >= p.band_lo * 0.9:
                sp = stockpile_assign[f]
                in_T[sp] += dig_amt
                in_specs[sp] += dig_amt * believed
        
        total_penalty = 0.0
        for sp in range(p.n_stockpiles):
            Tp = sim.pile_T[sp] + in_T[sp]
            if Tp > 1.0:
                fe_grade = (sim.pile_specs[sp, 0] + in_specs[sp, 0]) / Tp
                dev = max(0.0, p.band_lo - fe_grade) + max(0.0, fe_grade - p.band_hi)
                total_penalty += dev * Tp
        
        total_ore = in_T.sum()
        if total_ore > 0:
            blend_specs = in_specs.sum(axis=0) / total_ore
            revenue = self._compute_payable(blend_specs) * total_ore * sim.scen.price[sim.t]
        else:
            revenue = 0
        
        mining_cost = sum(dig_frac[f] * sim.max_dig(f) * sim.mine.c_mine[f, sim.seg[f]]
                          for f in range(p.K) if dig_frac[f] > 0 and sim.seg[f] < p.N)
        
        proc_cost = p.proc_cost * min(total_ore, phi_array.sum() * sim.pile_T.sum() / p.n_stockpiles)
        
        return revenue - proc_cost - mining_cost - p.band_penalty * total_penalty
    
    def act(self, sim: MultiSpecSim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        K, N = self.p.K, self.p.N
        best_reward = -np.inf
        best_dig = np.zeros(K)
        best_assign = np.zeros(K, dtype=int)
        best_phi = np.full(self.p.n_stockpiles, self.phi_levels[3])
        
        for phi_idx in [2, 3, 4]:
            base_phi = self.phi_levels[phi_idx]
            dig_frac = np.zeros(K)
            assign = np.zeros(K, dtype=int)
            
            face_scores = np.zeros(K)
            for f in range(K):
                face_scores[f] = self._lookahead_fe(sim, f)
            
            order = np.argsort(-face_scores)
            cap = sim.capacity(sim.t)
            remaining = cap
            
            for f in order:
                if remaining <= 0 or face_scores[f] < self.p.band_lo * 0.9:
                    break
                max_dig = sim.max_dig(f)
                if max_dig <= 0:
                    continue
                dig_amt = min(max_dig, remaining)
                dig_frac[f] = dig_amt / max_dig
                remaining -= dig_amt
                
                s = sim.seg[f]
                fe = self.belief_fe(sim, f, s)
                if fe >= self.p.band_lo * 0.9:
                    best_sp = 1
                    best_score = -1
                    for sp in range(1, self.p.n_stockpiles):
                        current_fe = sim.pile_specs[sp, 0] / max(sim.pile_T[sp], 1)
                        score = -abs(current_fe - 62.0)
                        if score > best_score:
                            best_score = score
                            best_sp = sp
                    assign[f] = best_sp
                else:
                    assign[f] = 0
            
            phi_array = np.full(self.p.n_stockpiles, base_phi)
            r = self._eval_action(sim, dig_frac, assign, phi_array)
            if r > best_reward:
                best_reward = r
                best_dig = dig_frac.copy()
                best_assign = assign.copy()
                best_phi = phi_array
        
        drill = None
        if self.p.drill:
            best_voi = -1
            for f in range(K):
                s = sim.seg[f]
                if s < N and not sim.revealed[f, s]:
                    voi = sum(max(0, self.p.band_lo - self.belief_fe(sim, f, s + o)) * sim.max_dig(f) / (o + 1)
                              for o in range(self.horizon) if s + o < N and not sim.revealed[f, s + o])
                    if voi > best_voi:
                        best_voi = voi
                        drill = f
        
        return best_dig, best_assign, best_phi, drill


class MultiSpecOptimizingRule(MultiSpecRule):
    """Rule that explicitly optimizes full multi-spec smelter payable.
    This is the key channel where RL can win - balancing Fe, SiO2, Al2O3, P, S, moisture
    for maximum payable, considering non-linear interactions.
    """
    
    def __init__(self, p: MultiSpecParams, theta: Optional[np.ndarray] = None, horizon: int = 6):
        super().__init__(p, theta)
        self.horizon = horizon
        self.phi_levels = list(p.phi_levels)
    
    def _lookahead_specs(self, sim: MultiSpecSim, f: int) -> np.ndarray:
        """Get average believed specs over lookahead horizon."""
        s = sim.seg[f]
        if s >= self.p.N:
            return np.zeros(N_SPECS)
        
        total_specs = np.zeros(N_SPECS)
        total_weight = 0.0
        for offset in range(self.horizon):
            seg_idx = s + offset
            if seg_idx >= self.p.N:
                break
            believed = self.belief(sim, f, seg_idx)
            weight = 1.0 / (offset + 1)
            total_specs += believed * weight
            total_weight += weight
        return total_specs / total_weight if total_weight > 0 else np.zeros(N_SPECS)
    
    def _face_value(self, sim: MultiSpecSim, f: int) -> float:
        """Value of face based on multi-spec payable of lookahead specs."""
        specs = self._lookahead_specs(sim, f)
        if specs[0] < self.p.band_lo * 0.9:
            return -1.0
        return self._compute_payable(specs)
    
    def _eval_blend(self, sim: MultiSpecSim, dig_frac: np.ndarray, 
                    stockpile_assign: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate inflow specs per stockpile."""
        p = self.p
        in_T = np.zeros(p.n_stockpiles)
        in_specs = np.zeros((p.n_stockpiles, N_SPECS))
        
        for f in range(p.K):
            if dig_frac[f] <= 0:
                continue
            s = sim.seg[f]
            if s >= p.N:
                continue
            max_dig = sim.max_dig(f)
            dig_amt = dig_frac[f] * max_dig
            believed = self.belief(sim, f, s)
            fe = believed[0]
            if fe >= p.band_lo * 0.9:
                sp = stockpile_assign[f]
                in_T[sp] += dig_amt
                in_specs[sp] += dig_amt * believed
        return in_T, in_specs
    
    def _optimize_phi_array(self, sim: MultiSpecSim, dig_frac: np.ndarray, 
                            stockpile_assign: np.ndarray) -> np.ndarray:
        """Optimize per-stockpile draw to maximize payable."""
        p = self.p
        phi_array = np.zeros(p.n_stockpiles)
        
        in_T, in_specs = self._eval_blend(sim, dig_frac, stockpile_assign)
        
        for sp in range(p.n_stockpiles):
            Tp = sim.pile_T[sp] + in_T[sp]
            if Tp > 1.0:
                # Blended specs after inflow
                blended_specs = (sim.pile_specs[sp] + in_specs[sp]) / Tp
                payable = self._compute_payable(blended_specs)
                
                # Also consider future ore
                future_specs = np.zeros(N_SPECS)
                future_T = 0.0
                for f in range(p.K):
                    if sim.seg[f] < p.N:
                        fs = self._lookahead_specs(sim, f)
                        if fs[0] >= p.band_lo * 0.9:
                            future_specs += fs * p.face_cap
                            future_T += p.face_cap
                
                if future_T > 0:
                    future_specs = future_specs / future_T
                    future_payable = self._compute_payable(future_specs)
                    
                    # If future is better, draw less now
                    if future_payable > payable * 1.05:
                        phi_array[sp] = self.phi_levels[1]  # 0.05
                    elif future_payable < payable * 0.95:
                        phi_array[sp] = self.phi_levels[4]  # 0.20
                    else:
                        phi_array[sp] = self.phi_levels[3]  # 0.15
                else:
                    # No future ore - draw based on current payable
                    if payable > 0.8 * p.base_price:
                        phi_array[sp] = self.phi_levels[4]
                    elif payable > 0.5 * p.base_price:
                        phi_array[sp] = self.phi_levels[3]
                    else:
                        phi_array[sp] = self.phi_levels[2]
            else:
                phi_array[sp] = 0.0
        
        return phi_array
    
    def _eval_action(self, sim: MultiSpecSim, dig_frac: np.ndarray, 
                     stockpile_assign: np.ndarray, phi_array: np.ndarray) -> float:
        p = self.p
        
        in_T, in_specs = self._eval_blend(sim, dig_frac, stockpile_assign)
        
        total_penalty = 0.0
        for sp in range(p.n_stockpiles):
            Tp = sim.pile_T[sp] + in_T[sp]
            if Tp > 1.0:
                fe_grade = (sim.pile_specs[sp, 0] + in_specs[sp, 0]) / Tp
                dev = max(0.0, p.band_lo - fe_grade) + max(0.0, fe_grade - p.band_hi)
                total_penalty += dev * Tp
        
        total_ore = in_T.sum()
        if total_ore > 0:
            blend_specs = in_specs.sum(axis=0) / total_ore
            revenue = self._compute_payable(blend_specs) * total_ore * sim.scen.price[sim.t]
        else:
            revenue = 0
        
        mining_cost = sum(dig_frac[f] * sim.max_dig(f) * sim.mine.c_mine[f, sim.seg[f]]
                          for f in range(p.K) if dig_frac[f] > 0 and sim.seg[f] < p.N)
        
        proc_cost = p.proc_cost * min(total_ore, phi_array.sum() * sim.pile_T.sum() / p.n_stockpiles)
        
        return revenue - proc_cost - mining_cost - p.band_penalty * total_penalty
    
    def act(self, sim: MultiSpecSim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        K, N = self.p.K, self.p.N
        best_reward = -np.inf
        best_dig = np.zeros(K)
        best_assign = np.zeros(K, dtype=int)
        best_phi = np.full(self.p.n_stockpiles, self.phi_levels[3])
        
        for phi_idx in [2, 3, 4]:
            base_phi = self.phi_levels[phi_idx]
            dig_frac = np.zeros(K)
            assign = np.zeros(K, dtype=int)
            
            face_scores = np.zeros(K)
            for f in range(K):
                face_scores[f] = self._face_value(sim, f)
            
            order = np.argsort(-face_scores)
            cap = sim.capacity(sim.t)
            remaining = cap
            
            for f in order:
                if remaining <= 0 or face_scores[f] <= 0:
                    break
                max_dig = sim.max_dig(f)
                if max_dig <= 0:
                    continue
                dig_amt = min(max_dig, remaining)
                dig_frac[f] = dig_amt / max_dig
                remaining -= dig_amt
                
                s = sim.seg[f]
                fe = self.belief_fe(sim, f, s)
                if fe >= self.p.band_lo * 0.9:
                    best_sp = 1
                    best_score = -1
                    for sp in range(1, self.p.n_stockpiles):
                        current_fe = sim.pile_specs[sp, 0] / max(sim.pile_T[sp], 1)
                        score = -abs(current_fe - 62.0)
                        if score > best_score:
                            best_score = score
                            best_sp = sp
                    assign[f] = best_sp
                else:
                    assign[f] = 0
            
            phi_array = self._optimize_phi_array(sim, dig_frac, assign)
            phi_array = phi_array * (base_phi / self.phi_levels[3])
            
            r = self._eval_action(sim, dig_frac, assign, phi_array)
            if r > best_reward:
                best_reward = r
                best_dig = dig_frac.copy()
                best_assign = assign.copy()
                best_phi = phi_array
        
        drill = None
        if self.p.drill:
            best_voi = -1
            for f in range(K):
                s = sim.seg[f]
                if s < N and not sim.revealed[f, s]:
                    voi = 0
                    for offset in range(self.horizon):
                        seg_idx = s + offset
                        if seg_idx >= N:
                            break
                        if not sim.revealed[f, seg_idx]:
                            # VOI based on payable change
                            current_specs = self._lookahead_specs(sim, f)
                            # Simulate revealing this segment
                            true_specs = sim.scen.true_specs[f, seg_idx]
                            # Approximate VOI as payable improvement potential
                            fe = self.belief_fe(sim, f, seg_idx)
                            voi += max(0, self.p.band_lo - fe) * sim.max_dig(f) / (offset + 1)
                    if voi > best_voi:
                        best_voi = voi
                        drill = f
        
        return best_dig, best_assign, best_phi, drill


class AdaptiveBlendingRule(MultiSpecRule):
    """Advanced rule: adapts phi to hardness, manages stockpile draws."""
    
    def __init__(self, p: MultiSpecParams, theta: Optional[np.ndarray] = None, horizon: int = 6):
        super().__init__(p, theta)
        self.horizon = horizon
        self.phi_levels = list(p.phi_levels)
    
    def _estimate_face_hardness(self, sim: MultiSpecSim, f: int) -> float:
        s = sim.seg[f]
        revealed = []
        for offset in range(min(3, self.p.N - s)):
            seg_idx = s + offset
            if sim.revealed[f, seg_idx]:
                revealed.append(sim.scen.true_hardness[f, seg_idx])
        return np.mean(revealed) if revealed else 1.0
    
    def _lookahead_value(self, sim: MultiSpecSim, f: int) -> float:
        s = sim.seg[f]
        if s >= self.p.N:
            return -1.0
        val = 0.0
        for offset in range(self.horizon):
            seg_idx = s + offset
            if seg_idx >= self.p.N:
                break
            believed = self.belief(sim, f, seg_idx)
            fe = believed[0]
            weight = 1.0 / (offset + 1)
            val += (fe * weight if fe >= self.p.band_lo * 0.9 else -0.5 * weight)
        return val
    
    def _optimize_phi_array(self, sim: MultiSpecSim, dig_frac: np.ndarray) -> np.ndarray:
        phi_array = np.zeros(self.p.n_stockpiles)
        total_dig = dig_frac.sum()
        avg_hardness = 1.0
        if total_dig > 0:
            wh = sum(self._estimate_face_hardness(sim, f) * dig_frac[f] * sim.max_dig(f)
                     for f in range(self.p.K) if dig_frac[f] > 0)
            tw = sum(dig_frac[f] * sim.max_dig(f) for f in range(self.p.K) if dig_frac[f] > 0)
            avg_hardness = wh / tw if tw > 0 else 1.0
        
        for sp in range(self.p.n_stockpiles):
            if sim.pile_T[sp] > 1.0:
                fe = sim.pile_specs[sp, 0] / sim.pile_T[sp]
                if fe > self.p.band_hi:
                    base_phi = self.phi_levels[4]
                elif fe > self.p.band_lo:
                    base_phi = self.phi_levels[3]
                elif fe > self.p.band_lo * 0.9:
                    base_phi = self.phi_levels[2]
                else:
                    base_phi = self.phi_levels[1]
                
                if avg_hardness > 1.3:
                    base_phi *= 0.5
                elif avg_hardness > 1.1:
                    base_phi *= 0.75
                elif avg_hardness < 0.9:
                    base_phi *= 1.3
                phi_array[sp] = np.clip(base_phi, 0.0, self.phi_levels[-1])
        return phi_array
    
    def _eval_action(self, sim: MultiSpecSim, dig_frac: np.ndarray, 
                     stockpile_assign: np.ndarray, phi_array: np.ndarray) -> float:
        p = self.p
        in_T = np.zeros(p.n_stockpiles)
        in_specs = np.zeros((p.n_stockpiles, N_SPECS))
        
        for f in range(p.K):
            if dig_frac[f] <= 0:
                continue
            s = sim.seg[f]
            if s >= p.N:
                continue
            max_dig = sim.max_dig(f)
            dig_amt = dig_frac[f] * max_dig
            believed = self.belief(sim, f, s)
            fe = believed[0]
            if fe >= p.band_lo * 0.9:
                sp = stockpile_assign[f]
                in_T[sp] += dig_amt
                in_specs[sp] += dig_amt * believed
        
        total_penalty = 0.0
        for sp in range(p.n_stockpiles):
            Tp = sim.pile_T[sp] + in_T[sp]
            if Tp > 1.0:
                fe_grade = (sim.pile_specs[sp, 0] + in_specs[sp, 0]) / Tp
                dev = max(0.0, p.band_lo - fe_grade) + max(0.0, fe_grade - p.band_hi)
                total_penalty += dev * Tp
        
        total_ore = in_T.sum()
        if total_ore > 0:
            blend_specs = in_specs.sum(axis=0) / total_ore
            fe = blend_specs[0]
            if fe >= p.fe_payable_min:
                payable = min(1.0, (fe - p.fe_payable_min) / (p.fe_payable_max - p.fe_payable_min))
                revenue = p.base_price * fe * payable * total_ore * sim.scen.price[sim.t]
            else:
                revenue = 0
        else:
            revenue = 0
        
        mining_cost = sum(dig_frac[f] * sim.max_dig(f) * sim.mine.c_mine[f, sim.seg[f]]
                          for f in range(p.K) if dig_frac[f] > 0 and sim.seg[f] < p.N)
        proc_cost = p.proc_cost * min(total_ore, phi_array.sum() * sim.pile_T.sum() / p.n_stockpiles)
        return revenue - proc_cost - mining_cost - p.band_penalty * total_penalty
    
    def act(self, sim: MultiSpecSim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        K, N = self.p.K, self.p.N
        best_reward = -np.inf
        best_dig = np.zeros(K)
        best_assign = np.zeros(K, dtype=int)
        best_phi = np.full(self.p.n_stockpiles, self.phi_levels[3])
        
        for phi_idx in [2, 3, 4]:
            base_phi = self.phi_levels[phi_idx]
            dig_frac = np.zeros(K)
            assign = np.zeros(K, dtype=int)
            
            face_scores = np.zeros(K)
            for f in range(K):
                face_scores[f] = self._lookahead_value(sim, f)
            
            order = np.argsort(-face_scores)
            cap = sim.capacity(sim.t)
            remaining = cap
            
            for f in order:
                if remaining <= 0 or face_scores[f] <= -1:
                    break
                max_dig = sim.max_dig(f)
                if max_dig <= 0:
                    continue
                dig_amt = min(max_dig, remaining)
                dig_frac[f] = dig_amt / max_dig
                remaining -= dig_amt
                
                s = sim.seg[f]
                fe = self.belief_fe(sim, f, s)
                if fe >= self.p.band_lo * 0.9:
                    best_sp = 1
                    best_score = -1
                    for sp in range(1, self.p.n_stockpiles):
                        current_fe = sim.pile_specs[sp, 0] / max(sim.pile_T[sp], 1)
                        score = -abs(current_fe - 62.0)
                        if score > best_score:
                            best_score = score
                            best_sp = sp
                    assign[f] = best_sp
                else:
                    assign[f] = 0
            
            phi_array = self._optimize_phi_array(sim, dig_frac)
            phi_array = phi_array * (base_phi / self.phi_levels[3])
            
            r = self._eval_action(sim, dig_frac, assign, phi_array)
            if r > best_reward:
                best_reward = r
                best_dig = dig_frac.copy()
                best_assign = assign.copy()
                best_phi = phi_array
        
        drill = None
        if self.p.drill:
            best_voi = -1
            for f in range(K):
                s = sim.seg[f]
                if s < N and not sim.revealed[f, s]:
                    voi = sum(max(0, self.p.band_lo - self.belief_fe(sim, f, s + o)) * sim.max_dig(f) / (o + 1)
                              for o in range(self.horizon) if s + o < N and not sim.revealed[f, s + o])
                    if voi > best_voi:
                        best_voi = voi
                        drill = f
        
        return best_dig, best_assign, best_phi, drill


class StockpileOptimizingRule(MultiSpecRule):
    """Rule that optimizes stockpile draw fractions per stockpile based on lookahead value.
    This is the strongest baseline - explicitly manages multi-period stockpile draws.
    """
    
    def __init__(self, p: MultiSpecParams, theta: Optional[np.ndarray] = None, horizon: int = 8):
        super().__init__(p, theta)
        self.horizon = horizon
        self.phi_levels = list(p.phi_levels)
    
    def _lookahead_specs(self, sim: MultiSpecSim, f: int) -> np.ndarray:
        s = sim.seg[f]
        if s >= self.p.N:
            return np.zeros(N_SPECS)
        total = np.zeros(N_SPECS)
        weight = 0.0
        for offset in range(self.horizon):
            seg_idx = s + offset
            if seg_idx >= self.p.N:
                break
            b = self.belief(sim, f, seg_idx)
            w = 1.0 / (offset + 1)
            total += b * w
            weight += w
        return total / weight if weight > 0 else np.zeros(N_SPECS)
    
    def _face_value(self, sim: MultiSpecSim, f: int) -> float:
        specs = self._lookahead_specs(sim, f)
        if specs[0] < self.p.band_lo * 0.9:
            return -1.0
        return self._compute_payable(specs)
    
    def _eval_draw(self, sim: MultiSpecSim, phi_array: np.ndarray) -> float:
        p = self.p
        total_draw = 0.0
        total_specs = np.zeros(N_SPECS)
        
        for sp in range(1, p.n_stockpiles):
            if sim.pile_T[sp] > 1.0:
                draw = min(sim.pile_T[sp] * phi_array[sp], p.plant_cap / max(1, p.n_stockpiles - 1))
                total_draw += draw
                total_specs += draw * (sim.pile_specs[sp] / sim.pile_T[sp])
        
        if total_draw > 0:
            blend = total_specs / total_draw
            revenue = self._compute_payable(blend) * total_draw * sim.scen.price[sim.t]
        else:
            revenue = 0
        
        proc_cost = p.proc_cost * total_draw
        return revenue - proc_cost
    
    def _optimize_phi_array(self, sim: MultiSpecSim) -> np.ndarray:
        """Find optimal phi per stockpile by evaluating combinations."""
        best_phi = np.zeros(self.p.n_stockpiles)
        best_val = -np.inf
        
        # Try discrete levels per stockpile
        levels = [self.phi_levels[1], self.phi_levels[2], self.phi_levels[3], self.phi_levels[4]]
        
        # For tractability, optimize each stockpile independently
        for sp in range(1, self.p.n_stockpiles):
            if sim.pile_T[sp] <= 1.0:
                best_phi[sp] = 0.0
                continue
            
            best_sp_phi = self.phi_levels[2]
            best_sp_val = -np.inf
            
            for phi in levels:
                test_phi = best_phi.copy()
                test_phi[sp] = phi
                val = self._eval_draw(sim, test_phi)
                if val > best_sp_val:
                    best_sp_val = val
                    best_sp_phi = phi
            
            best_phi[sp] = best_sp_phi
        
        return best_phi
    
    def _eval_action(self, sim: MultiSpecSim, dig_frac: np.ndarray, 
                     stockpile_assign: np.ndarray, phi_array: np.ndarray) -> float:
        p = self.p
        in_T = np.zeros(p.n_stockpiles)
        in_specs = np.zeros((p.n_stockpiles, N_SPECS))
        
        for f in range(p.K):
            if dig_frac[f] <= 0:
                continue
            s = sim.seg[f]
            if s >= p.N:
                continue
            max_dig = sim.max_dig(f)
            dig_amt = dig_frac[f] * max_dig
            believed = self.belief(sim, f, s)
            fe = believed[0]
            if fe >= p.band_lo * 0.9:
                sp = stockpile_assign[f]
                in_T[sp] += dig_amt
                in_specs[sp] += dig_amt * believed
        
        total_penalty = 0.0
        for sp in range(p.n_stockpiles):
            Tp = sim.pile_T[sp] + in_T[sp]
            if Tp > 1.0:
                fe_grade = (sim.pile_specs[sp, 0] + in_specs[sp, 0]) / Tp
                dev = max(0.0, p.band_lo - fe_grade) + max(0.0, fe_grade - p.band_hi)
                total_penalty += dev * Tp
        
        # Draw revenue
        total_draw = 0.0
        draw_specs = np.zeros(N_SPECS)
        for sp in range(1, p.n_stockpiles):
            if sim.pile_T[sp] > 1.0:
                draw = min(sim.pile_T[sp] * phi_array[sp], p.plant_cap / max(1, p.n_stockpiles - 1))
                total_draw += draw
                draw_specs += draw * (sim.pile_specs[sp] / sim.pile_T[sp])
        
        if total_draw > 0:
            blend = draw_specs / total_draw
            revenue = self._compute_payable(blend) * total_draw * sim.scen.price[sim.t]
        else:
            revenue = 0
        
        mining_cost = sum(dig_frac[f] * sim.max_dig(f) * sim.mine.c_mine[f, sim.seg[f]]
                          for f in range(p.K) if dig_frac[f] > 0 and sim.seg[f] < p.N)
        proc_cost = p.proc_cost * total_draw
        return revenue - proc_cost - mining_cost - p.band_penalty * total_penalty
    
    def act(self, sim: MultiSpecSim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        K, N = self.p.K, self.p.N
        best_reward = -np.inf
        best_dig = np.zeros(K)
        best_assign = np.zeros(K, dtype=int)
        best_phi = np.full(self.p.n_stockpiles, self.phi_levels[3])
        
        # Choose best phi level for digging
        for phi_idx in [2, 3, 4]:
            base_phi = self.phi_levels[phi_idx]
            dig_frac = np.zeros(K)
            assign = np.zeros(K, dtype=int)
            
            face_scores = np.zeros(K)
            for f in range(K):
                face_scores[f] = self._face_value(sim, f)
            
            order = np.argsort(-face_scores)
            cap = sim.capacity(sim.t)
            remaining = cap
            
            for f in order:
                if remaining <= 0 or face_scores[f] <= 0:
                    break
                max_dig = sim.max_dig(f)
                if max_dig <= 0:
                    continue
                dig_amt = min(max_dig, remaining)
                dig_frac[f] = dig_amt / max_dig
                remaining -= dig_amt
                
                s = sim.seg[f]
                fe = self.belief_fe(sim, f, s)
                if fe >= self.p.band_lo * 0.9:
                    best_sp = 1
                    best_score = -1
                    for sp in range(1, self.p.n_stockpiles):
                        current_fe = sim.pile_specs[sp, 0] / max(sim.pile_T[sp], 1)
                        score = -abs(current_fe - 62.0)
                        if score > best_score:
                            best_score = score
                            best_sp = sp
                    assign[f] = best_sp
                else:
                    assign[f] = 0
            
            # Optimize phi array for stockpile draws
            phi_array = self._optimize_phi_array(sim)
            phi_array = phi_array * (base_phi / self.phi_levels[3])
            
            r = self._eval_action(sim, dig_frac, assign, phi_array)
            if r > best_reward:
                best_reward = r
                best_dig = dig_frac.copy()
                best_assign = assign.copy()
                best_phi = phi_array
        
        drill = None
        if self.p.drill:
            best_voi = -1
            for f in range(K):
                s = sim.seg[f]
                if s < N and not sim.revealed[f, s]:
                    voi = sum(max(0, self.p.band_lo - self.belief_fe(sim, f, s + o)) * sim.max_dig(f) / (o + 1)
                              for o in range(self.horizon) if s + o < N and not sim.revealed[f, s + o])
                    if voi > best_voi:
                        best_voi = voi
                        drill = f
        
        return best_dig, best_assign, best_phi, drill


class MILPBlendingRule(MultiSpecRule):
    """MILP-based blending with rolling horizon (placeholder)."""
    
    def __init__(self, p: MultiSpecParams, theta: Optional[np.ndarray] = None, horizon: int = 8):
        super().__init__(p, theta)
        self.horizon = horizon
    
    def act(self, sim: MultiSpecSim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        fallback = MultiSpecOptimizingRule(self.p, self.theta, horizon=self.horizon)
        return fallback.act(sim)


def theta_from_unit(unit: np.ndarray, rule_type: str = "simple") -> np.ndarray:
    if rule_type == "simple":
        return np.array([0.1 + 0.8 * unit[0], 59.0 + 5.0 * unit[1], 0.05 + 0.2 * unit[2]])
    elif rule_type in ("greedy", "lookahead", "adaptive", "multispec_opt", "milp", "stockpile_opt"):
        return unit
    return unit


def run_episode(rule: MultiSpecRule, sim: MultiSpecSim, verbose: bool = False) -> float:
    sim.reset()
    total_profit = 0.0
    while True:
        dig_frac, stockpile_assign, phi_level, drill = rule.act(sim)
        reward, terminal = sim.step(dig_frac, stockpile_assign, phi_level, drill)
        total_profit += reward
        if terminal:
            break
    return total_profit
