"""The shared simulator. Environment, baselines, MILP replay and tests all call this.

Order inside one shift:
 1. dig: each face works the first unfinished segment, at most face_cap tonnes,
    all faces together at most the capacity left by breakdowns and rain,
    ore inflow at most the free room in the pile
 2. ore (routed on the estimated grade) joins the pile with its TRUE grade; waste is dumped
 3. the pile grade is checked against the plant band, deviation is penalised
 4. the plant reclaims a fixed share of the (perfectly mixed) pile; revenue and costs are booked
"""
import numpy as np

from .config import MineParams
from .mine import Mine
from .scenario import Scenario

SEG_DONE_TOL = 0.5  # tonnes; a segment counts as finished when this little is left


class MineSim:
    def __init__(self, mine: Mine, scen: Scenario, p: MineParams):
        self.mine, self.scen, self.p = mine, scen, p
        self.reset()

    def reset(self):
        p = self.p
        self.t = 0
        self.pile_T = 0.0
        self.pile_M = 0.0
        self.pile_H = 0.0                    # hardness-tonnes in the pile
        self.pile_face = np.zeros(p.K)       # tonnes in the pile by face of origin
        self.last_ratio = 1.0                # plant capacity ratio seen last shift (1 / pile hardness)
        self.last_rec = 1.0                  # recovery multiplier realised last shift
        self.hist = []                       # last p.history shifts of plant feedback (ran, grade, util, noisy recovery)
        self.ore = self.mine.is_ore.copy()   # routing flag, updated when a segment's true grade is revealed
        self.revealed = np.zeros((p.K, p.N), dtype=bool)
        self.rev_log = [dict() for _ in range(p.K)]   # segment -> log(true / estimated grade) once revealed
        self.drill_total = 0.0
        if p.info_oracle:
            self.revealed[:] = True
            self.ore = self.scen.true_grade >= p.cutoff
        self.seg = np.zeros(p.K, dtype=int)
        self.dug = np.zeros(p.K)
        self.profit = 0.0
        self.bias_obs = [[] for _ in range(p.K)]
        self._counted = np.full(p.K, -1)
        self.log = []

    # ---- helpers -------------------------------------------------------------------
    @property
    def price(self):
        return self.scen.price

    def capacity(self, t=None):
        t = self.t if t is None else t
        return self.p.haul_cap * self.scen.avail[t] * self.scen.rain_factor[t]

    def remaining(self, f):
        s = self.seg[f]
        return 0.0 if s >= self.p.N else self.mine.tonn[f, s] - self.dug[f]

    def max_dig(self, f):
        return min(self.p.face_cap, self.remaining(f))

    def bias(self, f):
        """Mean log(true/estimated) of segments already dug in this face (0 if none)."""
        return float(np.mean(self.bias_obs[f])) if self.bias_obs[f] else 0.0

    def feasible_level(self, T_after_dig, level, cap=None):
        phis = self.p.phi_levels
        cap = self.p.plant_cap if cap is None else cap
        k = int(level)
        while k > 0 and phis[k] * T_after_dig > cap + 1e-9:
            k -= 1
        return k

    # ---- one shift -----------------------------------------------------------------
    def _reveal(self, f, s):
        """True grade of segment (f, s) becomes known: route on it from now on and remember the bias."""
        p, m, sc = self.p, self.mine, self.scen
        self.revealed[f, s] = True
        self.ore[f, s] = sc.true_grade[f, s] >= p.cutoff
        if m.est_grade[f, s] > 0.1:
            self.rev_log[f][s] = float(np.log(max(sc.true_grade[f, s], 1e-6) / m.est_grade[f, s]))

    def step(self, dig_frac, phi_level, drill=None):
        p, m, sc, t = self.p, self.mine, self.scen, self.t
        K = p.K
        seg_before = self.seg.copy()
        drill_cost = 0.0
        if p.drill and drill is not None and 0 <= int(drill) < K:
            f0 = int(drill)
            cand = [s for s in range(self.seg[f0], p.N) if not self.revealed[f0, s]]
            if cand:
                self._reveal(f0, cand[0])
                drill_cost = p.drill_cost
                self.drill_total += drill_cost
        d = np.zeros(K)
        for f in range(K):
            d[f] = float(np.clip(dig_frac[f], 0.0, 1.0)) * self.max_dig(f)
        cap = self.capacity(t)
        if d.sum() > cap:
            d *= cap / d.sum()
        ore = np.array([self.seg[f] < p.N and self.ore[f, self.seg[f]] for f in range(K)])
        inflow = d[ore].sum()
        room = max(p.pile_cap - self.pile_T, 0.0)
        if inflow > room:
            d[ore] *= room / inflow

        in_T = in_M = in_H = mining_cost = 0.0
        in_face = np.zeros(p.K)
        for f in range(K):
            if d[f] <= 0:
                continue
            s = self.seg[f]
            g_true = sc.true_grade[f, s]
            mining_cost += d[f] * m.c_mine[f, s]
            if m.est_grade[f, s] > 0.1 and self._counted[f] != s:
                self.bias_obs[f].append(float(np.log(max(g_true, 1e-6) / m.est_grade[f, s])))
                self._counted[f] = s
            if (p.drill or p.info_oracle) and not self.revealed[f, s]:
                self._reveal(f, s)      # digging shows the true grade; later digs of this segment route on it
            if ore[f]:
                in_T += d[f]
                in_M += d[f] * g_true
                in_H += d[f] * sc.true_hardness[f, s]
                in_face[f] += d[f]
            self.dug[f] += d[f]
            if m.tonn[f, s] - self.dug[f] <= SEG_DONE_TOL:
                self.seg[f] += 1
                self.dug[f] = 0.0

        Tp, Mp = self.pile_T + in_T, self.pile_M + in_M
        dev = max(0.0, p.band_lo * Tp - Mp) + max(0.0, Mp - p.band_hi * Tp)
        penalty = p.band_penalty * dev

        Hp = self.pile_H + in_H
        face_p = self.pile_face + in_face
        h_pile = Hp / Tp if Tp > 1.0 else 1.0
        cap_eff = p.plant_cap
        if p.hardness_sigma > 0:
            cap_eff = min(1.25 * p.plant_cap, p.plant_cap / max(h_pile, 0.5))
        k = self.feasible_level(Tp, phi_level, cap=cap_eff)
        phi = p.phi_levels[k]
        out_T, out_M = phi * Tp, phi * Mp
        g_feed = Mp / Tp if Tp > 1.0 else 0.0
        util = out_T / cap_eff if cap_eff > 0 else 0.0
        if p.plant_unknown:
            g_mid, g_scale, upen = sc.plant
        else:
            g_mid, g_scale, upen = 1.1, 0.25, p.util_penalty
        rec_curve = p.recovery(g_feed, g_mid, g_scale)
        rec = rec_curve * (1.0 - upen * max(0.0, util - 0.8))
        revenue = p.rev_per_gt * sc.price[t] * out_M * rec
        proc = p.proc_cost * out_T
        self.pile_T, self.pile_M = Tp - out_T, Mp - out_M
        self.pile_H, self.pile_face = Hp * (1 - phi), face_p * (1 - phi)
        self.last_ratio = cap_eff / p.plant_cap
        if p.plant_unknown:
            ran = out_T > 0
            rec_obs = rec * (1.0 + p.fb_noise * sc.fb_noise_draws[t]) if ran else 0.0
            self.hist = (self.hist + [(1.0 if ran else 0.0, g_feed if ran else 0.0, util if ran else 0.0, rec_obs)])[-p.history:]
            if ran:
                self.last_rec = rec_obs
        else:
            self.last_rec = rec

        reward = revenue - proc - mining_cost - penalty - drill_cost
        terminal = t == p.T - 1
        if terminal:
            reward += p.salvage_factor * (p.planner_rev * sc.price[t] * self.pile_M
                                          - p.proc_cost * self.pile_T)
        self.profit += reward
        self.log.append(dict(t=t, dug=d.copy(), in_T=in_T, in_M=in_M, out_T=out_T, out_M=out_M,
                             pile_T=self.pile_T, pile_M=self.pile_M, dev=dev, penalty=penalty,
                             revenue=revenue, proc=proc, mining=mining_cost, reward=reward,
                             level=k, cap=cap, drill=drill_cost,
                             rec=rec, rec_curve=rec_curve, cap_eff=cap_eff, g_feed=g_feed, util=util,
                             seg0=seg_before, ore=ore.copy(), price=float(sc.price[t])))
        self.t += 1
        return reward, terminal
