"""CMA-ES tuning of StockpileOptimizingRule on Moderate 3."""
import numpy as np
import sys
sys.path.insert(0, 'src')

from minerl.multispec_config import MultiSpecParams, multispec_high_uncertainty
from minerl.multispec import make_multispec_mine_and_scenario, MultiSpecSim
from minerl.multispec_rules import StockpileOptimizingRule, run_episode


def create_moderate3_params():
    base = multispec_high_uncertainty().to_dict()
    test = dict(
        base_price=110.0, proc_cost=3.0,
        band_lo=50.0, band_hi=70.0, band_penalty=5.0,
        sio2_threshold=8.0, sio2_penalty=1.5,
        al2o3_threshold=3.5, al2o3_penalty=1.5,
        p_threshold=0.12, p_penalty=5.0,
        grade_sigma=0.12, hardness_sigma=0.25,
        fe_payable_min=48.0, fe_payable_max=72.0,
    )
    base.update(test)
    base.pop('spec_sigmas', None)
    base.pop('spec_corr', None)
    if 'phi_levels' in base:
        base['phi_levels'] = tuple(base['phi_levels'])
    if 'stockpile_caps' in base:
        base['stockpile_caps'] = tuple(base['stockpile_caps'])
    return MultiSpecParams(**base)


class TunableSOR(StockpileOptimizingRule):
    """SOR with 5 tunable knobs."""
    def __init__(self, p, theta):
        super().__init__(p)
        # theta in [0,1]^5 mapped to:
        # theta[0]: horizon multiplier (1-20)
        # theta[1]: target Fe for assignment (55-70)
        # theta[2]: phi scale multiplier (0.5-2.0)
        # theta[3]: band margin for face scoring (0-0.5)
        # theta[4]: blend aggressiveness (0-1)
        self.theta = np.clip(theta, 0, 1)
        self.horizon = max(1, int(self.theta[0] * 20))
        self.target_fe = 55 + self.theta[1] * 15  # 55-70
        self.phi_scale = 0.5 + self.theta[2] * 1.5  # 0.5-2.0
        self.band_margin = self.theta[3] * 0.5  # 0-0.5
        self.blend_agg = self.theta[4]  # 0-1

    def _face_value(self, sim, f):
        s = sim.seg[f]
        if s >= self.p.N:
            return -1e9
        est_fe = sim.mine.est_specs[f, s, 0]
        margin = self.p.band_lo * (1 - self.band_margin)
        if est_fe < margin:
            return -1e9
        return est_fe

    def act(self, sim):
        # Override stockpile assignment to use tunable target_fe
        dig_frac, _, phi, drill = super().act(sim)

        # Reassign faces to stockpiles targeting self.target_fe
        assign = np.zeros(self.p.K, dtype=int)
        for f in range(self.p.K):
            if sim.seg[f] >= self.p.N:
                assign[f] = 0
                continue

            best_sp = 1
            best_score = -1e9
            for sp in range(1, self.p.n_stockpiles):
                current_fe = sim.pile_specs[sp, 0] / max(sim.pile_T[sp], 1)
                # Score based on how well this stockpile's Fe complements face Fe
                face_fe = sim.mine.est_specs[f, sim.seg[f], 0]
                blended_fe = (current_fe * sim.pile_T[sp] + face_fe * 1000) / (sim.pile_T[sp] + 1000)
                score = -abs(blended_fe - self.target_fe)
                if score > best_score:
                    best_score = score
                    best_sp = sp
            assign[f] = best_sp

        # Scale phi by phi_scale
        phi = np.clip(phi * self.phi_scale, 0, 1)
        phi[0] = 0.0

        return dig_frac, assign, phi, drill


class FixedReclaimOffsets(StockpileOptimizingRule):
    """Fixed offsets on the same per-pile reclaim controls exposed to PPO."""

    def __init__(self, p, offsets):
        super().__init__(p)
        self.offsets = np.asarray(offsets, dtype=float)
        if self.offsets.shape != (p.n_stockpiles - 1,):
            raise ValueError("Provide one offset per blending stockpile")

    def act(self, sim):
        dig, assignment, phi, drill = super().act(sim)
        reclaim = np.zeros(self.p.n_stockpiles)
        reclaim[1:] = np.clip(phi[1:] + self.offsets, 0.0, 1.0)
        return dig, assignment, reclaim, drill


def tune_reclaim_offsets(p, evaluate, seed, record_generation, scale=0.2):
    """Tune on 12,000 episodes and select generation winners on validation."""
    import cma

    mine_order = np.random.default_rng(seed).permutation(100)
    limit = float(np.nextafter(np.float32(scale), np.float32(0)))
    strategy = cma.CMAEvolutionStrategy(
        np.zeros(p.n_stockpiles - 1), scale / 3,
        {"bounds": [-limit, limit], "popsize": 12, "seed": seed, "verbose": -9},
    )
    best_offsets = None
    best_score = -np.inf
    for generation in range(100):
        start = generation % 10 * 10
        seeds = mine_order[start:start + 10].tolist()
        candidates = strategy.ask()
        profits = evaluate(candidates, seeds)
        scores = -profits.mean(axis=1)
        strategy.tell(candidates, scores.tolist())
        winner = int(np.argmin(scores))
        offsets = candidates[winner]
        validation = evaluate([offsets], list(range(100, 140)))[0]
        if validation.mean() > best_score:
            best_score = validation.mean()
            best_offsets = offsets.copy()
        record_generation(generation, seeds, candidates, profits, winner, validation)
    return best_offsets


def evaluate_theta(theta, p, seeds, n_seeds=None):
    if n_seeds is None:
        n_seeds = len(seeds)
    rule = TunableSOR(p, theta)
    profits = []
    for seed in seeds[:n_seeds]:
        mine, scen = make_multispec_mine_and_scenario(seed, p)
        sim = MultiSpecSim(mine, scen, p)
        profits.append(run_episode(rule, sim))
    return np.mean(profits)


def main():
    import cma

    p = create_moderate3_params()

    train_seeds = list(range(0, 100))
    val_seeds = list(range(100, 140))
    test_seeds = list(range(200, 240))

    print(f"Train: {len(train_seeds)} seeds, Val: {len(val_seeds)}, Test: {len(test_seeds)}")

    def objective(x):
        return -evaluate_theta(x, p, train_seeds, n_seeds=30)  # Negative for minimization

    # Initial guess: moderate values
    x0 = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    sigma0 = 0.3

    print("Starting CMA-ES...")
    es = cma.CMAEvolutionStrategy(x0, sigma0, {
        'bounds': [0, 1],
        'maxiter': 50,
        'popsize': 12,
        'verbose': -9,
    })

    best_val = -np.inf
    best_theta = None
    gen = 0

    while not es.stop() and gen < 50:
        solutions = es.ask()
        fitnesses = [objective(x) for x in solutions]
        es.tell(solutions, fitnesses)

        # Evaluate best on validation
        best_idx = np.argmin(fitnesses)
        val_profit = evaluate_theta(solutions[best_idx], p, val_seeds)

        if val_profit > best_val:
            best_val = val_profit
            best_theta = solutions[best_idx].copy()

        if gen % 5 == 0:
            print(f"Gen {gen}: train_best={-fitnesses[best_idx]:,.0f}, val_best={val_profit:,.0f}, best_overall={best_val:,.0f}")

        gen += 1

    print(f"\nBest theta: {best_theta}")
    print(f"Best val profit: {best_val:,.0f}")

    # Test on test seeds
    test_profit = evaluate_theta(best_theta, p, test_seeds)
    print(f"Test profit: {test_profit:,.0f}")

    # Bootstrap CI vs idle
    rule = TunableSOR(p, best_theta)
    profits = []
    for seed in test_seeds:
        mine, scen = make_multispec_mine_and_scenario(seed, p)
        sim = MultiSpecSim(mine, scen, p)
        profits.append(run_episode(rule, sim))
    profits = np.array(profits)

    n_boot = 5000
    boot_means = [np.mean(np.random.choice(profits, len(profits), replace=True)) for _ in range(n_boot)]
    ci = np.percentile(boot_means, [2.5, 97.5])
    print(f"Test mean: {np.mean(profits):,.0f}")
    print(f"95% CI vs Idle: [{ci[0]:,.0f}, {ci[1]:,.0f}] Significant: {ci[0] > 0}")

    # Save best theta
    np.save('best_theta_moderate3.npy', best_theta)
    print("Saved best_theta_moderate3.npy")


if __name__ == "__main__":
    main()