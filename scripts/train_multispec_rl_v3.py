"""RL training on calibrated scenario (Moderate 3)."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, 'src')

from minerl.multispec_config import MultiSpecParams, multispec_high_uncertainty
from minerl.multispec import make_multispec_mine_and_scenario, MultiSpecSim
from minerl.rl_multispec import MultiSpecRLAgent, MultiSpecRLConfig, run_rl_episode

def create_moderate3_params():
    """Create Moderate 3 calibrated parameters."""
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


def evaluate_agent(agent, p, seeds, name="Agent", deterministic=True):
    """Evaluate agent on given seeds."""
    profits = []
    for seed in seeds:
        mine, scen = make_multispec_mine_and_scenario(seed, p)
        sim = MultiSpecSim(mine, scen, p)
        profit = run_rl_episode(agent, sim, deterministic=deterministic, train=False)
        profits.append(profit)
    return np.array(profits)


def train_qualified_reclaim(p, scenario_factory, offsets, output, scenario_id, training_seed):
    """Fit three reclaim policies after the caller has qualified the baseline."""
    import torch

    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    validation_seeds = range(100, 140)
    episodes_per_update = 16
    updates = (1_000_000 + p.T * episodes_per_update - 1) // (p.T * episodes_per_update)

    torch.manual_seed(training_seed)
    rng = np.random.default_rng(training_seed)
    agent = MultiSpecRLAgent(
        p,
        MultiSpecRLConfig(
            episodes_per_update=episodes_per_update,
            reward_scale=100_000.0,
            initial_log_std=-2.0,
            start_at_baseline=True,
            bounded_exploration=True,
            residual_scale=0.2,
        ),
    )
    agent.initialize_reclaim_offsets(offsets)
    best = -np.inf
    checkpoint = output / f"{scenario_id}_ppo_seed_{training_seed}.pt"
    metrics = output / f"{scenario_id}_ppo_seed_{training_seed}.jsonl"
    for update in range(updates + 1):
        if update % 10 == 0 or update == updates:
            scores = []
            for seed in validation_seeds:
                mine, scenario = scenario_factory(seed, p)
                sim = MultiSpecSim(mine, scenario, p)
                scores.append(run_rl_episode(agent, sim, deterministic=True, train=False))
            mean = float(np.mean(scores))
            print(f"Seed {training_seed}, update {update}, validation profit {mean:,.0f}", flush=True)
            import json
            with metrics.open("a") as log:
                log.write(json.dumps({"scenario": scenario_id, "training_seed": training_seed,
                                      "update": update, "validation_profits": scores}) + "\n")
            if mean > best:
                best = mean
                agent.save(str(checkpoint))
        if update == updates:
            break
        progress = update / max(1, updates - 1)
        agent.config.entropy_coef = 0.01 * (1.0 - progress)
        for seed in rng.choice(100, size=episodes_per_update, replace=False):
            mine, scenario = scenario_factory(int(seed), p)
            sim = MultiSpecSim(mine, scenario, p)
            run_rl_episode(agent, sim, train=True)
    return checkpoint


if __name__ == "__main__":
    from moderate3_tail_experiment import main

    main()
