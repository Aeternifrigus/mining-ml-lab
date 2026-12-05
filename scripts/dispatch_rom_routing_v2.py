"""Run the final exploratory Dispatch routing study."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from os import cpu_count
from statistics import mean

import numpy as np

from dispatch_rom_confirm import CONDITIONS, SIZES, ROOT, compare, task as archived_task
from evaluate_dispatch_v3_validation import atomic_json, selected_parameters
from minerl.dispatch_rom_confirm import ForecastRule, MatchedPolicy, make_controller
from minerl.dispatch_rom_control import ROMControlSim
from minerl.dispatch_rom_routing_v2 import RoutingPlanner
from minerl.dispatch_v3 import DispatchV3World
from tune_dispatch_v3 import make_policy


OUT = ROOT / "results" / "dispatch_rom_routing_v2"
ARCHIVE = ROOT / "results" / "dispatch_rom_confirm"
GRID = {"weighted": [()], "rule": list(product((10, 30), (5, 15))),
        "planner": [(20,), (30,), (40,), (50,)]}


class AccountingSim(ROMControlSim):
    def __init__(self, world, stress):
        super().__init__(world, stress)
        self.grade_premium = self.blend_penalty = self.haul_cost = 0.0
        self.routing_calls = self.eta_at_or_beyond_horizon = 0

    def _plant_step(self):
        buffer, iron = self.buffer.copy(), self.iron.copy()
        super()._plant_step()
        for plant in range(2):
            if buffer[plant] > 0:
                tonnes = min(buffer[plant], self.world.plant_rate[plant])
                grade = iron[plant] / buffer[plant]
                low, high = self._band(plant)
                self.grade_premium += tonnes * 1.5 * (grade - 60)
                self.blend_penalty += tonnes * 12 * max(0.0, low - grade, grade - high)

    def _finish_load(self, index, policy):
        profit, mined = self.profit, self.mined
        planner = policy.routing
        if hasattr(planner, "horizon"):
            self.routing_calls += 1
            face = self.trucks[index].face
            self.eta_at_or_beyond_horizon += sum(
                self.world.nominal_route(index, face, plant, loaded=True) + 2 >= planner.horizon
                for plant in range(2)
            )
        super()._finish_load(index, policy)
        self.haul_cost += profit - self.profit - 40 * (self.mined - mined)

    def metrics(self):
        row = super().metrics()
        row.update(grade_premium=float(self.grade_premium), blend_penalty=float(self.blend_penalty),
                   haul_cost=float(self.haul_cost), mining_cost=float(40 * self.mined),
                   eta_at_or_beyond_horizon=int(self.eta_at_or_beyond_horizon),
                   diagnostic_routing_calls=self.routing_calls)
        profit = (75 * row["processed_tonnes"] + row["grade_premium"] - row["blend_penalty"]
                  - row["haul_cost"] - row["mining_cost"] - row["rom_rehandle_cost"])
        assert abs(profit - row["profit"]) < 1e-4
        return row


def controller(weighted, name, setting):
    routing = weighted
    if name == "rule":
        reserve, lookahead = setting
        routing = ForecastRule(weighted, reserve, 5, lookahead)
    elif name == "planner":
        routing = RoutingPlanner(weighted, setting[0], 30)
    return MatchedPolicy(weighted, routing, weighted)


def outcome(sim, policy, name, setting, stress):
    row = sim.run(policy)
    for action, times in policy.latencies.items():
        row[action + "_calls"] = len(times)
        row[action + "_ns"] = sum(times)
        row[action + "_p95_ns"] = float(np.percentile(times, 95)) if times else None
    return dict(row, policy=name, setting=setting, stress=stress)


def episode(args):
    name, size, stress, seed, setting, params = args
    weighted = make_policy("weighted", params[str(size)])
    policy = controller(weighted, name, setting)
    return outcome(AccountingSim(DispatchV3World(seed, size), stress), policy, name, setting, stress)


def diagnose_episode(args):
    name, size, stress, seed, planner_config, rule_config, best, params = args
    policy = make_controller(make_policy("weighted", params), name, planner_config, rule_config, best)
    return outcome(AccountingSim(DispatchV3World(seed, size), stress), policy, name, planner_config, stress)


def stage(pool, worker, name, tasks, fingerprint):
    path = OUT / (name + "_checkpoint.jsonl")
    rows = []
    if path.exists():
        with path.open() as stream:
            assert json.loads(stream.readline()) == fingerprint
            rows = [json.loads(line) for line in stream]
    with path.open("a", buffering=1) as stream:
        if stream.tell() == 0:
            stream.write(json.dumps(fingerprint) + "\n")
        for row in pool.map(worker, tasks[len(rows):]):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 40 == 0 or len(rows) == len(tasks):
                print(name, len(rows), "/", len(tasks), flush=True)
    return rows


def differences(rows, size, stress, policy, reference):
    def group(name):
        return {r["seed"]: r["profit"] for r in rows if r["policy"] == name
                and r["shovels"] == size and r["stress"] == stress}

    left, right = group(policy), group(reference)
    assert left.keys() == right.keys() and left
    return [dict(seed=seed, planner=left[seed], reference=right[seed], delta=left[seed] - right[seed])
            for seed in sorted(right)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params = {str(size): selected_parameters(size, "weighted")[0] for size in SIZES}
    files = ("docs/experiments/PREREGISTRATION_ROM_ROUTING_V2.md", "scripts/dispatch_rom_routing_v2.py",
             "src/minerl/dispatch_rom_routing_v2.py", "src/minerl/dispatch_rom_confirm.py",
             "src/minerl/dispatch_rom_control.py", "src/minerl/dispatch_v3.py",
             "scripts/dispatch_rom_confirm.py", "scripts/tune_dispatch_v3.py",
             "results/dispatch_rom_confirm/confirmation.json", "results/dispatch_rom_confirm/selected.json")
    config = dict(weighted=params, files={path: sha256((ROOT / path).read_bytes()).hexdigest()
                                         for path in files})
    atomic_json(OUT / "config.json", config)
    fingerprint = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    archive = json.loads((ARCHIVE / "confirmation.json").read_text())
    old = json.loads((ARCHIVE / "selected.json").read_text())["8"]
    with ProcessPoolExecutor(max_workers=min(8, cpu_count() or 1)) as pool:
        replay = stage(pool, diagnose_episode, "diagnosis", [
            archived_task(name, 8, stress, seed, params, old["planner"], old["rule"], old["best"])
            for name, stress, seed in product(("weighted", "planner", "routing_only"),
                                              CONDITIONS, range(6600, 6640))
        ], fingerprint)
        prior = {(r["policy"], r["stress"], r["seed"]): r for r in archive["rows"] if r["shovels"] == 8}
        assert all(r["profit"] == prior[r["policy"], r["stress"], r["seed"]]["profit"] for r in replay)
        atomic_json(OUT / "diagnosis.json", dict(parity=True, archive_selection=old, rows=replay))
        tuning = stage(pool, episode, "tuning", [
            (name, size, stress, seed, setting, params)
            for size, name in product(SIZES, GRID) for setting in GRID[name]
            for stress, seed in product(CONDITIONS, range(6900, 6906))
        ], fingerprint)
        picks = {}
        for size in SIZES:
            def score(name, setting):
                return mean(r["profit"] for r in tuning if r["shovels"] == size
                            and r["policy"] == name and tuple(r["setting"]) == setting)

            chosen = {name: max(GRID[name], key=lambda s: score(name, s)) for name in GRID}
            scores = {name: score(name, setting) for name, setting in chosen.items()}
            picks[str(size)] = dict(settings=chosen, scores=scores,
                                    best=max(("weighted", "rule"), key=scores.get))
        atomic_json(OUT / "selected.json", picks)
        rows = stage(pool, episode, "gate", [
            (name, size, stress, seed, picks[str(size)]["settings"][name], params)
            for name, size, stress, seed in product(GRID, SIZES, CONDITIONS, range(7000, 7060))
        ], fingerprint)
    cells = []
    for size, stress in product(SIZES, CONDITIONS):
        best = picks[str(size)]["best"]
        paired = differences(rows, size, stress, "planner", best)
        result = compare(rows, stress, {size: ("planner", best)}, (size,), relative=True)
        relative = result.get("relative", {})
        checks = {"positive_reference": not result["nonpositive"]}
        for key in ("mean", "median"):
            checks[key + "_over_3pct"] = key in relative and relative[key] > .03
            checks[key + "_lower_above_zero"] = key + "_ci" in relative and relative[key + "_ci"][0] > 0
        cells.append(dict(size=size, stress=stress, reference=best, checks=checks,
                          passed=all(checks.values()), loss_share=mean(r["delta"] < 0 for r in paired),
                          worst=sorted(paired, key=lambda r: (r["delta"], r["seed"]))[:5], **result))
    passing = [size for size in SIZES if all(c["passed"] for c in cells if c["size"] == size)]
    atomic_json(OUT / "gate.json", dict(passing=passing, cells=cells, rows=rows))
    print("Passing sizes", passing, flush=True)


if __name__ == "__main__":
    main()
