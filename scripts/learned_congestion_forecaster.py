"""Train and evaluate the supervised public-state congestion forecaster."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from statistics import mean
import subprocess
import gc

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_dispatch_v3_validation import atomic_json, selected_parameters
from minerl.dispatch_rom_confirm import ForecastRule, MatchedPolicy, PublicROMState
from minerl.dispatch_rom_control import ROMControlSim
from minerl.dispatch_rom_routing_v2 import RoutingPlanner
from minerl.dispatch_v3 import DispatchV3World, STEPS
from tune_dispatch_v3 import make_policy


OUT = ROOT / "results" / "learned_congestion_forecaster"
SIZES = (4, 6, 8)
CONDITIONS = (False, True)
HORIZONS = (5, 10, 15, 20)
TUNE_SEEDS = range(12000, 12200)
VALIDATION_SEEDS = range(12200, 12320)
FINAL_SEEDS = range(12400, 12520)
BOOTSTRAPS = 20000
BOOTSTRAP_SEED = 20261204
MAX_SHOVELS = 8
MAX_LANES = 4
QUEUE_OUTPUTS = MAX_SHOVELS * len(HORIZONS)
ROUTE_OUTPUTS = MAX_SHOVELS * MAX_LANES * len(HORIZONS)
OUTPUTS = QUEUE_OUTPUTS + ROUTE_OUTPUTS
MODEL_CACHE = {}


def frozen_inputs():
    selected = json.loads((ROOT / "results/dispatch_rom_routing_v2/selected.json").read_text())
    params = {str(size): selected_parameters(size, "weighted")[0] for size in SIZES}
    return params, selected


def feature_size():
    return 5 + 2 * 5 + MAX_SHOVELS * 10 + MAX_SHOVELS * MAX_LANES * 6


def public_features(sim, size, stress):
    """Fixed-width vector made only from current public state and published parameters."""
    world = sim.world
    x = [sim.minute / STEPS, size / MAX_SHOVELS, float(stress),
         len(sim.trucks) / 100, float(np.mean(world.truck_speed))]
    for plant in range(2):
        yard = sim.yard(plant)
        low, high = sim._band(plant)
        x.extend((yard["buffer"] / max(1.0, yard["capacity"]),
                  yard["rom"] / max(1.0, yard["rom_capacity"]),
                  yard["rate"] / 300,
                  yard["direct_committed"] / max(1.0, yard["capacity"]),
                  yard["rom_committed"] / max(1.0, yard["rom_capacity"])))
    face_queued = [0] * MAX_SHOVELS
    face_incoming = [0] * MAX_SHOVELS
    face_commitments = [0] * MAX_SHOVELS
    route_groups = {(face, lane): [] for face in range(size) for lane in range(MAX_LANES)}
    for truck in sim.trucks:
        face = int(truck.face)
        if face not in range(size):
            continue
        if truck.phase == "queue_load":
            face_queued[face] += 1
        if truck.phase == "to_face":
            face_incoming[face] += 1
        if truck.phase in ("to_face", "queue_load", "loading"):
            face_commitments[face] += 1
        lane = int(truck.destination)
        if lane in range(MAX_LANES) and truck.phase in ("to_dest", "queue_dump", "dumping"):
            route_groups[face, lane].append(truck)
    for face in range(MAX_SHOVELS):
        if face >= size:
            x.extend([0.0] * 10)
            continue
        shovel = sim.shovels[face]
        loading = sim.trucks[shovel.truck] if shovel.truck >= 0 else None
        x.extend((world.load_time[face] / 5,
                  world.shovel_rate[face],
                  float(shovel.down > 0),
                  float(loading is not None),
                  (0.0 if loading is None else loading.left) / 20,
                  face_queued[face] / 10,
                  face_incoming[face] / 10,
                  face_commitments[face] / 12,
                  float(sim.closed(face)),
                  (world.face_grade[face] - 60) / 10))
    speeds = np.asarray(world.truck_speed)
    median_truck = int(np.argsort(speeds)[len(speeds) // 2])
    for face in range(MAX_SHOVELS):
        for lane in range(MAX_LANES):
            if face >= size:
                x.extend([0.0] * 6)
                continue
            plant = lane % 2
            group = route_groups[face, lane]
            to_dest = [t for t in group if t.phase == "to_dest"]
            queued = [t for t in group if t.phase == "queue_dump"]
            dumping = [t for t in group if t.phase == "dumping"]
            history = sim.public_trip_history[(face, lane)]
            route = world.nominal_route(median_truck, face, plant, loaded=True)
            x.extend((route / 30,
                      len(to_dest) / 10,
                      len(queued) / 10,
                      len(dumping) / 10,
                      (float(np.mean([t.left for t in group])) if group else 0.0) / 20,
                      (float(np.mean(history[-5:])) if history else route + 2) / 30))
    values = np.asarray(x, dtype=np.float32)
    if values.shape != (feature_size(),):
        raise ValueError(f"public feature width mismatch: {values.shape} != {feature_size()}")
    return values


def deterministic_projection(sim, size):
    """The public queue-count and nominal-route projection used as the error baseline."""
    world = sim.world
    queue = np.full(MAX_SHOVELS, 25.0, dtype=np.float32)
    route = np.full((MAX_SHOVELS, MAX_LANES), 25.0, dtype=np.float32)
    queued_by_face = [0] * size
    route_groups = {(face, lane): [] for face in range(size) for lane in range(MAX_LANES)}
    for truck in sim.trucks:
        face, lane = int(truck.face), int(truck.destination)
        if face in range(size) and truck.phase == "queue_load":
            queued_by_face[face] += 1
        if face in range(size) and lane in range(MAX_LANES) and truck.phase in (
                "to_dest", "queue_dump", "dumping"):
            route_groups[face, lane].append(truck)
    for face in range(size):
        shovel = sim.shovels[face]
        active = sim.trucks[shovel.truck].left if shovel.truck >= 0 else 0.0
        waiting = queued_by_face[face]
        queue[face] = max(0.0, active + waiting * world.load_time[face] / world.shovel_rate[face])
        for lane in range(MAX_LANES):
            plant = lane % 2
            speed = float(np.median(world.truck_speed))
            nominal = float(world.loaded_route[face, plant] / speed + 2.0)
            group = route_groups[face, lane]
            if group:
                estimates = []
                for truck in group:
                    if truck.phase == "to_dest":
                        estimates.append(max(0.0, truck.left) + 2)
                    elif truck.phase == "dumping":
                        estimates.append(max(0.0, truck.left))
                    else:
                        estimates.append(2.0)
                nominal = min(estimates)
            route[face, lane] = nominal
    baseline = np.zeros(OUTPUTS, dtype=np.float32)
    offset = 0
    for horizon in HORIZONS:
        cap = horizon + 5.0
        baseline[offset:offset + MAX_SHOVELS] = np.minimum(queue, cap)
        offset += MAX_SHOVELS
    for horizon in HORIZONS:
        cap = horizon + 5.0
        baseline[offset:offset + MAX_SHOVELS * MAX_LANES] = np.minimum(route.reshape(-1), cap)
        offset += MAX_SHOVELS * MAX_LANES
    return baseline


def labels_for_snapshots(times, load_events, route_events, size):
    load_by_face = {face: np.asarray(sorted(t for t, f in load_events if f == face), dtype=np.float32)
                    for face in range(size)}
    route_by_key = {(face, lane): np.asarray(
        sorted(t for t, f, l in route_events if f == face and l == lane), dtype=np.float32)
        for face in range(size) for lane in range(MAX_LANES)}
    y = np.zeros((len(times), OUTPUTS), dtype=np.float32)
    for row, now in enumerate(times):
        delays = np.full(MAX_SHOVELS, 25.0, dtype=np.float32)
        for face, events in load_by_face.items():
            idx = np.searchsorted(events, now - 1e-7, side="left")
            if idx < len(events):
                delays[face] = max(0.0, float(events[idx] - now))
        offset = 0
        for horizon in HORIZONS:
            cap = horizon + 5.0
            y[row, offset:offset + MAX_SHOVELS] = np.minimum(delays, cap)
            offset += MAX_SHOVELS
        route_delays = np.full((MAX_SHOVELS, MAX_LANES), 25.0, dtype=np.float32)
        for (face, lane), events in route_by_key.items():
            idx = np.searchsorted(events, now - 1e-7, side="left")
            if idx < len(events):
                route_delays[face, lane] = max(0.0, float(events[idx] - now + 2.0))
        for horizon in HORIZONS:
            cap = horizon + 5.0
            y[row, offset:offset + MAX_SHOVELS * MAX_LANES] = np.minimum(route_delays.reshape(-1), cap)
            offset += MAX_SHOVELS * MAX_LANES
    return y


class TraceROMControlSim(ROMControlSim):
    def __init__(self, world, stress=False):
        super().__init__(world, stress)
        self.load_events = []
        self.route_events = []
        self.public_trip_history = {(face, lane): [] for face in range(world.shovels)
                                    for lane in range(MAX_LANES)}
        self.route_departures = {}
        self.seen_route_arrivals = set()

    def _start_loading(self):
        old = [s.truck for s in self.shovels]
        super()._start_loading()
        for face, shovel in enumerate(self.shovels):
            if shovel.truck >= 0 and shovel.truck != old[face]:
                self.load_events.append((float(self.minute), face))

    def _finish_load(self, index, policy):
        trip = self.trucks[index].trips
        face = self.trucks[index].face
        super()._finish_load(index, policy)
        truck = self.trucks[index]
        if truck.phase == "to_dest":
            self.route_departures[(index, trip)] = (float(self.minute), face, truck.destination)

    def _start_dumping(self):
        for index, truck in enumerate(self.trucks):
            if truck.phase != "queue_dump" or abs(truck.queued - self.minute) > 1e-7:
                continue
            key = (index, truck.trips)
            if key in self.seen_route_arrivals:
                continue
            self.seen_route_arrivals.add(key)
            lane = int(truck.destination)
            face = int(truck.face)
            self.route_events.append((float(self.minute), face, lane))
            departure = self.route_departures.get(key)
            if departure is not None:
                self.public_trip_history[(face, lane)].append(float(self.minute - departure[0]))
        super()._start_dumping()


class SnapshotPolicy:
    def __init__(self, policy, size, stress, collect):
        self.policy, self.size, self.stress, self.collect = policy, size, stress, collect
        self.latencies = policy.latencies

    def assignments(self, sim):
        if self.collect is not None:
            self.collect.append((float(sim.minute), public_features(sim, self.size, self.stress),
                                 deterministic_projection(sim, self.size)))
        return self.policy.assignments(sim)

    def destination(self, sim, index):
        return self.policy.destination(sim, index)

    def reclaim(self, sim, plant):
        return self.policy.reclaim(sim, plant)


def baseline_controller(weighted, name, size, settings):
    rule_setting = settings[str(size)]["settings"]["rule"]
    planner_setting = settings[str(size)]["settings"]["planner"]
    if name == "rule":
        reserve, lookahead = rule_setting
        routing = ForecastRule(weighted, reserve, 5, lookahead)
    elif name == "planner":
        routing = RoutingPlanner(weighted, planner_setting[0], 30)
    elif name == "weighted":
        routing = weighted
    else:
        raise ValueError(name)
    return MatchedPolicy(weighted, routing, weighted)


def collect_episode(args):
    size, stress, seed, params, settings, is_training = args
    best = settings[str(size)]["best"]
    weighted = make_policy("weighted", params[str(size)])
    policy = baseline_controller(weighted, best, size, settings)
    sim = TraceROMControlSim(DispatchV3World(seed, size), stress)
    snapshots = []
    traced = SnapshotPolicy(policy, size, stress, snapshots)
    row = sim.run(traced)
    times = np.asarray([t for t, _, _ in snapshots], dtype=np.float32)
    x = np.stack([r[1] for r in snapshots])
    base = np.stack([r[2] for r in snapshots])
    y = labels_for_snapshots(times, sim.load_events, sim.route_events, size)
    return dict(size=size, stress=stress, seed=seed, x=x, y=y, base=base, profit=float(row["profit"]))


class Forecaster(nn.Module):
    def __init__(self, input_size, output_size=OUTPUTS):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_size, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, output_size))

    def forward(self, x):
        return self.net(x)


def fit_size(size, rows):
    x = np.concatenate([r["x"] for r in rows])
    y = np.concatenate([r["y"] for r in rows])
    x_mean, x_std = x.mean(axis=0), x.std(axis=0)
    y_mean, y_std = y.mean(axis=0), y.std(axis=0)
    x_std[x_std < 1e-5] = 1.0
    y_std[y_std < 1e-5] = 1.0
    tx = torch.from_numpy(((x - x_mean) / x_std).astype(np.float32))
    ty = torch.from_numpy(((y - y_mean) / y_std).astype(np.float32))
    torch.manual_seed(BOOTSTRAP_SEED + size)
    rng = np.random.default_rng(BOOTSTRAP_SEED + size)
    model = Forecaster(tx.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    for _ in range(100):
        order = rng.permutation(len(tx))
        for start in range(0, len(order), 512):
            idx = torch.from_numpy(order[start:start + 512])
            pred = model(tx[idx])
            qloss = nn.functional.mse_loss(pred[:, :QUEUE_OUTPUTS], ty[idx, :QUEUE_OUTPUTS])
            rloss = nn.functional.mse_loss(pred[:, QUEUE_OUTPUTS:], ty[idx, QUEUE_OUTPUTS:])
            loss = .5 * qloss + .5 * rloss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    path = OUT / f"forecaster_{size}.pt"
    torch.save(dict(size=size, x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
                    model=model.state_dict(), input_size=tx.shape[1], examples=len(tx)), path)
    return dict(size=size, examples=int(len(tx)), path=path.name,
                sha256=sha256(path.read_bytes()).hexdigest())


def load_model(size):
    if size in MODEL_CACHE:
        return MODEL_CACHE[size]
    blob = torch.load(OUT / f"forecaster_{size}.pt", map_location="cpu", weights_only=False)
    model = Forecaster(blob["input_size"])
    model.load_state_dict(blob["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    item = (model, np.asarray(blob["x_mean"], dtype=np.float32),
            np.asarray(blob["x_std"], dtype=np.float32), np.asarray(blob["y_mean"], dtype=np.float32),
            np.asarray(blob["y_std"], dtype=np.float32))
    MODEL_CACHE[size] = item
    return item


def predict(size, x):
    model, xm, xs, ym, ys = load_model(size)
    tensor = torch.from_numpy(((x - xm) / xs).astype(np.float32))
    with torch.no_grad():
        return model(tensor).numpy() * ys + ym


def cell_tasks(seeds, sizes=SIZES):
    return [(size, stress, seed) for size in sizes for stress in CONDITIONS for seed in seeds]


def run_collection(pool, seeds, params, settings):
    tasks = [(size, stress, seed, params, settings, seeds is TUNE_SEEDS)
             for size, stress, seed in cell_tasks(seeds)]
    rows = list(pool.map(collect_episode, tasks))
    return rows


def bootstrap_mean(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    draws = values[indices].mean(axis=1)
    return dict(mean=float(values.mean()), ci=np.percentile(draws, (2.5, 97.5)).tolist())


def accuracy_for_episode(row):
    prediction = predict(row["size"], row["x"])
    base = row["base"]
    y = row["y"]
    size = row["size"]
    route_start = QUEUE_OUTPUTS
    q_slice = slice(0, QUEUE_OUTPUTS)
    r_slice = slice(route_start, OUTPUTS)
    q_model = np.mean(np.abs(prediction[:, q_slice] - y[:, q_slice]))
    q_base = np.mean(np.abs(base[:, q_slice] - y[:, q_slice]))
    r_model = np.mean(np.abs(prediction[:, r_slice] - y[:, r_slice]))
    r_base = np.mean(np.abs(base[:, r_slice] - y[:, r_slice]))
    beyond = {}
    for hi, horizon in enumerate(HORIZONS):
        q_idx = slice(hi * MAX_SHOVELS, (hi + 1) * MAX_SHOVELS)
        r0 = QUEUE_OUTPUTS + hi * MAX_SHOVELS * MAX_LANES
        r_idx = slice(r0, r0 + MAX_SHOVELS * MAX_LANES)
        active_q = np.arange(MAX_SHOVELS) < size
        active_r = np.repeat(active_q, MAX_LANES)
        beyond[str(horizon)] = dict(
            queue_observed=float(np.mean(y[:, q_idx][:, active_q] > horizon)),
            queue_forecast=float(np.mean(prediction[:, q_idx][:, active_q] > horizon)),
            queue_projection=float(np.mean(base[:, q_idx][:, active_q] > horizon)),
            route_observed=float(np.mean(y[:, r_idx][:, active_r] > horizon)),
            route_forecast=float(np.mean(prediction[:, r_idx][:, active_r] > horizon)),
            route_projection=float(np.mean(base[:, r_idx][:, active_r] > horizon)))
    return dict(size=size, stress=row["stress"], seed=row["seed"], profit=row["profit"],
                queue_model_mae=float(q_model), queue_projection_mae=float(q_base),
                route_model_mae=float(r_model), route_projection_mae=float(r_base), beyond=beyond)


def accuracy_gate(rows):
    summaries = [accuracy_for_episode(row) for row in rows]
    checks = {}
    details = {}
    for task in ("queue", "route"):
        base_key, model_key = task + "_projection_mae", task + "_model_mae"
        base = np.asarray([r[base_key] for r in summaries])
        model = np.asarray([r[model_key] for r in summaries])
        reduction = (base - model) / np.maximum(base, 1e-8)
        ci = bootstrap_mean(reduction)
        details[task] = dict(projection_mae=float(base.mean()), forecaster_mae=float(model.mean()),
                             relative_reduction=float(reduction.mean()), reduction_ci=ci["ci"])
        checks[task + "_five_percent_reduction"] = reduction.mean() >= .05
        checks[task + "_lower_bound_above_zero"] = ci["ci"][0] > 0
    cells = []
    for size, stress in product(SIZES, CONDITIONS):
        group = [r for r in summaries if r["size"] == size and r["stress"] == stress]
        cells.append(dict(size=size, stress=stress,
                          queue_projection_mae=mean(r["queue_projection_mae"] for r in group),
                          queue_forecaster_mae=mean(r["queue_model_mae"] for r in group),
                          route_projection_mae=mean(r["route_projection_mae"] for r in group),
                          route_forecaster_mae=mean(r["route_model_mae"] for r in group),
                          beyond={h: {key: mean(r["beyond"][h][key] for r in group)
                                      for key in group[0]["beyond"][h]} for h in group[0]["beyond"]}))
    return dict(passed=all(checks.values()), checks=checks, pooled=details, cells=cells,
                mine_rows=summaries)


class ForecastWeighted:
    """Retain tuned weighted assignments, replacing their queue projection only."""
    def __init__(self, base, size, stress):
        self.base, self.size, self.stress = base, size, stress

    def __getattr__(self, key):
        return getattr(self.base, key)

    def assignments(self, sim):
        predicted = np.asarray(predict(
            self.size, public_features(sim, self.size, self.stress)
        )).reshape(-1)
        qwait = predicted[:QUEUE_OUTPUTS].reshape(len(HORIZONS), MAX_SHOVELS)[-1]
        world = sim.world
        commitments = [sum(t.face == face and t.phase in ("to_face", "queue_load", "loading")
                           for t in sim.trucks) for face in range(world.shovels)]
        preload = [sum(t.face == face and t.phase in ("to_face", "queue_load")
                       for t in sim.trucks) for face in range(world.shovels)]
        decisions = []
        for truck in (i for i, t in enumerate(sim.trucks) if t.phase == "idle" and t.down <= 0):
            choices = []
            for face, shovel in enumerate(sim.shovels):
                if shovel.down > 0 or sim.closed(face) or preload[face] >= self.base.queue_cap:
                    continue
                travel = world.nominal_route(truck, face, sim.trucks[truck].origin)
                load = world.load_time[face]
                q = float(qwait[face]) / max(.1, load)
                cycle = travel + world.loaded_route[face].mean() + load + 1.75
                deficit = cycle / max(.1, load) - q
                grade = world.face_grade[face] + (sim.grade_bias[face] if self.base.use_feedback else 0)
                score = (self.base.distance_weight * travel - self.base.need_weight * deficit
                         + self.base.queue_weight * q + self.base.grade_weight * abs(grade - 60))
                choices.append((score, face))
            if choices:
                _, face = min(choices)
                decisions.append((truck, face))
                commitments[face] += 1
                preload[face] += 1
        return decisions

    def destination(self, sim, index):
        return self.base.destination(sim, index)

    def reclaim(self, sim, plant):
        return self.base.reclaim(sim, plant)


class EtaWorldProxy:
    def __init__(self, world, state, lane_override=None, truck_override=None):
        self.world, self.state = world, state
        self.lane_override, self.truck_override = lane_override, truck_override

    def __getattr__(self, key):
        return getattr(self.world, key)

    def nominal_route(self, truck, face, plant, loaded=True):
        if not loaded:
            return self.world.nominal_route(truck, face, plant, loaded=False)
        lane = self.lane_override if truck == self.truck_override else self.state.trucks[truck].destination
        if lane not in range(MAX_LANES) or lane % 2 != plant or face not in range(self.state.world.loaded_route.shape[0]):
            return self.world.nominal_route(truck, face, plant, loaded=loaded)
        pred = self.state.learned_forecast
        hi = len(HORIZONS) - 1
        idx = QUEUE_OUTPUTS + hi * MAX_SHOVELS * MAX_LANES + face * MAX_LANES + lane
        eta = float(pred[idx])
        # The existing projection computes route / 2 + 2. Convert ETA back to its route slot.
        return max(0.0, eta - 2.0) * 2.0


class LearnedForecastRule(ForecastRule):
    def projected(self, state, plant):
        old = state.world
        state.world = EtaWorldProxy(old, state)
        try:
            return super().projected(state, plant)
        finally:
            state.world = old


class LearnedRoutingPlanner(RoutingPlanner):
    def _forecast(self, sim, plant, load=None, reclaim_now=None):
        old = sim.world
        lane = None if load is None else plant + 2 * bool(load[1])
        truck = None if load is None else load[0]
        sim.world = EtaWorldProxy(old, sim, lane, truck)
        try:
            return super()._forecast(sim, plant, load, reclaim_now)
        finally:
            sim.world = old


class ForecasterPolicy:
    def __init__(self, size, stress, params, settings, forecaster_name):
        self.size, self.stress = size, stress
        self.base_weighted = make_policy("weighted", params[str(size)])
        self.weighted = ForecastWeighted(self.base_weighted, size, stress)
        if forecaster_name == "rule_forecast":
            reserve, lookahead = settings[str(size)]["settings"]["rule"]
            self.routing = LearnedForecastRule(self.weighted, reserve, 5, lookahead)
        elif forecaster_name == "planner_forecast":
            horizon = settings[str(size)]["settings"]["planner"][0]
            self.routing = LearnedRoutingPlanner(self.weighted, horizon, 30)
        else:
            raise ValueError(forecaster_name)
        self.latencies = {"routing": [], "reclaim": []}

    def assignments(self, sim):
        return self.weighted.assignments(sim)

    def destination(self, sim, index):
        from time import perf_counter_ns
        started = perf_counter_ns()
        state = PublicROMState(sim)
        state.learned_forecast = np.asarray(predict(
            self.size, public_features(sim, self.size, self.stress)
        )).reshape(-1)
        lane = self.routing.destination(state, index)
        self.latencies["routing"].append(perf_counter_ns() - started)
        return lane

    def reclaim(self, sim, plant):
        from time import perf_counter_ns
        started = perf_counter_ns()
        result = self.weighted.reclaim(PublicROMState(sim), plant)
        self.latencies["reclaim"].append(perf_counter_ns() - started)
        return result


def run_policy(args):
    name, size, stress, seed, params, settings = args
    weighted = make_policy("weighted", params[str(size)])
    if name in ("rule", "planner", "weighted"):
        policy = baseline_controller(weighted, name, size, settings)
    else:
        policy = ForecasterPolicy(size, stress, params, settings, name)
    sim = TraceROMControlSim(DispatchV3World(seed, size), stress)
    result = sim.run(policy)
    return dict(result, size=size, policy=name, stress=stress, setting=settings[str(size)]["settings"].get(name, []),
                routing_ns=sum(policy.latencies["routing"]), routing_calls=len(policy.latencies["routing"]))


def policy_validation(rows, params, settings):
    tasks = [(name, size, stress, seed, params, settings)
             for name in ("rule", "planner", "rule_forecast", "planner_forecast")
             for size, stress, seed in cell_tasks(VALIDATION_SEEDS)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        candidate_rows = list(pool.map(run_policy, tasks))
    best_rows = {(r["size"], r["stress"], r["seed"]): r["profit"] for r in rows}
    scores = {}
    for size in SIZES:
        for name in ("rule_forecast", "planner_forecast"):
            gains = []
            for r in candidate_rows:
                if r["size"] == size and r["policy"] == name:
                    gains.append(r["profit"] - best_rows[size, r["stress"], r["seed"]])
            scores[size, name] = float(np.mean(gains))
    selected = {str(size): max(("rule_forecast", "planner_forecast"),
                                key=lambda name: (scores[size, name], name == "rule_forecast"))
                for size in SIZES}
    return dict(rows=candidate_rows, scores={f"{size}:{name}": value for (size, name), value in scores.items()},
                selected=selected)


def config_hashes():
    paths = ("docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER.md",
             "docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER_AMENDMENT.md",
             "docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER_EXECUTION_AMENDMENT.md",
             "scripts/learned_congestion_forecaster.py", "scripts/report_learned_congestion_forecaster.py",
             "src/minerl/dispatch_v3.py",
             "src/minerl/dispatch_rom_control.py", "src/minerl/dispatch_rom_confirm.py",
             "src/minerl/dispatch_rom_routing_v2.py", "scripts/dispatch_rom_routing_v2.py",
             "scripts/tune_dispatch_v3.py", "results/dispatch_rom_routing_v2/selected.json")
    return {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    params, settings = frozen_inputs()
    frozen = dict(sizes=SIZES, conditions=CONDITIONS, tuning=[TUNE_SEEDS.start, TUNE_SEEDS.stop - 1],
                  validation=[VALIDATION_SEEDS.start, VALIDATION_SEEDS.stop - 1],
                  final=[FINAL_SEEDS.start, FINAL_SEEDS.stop - 1], params=params,
                  settings=settings, torch=torch.__version__, numpy=np.__version__, files=config_hashes())
    if (OUT / "config.json").exists() and json.loads((OUT / "config.json").read_text()) != frozen:
        started = any(OUT.glob("forecaster_*.pt")) or any(
            (OUT / name).exists() for name in
            ("training_manifest.json", "forecast_gate.json", "selection.json", "final.json"))
        if started:
            raise ValueError("Frozen forecasting configuration changed after training started")
    atomic_json(OUT / "config.json", frozen)
    with ProcessPoolExecutor(max_workers=8) as pool:
        tune_rows = run_collection(pool, TUNE_SEEDS, params, settings)
    manifests = []
    episode_count = len(tune_rows)
    for size in SIZES:
        model_rows = [r for r in tune_rows if r["size"] == size]
        manifests.append(fit_size(size, model_rows))
        del model_rows
    del tune_rows
    gc.collect()
    atomic_json(OUT / "training_manifest.json", dict(config=frozen, models=manifests,
                                                        episodes=episode_count))
    with ProcessPoolExecutor(max_workers=8) as pool:
        validation = run_collection(pool, VALIDATION_SEEDS, params, settings)
    gate = accuracy_gate(validation)
    atomic_json(OUT / "forecast_gate.json", gate)
    print("Forecast accuracy gate", gate["passed"], gate["pooled"], flush=True)
    if not gate["passed"]:
        return
    validation_profits = [dict(size=r["size"], stress=r["stress"], seed=r["seed"], profit=r["profit"])
                          for r in validation]
    del validation
    gc.collect()
    selection = policy_validation(validation_profits, params, settings)
    atomic_json(OUT / "selection.json", dict(config=frozen, selection=selection))


def bootstrap_relative(delta, reference):
    delta, reference = np.asarray(delta, dtype=float), np.asarray(reference, dtype=float)
    if np.any(reference == 0):
        return None
    values = delta / np.abs(reference)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    draws = values[idx]
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                mean_ci=np.percentile(draws.mean(axis=1), (2.5, 97.5)).tolist(),
                median_ci=np.percentile(np.median(draws, axis=1), (2.5, 97.5)).tolist())


def final():
    config = json.loads((OUT / "config.json").read_text())
    gate = json.loads((OUT / "forecast_gate.json").read_text())
    if not gate["passed"]:
        raise RuntimeError("Forecast accuracy gate failed; final seeds must remain unopened")
    selection = json.loads((OUT / "selection.json").read_text())
    for path in (OUT / "config.json", OUT / "training_manifest.json", OUT / "forecast_gate.json",
                 OUT / "selection.json", *(OUT / f"forecaster_{size}.pt" for size in SIZES)):
        committed = subprocess.check_output(["git", "show", f"HEAD:{path.relative_to(ROOT)}"], cwd=ROOT)
        if committed != path.read_bytes():
            raise ValueError(f"Final-stage artifact is not frozen in Git: {path.name}")
    if (OUT / "final.json").exists():
        raise RuntimeError("Final split already opened")
    params, settings = frozen_inputs()
    tasks = []
    for size, stress, seed in cell_tasks(FINAL_SEEDS):
        names = ["best", "planner", "rule_forecast", "planner_forecast"]
        if settings[str(size)]["best"] != "rule":
            names.append("rule")
        for name in names:
            base_name = settings[str(size)]["best"] if name == "best" else name
            tasks.append((base_name, size, stress, seed, params, settings))
    checkpoint = OUT / "final_checkpoint.jsonl"
    fingerprint = sha256(json.dumps(dict(config=config, selection=selection), sort_keys=True).encode()).hexdigest()
    rows = []
    if checkpoint.exists():
        with checkpoint.open() as stream:
            if json.loads(stream.readline()) != fingerprint:
                raise ValueError("Final checkpoint configuration mismatch")
            rows = [json.loads(line) for line in stream]
        if len(rows) > len(tasks):
            raise ValueError("Final checkpoint contains extra rows")
        expected = [(task[1], task[2], task[3], task[0]) for task in tasks[:len(rows)]]
        observed = [(row["size"], row["stress"], row["seed"], row["policy"]) for row in rows]
        if observed != expected:
            raise ValueError("Final checkpoint is not a prefix of the frozen run order")
    with ProcessPoolExecutor(max_workers=8) as pool, checkpoint.open("a", buffering=1) as stream:
        if stream.tell() == 0:
            stream.write(json.dumps(fingerprint) + "\n")
        for row in pool.map(run_policy, tasks[len(rows):]):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 40 == 0 or len(rows) == len(tasks):
                print("final", len(rows), "/", len(tasks), flush=True)
    result = []
    all_comparisons = []
    selected = selection["selection"]["selected"]
    for size, stress in product(SIZES, CONDITIONS):
        baseline = settings[str(size)]["best"]
        base = {(r["stress"], r["seed"]): r["profit"] for r in rows
                if r["size"] == size and r["policy"] == baseline}
        keys = sorted(k for k in base if k[0] == stress)
        reference = np.asarray([base[k] for k in keys])
        for candidate in ("rule_forecast", "planner_forecast"):
            left = {(r["stress"], r["seed"]): r["profit"] for r in rows
                    if r["size"] == size and r["policy"] == candidate}
            delta = np.asarray([left[k] - base[k] for k in keys])
            stats = bootstrap_relative(delta, reference)
            lost = float(np.mean(delta < 0))
            checks = {"nonzero_reference": stats is not None,
                      "mean_over_2pct": stats is not None and stats["mean"] > .02,
                      "median_over_2pct": stats is not None and stats["median"] > .02,
                      "mean_lower_above_zero": stats is not None and stats["mean_ci"][0] > 0,
                      "median_lower_above_zero": stats is not None and stats["median_ci"][0] > 0,
                      "loss_share_under_40pct": lost < .40}
            worst = sorted((dict(seed=k[1], delta=float(left[k] - base[k]), candidate=float(left[k]),
                                 reference=float(base[k])) for k in keys), key=lambda r: r["delta"])[:5]
            all_comparisons.append(dict(size=size, stress=stress, baseline=baseline,
                                        candidate=candidate, selected=(candidate == selected[str(size)]),
                                        relative=stats, loss_share=lost, checks=checks,
                                        passed=all(checks.values()), worst=worst))
        result.append(next(r for r in all_comparisons if r["size"] == size and r["stress"] == stress
                           and r["candidate"] == selected[str(size)]))
    winners = [size for size in SIZES if all(r["passed"] for r in result if r["size"] == size)]
    atomic_json(OUT / "final.json", dict(rows=rows, cells=result, comparisons=all_comparisons,
                                         passing_sizes=winners,
                                         passed=bool(winners), selection=selection["selection"]))
    print("Passing sizes", winners, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "final"))
    args = parser.parse_args()
    (train if args.stage == "train" else final)()
