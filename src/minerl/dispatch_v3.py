"""Independent multi-pit, multi-destination dispatch simulator for Dispatch V3."""
from dataclasses import dataclass
import math
import time

import numpy as np
from .dispatch import grade_cholesky

WORLD = "dispatch_v3_2"
SIZES = (4, 6, 8)
STEP = 1.0
ACTION_INTERVAL = 5.0
HOURS = 50.0
STEPS = int(HOURS * 60 / STEP)
DESTINATIONS = ("crusher_0", "crusher_1", "rom_0", "rom_1")


class Streams:
    KEYS = {name: index for index, name in enumerate((
        "fleet", "truck", "shovel", "route", "road", "truck_failure", "shovel_failure",
        "truck_repair", "shovel_repair", "blast", "move", "grade", "grade_noise",
        "crew", "shift", "contract", "crusher", "face_estimate"))}

    def __init__(self, seed):
        self.seed = int(seed)

    def rng(self, name, *coords):
        return np.random.default_rng(np.random.SeedSequence(
            [self.seed, self.KEYS[name], *(int(c) for c in coords)]))


def _uptime(streams, name, asset, event, mean_hours):
    rng = streams.rng(name, asset, event)
    return float(mean_hours * rng.weibull(1.2) / math.gamma(1 + 1 / 1.2))


class DispatchV3World:
    def __init__(self, seed, shovels):
        if shovels not in SIZES:
            raise ValueError(f"Unsupported V3 size: {shovels}")
        self.seed, self.shovels, self.streams = int(seed), int(shovels), Streams(seed)
        self.trucks = int(sum(self.streams.rng("fleet", face).integers(7, 11)
                              for face in range(shovels)))
        self.payload = np.array([self.streams.rng("truck", i, 0).uniform(180, 240)
                                 for i in range(self.trucks)])
        self.truck_speed = np.array([self.streams.rng("truck", i, 1).uniform(.85, 1.15)
                                     for i in range(self.trucks)])
        self.load_time = np.array([self.streams.rng("shovel", f, 0).uniform(2.5, 5)
                                   for f in range(shovels)])
        self.shovel_rate = np.array([self.streams.rng("shovel", f, 1).uniform(.8, 1.2)
                                     for f in range(shovels)])
        self.face_zone = np.arange(shovels) % 3
        self.true_face_grade = np.array([self.streams.rng("grade", f, 0).uniform(54, 65)
                                         for f in range(shovels)])
        self.face_grade = np.array([np.clip(self.true_face_grade[f] +
                                            self.streams.rng("face_estimate", f).normal(0, 1.5), 50, 69)
                                    for f in range(shovels)])
        blocks = 256
        white = np.array([self.streams.rng("grade", f, b + 10000).normal()
                          for b in range(blocks) for f in range(shovels)])
        self.block_offsets = (grade_cholesky(shovels, blocks) @ white).reshape(blocks, shovels) * 1.4
        self.truck_uptime = np.array([self.streams.rng("truck_failure", i, 0).uniform(45, 100)
                                      for i in range(self.trucks)])
        self.shovel_uptime = np.array([self.streams.rng("shovel_failure", f, 0).uniform(30, 75)
                                       for f in range(shovels)])
        self.crew = self.streams.rng("crew").uniform(.9, 1.1, size=2)
        self.roster = float(self.streams.rng("shift").uniform(0, 1440))
        self.loaded_route = np.zeros((shovels, 2))
        self.empty_route = np.zeros((2, shovels))
        for face in range(shovels):
            zone = self.face_zone[face]
            for plant in range(2):
                base = 5 + abs(zone - plant) * 4 + self.streams.rng("route", face, plant).uniform(0, 11)
                self.loaded_route[face, plant] = base
                self.empty_route[plant, face] = base * self.streams.rng("route", face, plant, 1).uniform(.8, 1.2)
        nominal_cycle = self.load_time + self.loaded_route.mean(axis=1) + self.empty_route.mean(axis=0) + 1.75
        truck_capacity = float(np.sum(self.payload * 60 / np.maximum(1, np.mean(nominal_cycle))))
        shovel_capacity = float(np.sum(np.median(self.payload) * 60 / self.load_time))
        design = min(truck_capacity, shovel_capacity)
        variation = self.streams.rng("crusher").uniform(.85, 1.15)
        self.plant_rate = np.array([design * variation * .55 / 60, design * variation * .45 / 60])
        self.plant_capacity = self.plant_rate * 90
        self.rom_capacity = self.plant_rate * 120
        self.contracts = []
        for plant, bands in enumerate((((58, 62), (60, 64)), ((56, 60), (58, 62)))):
            rng = self.streams.rng("contract", plant)
            intervals, at = [], 0.0
            while at < HOURS * 60:
                band = bands[int(rng.integers(0, len(bands)))]
                duration = float(rng.uniform(24, 48) * 60)
                intervals.append((at, at + duration, band))
                at += duration
            self.contracts.append(intervals)
        self.closures = []
        self.relocations = []
        for face in range(shovels):
            self.closures.append(self._intervals("blast", face, (720, 1800), (20, 60)))
            self.relocations.append(self._intervals("move", face, (1080, 2520), (45, 150)))

    def _intervals(self, stream, face, spacing, duration):
        rng = self.streams.rng(stream, face)
        at = float(rng.uniform(0, spacing[1]))
        ranges = []
        while at < HOURS * 60:
            ranges.append((at, at + float(rng.uniform(*duration))))
            at += float(rng.uniform(*spacing))
        return ranges

    def route(self, truck, face, plant, minute, loaded, event):
        bucket = int(minute // 30)
        road = self.streams.rng("road", face, plant, bucket).random() < .20
        factor = self.streams.rng("road", face, plant, bucket, 1).uniform(1.15, 1.35) if road else 1.0
        base = self.loaded_route[face, plant] if loaded else self.empty_route[plant, face]
        noise = self.streams.rng("route", truck, face, plant, bucket, int(loaded), event).lognormal(-.12**2 / 2, .12)
        return float(base * factor * noise / self.truck_speed[truck])

    def nominal_route(self, truck, face, plant, loaded=False):
        base = self.loaded_route[face, plant] if loaded else self.empty_route[plant, face]
        return float(base / self.truck_speed[truck])

    def grade(self, face, parcel):
        block = (parcel // 12) % len(self.block_offsets)
        truth = float(np.clip(self.true_face_grade[face] + self.block_offsets[block, face], 45, 70))
        estimate = float(np.clip(truth + self.streams.rng("grade_noise", face, block).normal(0, 1), 45, 70))
        return estimate, truth

    def contract(self, plant, minute):
        for start, end, band in self.contracts[plant]:
            if start <= minute < end:
                return band
        return self.contracts[plant][-1][2]


@dataclass
class Truck:
    phase: str = "idle"
    face: int = -1
    origin: int = 0
    destination: int = -1
    left: float = 0.0
    payload: float = 0.0
    estimate: float = 60.0
    grade: float = 60.0
    parcel: int = -1
    down: float = 0.0
    up_left: float = 0.0
    failures: int = 0
    queued: float = 0.0
    trips: int = 0
    cycle_start: float = -1.0


@dataclass
class Shovel:
    parcel: int = 0
    truck: int = -1
    down: float = 0.0
    up_left: float = 0.0
    failures: int = 0


class DispatchV3Sim:
    def __init__(self, world):
        self.world = world
        self.minute = 0.0
        self.trucks = [Truck(up_left=_uptime(world.streams, "truck_failure", i, 0,
                                              world.truck_uptime[i]) * 60)
                        for i in range(world.trucks)]
        self.shovels = [Shovel(up_left=_uptime(world.streams, "shovel_failure", f, 0,
                                                world.shovel_uptime[f]) * 60)
                        for f in range(world.shovels)]
        self.buffer = np.zeros(2)
        self.iron = np.zeros(2)
        self.rom = np.zeros(2)
        self.rom_iron = np.zeros(2)
        self.plant_wait = [[], []]
        self.rom_wait = [[], []]
        self.assays = []
        self.grade_bias = np.zeros(world.shovels)
        self.latest_grade = [None] * world.shovels
        self.profit = self.processed = self.mined = self.rom_cost = 0.0
        self.rom_deposited = 0.0
        self.starved = self.truck_queue = self.shovel_busy = 0.0
        self.dump_queue = 0.0
        self.truck_busy = 0.0
        self.truck_available = self.truck_calendar_busy = 0.0
        self.shovel_available = self.shovel_calendar_busy = 0.0
        self.policy = None
        self.cycles = 0
        self.cycle_minutes = 0.0
        self.failure_events = []
        self.dispatch_seconds = 0.0
        self.dispatch_decisions = 0
        self.dispatch_timeouts = 0

    def closed(self, face):
        t = self.minute
        return any(a <= t < b for a, b in self.world.closures[face] + self.world.relocations[face])

    def _band(self, plant):
        return self.world.contract(plant, self.minute)

    def _plant_step(self):
        for plant in range(2):
            band = self._band(plant)
            rate = self.world.plant_rate[plant] * STEP
            tonnes = min(self.buffer[plant], rate)
            if tonnes > 0:
                grade = self.iron[plant] / self.buffer[plant]
                self.buffer[plant] -= tonnes
                self.iron[plant] -= tonnes * grade
                off = max(0.0, band[0] - grade, grade - band[1])
                revenue = 90 + 1.5 * (grade - 60) - 12 * off
                self.profit += tonnes * (revenue - 15)
                self.processed += tonnes
            else:
                self.starved += STEP
        ready = [a for a in self.assays if a[0] <= self.minute + STEP]
        self.assays = [a for a in self.assays if a[0] > self.minute + STEP]
        for _, face, estimate, truth in ready:
            alpha = getattr(self.policy, "ewma", .3)
            self.grade_bias[face] = (1 - alpha) * self.grade_bias[face] + alpha * (truth - estimate)
            self.latest_grade[face] = truth

    def _failure_clock(self, asset_type, index, asset, active=True):
        if asset.down > 0:
            asset.down = max(0.0, asset.down - STEP)
            return False
        if not active:
            return True
        asset.up_left -= STEP
        if asset.up_left > 0:
            return True
        event = asset.failures
        stream = "truck_failure" if asset_type == 0 else "shovel_failure"
        repair_stream = "truck_repair" if asset_type == 0 else "shovel_repair"
        mean = self.world.truck_uptime[index] if asset_type == 0 else self.world.shovel_uptime[index]
        asset.down = float(self.world.streams.rng(repair_stream, index, event).lognormal(
            math.log(1.5 if asset_type == 0 else 2.0), 1.0) * 60)
        asset.up_left = _uptime(self.world.streams, stream, index, event + 1, mean) * 60
        asset.failures += 1
        self.failure_events.append((asset_type, index, self.minute, asset.down))
        return False

    def _start_loading(self):
        for face, shovel in enumerate(self.shovels):
            if shovel.truck >= 0 or self.closed(face) or shovel.down > 0:
                continue
            queue = [(t.queued, i) for i, t in enumerate(self.trucks)
                     if t.phase == "queue_load" and t.face == face and t.down <= 0]
            if queue:
                _, i = min(queue)
                shovel.truck = i
                truck = self.trucks[i]
                truck.phase = "loading"
                shift = int((self.minute + self.world.roster) // 720)
                truck.left = self.world.load_time[face] / (
                    self.world.shovel_rate[face] * self.world.crew[shift % 2])

    def _start_dumping(self):
        for lane, spaces, inventory, capacity in (
            (0, 2, self.buffer[0], self.world.plant_capacity[0]),
            (1, 2, self.buffer[1], self.world.plant_capacity[1]),
            (2, 1, self.rom[0], self.world.rom_capacity[0]),
            (3, 1, self.rom[1], self.world.rom_capacity[1]),
        ):
            active = sum(t.phase == "dumping" and t.destination == lane for t in self.trucks)
            queue = sorted((t.queued, i) for i, t in enumerate(self.trucks)
                           if t.phase == "queue_dump" and t.destination == lane and t.down <= 0)
            for _, i in queue[:max(0, spaces - active)]:
                truck = self.trucks[i]
                if inventory + truck.payload > capacity + 1e-8:
                    continue
                truck.phase = "dumping"
                truck.left = 1.75 * (1.15 if lane >= 2 else 1.0)

    def _finish_load(self, index, policy):
        truck = self.trucks[index]
        face = truck.face
        shovel = self.shovels[face]
        shovel.truck = -1
        truck.parcel = shovel.parcel
        shovel.parcel += 1
        truck.payload = self.world.payload[index]
        truck.estimate, truck.grade = self.world.grade(face, truck.parcel)
        self.mined += truck.payload
        self.profit -= truck.payload * 40
        truck.destination = int(policy.destination(self, index))
        if truck.destination not in range(4):
            raise ValueError("Destination must be one of the four legal lanes")
        plant = truck.destination % 2
        truck.phase = "to_dest"
        travel = self.world.route(index, face, plant, self.minute, True, truck.trips)
        truck.left = travel
        self.profit -= .10 * truck.payload * travel

    def _finish_dump(self, index):
        truck = self.trucks[index]
        lane, plant = truck.destination, truck.destination % 2
        if lane < 2:
            if self.buffer[plant] + truck.payload > self.world.plant_capacity[plant] + 1e-6:
                truck.phase = "queue_dump"
                return
            self.buffer[plant] += truck.payload
            self.iron[plant] += truck.payload * truck.grade
        else:
            if self.rom[plant] + truck.payload > self.world.rom_capacity[plant] + 1e-6:
                truck.phase = "queue_dump"
                return
            self.rom[plant] += truck.payload
            self.rom_iron[plant] += truck.payload * truck.grade
            self.rom_deposited += truck.payload
        self.assays.append((self.minute + 15, truck.face, truck.estimate, truck.grade))
        truck.origin = plant
        truck.phase = "idle"
        truck.face = -1
        truck.destination = -1
        truck.trips += 1
        if truck.cycle_start >= 0:
            self.cycle_minutes += self.minute - truck.cycle_start
        truck.cycle_start = -1.0
        self.cycles += 1

    def yard(self, plant):
        direct = sum(t.payload for t in self.trucks if t.destination == plant and t.phase in ("to_dest", "queue_dump", "dumping"))
        rom = sum(t.payload for t in self.trucks if t.destination == plant + 2 and t.phase in ("to_dest", "queue_dump", "dumping"))
        return dict(buffer=self.buffer[plant], capacity=self.world.plant_capacity[plant],
                    rate=self.world.plant_rate[plant], rom=self.rom[plant],
                    rom_capacity=self.world.rom_capacity[plant],
                    direct_committed=direct, rom_committed=rom, band=self._band(plant))

    def assign(self, index, face):
        truck = self.trucks[index]
        truck.face = int(face)
        truck.phase = "to_face"
        truck.queued = self.minute
        if truck.cycle_start < 0:
            truck.cycle_start = self.minute
        plant = truck.origin
        truck.left = self.world.route(index, face, plant, self.minute, False, truck.trips)

    def run(self, policy):
        self.policy = policy
        for step in range(STEPS):
            self.minute = step * STEP
            self._plant_step()
            healthy_trucks = [self._failure_clock(0, i, t, t.phase != "idle")
                              for i, t in enumerate(self.trucks)]
            healthy_shovels = [self._failure_clock(1, i, s, s.truck >= 0)
                               for i, s in enumerate(self.shovels)]
            self.truck_available += STEP * sum(t.down <= 0 for t in self.trucks)
            self.truck_busy += STEP * sum(t.phase != "idle" and t.down <= 0 for t in self.trucks)
            self.truck_calendar_busy += STEP * sum(t.phase != "idle" for t in self.trucks)
            self.shovel_available += STEP * sum(
                s.down <= 0 and not self.closed(face) for face, s in enumerate(self.shovels))
            self.shovel_busy += STEP * sum(
                s.truck >= 0 and s.down <= 0 and not self.closed(face)
                for face, s in enumerate(self.shovels))
            self.shovel_calendar_busy += STEP * sum(s.truck >= 0 for s in self.shovels)
            for i, truck in enumerate(self.trucks):
                if truck.phase in ("to_face", "to_dest") and healthy_trucks[i]:
                    truck.left -= STEP
                    if truck.left <= 0:
                        if truck.phase == "to_face":
                            truck.phase, truck.queued = "queue_load", self.minute
                        else:
                            truck.phase = "queue_dump"
                            truck.queued = self.minute
                elif truck.phase == "loading" and healthy_trucks[i] and healthy_shovels[truck.face]:
                    truck.left -= STEP
                    if truck.left <= 0:
                        self._finish_load(i, policy)
                elif truck.phase == "dumping" and healthy_trucks[i]:
                    truck.left -= STEP
                    if truck.left <= 0:
                        self._finish_dump(i)
            self._start_loading()
            self._start_dumping()
            self.dump_queue += STEP * sum(t.phase == "queue_dump" for t in self.trucks)
            for plant in range(2):
                if self.rom[plant] > 0 and policy.reclaim(self, plant):
                    amount = min(100.0, self.rom[plant],
                                 self.world.plant_capacity[plant] - self.buffer[plant])
                    if amount > 0:
                        grade = self.rom_iron[plant] / self.rom[plant]
                        self.rom[plant] -= amount
                        self.rom_iron[plant] -= amount * grade
                        self.buffer[plant] += amount
                        self.iron[plant] += amount * grade
                        self.rom_cost += amount * 2.5
                        self.profit -= amount * 2.5
            if step % int(ACTION_INTERVAL / STEP) == 0:
                started = time.perf_counter()
                assignments = policy.assignments(self)
                elapsed = time.perf_counter() - started
                self.dispatch_seconds += elapsed
                self.dispatch_decisions += 1
                self.max_dispatch_seconds_seen = max(
                    getattr(self, "max_dispatch_seconds_seen", 0.0), elapsed)
                if getattr(policy, "last_timeout", False) or elapsed > 1.0:
                    self.dispatch_timeouts += 1
                for index, face in assignments:
                    if self.trucks[index].phase == "idle":
                        self.assign(index, face)
            self.truck_queue += STEP * sum(t.phase == "queue_load" for t in self.trucks)
        return self.metrics()

    def metrics(self):
        total_rate = float(sum(self.world.plant_rate) * 60)
        return dict(world=WORLD, seed=self.world.seed, shovels=self.world.shovels,
                    trucks=self.world.trucks, profit=float(self.profit), processed_tonnes=float(self.processed),
                    mined_tonnes=float(self.mined), tonnes_per_hour=float(self.processed / HOURS),
                    nominal_cycle_min=float(np.mean(self.world.load_time + self.world.loaded_route.mean(axis=1)
                                                    + self.world.empty_route.mean(axis=0) + 1.75)),
                    observed_cycle_min=float(self.cycle_minutes / self.cycles) if self.cycles else None,
                    plant_capacity_tph=total_rate, rated_fraction=float(self.processed / max(1, total_rate * HOURS)),
                    truck_utilisation=float(self.truck_busy / max(1, self.truck_available)),
                    truck_calendar_utilisation=float(self.truck_calendar_busy / max(1, self.world.trucks * HOURS * 60)),
                    shovel_utilisation=float(self.shovel_busy / max(1, self.shovel_available)),
                    shovel_calendar_utilisation=float(self.shovel_busy / max(1, self.world.shovels * HOURS * 60)),
                    mean_shovel_queue=float(self.truck_queue / max(1, self.world.shovels * HOURS * 60)),
                    crusher_starvation_share=float(self.starved / (2 * HOURS * 60)),
                    dump_queue=float(self.dump_queue / max(1, HOURS * 60)), cycles=int(self.cycles),
                    rom_deposited=float(self.rom_deposited), rom_terminal=float(sum(self.rom)),
                    rom_rehandle_cost=float(self.rom_cost),
                    truck_failures=sum(kind == 0 for kind, *_ in self.failure_events),
                    shovel_failures=sum(kind == 1 for kind, *_ in self.failure_events),
                    mean_dispatch_seconds=float(self.dispatch_seconds / max(1, self.dispatch_decisions)),
                    max_dispatch_seconds=float(getattr(self, "max_dispatch_seconds_seen", 0.0)),
                    dispatch_timeout_rate=float(self.dispatch_timeouts / max(1, self.dispatch_decisions)),
                    long_outage=any(duration > 360 for _, _, _, duration in self.failure_events),
                    long_outage_observed=any(min(HOURS * 60 - start, duration) > 360
                                             for _, _, start, duration in self.failure_events),
                    repair_censored=any(start + duration > HOURS * 60
                                        for _, _, start, duration in self.failure_events))


@dataclass
class NearestTruckRule:
    queue_cap: int = 3
    reserve: float = .75
    rom_threshold: float = .6
    ewma: float = .3

    def assignments(self, sim):
        world = sim.world
        commitments = [sum(t.face == face and t.phase in ("to_face", "queue_load", "loading")
                           for t in sim.trucks) for face in range(world.shovels)]
        preload = [sum(t.face == face and t.phase in ("to_face", "queue_load")
                       for t in sim.trucks) for face in range(world.shovels)]
        decisions = []
        for truck in (i for i, t in enumerate(sim.trucks) if t.phase == "idle" and t.down <= 0):
            choices = []
            for face, shovel in enumerate(sim.shovels):
                queue = commitments[face]
                if shovel.down > 0 or sim.closed(face) or preload[face] >= self.queue_cap:
                    continue
                travel = world.nominal_route(truck, face, sim.trucks[truck].origin)
                load = world.load_time[face]
                deficit = (travel + world.loaded_route[face].mean() + load + 1.75) / max(.1, load) - queue
                choices.append((-deficit, travel, face))
            if choices:
                _, _, face = min(choices)
                decisions.append((truck, face))
                commitments[face] += 1
                preload[face] += 1
        return decisions

    def destination(self, sim, index):
        return DispatchRule(reserve=self.reserve, rom_threshold=self.rom_threshold).destination(sim, index)

    def reclaim(self, sim, plant):
        return sim.buffer[plant] < .5 * sim.world.plant_rate[plant] * 60


@dataclass
class DispatchRule:
    reserve: float = .75
    queue_cap: int = 3
    distance_weight: float = 1.0
    need_weight: float = 1.0
    queue_weight: float = .5
    grade_weight: float = .25
    ewma: float = .3
    rom_threshold: float = .6
    use_feedback: bool = False

    def assignments(self, sim):
        world = sim.world
        idle = [i for i, t in enumerate(sim.trucks) if t.phase == "idle" and t.down <= 0]
        commitments = [sum(t.face == face and t.phase in ("to_face", "queue_load", "loading")
                           for t in sim.trucks) for face in range(world.shovels)]
        preload = [sum(t.face == face and t.phase in ("to_face", "queue_load")
                       for t in sim.trucks) for face in range(world.shovels)]
        results = []
        for truck in idle:
            choices = []
            for face, shovel in enumerate(sim.shovels):
                if shovel.down > 0 or sim.closed(face):
                    continue
                queue = commitments[face]
                if preload[face] >= self.queue_cap:
                    continue
                travel = world.nominal_route(truck, face, sim.trucks[truck].origin)
                load = world.load_time[face]
                cycle = travel + world.loaded_route[face].mean() + load + 1.75
                deficit = cycle / max(.1, load) - queue
                grade = world.face_grade[face] + (sim.grade_bias[face] if self.use_feedback else 0)
                score = (self.distance_weight * travel - self.need_weight * deficit
                         + self.queue_weight * queue + self.grade_weight * abs(grade - 60))
                choices.append((score, face))
            if choices:
                _, face = min(choices)
                results.append((truck, face))
                commitments[face] += 1
                preload[face] += 1
        return results

    def destination(self, sim, index):
        t = sim.trucks[index]
        options = []
        for plant in range(2):
            yard = sim.yard(plant)
            band = yard["band"]
            off = max(0.0, band[0] - t.estimate, t.estimate - band[1])
            pressure = (yard["buffer"] + yard["direct_committed"]) / max(1, yard["capacity"])
            score = 12 * off + 8 * pressure + self.distance_weight * sim.world.loaded_route[t.face, plant]
            if pressure > self.reserve:
                score += 12 * (pressure - self.reserve)
            options.append((score, plant))
        _, plant = min(options)
        yard = sim.yard(plant)
        band = yard["band"]
        estimate = t.estimate + (sim.grade_bias[t.face] if self.use_feedback else 0)
        off = max(0.0, band[0] - estimate, estimate - band[1])
        if off > 0 and yard["rom"] + yard["rom_committed"] + t.payload <= yard["rom_capacity"]:
            if yard["buffer"] + yard["direct_committed"] >= self.rom_threshold * yard["capacity"]:
                return plant + 2
        return plant

    def reclaim(self, sim, plant):
        return sim.buffer[plant] < .5 * sim.world.plant_rate[plant] * 60


@dataclass
class AdaptiveDispatchRule(DispatchRule):
    use_feedback: bool = True

    def assignments(self, sim):
        return super().assignments(sim)


class RollingAssignmentRule(DispatchRule):
    def assignments(self, sim):
        from scipy.optimize import linear_sum_assignment
        started = time.perf_counter()
        self.last_timeout = False
        incumbent = NearestTruckRule(queue_cap=self.queue_cap, reserve=self.reserve,
                                     rom_threshold=self.rom_threshold).assignments(sim)
        if time.perf_counter() - started > .9:
            self.last_timeout = True
            return incumbent
        idle = [i for i, t in enumerate(sim.trucks) if t.phase == "idle" and t.down <= 0]
        open_faces = [f for f, s in enumerate(sim.shovels) if s.down <= 0 and not sim.closed(f)]
        if not idle or not open_faces:
            return []
        costs = np.full((len(idle), len(open_faces)), 1e6)
        for row, truck in enumerate(idle):
            for col, face in enumerate(open_faces):
                q = sum(t.face == face and t.phase in ("to_face", "queue_load", "loading") for t in sim.trucks)
                if q < self.queue_cap:
                    travel = sim.world.nominal_route(truck, face, sim.trucks[truck].origin)
                    costs[row, col] = self.distance_weight * travel - self.need_weight / (1 + q) + self.queue_weight * q
        rows, cols = linear_sum_assignment(costs)
        if time.perf_counter() - started > 1.0:
            self.last_timeout = True
            return incumbent
        return [(idle[r], open_faces[c]) for r, c in zip(rows, cols) if costs[r, c] < 1e5]


@dataclass
class CyclicDispatchRule:
    queue_cap: int = 3
    reserve: float = .75
    cursor: int = 0

    def assignments(self, sim):
        decisions = []
        queued = [sum(t.face == face and t.phase in ("to_face", "queue_load")
                      for t in sim.trucks) for face in range(sim.world.shovels)]
        for truck, state in enumerate(sim.trucks):
            if state.phase != "idle" or state.down > 0:
                continue
            for offset in range(sim.world.shovels):
                face = (self.cursor + offset) % sim.world.shovels
                if queued[face] < self.queue_cap and sim.shovels[face].down <= 0 and not sim.closed(face):
                    decisions.append((truck, face))
                    queued[face] += 1
                    self.cursor = (face + 1) % sim.world.shovels
                    break
        return decisions

    def destination(self, sim, index):
        truck = sim.trucks[index]
        plants = sorted(range(2), key=lambda p: sim.world.loaded_route[truck.face, p])
        for plant in plants:
            yard = sim.yard(plant)
            if yard["buffer"] + yard["direct_committed"] + truck.payload <= yard["capacity"]:
                return plant
        for plant in plants:
            yard = sim.yard(plant)
            if yard["rom"] + yard["rom_committed"] + truck.payload <= yard["rom_capacity"]:
                return plant + 2
        return plants[0]

    def reclaim(self, sim, plant):
        return sim.buffer[plant] < .5 * sim.world.plant_rate[plant] * 60


class IdlePolicy:
    def assignments(self, sim):
        return []

    def destination(self, sim, index):
        return 0

    def reclaim(self, sim, plant):
        return False
