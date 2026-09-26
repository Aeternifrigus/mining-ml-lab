"""Frozen dispatch_v1 event simulator and nearest-truck plausibility policy."""
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
import math

import numpy as np

WORLD = "dispatch_v1"
SIZES = (2, 4, 6, 1)
WINDOW = 30.0
WINDOWS = 100
END = WINDOW * WINDOWS
CRUSHER = -1
EPS = 1e-8


class DispatchStreams:
    """Address random innovations by source, not by call order."""

    STREAMS = dict(layout=1, vehicle=2, failure=3, repair=4, road=5, travel=6,
                   blast=7, relocation=8, face_grade=9, block_grade=10,
                   grade_error=11, roster=12, crew=13, shift=14, load=15,
                   dump=16, crusher=17)

    def __init__(self, seed):
        self.seed = seed

    def generator(self, stream, *coordinates):
        if any(index < 0 for index in coordinates):
            raise ValueError("Encode source coordinates as nonnegative integers")
        return np.random.default_rng(np.random.SeedSequence(
            [self.seed, self.STREAMS[stream], *coordinates]
        ))


@lru_cache(maxsize=32)
def grade_cholesky(shovels, blocks):
    # Block-major order keeps a sampled prefix fixed if the mine extends.
    positions = np.array([(180 * face, 40 * block)
                          for block in range(blocks) for face in range(shovels)])
    distances = positions[:, None, :] - positions[None, :, :]
    covariance = np.exp(-np.linalg.norm(distances, axis=-1) / 150)
    return np.linalg.cholesky(covariance)


class DispatchWorld:
    """Mine inputs; caches change lookup cost but never the keyed innovations."""

    def __init__(self, seed, shovels):
        if shovels not in SIZES:
            raise ValueError(f"Unsupported dispatch size: {shovels}")
        self.seed, self.shovels = seed, shovels
        self.streams = DispatchStreams(seed)
        self.trucks = int(sum(self.streams.generator("layout", face).integers(4, 8)
                              for face in range(shovels)))
        self.payload = [self.streams.generator("vehicle", 0, truck).uniform(180, 240)
                        for truck in range(self.trucks)]
        self.load_time = [self.streams.generator("vehicle", 1, face).uniform(2.5, 5)
                          for face in range(shovels)]
        self.empty_time, self.loaded_time = [], []
        for face in range(shovels):
            rng = self.streams.generator("layout", face, 0)
            empty = rng.uniform(5, 11)
            self.empty_time.append(empty)
            self.loaded_time.append(empty * rng.uniform(1.2, 1.6))
        self.nominal_cycle = float(np.mean(self.empty_time) + np.mean(self.loaded_time)
                                   + np.mean(self.load_time) * np.mean(self.payload) / 200 + 1.75)
        rate = (self.streams.generator("crusher").uniform(.75, 1.05) * np.median(self.payload)
                * self.trucks * 60 / self.nominal_cycle)
        self.rate = float(np.clip(rate, 5000, 14000)) / 60
        self.minimum, self.maximum = 15 * self.rate, 90 * self.rate
        self.roster = self.streams.generator("roster").uniform(0, 1440)
        self.crew = [self.streams.generator("crew", crew).uniform(.85, 1.15) for crew in range(2)]
        self.face_grade = [self.streams.generator("face_grade", face).uniform(54, 65)
                           for face in range(shovels)]
        self.closures = [self.closure_schedule(face) for face in range(shovels)]
        self._grade_errors = np.empty((0, shovels))

    @cached_property
    def road(self):
        degraded = self.streams.generator("road", 0).random() < .20
        states = [degraded]
        for index in range(1, math.ceil(END / 120) + 1):
            u = self.streams.generator("road", index).random()
            degraded = u >= .30 if degraded else u < .10
            states.append(degraded)
        return states

    def failure(self, asset_type, asset, event):
        rng = self.streams.generator("failure", asset_type, asset)
        low, high = (45, 100) if asset_type == 0 else (30, 75)
        mean = rng.uniform(low, high) * 60
        draw = self.streams.generator("failure", asset_type, asset, event).weibull(1.2)
        return float(mean / math.gamma(1 + 1 / 1.2) * draw)

    def repair(self, asset_type, asset, event):
        low, high = (.75, 2) if asset_type == 0 else (1, 3)
        median = self.streams.generator("repair", asset_type, asset).uniform(low, high)
        return float(60 * self.streams.generator("repair", asset_type, asset, event)
                     .lognormal(np.log(median), 1))

    def closure_schedule(self, face):
        intervals = []
        for stream, spacing, duration in (("blast", (720, 1800), (20, 60)),
                                          ("relocation", (1080, 2520), (45, 150))):
            start = self.streams.generator(stream, face).uniform() * self.streams.generator(
                stream, face, 0).uniform(*spacing)
            index = 0
            while start < END:
                rng = self.streams.generator(stream, face, index, 1)
                intervals.append((start, start + rng.uniform(*duration)))
                start += rng.uniform(*spacing)
                index += 1
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        return merged

    def nominal_route(self, origin, destination):
        if origin == destination:
            return 0.0
        if destination == CRUSHER:
            return self.loaded_time[origin]
        if origin == CRUSHER:
            return self.empty_time[destination]
        # An empty transfer between faces uses the two connecting empty legs.
        return self.empty_time[origin] + self.empty_time[destination]

    def travel(self, truck, origin, destination, clock, ramp):
        rng = self.streams.generator("travel", truck, origin + 1, destination + 1, int(clock // 5))
        road = 1.20 if self.road[int(clock // 120)] else 1.0
        return float(self.nominal_route(origin, destination) * rng.lognormal(-.15**2 / 2, .15)
                     * road * min(1.48, 1 + .06 * max(0, ramp - 3)))

    def loading(self, face, parcel, truck, clock):
        shift = int((clock + self.roster) // 720)
        shift_factor = self.streams.generator("shift", face, shift).lognormal(-.10**2 / 2, .10)
        load_factor = self.streams.generator("load", face, parcel).lognormal(-.10**2 / 2, .10)
        return float(self.load_time[face] * self.payload[truck] / 200
                     * self.crew[shift % 2] * shift_factor * load_factor)

    def dumping(self, face, parcel):
        return float(self.streams.generator("dump", face, parcel).uniform(1, 2.5))

    def grade(self, face, parcel):
        block = parcel // 12
        while block >= len(self._grade_errors):
            previous = len(self._grade_errors)
            blocks = previous + 32
            white = np.array([self.streams.generator("grade_error", f, b).normal()
                              for b in range(blocks) for f in range(self.shovels)])
            matrix = grade_cholesky(self.shovels, blocks)
            extension = (matrix[previous * self.shovels:] @ white).reshape(-1, self.shovels)
            self._grade_errors = np.vstack((self._grade_errors, extension))
        estimated = self.face_grade[face] + self.streams.generator("block_grade", face, block).normal()
        return (float(np.clip(estimated, 40, 72)),
                float(np.clip(estimated + 2 * self._grade_errors[block, face], 40, 72)))


@dataclass
class Asset:
    busy_left: float
    failed_until: float = 0.0
    failures: int = 0


@dataclass
class Truck(Asset):
    phase: str = "idle"
    left: float = 0.0
    location: int = CRUSHER
    destination: int = CRUSHER
    face: int = CRUSHER
    parcel: int = -1
    queued_at: float = 0.0


@dataclass
class Shovel(Asset):
    truck: int | None = None
    parcel: int = 0


@dataclass
class NearestTruck:
    reserve_hours: float = .75
    queue_cap: int = 3

    def assignments(self, sim):
        world = sim.world
        trucks = sim.trucks
        ready = {i for i, t in enumerate(trucks)
                 if t.phase in ("idle", "queue_load") and t.failed_until <= sim.now + EPS}
        if not ready:
            return
        outstanding = sum(world.payload[i] for i, t in enumerate(trucks)
                          if t.phase in ("loaded_travel", "queue_dump", "dumping"))
        occupied = sim.buffer + outstanding
        if occupied > self.reserve_hours * 60 * world.rate and occupied + min(world.payload) > world.maximum:
            return
        commitments = [sum(t.face == face and t.phase != "idle" for t in trucks)
                       for face in range(world.shovels)]
        preload = [sum(t.face == face and t.phase in ("empty_travel", "queue_load") for t in trucks)
                   for face in range(world.shovels)]
        while ready:
            choices = []
            for face, shovel in enumerate(sim.shovels):
                if shovel.failed_until > sim.now + EPS or sim.closed(face):
                    continue
                need = world.nominal_cycle / world.load_time[face] - commitments[face]
                for truck in ready:
                    t = trucks[truck]
                    staying = t.phase == "queue_load" and t.face == face
                    if staying or (preload[face] < self.queue_cap and occupied + world.payload[truck] <= world.maximum):
                        choices.append((-need, world.nominal_route(t.location, face), face, truck))
            if not choices:
                break
            _, _, face, truck = min(choices)
            ready.remove(truck)
            t = trucks[truck]
            if t.phase == "queue_load" and face == t.face:
                continue
            if t.phase == "queue_load":
                commitments[t.face] -= 1
                preload[t.face] -= 1
            commitments[face] += 1
            preload[face] += 1
            sim.assign(truck, face)


@dataclass
class Counters:
    truck_minutes: float = 0
    shovel_minutes: float = 0
    truck_down: float = 0
    shovel_down_or_closed: float = 0
    truck_queue_minutes: float = 0
    dump_queue_minutes: float = 0
    starved_minutes: float = 0
    initial_starvation: float = 0
    dry_tonnes: float = 0
    loaded_tonnes: float = 0
    profit: float = 0
    cycle_minutes: float = 0
    cycles: int = 0
    failures: list = field(default_factory=list)


class DispatchSim:
    """Advance exact continuous-time events, with no simulator RNG cursor."""

    def __init__(self, world):
        self.world = world
        self.now = 0.0
        self.trucks = [Truck(world.failure(0, i, 0)) for i in range(world.trucks)]
        self.shovels = [Shovel(world.failure(1, i, 0)) for i in range(world.shovels)]
        self.buffer = self.iron = 0.0
        self.running = self.started = False
        self.counters = Counters()
        self.cycle_start = [None] * world.trucks
        self.arrival_grades = []

    def closed(self, face):
        return any(start <= self.now < end for start, end in self.world.closures[face])

    def active_truck(self, truck):
        if truck.failed_until > self.now + EPS:
            return False
        if truck.phase == "loading":
            return self.shovels[truck.face].failed_until <= self.now + EPS and not self.closed(truck.face)
        return truck.phase in ("empty_travel", "loaded_travel", "dumping")

    def assign(self, index, face):
        t = self.trucks[index]
        if self.cycle_start[index] is None:
            self.cycle_start[index] = self.now
        t.face = t.destination = face
        if t.location == face:
            t.phase, t.queued_at = "queue_load", self.now
        else:
            t.phase = "empty_travel"
            ramp = sum(u.phase in ("empty_travel", "loaded_travel")
                       for j, u in enumerate(self.trucks) if j != index)
            t.left = self.world.travel(index, t.location, face, self.now, ramp)

    def _active(self):
        trucks = [i for i, truck in enumerate(self.trucks) if self.active_truck(truck)]
        shovels = {self.trucks[i].face for i in trucks if self.trucks[i].phase == "loading"}
        return trucks, shovels

    def _fail(self, kind, i, asset):
        duration = self.world.repair(kind, i, asset.failures)
        asset.failed_until = self.now + duration
        self.counters.failures.append((kind, i, self.now, duration))
        asset.failures += 1
        asset.busy_left = self.world.failure(kind, i, asset.failures)

    def _finish(self, index, t):
        world, counters = self.world, self.counters
        if t.phase == "empty_travel":
            t.location, t.phase, t.queued_at = t.destination, "queue_load", self.now
        elif t.phase == "loading":
            shovel = self.shovels[t.face]
            shovel.truck = None
            shovel.parcel += 1
            t.phase, t.destination = "loaded_travel", CRUSHER
            counters.loaded_tonnes += world.payload[index]
            counters.profit -= 10 * world.payload[index]
            ramp = sum(u.phase in ("empty_travel", "loaded_travel")
                       for j, u in enumerate(self.trucks) if j != index)
            t.left = world.travel(index, t.location, CRUSHER, self.now, ramp)
        elif t.phase == "loaded_travel":
            t.location, t.phase, t.queued_at = CRUSHER, "queue_dump", self.now
            self.arrival_grades.append((self.now, t.face, t.parcel, *world.grade(t.face, t.parcel)))
        else:
            tonnes = world.payload[index]
            if self.buffer + tonnes > world.maximum + EPS:
                raise RuntimeError("Crusher buffer overflow")
            self.buffer += tonnes
            self.iron += tonnes * world.grade(t.face, t.parcel)[1]
            counters.cycle_minutes += self.now - self.cycle_start[index]
            counters.cycles += 1
            self.cycle_start[index] = None
            t.phase, t.face = "idle", CRUSHER

    def _start_services(self):
        for face, shovel in enumerate(self.shovels):
            if shovel.truck is not None or self.closed(face) or shovel.failed_until > self.now + EPS:
                continue
            eligible = [(t.queued_at, i) for i, t in enumerate(self.trucks)
                        if t.phase == "queue_load" and t.face == face and t.failed_until <= self.now + EPS]
            if eligible:
                _, index = min(eligible)
                truck = self.trucks[index]
                shovel.truck = index
                truck.phase, truck.parcel = "loading", shovel.parcel
                truck.left = self.world.loading(face, truck.parcel, index, self.now)
        if any(t.phase == "dumping" for t in self.trucks):
            return
        eligible = [(t.queued_at, i) for i, t in enumerate(self.trucks)
                    if t.phase == "queue_dump" and t.failed_until <= self.now + EPS]
        if eligible:
            _, index = min(eligible)
            if self.buffer + self.world.payload[index] <= self.world.maximum + EPS:
                truck = self.trucks[index]
                truck.phase = "dumping"
                truck.left = self.world.dumping(truck.face, truck.parcel)

    def _run_crusher(self):
        if self.buffer <= EPS:
            self.running = False
            self.buffer = self.iron = 0.0
        if not self.running and self.buffer >= self.world.minimum - EPS:
            self.running = self.started = True

    def _next(self, active, shovels):
        world = self.world
        times = [END, min(END, (int(self.now / WINDOW + EPS) + 1) * WINDOW)]
        times.extend(self.now + min(self.trucks[i].left, self.trucks[i].busy_left) for i in active)
        times.extend(self.now + self.shovels[i].busy_left for i in shovels)
        times.extend(asset.failed_until for asset in (*self.trucks, *self.shovels)
                     if asset.failed_until > self.now + EPS)
        times.extend(edge for ranges in world.closures for interval in ranges
                     for edge in interval if edge > self.now + EPS)
        if self.running:
            times.append(self.now + self.buffer / world.rate)
            waiting = [(t.queued_at, i) for i, t in enumerate(self.trucks)
                       if t.phase == "queue_dump" and t.failed_until <= self.now + EPS]
            if waiting and not any(t.phase == "dumping" for t in self.trucks):
                _, i = min(waiting)
                overflow = self.buffer + world.payload[i] - world.maximum
                if overflow > EPS:
                    times.append(self.now + overflow / world.rate)
        return min(times)

    def _advance(self, dt, active, shovels):
        counts, world = self.counters, self.world
        counts.truck_minutes += dt * len(active)
        counts.shovel_minutes += dt * len(shovels)
        counts.truck_down += dt * sum(t.failed_until > self.now + EPS for t in self.trucks)
        counts.shovel_down_or_closed += dt * sum(s.failed_until > self.now + EPS or self.closed(face)
                                                 for face, s in enumerate(self.shovels))
        counts.truck_queue_minutes += dt * sum(t.phase == "queue_load" for t in self.trucks)
        counts.dump_queue_minutes += dt * sum(t.phase == "queue_dump" for t in self.trucks)
        working = len(active) + sum(t.phase in ("queue_load", "queue_dump")
                                    and t.failed_until <= self.now + EPS for t in self.trucks)
        counts.profit -= dt * working * 4
        if self.running:
            grade = self.iron / self.buffer
            tonnes = min(self.buffer, world.rate * dt)
            self.buffer -= tonnes
            self.iron -= tonnes * grade
            counts.dry_tonnes += tonnes
            band = max(0, 58 - grade, grade - 64)
            counts.profit += tonnes * (56 + 1.25 * (grade - 60) - 2 * band - 11)
        else:
            counts.starved_minutes += dt
            if not self.started:
                counts.initial_starvation += dt
        for i in active:
            self.trucks[i].left -= dt
            self.trucks[i].busy_left -= dt
        for face in shovels:
            self.shovels[face].busy_left -= dt

    def run(self, policy):
        while self.now < END - EPS:
            self._run_crusher()
            policy.assignments(self)
            self._start_services()
            active, shovels = self._active()
            target = self._next(active, shovels)
            if target < self.now - EPS:
                raise RuntimeError("Dispatch event time moved backwards")
            self._advance(max(0, target - self.now), active, shovels)
            self.now = target
            # Complete a service before handling a simultaneous failure. The
            # failure still occurs and pauses the next service for that asset.
            for i in active:
                truck = self.trucks[i]
                if truck.left <= EPS:
                    self._finish(i, truck)
                if truck.busy_left <= EPS:
                    self._fail(0, i, truck)
            for i in sorted(shovels):
                shovel = self.shovels[i]
                if shovel.busy_left <= EPS:
                    self._fail(1, i, shovel)
        return self.metrics()

    def metrics(self):
        c, w = self.counters, self.world
        return dict(seed=w.seed, shovels=w.shovels, trucks=w.trucks, nominal_cycle_min=w.nominal_cycle,
                    observed_cycle_min=c.cycle_minutes / c.cycles if c.cycles else None,
                    truck_utilisation=c.truck_minutes / (w.trucks * END),
                    truck_available_utilisation=c.truck_minutes / max(EPS, w.trucks * END - c.truck_down),
                    shovel_utilisation=c.shovel_minutes / (w.shovels * END),
                    shovel_available_utilisation=c.shovel_minutes / max(EPS, w.shovels * END - c.shovel_down_or_closed),
                    mean_shovel_queue=c.truck_queue_minutes / (w.shovels * END), dump_queue=c.dump_queue_minutes / END,
                    starvation_share=c.starved_minutes / END, first_startup_share=c.initial_starvation / END,
                    tonnes_per_hour=c.dry_tonnes * 60 / END, crusher_rating=w.rate * 60,
                    rated_fraction=c.dry_tonnes / (END * w.rate),
                    shovel_tonnes_per_hour=c.loaded_tonnes * 60 / (END * w.shovels),
                    profit=c.profit, truck_failures=sum(kind == 0 for kind, *_ in c.failures),
                    shovel_failures=sum(kind == 1 for kind, *_ in c.failures),
                    long_outage=any(duration > 360 for _, _, _, duration in c.failures),
                    long_outage_observed=any(min(END - start, duration) > 360
                                             for _, _, start, duration in c.failures),
                    repair_censored=any(start + duration > END for _, _, start, duration in c.failures))
