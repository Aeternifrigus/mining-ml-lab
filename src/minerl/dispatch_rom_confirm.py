"""Information-matched controllers for the ROM confirmation."""
from dataclasses import dataclass, field
from time import perf_counter_ns

import numpy as np

from .dispatch_rom_control import ROMPlanner


@dataclass(frozen=True)
class PublicTruck:
    phase: str
    destination: int
    face: int
    down: bool
    payload: float
    estimate: float


@dataclass(frozen=True)
class PublicRoutes:
    loaded_route: np.ndarray
    truck_speed: tuple
    plant_rate: tuple
    plant_capacity: tuple
    rom_capacity: tuple

    def nominal_route(self, truck, face, plant, loaded=True):
        return self.loaded_route[face][plant] / self.truck_speed[truck]


class PublicROMState:
    """Copy the approved observation fields without retaining a simulator reference."""

    def __init__(self, sim):
        world = sim.world
        self.world = PublicRoutes(
            world.loaded_route.copy(), tuple(world.truck_speed),
            tuple(world.plant_rate), tuple(world.plant_capacity), tuple(world.rom_capacity),
        )
        self.minute = sim.minute
        self.trucks = tuple(PublicTruck(t.phase, t.destination, t.face, t.down > 0,
                                       t.payload, t.estimate) for t in sim.trucks)
        self.buffer = tuple(sim.buffer)
        self.rom = tuple(sim.rom)
        self.estimated_buffer_grade = tuple(sim.estimated_buffer_grade)
        self.estimated_rom_grade = tuple(sim.estimated_rom_grade)
        self.bands = tuple(sim._band(plant) for plant in range(2))

    def _band(self, plant):
        return self.bands[plant]

    def yard(self, plant):
        direct = rom = 0
        for truck in self.trucks:
            if truck.phase in ("to_dest", "queue_dump", "dumping"):
                if truck.destination == plant:
                    direct += truck.payload
                elif truck.destination == plant + 2:
                    rom += truck.payload
        return dict(buffer=self.buffer[plant], capacity=self.world.plant_capacity[plant],
                    rate=self.world.plant_rate[plant], rom=self.rom[plant],
                    rom_capacity=self.world.rom_capacity[plant],
                    direct_committed=direct, rom_committed=rom, band=self.bands[plant])


@dataclass
class ForecastRule:
    weighted: object
    reserve: int
    width: int
    lookahead: int
    reclaiming: list = field(default_factory=lambda: [False, False])

    def projected(self, state, plant):
        minutes = self.lookahead
        rate = state.world.plant_rate[plant]
        tonnes = max(0.0, state.buffer[plant] - rate * minutes)
        iron = tonnes * state.estimated_buffer_grade[plant]
        for index, truck in enumerate(state.trucks):
            if truck.destination != plant or truck.down:
                continue
            if truck.phase in ("queue_dump", "dumping"):
                arrival = 2
            elif truck.phase == "to_dest":
                arrival = 2 + state.world.nominal_route(index, truck.face, plant) / 2
            else:
                continue
            if arrival <= minutes:
                tonnes += truck.payload
                iron += truck.payload * truck.estimate
        return tonnes, iron

    def destination(self, state, index):
        truck = state.trucks[index]
        choices = []
        for plant in range(2):
            yard = state.yard(plant)
            tonnes, iron = self.projected(state, plant)
            combined = (iron + truck.payload * truck.estimate) / (tonnes + truck.payload)
            low, high = yard["band"]
            off = max(0.0, low - combined, combined - high)
            pressure = (tonnes + truck.payload) / yard["capacity"]
            travel = state.world.nominal_route(index, truck.face, plant)
            score = 12 * off + 8 * pressure + self.weighted.distance_weight * travel
            score += 12 * max(0.0, pressure - self.weighted.reserve)
            choices.append((score, plant, off, pressure, tonnes, yard))
        _, plant, off, pressure, tonnes, yard = min(choices)
        space = yard["rom"] + yard["rom_committed"] + truck.payload <= yard["rom_capacity"]
        if space and (pressure > 1 or (off > 0 and tonnes >= self.reserve * yard["rate"])):
            return plant + 2
        return plant

    def reclaim(self, state, plant):
        tonnes, _ = self.projected(state, plant)
        limit = self.reserve + self.width * self.reclaiming[plant]
        self.reclaiming[plant] = tonnes < limit * state.world.plant_rate[plant]
        return self.reclaiming[plant]


class MatchedPolicy:
    def __init__(self, weighted, routing, reclaim):
        self.weighted = weighted
        self.routing = routing
        self.reclaimer = reclaim
        self.latencies = {"routing": [], "reclaim": []}

    def assignments(self, sim):
        return self.weighted.assignments(sim)

    def destination(self, sim, index):
        started = perf_counter_ns()
        lane = self.routing.destination(PublicROMState(sim), index)
        self.latencies["routing"].append(perf_counter_ns() - started)
        return lane

    def reclaim(self, sim, plant):
        started = perf_counter_ns()
        decision = self.reclaimer.reclaim(PublicROMState(sim), plant)
        self.latencies["reclaim"].append(perf_counter_ns() - started)
        return decision


def make_controller(weighted, name, planner_config=(), rule_config=(), best_rule="weighted"):
    if name == "weighted":
        return MatchedPolicy(weighted, weighted, weighted)
    rule = ForecastRule(weighted, *rule_config) if rule_config else weighted
    if name == "rule":
        return MatchedPolicy(weighted, rule, rule)
    planner = ROMPlanner(weighted, *planner_config)
    fallback = rule if best_rule == "rule" else weighted
    routing = fallback if name == "reclaim_only" else planner
    reclaim = fallback if name == "routing_only" else planner
    return MatchedPolicy(weighted, routing, reclaim)
