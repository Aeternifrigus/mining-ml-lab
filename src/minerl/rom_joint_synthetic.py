"""Public joint ROM control in a separate synthetic regime simulator."""
from dataclasses import dataclass, replace

import numpy as np

from .dispatch_rom_confirm import ForecastRule, MatchedPolicy, PublicROMState
from .dispatch_rom_control import ROMControlSim
from .dispatch_v3 import DispatchV3World, STEPS


class RegimeWorld(DispatchV3World):
    def __init__(self, seed, severe):
        super().__init__(seed, 6)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 48119]))
        independent = rng.random((STEPS // 5, 3)) < .06
        states = np.logical_xor.accumulate(independent, axis=0) ^ rng.integers(0, 2, size=3).astype(bool)
        self.rates = self.plant_rate * (1 - (.45 if severe else .15) * states[:, :2])
        delay = np.maximum(0, np.arange(len(states)) - 2)
        reports = self.rates[delay] / self.plant_rate + rng.normal(0, .08, (len(states), 2))
        self.reports = self.plant_rate * np.clip(reports, .40, 1.15)
        self.ore_offsets = np.where(states[:, 2], 1, -1) * (2.25 if severe else .75)
        self.window = 0

    def grade(self, face, parcel):
        estimate, truth = super().grade(face, parcel)
        offset = self.ore_offsets[self.window] * (1 if face % 2 == 0 else -1)
        return float(np.clip(estimate + offset, 45, 70)), float(np.clip(truth + offset, 45, 70))


class RegimeSim(ROMControlSim):
    def _plant_step(self):
        self.world.window = int(self.minute) // 5
        self.world.plant_rate[:] = self.world.rates[self.world.window]
        super()._plant_step()

    def metrics(self):
        row = super().metrics()
        row["world"] = "rom_joint_synthetic"
        row["nominal_plant_capacity_tph"] = float(60 * sum(self.nominal_rate))
        return row


class ReportingState(PublicROMState):
    def __init__(self, sim):
        super().__init__(sim)
        window = int(sim.minute) // 5
        current = tuple(sim.world.reports[window])
        # Each completed window contributes only the report available at that time.
        self.report_history = tuple(tuple(sim.world.reports[i]) for i in range(max(0, window - 4), window))
        self.world = replace(self.world, plant_rate=current)

    def smooth(self):
        reports = (*self.report_history, self.world.plant_rate)
        self.world = replace(self.world, plant_rate=tuple(np.mean(reports, axis=0)))
        return self


def off_band(grade, band):
    return max(0.0, band[0] - grade, grade - band[1])


class BlendRule(ForecastRule):
    def destination(self, state, index):
        state.smooth()
        truck = state.trucks[index]
        options = []
        for plant in range(2):
            yard = state.yard(plant)
            tonnes, iron = self.projected(state, plant)
            combined = (iron + truck.estimate * truck.payload) / (tonnes + truck.payload)
            deviation = off_band(combined, yard["band"])
            previous = off_band(iron / tonnes, yard["band"]) if tonnes else deviation
            pressure = (tonnes + truck.payload) / yard["capacity"]
            travel = state.world.nominal_route(index, truck.face, plant)
            score = 12 * deviation + 8 * pressure + self.weighted.distance_weight * travel
            score += 12 * max(0.0, pressure - self.weighted.reserve)
            options.append((score, plant, pressure, deviation - previous, tonnes))
        _, plant, pressure, change, tonnes = min(options)
        yard = state.yard(plant)
        space = yard["rom"] + yard["rom_committed"] + truck.payload <= yard["rom_capacity"]
        divert = pressure > 1 or (tonnes >= self.reserve * yard["rate"] and change > 0)
        return plant + 2 * bool(space and divert)

    def reclaim(self, state, plant):
        state.smooth()
        tonnes, iron = self.projected(state, plant)
        if tonnes < self.reserve * state.world.plant_rate[plant]:
            return True
        buffer = state.buffer[plant]
        amount = min(100.0, state.rom[plant], state.world.plant_capacity[plant] - buffer)
        if amount <= 0 or buffer <= 0:
            return False
        grade = state.estimated_buffer_grade[plant]
        mixed = (buffer * grade + amount * state.estimated_rom_grade[plant]) / (buffer + amount)
        band = state.bands[plant]
        return off_band(mixed, band) < off_band(grade, band)


@dataclass
class JointPlanner:
    weighted: object
    horizon: int
    reserve: int

    def _arrivals(self, state, plant, duration):
        bins = [[0.0, 0.0, 0.0, 0.0] for _ in range((duration + 4) // 5)]
        for index, truck in enumerate(state.trucks):
            if truck.destination not in (plant, plant + 2) or truck.down:
                continue
            if truck.phase not in ("to_dest", "queue_dump", "dumping"):
                continue
            delay = 2.0
            if truck.phase == "to_dest":
                delay += state.world.nominal_route(index, truck.face, plant) / 2
            if delay < duration:
                lane = 0 if truck.destination == plant else 2
                bucket = bins[int(delay) // 5]
                bucket[lane] += truck.payload
                bucket[lane + 1] += truck.payload * truck.estimate
        return bins

    def _project(self, state, plant, duration, bins, first=None):
        rate = state.world.plant_rate[plant]
        capacity = state.world.plant_capacity[plant]
        rom_capacity = state.world.rom_capacity[plant]
        band = state.bands[plant]
        buffer, rom = state.buffer[plant], state.rom[plant]
        iron = buffer * state.estimated_buffer_grade[plant]
        rom_iron = rom * state.estimated_rom_grade[plant]
        backlog = [0.0, 0.0, 0.0, 0.0]
        profit = 0.0
        for minute in range(duration + 1):
            # For a reclaim decision, minute zero is the already observed plant state.
            if first is None and minute == 0:
                continue
            if minute > 0:
                processed = min(buffer, rate)
                if processed > 0:
                    grade = iron / buffer
                    profit += processed * (75 + 1.5 * (grade - 60) - 12 * off_band(grade, band))
                    buffer -= processed
                    iron -= processed * grade
                if (minute - 1) % 5 == 0:
                    arrivals = bins[(minute - 1) // 5]
                    for i in range(4):
                        backlog[i] += arrivals[i]
                if backlog[0] > 0 and buffer < capacity:
                    accepted = min(backlog[0], capacity - buffer)
                    accepted_iron = backlog[1] * accepted / backlog[0]
                    buffer += accepted
                    iron += accepted_iron
                    backlog[0] -= accepted
                    backlog[1] -= accepted_iron
                if backlog[2] > 0 and rom < rom_capacity:
                    accepted = min(backlog[2], rom_capacity - rom)
                    accepted_iron = backlog[3] * accepted / backlog[2]
                    rom += accepted
                    rom_iron += accepted_iron
                    backlog[2] -= accepted
                    backlog[3] -= accepted_iron
            if rom <= 0 or buffer >= capacity or minute == duration:
                continue
            amount = min(100.0, rom, capacity - buffer)
            grade = rom_iron / rom
            beneficial = buffer > 0 and off_band((iron + amount * grade) / (buffer + amount), band) < (
                off_band(iron / buffer, band)
            )
            reclaim = first if minute == 0 else buffer < self.reserve * rate or beneficial
            if reclaim:
                buffer += amount
                iron += amount * grade
                rom -= amount
                rom_iron -= amount * grade
                profit -= 2.5 * amount
        return profit

    def destination(self, state, index):
        state.smooth()
        duration = min(self.horizon, STEPS - int(state.minute) - 1)
        truck = state.trucks[index]
        best = (-float("inf"), 0)
        for plant in range(2):
            bins = self._arrivals(state, plant, duration)
            baseline = self._project(state, plant, duration, bins)
            travel = state.world.nominal_route(index, truck.face, plant)
            delay = travel + 2
            yard = state.yard(plant)
            for to_rom in (False, True):
                if to_rom and yard["rom"] + yard["rom_committed"] + truck.payload > yard["rom_capacity"]:
                    continue
                value = baseline
                if delay < duration:
                    bucket = bins[int(delay) // 5]
                    lane = 2 if to_rom else 0
                    bucket[lane] += truck.payload
                    bucket[lane + 1] += truck.payload * truck.estimate
                    value = self._project(state, plant, duration, bins)
                    bucket[lane] -= truck.payload
                    bucket[lane + 1] -= truck.payload * truck.estimate
                score = value - baseline - .1 * travel * truck.payload
                if score > best[0]:
                    best = score, plant + 2 * to_rom
        return best[1]

    def reclaim(self, state, plant):
        if state.rom[plant] <= 0 or state.buffer[plant] >= state.world.plant_capacity[plant]:
            return False
        state.smooth()
        duration = min(self.horizon, STEPS - int(state.minute) - 1)
        bins = self._arrivals(state, plant, duration)
        return self._project(state, plant, duration, bins, True) > (
            self._project(state, plant, duration, bins, False) + 1e-6
        )


class PublicJointPolicy(MatchedPolicy):
    def destination(self, sim, index):
        from time import perf_counter_ns

        started = perf_counter_ns()
        lane = self.routing.destination(ReportingState(sim), index)
        self.latencies["routing"].append(perf_counter_ns() - started)
        return lane

    def reclaim(self, sim, plant):
        from time import perf_counter_ns

        started = perf_counter_ns()
        choice = self.reclaimer.reclaim(ReportingState(sim), plant)
        self.latencies["reclaim"].append(perf_counter_ns() - started)
        return choice


def controller(weighted, name, setting):
    if name == "weighted":
        return PublicJointPolicy(weighted, weighted, weighted)
    if name == "rule":
        lookahead, reserve = setting
        rule = BlendRule(weighted, reserve, 5, lookahead)
        return PublicJointPolicy(weighted, rule, rule)
    horizon, reserve = setting
    planner = JointPlanner(weighted, horizon, reserve)
    return PublicJointPolicy(weighted, planner, weighted if name == "routing" else planner)
