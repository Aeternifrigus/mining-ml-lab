"""Public-estimate ROM routing and reclaim for the Dispatch V3.2 pilot."""
from dataclasses import dataclass

from .dispatch_v3 import DispatchV3Sim, STEPS


class ROMControlSim(DispatchV3Sim):
    """Track inventory grades from load estimates and observed mass transfers."""

    def __init__(self, world, stress=False):
        super().__init__(world)
        self.stress = stress
        self.nominal_rate = world.plant_rate.copy()
        self.estimated_buffer_grade = [0.0, 0.0]
        self.estimated_rom_grade = [0.0, 0.0]
        self.rom_after_dump = [0.0, 0.0]
        self.reclaimed_tonnes = 0.0

    def _plant_step(self):
        if self.stress:
            self.world.plant_rate[:] = self.nominal_rate
            block, offset = divmod(int(self.minute), 240)
            if 90 <= offset < 150:
                self.world.plant_rate[block % 2] *= .35
        for plant in range(2):
            amount = self.rom_after_dump[plant] - self.rom[plant]
            if amount > 0:
                self.reclaimed_tonnes += amount
                grade = self.estimated_buffer_grade[plant]
                rom_grade = self.estimated_rom_grade[plant]
                self.estimated_buffer_grade[plant] = (
                    grade + amount / self.buffer[plant] * (rom_grade - grade)
                )
            self.rom_after_dump[plant] = self.rom[plant]
        super()._plant_step()

    def _finish_dump(self, index):
        truck = self.trucks[index]
        lane = truck.destination
        plant = lane % 2
        inventory = self.buffer if lane < 2 else self.rom
        grades = self.estimated_buffer_grade if lane < 2 else self.estimated_rom_grade
        previous = inventory[plant]
        estimate = truck.estimate
        super()._finish_dump(index)
        if inventory[plant] > previous:
            grades[plant] += (inventory[plant] - previous) / inventory[plant] * (
                estimate - grades[plant]
            )
        if lane >= 2:
            self.rom_after_dump[plant] = inventory[plant]

    def metrics(self):
        result = super().metrics()
        result["reclaimed_tonnes"] = float(
            self.reclaimed_tonnes + sum(self.rom_after_dump - self.rom)
        )
        return result


@dataclass
class InventoryRule:
    weighted: object
    deposit_fraction: float
    reclaim_minutes: int

    def assignments(self, sim):
        return self.weighted.assignments(sim)

    def destination(self, sim, index):
        return self.weighted.destination(sim, index)

    def reclaim(self, sim, plant):
        return sim.buffer[plant] < self.reclaim_minutes * sim.world.plant_rate[plant]

    def __post_init__(self):
        self.weighted.rom_threshold = self.deposit_fraction


@dataclass
class ROMPlanner:
    weighted: object
    horizon: int
    reserve_minutes: int

    def assignments(self, sim):
        return self.weighted.assignments(sim)

    def _forecast(self, sim, plant, load=None, reclaim_now=None):
        """Project public commitments in five-minute buckets at the current band."""
        rate = float(sim.world.plant_rate[plant])
        capacity = float(sim.world.plant_capacity[plant])
        rom_capacity = float(sim.world.rom_capacity[plant])
        buffer, rom = float(sim.buffer[plant]), float(sim.rom[plant])
        iron = buffer * sim.estimated_buffer_grade[plant]
        rom_iron = rom * sim.estimated_rom_grade[plant]
        band_low, band_high = sim._band(plant)
        duration = min(self.horizon, STEPS - int(sim.minute) - 1)
        bins = [[0.0, 0.0, 0.0, 0.0] for _ in range((duration + 4) // 5)]

        def arrival(minutes, lane, tonnes, grade):
            bucket = int(minutes) // 5
            if bucket < len(bins):
                bins[bucket][lane] += tonnes
                bins[bucket][lane + 1] += tonnes * grade

        for index, truck in enumerate(sim.trucks):
            if truck.destination not in (plant, plant + 2):
                continue
            if truck.phase not in ("to_dest", "queue_dump", "dumping") or truck.down > 0:
                continue
            travel = 0
            if truck.phase == "to_dest":
                travel = sim.world.nominal_route(index, truck.face, plant, loaded=True) / 2
            arrival(travel + 2, 0 if truck.destination == plant else 2,
                    truck.payload, truck.estimate)

        if load is not None:
            index, to_rom = load
            truck = sim.trucks[index]
            travel = sim.world.nominal_route(index, truck.face, plant, loaded=True)
            arrival(travel + 2, 2 if to_rom else 0, truck.payload, truck.estimate)

        profit = 0.0
        if reclaim_now and rom > 0:
            amount = min(100.0, rom, capacity - buffer)
            grade = rom_iron / rom
            buffer, iron = buffer + amount, iron + amount * grade
            rom, rom_iron = rom - amount, rom_iron - amount * grade
            profit -= 2.5 * amount

        for bucket, (direct, direct_iron, deposit, deposit_iron) in enumerate(bins):
            minutes = min(5, duration - 5 * bucket)
            if direct:
                accepted = min(direct, capacity - buffer)
                buffer += accepted
                iron += direct_iron * accepted / direct
            if deposit:
                accepted = min(deposit, rom_capacity - rom)
                rom += accepted
                rom_iron += deposit_iron * accepted / deposit
            if (bucket > 0 or reclaim_now is None) and rom > 0 and buffer < self.reserve_minutes * rate:
                amount = min(rom, 100.0 * minutes, capacity - buffer,
                             self.reserve_minutes * rate - buffer)
                grade = rom_iron / rom
                buffer, iron = buffer + amount, iron + amount * grade
                rom, rom_iron = rom - amount, rom_iron - amount * grade
                profit -= 2.5 * amount
            processed = min(buffer, rate * minutes)
            if processed:
                grade = iron / buffer
                off_band = max(0.0, band_low - grade, grade - band_high)
                profit += processed * (75 + 1.5 * (grade - 60) - 12 * off_band)
                buffer -= processed
                iron -= processed * grade
        return profit

    def destination(self, sim, index):
        truck = sim.trucks[index]
        choices = []
        for plant in range(2):
            yard = sim.yard(plant)
            baseline = self._forecast(sim, plant)
            travel = sim.world.nominal_route(index, truck.face, plant, loaded=True)
            for to_rom in (False, True):
                if to_rom and yard["rom"] + yard["rom_committed"] + truck.payload > yard["rom_capacity"]:
                    continue
                value = self._forecast(sim, plant, (index, to_rom)) - baseline
                choices.append((value - .1 * travel * truck.payload, plant + 2 * to_rom))
        return max(choices, key=lambda choice: choice[0])[1]

    def reclaim(self, sim, plant):
        if sim.buffer[plant] >= sim.world.plant_capacity[plant]:
            return False
        return self._forecast(sim, plant, reclaim_now=True) > self._forecast(
            sim, plant, reclaim_now=False
        ) + 1e-6
