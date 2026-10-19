"""Public ROM routing projection with carry-over receiving queues."""
from minerl.dispatch_rom_control import ROMPlanner
from minerl.dispatch_v3 import STEPS


class RoutingPlanner(ROMPlanner):
    def _forecast(self, sim, plant, load=None, reclaim_now=None):
        rate = float(sim.world.plant_rate[plant])
        capacity = float(sim.world.plant_capacity[plant])
        rom_capacity = float(sim.world.rom_capacity[plant])
        buffer, rom = float(sim.buffer[plant]), float(sim.rom[plant])
        iron = buffer * sim.estimated_buffer_grade[plant]
        rom_iron = rom * sim.estimated_rom_grade[plant]
        low, high = sim._band(plant)
        duration = min(self.horizon, STEPS - int(sim.minute) - 1)
        bins = [[0.0, 0.0, 0.0, 0.0] for _ in range((duration + 4) // 5)]

        def arrival(minutes, lane, tonnes, grade):
            if minutes < duration:
                bucket = bins[int(minutes) // 5]
                bucket[lane] += tonnes
                bucket[lane + 1] += tonnes * grade

        for index, truck in enumerate(sim.trucks):
            if truck.destination not in (plant, plant + 2):
                continue
            if truck.phase not in ("to_dest", "queue_dump", "dumping") or truck.down:
                continue
            travel = 0.0
            if truck.phase == "to_dest":
                travel = sim.world.nominal_route(index, truck.face, plant) / 2
            arrival(travel + 2, 0 if truck.destination == plant else 2,
                    truck.payload, truck.estimate)
        if load is not None:
            index, to_rom = load
            truck = sim.trucks[index]
            travel = sim.world.nominal_route(index, truck.face, plant)
            arrival(travel + 2, 2 if to_rom else 0, truck.payload, truck.estimate)

        profit = 0.0
        direct = direct_iron = deposit = deposit_iron = 0.0
        for bucket, arrivals in enumerate(bins):
            direct += arrivals[0]
            direct_iron += arrivals[1]
            deposit += arrivals[2]
            deposit_iron += arrivals[3]
            if direct > 0:
                accepted = min(direct, max(0.0, capacity - buffer))
                accepted_iron = direct_iron * accepted / direct
                buffer += accepted
                iron += accepted_iron
                direct -= accepted
                direct_iron -= accepted_iron
            if deposit > 0:
                accepted = min(deposit, max(0.0, rom_capacity - rom))
                accepted_iron = deposit_iron * accepted / deposit
                rom += accepted
                rom_iron += accepted_iron
                deposit -= accepted
                deposit_iron -= accepted_iron
            for _ in range(min(5, duration - 5 * bucket)):
                processed = min(buffer, rate)
                if processed > 0:
                    grade = iron / buffer
                    off_band = max(0.0, low - grade, grade - high)
                    profit += processed * (75 + 1.5 * (grade - 60) - 12 * off_band)
                    buffer -= processed
                    iron -= processed * grade
                if rom > 0 and buffer < 30 * rate:
                    amount = min(rom, 100.0, max(0.0, capacity - buffer))
                    grade = rom_iron / rom
                    buffer += amount
                    iron += amount * grade
                    rom -= amount
                    rom_iron -= amount * grade
                    profit -= 2.5 * amount
        return profit
