"""Dispatch V2 adds a separate ROM receiving and reclaim path to dispatch."""
from dataclasses import dataclass
import heapq

from .dispatch import CRUSHER, END, EPS, DispatchSim, NearestTruck

WORLD = "dispatch_v2"
DIRECT, ROM = "direct", "rom"
ROM_DUMP_FACTOR = 1.15
ROM_HOURS = 2
BATCH_TONNES = 40
BATCH_MINUTES = 2
REHANDLE_COST = 2.5
ASSAY_MINUTES = 15


@dataclass(frozen=True)
class YardObservation:
    """Information available to the direct/ROM/reclaim policy."""

    buffer: float
    minimum: float
    maximum: float
    crusher_rate: float
    direct_committed: float
    rom_tonnes: float
    rom_committed: float
    rom_capacity: float


@dataclass
class ROMNearestTruck(NearestTruck):
    def lane(self, yard: YardObservation, estimated_grade: float, payload: float):
        incoming = yard.buffer + yard.direct_committed
        off_band = estimated_grade < 58 or estimated_grade > 64
        rom_space = yard.rom_tonnes + yard.rom_committed + payload <= yard.rom_capacity + EPS
        if rom_space and (incoming + payload > yard.maximum or (off_band and incoming >= yard.minimum)):
            return ROM
        return DIRECT

    def reclaim(self, yard: YardObservation):
        return yard.buffer < 30 * yard.crusher_rate


class ROMDispatchSim(DispatchSim):
    def __init__(self, world):
        super().__init__(world)
        self.direct_positions = 2 if world.shovels >= 4 else 1
        self.rom_capacity = ROM_HOURS * 60 * world.rate
        self.rom_tonnes = self._rom_iron = 0.0
        self.receiving_lanes = {}
        self.assays = []
        self._pending_assays = []
        self._latest_grade_error = {}
        self._reclaim_batch = None
        self.rom_deposited = self.rom_reclaimed = self.rehandle_cost = 0.0
        self.direct_dumped = 0.0
        self.rom_queue_minutes = 0.0

    def yard_observation(self):
        def committed(lane):
            return sum(self.world.payload[i] for i, assigned in self.receiving_lanes.items() if assigned == lane)

        return YardObservation(
            self.buffer, self.world.minimum, self.world.maximum, self.world.rate,
            committed(DIRECT), self.rom_tonnes, committed(ROM), self.rom_capacity,
        )

    def _finish(self, index, truck):
        if truck.phase == "loaded_travel":
            estimate, _ = self.world.grade(truck.face, truck.parcel)
            estimate += self._latest_grade_error.get(truck.face, 0)
            lane = self.policy.lane(self.yard_observation(), estimate, self.world.payload[index])
            if lane not in (DIRECT, ROM):
                raise ValueError(f"Unknown receiving lane: {lane}")
            self.receiving_lanes[index] = lane
            truck.location, truck.phase, truck.queued_at = CRUSHER, "queue_dump", self.now
            return
        if truck.phase != "dumping":
            super()._finish(index, truck)
            return
        lane = self.receiving_lanes.pop(index)
        face, parcel = truck.face, truck.parcel
        estimate, true = self.world.grade(face, parcel)
        tonnes = self.world.payload[index]
        if lane == DIRECT:
            super()._finish(index, truck)
            self.direct_dumped += tonnes
        else:
            if self.rom_tonnes + tonnes > self.rom_capacity + EPS:
                raise RuntimeError("ROM capacity exceeded")
            self.rom_tonnes += tonnes
            self._rom_iron += tonnes * true
            self.rom_deposited += tonnes
            self.counters.cycle_minutes += self.now - self.cycle_start[index]
            self.counters.cycles += 1
            self.cycle_start[index] = None
            truck.phase, truck.face = "idle", CRUSHER
        heapq.heappush(self._pending_assays, (self.now + ASSAY_MINUTES, face, parcel, estimate, true))

    def _run_crusher(self):
        while self._pending_assays and self._pending_assays[0][0] <= self.now + EPS:
            report = heapq.heappop(self._pending_assays)
            self.assays.append(report)
            _, face, _, estimate, true = report
            self._latest_grade_error[face] = true - estimate
        if self._reclaim_batch and self._reclaim_batch[0] <= self.now + EPS:
            _, tonnes, iron = self._reclaim_batch
            self.buffer += tonnes
            self.iron += iron
            self.rom_reclaimed += tonnes
            self._reclaim_batch = None
        super()._run_crusher()

    def _reserved(self, lane):
        tonnes = sum(self.world.payload[i] for i, assigned in self.receiving_lanes.items()
                     if assigned == lane and self.trucks[i].phase == "dumping")
        if lane == DIRECT and self._reclaim_batch:
            tonnes += self._reclaim_batch[1]
        return tonnes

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

        for lane, count, inventory, capacity in ((DIRECT, self.direct_positions, self.buffer, self.world.maximum),
                                                 (ROM, 1, self.rom_tonnes, self.rom_capacity)):
            occupied = sum(assigned == lane and self.trucks[i].phase == "dumping"
                           for i, assigned in self.receiving_lanes.items())
            queue = sorted((self.trucks[i].queued_at, i) for i, assigned in self.receiving_lanes.items()
                           if assigned == lane and self.trucks[i].phase == "queue_dump"
                           and self.trucks[i].failed_until <= self.now + EPS)
            available = capacity - inventory - self._reserved(lane)
            for _, index in queue[:count - occupied]:
                tonnes = self.world.payload[index]
                if tonnes > available + EPS:
                    break
                available -= tonnes
                truck = self.trucks[index]
                truck.phase = "dumping"
                truck.left = self.world.dumping(truck.face, truck.parcel) * (ROM_DUMP_FACTOR if lane == ROM else 1)

        if not self._reclaim_batch and self.rom_tonnes > EPS and self.policy.reclaim(self.yard_observation()):
            tonnes = min(BATCH_TONNES, self.rom_tonnes)
            if self.buffer + self._reserved(DIRECT) + tonnes <= self.world.maximum + EPS:
                iron = tonnes * self._rom_iron / self.rom_tonnes
                self.rom_tonnes -= tonnes
                self._rom_iron -= iron
                self._reclaim_batch = self.now + BATCH_MINUTES, tonnes, iron
                cost = REHANDLE_COST * tonnes
                self.rehandle_cost += cost
                self.counters.profit -= cost

    def _next(self, active, shovels):
        target = super()._next(active, shovels)
        if self._reclaim_batch:
            target = min(target, self._reclaim_batch[0])
        if self._pending_assays:
            target = min(target, self._pending_assays[0][0])
        if self.running:
            waiting = [(self.trucks[i].queued_at, i) for i, lane in self.receiving_lanes.items()
                       if lane == DIRECT and self.trucks[i].phase == "queue_dump"
                       and self.trucks[i].failed_until <= self.now + EPS]
            occupied = sum(lane == DIRECT and self.trucks[i].phase == "dumping"
                           for i, lane in self.receiving_lanes.items())
            if waiting and occupied < self.direct_positions:
                _, index = min(waiting)
                overflow = self.buffer + self._reserved(DIRECT) + self.world.payload[index] - self.world.maximum
                if overflow > EPS:
                    target = min(target, self.now + overflow / self.world.rate)
            if self.rom_tonnes > EPS and not self._reclaim_batch:
                excess = self.buffer - 30 * self.world.rate
                if excess > EPS:
                    target = min(target, self.now + excess / self.world.rate)
        return target

    def _advance(self, dt, active, shovels):
        self.rom_queue_minutes += dt * sum(lane == ROM and self.trucks[i].phase == "queue_dump"
                                           for i, lane in self.receiving_lanes.items())
        super()._advance(dt, active, shovels)

    def run(self, policy):
        self.policy = policy
        return super().run(policy)

    def metrics(self):
        batch = self._reclaim_batch[1] if self._reclaim_batch else 0
        return dict(super().metrics(), direct_positions=self.direct_positions,
                    direct_dumped=self.direct_dumped, rom_deposited=self.rom_deposited,
                    rom_reclaimed=self.rom_reclaimed, rehandle_cost=self.rehandle_cost,
                    rom_terminal=self.rom_tonnes, in_reclaim_terminal=batch, assays_released=len(self.assays),
                    rom_dump_queue=self.rom_queue_minutes / END, crusher_buffer_terminal=self.buffer)
