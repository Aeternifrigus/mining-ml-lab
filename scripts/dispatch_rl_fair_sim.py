"""Interruptible minute loop for Phase 5, matching DispatchV3Sim.run."""
import time

from dispatch_rom_routing_v2 import AccountingSim
from minerl.dispatch_v3 import ACTION_INTERVAL, STEP, STEPS


class FairSim(AccountingSim):
    def __init__(self, world, stress):
        super().__init__(world, stress)
        self.next_step = 0

    def advance(self, policy, minutes):
        """Advance an existing mine and return true at its original terminal step."""
        self.policy = policy
        stop = min(STEPS, self.next_step + minutes)
        for step in range(self.next_step, stop):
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
        self.next_step = stop
        return stop == STEPS

