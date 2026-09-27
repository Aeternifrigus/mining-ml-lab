import pytest

from minerl.dispatch import DispatchWorld
from minerl.dispatch_rom import ASSAY_MINUTES, REHANDLE_COST, ROM, ROMDispatchSim, ROMNearestTruck


class SendToROM(ROMNearestTruck):
    def lane(self, yard, estimated_grade, payload):
        return ROM


@pytest.mark.parametrize("size", [1, 2, 4, 6])
def test_parallel_receiving_and_rom_preserve_tonnage(size):
    world = DispatchWorld(100, size)
    sim = ROMDispatchSim(world)
    result = sim.run(ROMNearestTruck())
    assert result["direct_positions"] == (2 if size >= 4 else 1)
    assert result["tonnes_per_hour"] > 0
    assert sim.buffer == pytest.approx(sim.direct_dumped + sim.rom_reclaimed - sim.counters.dry_tonnes)
    assert result["rom_deposited"] == pytest.approx(
        result["rom_reclaimed"] + result["rom_terminal"] + result["in_reclaim_terminal"])
    assert result["rehandle_cost"] == pytest.approx(
        REHANDLE_COST * (result["rom_reclaimed"] + result["in_reclaim_terminal"]))
    assert 0 <= sim.buffer <= world.maximum
    assert 0 <= sim.rom_tonnes <= sim.rom_capacity


def test_separate_rom_path_and_assay_release():
    world = DispatchWorld(101, 2)
    sim = ROMDispatchSim(world)
    sim.policy = SendToROM()
    t = sim.trucks[0]
    t.face, t.parcel, t.phase = 0, 0, "loaded_travel"
    sim.cycle_start[0] = 0
    sim._finish(0, t)
    assert sim.receiving_lanes[0] == ROM
    assert sim.assays == [] and sim._pending_assays == []
    t.phase = "dumping"
    sim._finish(0, t)
    assert sim.buffer == 0 and sim.rom_tonnes == world.payload[0]
    sim.now = ASSAY_MINUTES - 1
    sim._run_crusher()
    assert sim.assays == []
    sim.now = ASSAY_MINUTES
    sim._run_crusher()
    assert sim.assays[0][3:] == world.grade(0, 0)
