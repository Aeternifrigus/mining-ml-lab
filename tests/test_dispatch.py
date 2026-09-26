import pytest

from minerl.dispatch import CRUSHER, DispatchSim, DispatchStreams, DispatchWorld, NearestTruck, SIZES


def test_each_stream_has_stable_physical_addresses_in_any_call_order():
    keys = [(stream, (1, 2)) for stream in DispatchStreams.STREAMS]
    original, reordered = DispatchStreams(51), DispatchStreams(51)
    expected = {(stream, coords): original.generator(stream, *coords).random()
                for stream, coords in keys}
    assert len(set(expected.values())) == len(keys)
    for stream, coords in reversed(keys):
        reordered.generator(stream, 7, 1, 4).normal(size=20)
        assert reordered.generator(stream, *coords).random() == expected[(stream, coords)]
        assert reordered.generator(stream, 2, 1).random() != expected[(stream, coords)]


def test_grade_field_expansion_does_not_change_previously_addressed_blocks():
    world = DispatchWorld(52, 4)
    check = world.grade(1, 5)
    world.grade(2, 12 * 65)
    assert world.grade(1, 5) == check
    other = DispatchWorld(52, 4)
    other.grade(2, 12 * 65)
    assert other.grade(1, 5) == check


class HoldFirst(NearestTruck):
    def assignments(self, sim):
        if sim.now >= 120:
            super().assignments(sim)


@pytest.mark.parametrize("size", SIZES)
def test_dispatch_simulation_and_mass_balance(size):
    world = DispatchWorld(53, size)
    sim = DispatchSim(world)
    result = sim.run(NearestTruck())
    assert result["tonnes_per_hour"] > 0
    assert 0 <= sim.buffer <= world.maximum
    assert sim.counters.dry_tonnes + sim.buffer <= sim.counters.loaded_tonnes + 1e-5
    assert result["rated_fraction"] + result["starvation_share"] == pytest.approx(1)
    assert len(sim.arrival_grades) >= sim.counters.cycles


def test_policy_actions_do_not_advance_unrelated_random_streams():
    a, b = DispatchWorld(54, 2), DispatchWorld(54, 2)
    reference, delayed = DispatchSim(a), DispatchSim(b)
    reference.run(NearestTruck())
    delayed.run(HoldFirst())
    assert reference.arrival_grades != delayed.arrival_grades
    assert a.road == b.road
    assert a.closures == b.closures
    assert a.payload == b.payload and a.crew == b.crew and a.roster == b.roster
    assert a.grade(0, 174) == b.grade(0, 174)
    assert a.loading(1, 16, 2, 1500) == b.loading(1, 16, 2, 1500)
    assert a.dumping(1, 16) == b.dumping(1, 16)
    assert a.travel(2, CRUSHER, 1, 870, 4) == b.travel(2, CRUSHER, 1, 870, 4)
    for kind in (0, 1):
        assert a.failure(kind, 1, 6) == b.failure(kind, 1, 6)
        assert a.repair(kind, 1, 6) == b.repair(kind, 1, 6)
