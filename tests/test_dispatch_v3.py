import numpy as np

from minerl.dispatch_v3 import (DispatchV3Sim, DispatchV3World, NearestTruckRule, SIZES,
                                IdlePolicy, Streams, DispatchRule, CyclicDispatchRule)


def test_v3_random_inputs_are_keyed_by_physical_source():
    left = DispatchV3World(8123, 6)
    right = DispatchV3World(8123, 6)

    assert left.trucks == right.trucks
    np.testing.assert_array_equal(left.payload, right.payload)
    np.testing.assert_array_equal(left.truck_speed, right.truck_speed)
    np.testing.assert_array_equal(left.face_grade, right.face_grade)
    np.testing.assert_array_equal(left.true_face_grade, right.true_face_grade)
    np.testing.assert_array_equal(left.block_offsets, right.block_offsets)
    assert not np.array_equal(left.face_grade, left.true_face_grade)
    assert left.route(3, 2, 1, 150.0, True, 7) == right.route(3, 2, 1, 150.0, True, 7)
    assert left.grade(2, 19) == right.grade(2, 19)
    assert left.contract(1, 1800) == right.contract(1, 1800)
    for source in Streams.KEYS:
        a = left.streams.rng(source, 3, 7).normal(size=5)
        b = right.streams.rng(source, 3, 7).normal(size=5)
        np.testing.assert_array_equal(a, b)


def test_policy_actions_do_not_shift_unrelated_mine_innovations():
    world_a = DispatchV3World(9127, 4)
    world_b = DispatchV3World(9127, 4)
    DispatchV3Sim(world_a).run(IdlePolicy())
    DispatchV3Sim(world_b).run(NearestTruckRule())

    np.testing.assert_array_equal(world_a.payload, world_b.payload)
    np.testing.assert_array_equal(world_a.block_offsets, world_b.block_offsets)
    assert world_a.route(0, 3, 1, 720.0, False, 4) == world_b.route(0, 3, 1, 720.0, False, 4)
    assert world_a.grade(3, 24) == world_b.grade(3, 24)


def test_v3_preserves_material_mass_through_processing_and_stockpiles():
    sim = DispatchV3Sim(DispatchV3World(10027, 4))
    result = sim.run(NearestTruckRule())
    loaded_in_transit = sum(t.payload for t in sim.trucks
                            if t.phase in ("to_dest", "queue_dump", "dumping"))
    accounted = (sim.processed + sim.buffer.sum() + sim.rom.sum() + loaded_in_transit)

    assert result["processed_tonnes"] > 0
    assert np.isclose(accounted, result["mined_tonnes"], rtol=0, atol=1e-6)


def test_v3_fixed_sizes_are_four_six_and_eight():
    assert SIZES == (4, 6, 8)


def test_v3_utilization_is_bounded_and_separates_calendar_from_availability():
    result = DispatchV3Sim(DispatchV3World(10028, 4)).run(NearestTruckRule())
    for metric in ("truck_utilisation", "truck_calendar_utilisation",
                   "shovel_utilisation", "shovel_calendar_utilisation"):
        assert 0.0 <= result[metric] <= 1.0
    assert result["truck_utilisation"] != result["truck_calendar_utilisation"]


def test_static_rule_does_not_read_hidden_grade_or_productivity():
    a = DispatchV3World(10029, 4)
    b = DispatchV3World(10029, 4)
    sim_a, sim_b = DispatchV3Sim(a), DispatchV3Sim(b)
    b.true_face_grade += 5
    b.shovel_rate *= 2
    rule = DispatchRule()
    assert rule.assignments(sim_a) == rule.assignments(sim_b)


def test_cyclic_rule_returns_feasible_shovel_assignments():
    sim = DispatchV3Sim(DispatchV3World(10030, 4))
    assignments = CyclicDispatchRule().assignments(sim)
    assert len({truck for truck, _ in assignments}) == len(assignments)
    assert all(0 <= face < sim.world.shovels for _, face in assignments)
