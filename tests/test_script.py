"""The scripted reference solves every eligible map, and its pickups are counted once."""

import pytest

from helpers import EAST, NORTH, SOUTH, WEST, grid
from dataclasses import replace

from warehouse import (
    SOLO,
    TASK_A,
    TASK_B,
    TASK_C,
    Action,
    Item,
    ScriptedPolicy,
    WarehouseEnv,
    prebuilt_start,
    reference_plan,
    replay,
    sample_maps,
    solve,
    symmetries,
)
from warehouse.script import classify, pair_plan

# A one-cell-wide corridor along y = 0, sealed from the rest of the 5 x 5 grid.
CORRIDOR = [(x, 1) for x in range(5)]
EAST_END_TARGET = [Item(0, 4, 0, 1, target=True)]


def final_robots(record):
    env = WarehouseEnv(record.spec).reset()
    for joint in record.actions:
        env.step(joint)
    return env.robots


@pytest.mark.parametrize("task", [SOLO, TASK_A, TASK_B], ids=lambda task: task.name)
def test_the_script_solves_every_eligible_map(task):
    for spec in sample_maps(task, "validation", 300, seed=1).maps:
        plan = reference_plan(spec)
        record = solve(spec)

        assert record.success, spec.to_dict()
        assert record.stats.steps <= plan.bound <= spec.max_steps // 2
        assert len(record.events) == record.stats.pickups == 1
        assert replay(record).events == record.events

        event = record.events[0]
        assert event.target and event.collector == plan.collector
        assert event.height == task.target_level
        if task.target_level == 0:
            assert event.support_chain == ()
            continue
        assert event.support_chain == (plan.supporter,)
        bystanders = set(range(task.robots)) - {event.collector, plan.supporter}
        assert len(bystanders) == task.robots - 2
        end = final_robots(record)
        assert all(end[index] == spec.robots[index] for index in bystanders)  # they never move


def test_the_script_solves_every_mirror_image():
    for spec in sample_maps(TASK_B, "train", 30, seed=2).maps:
        assert all(solve(image).success for image in symmetries(spec))


def test_script_moves_never_fail():
    """The collector waits instead of contesting a cell, so no scripted move is ever rejected."""
    for spec in sample_maps(TASK_B, "train", 100, seed=5).maps:
        env = WarehouseEnv(spec).reset()
        policy = ScriptedPolicy(spec)
        while not env.done:
            env.step(policy(env))
            assert all(outcome.ok for outcome in env.outcomes)


def test_the_robot_ahead_in_a_corridor_becomes_the_supporter():
    spec = grid([(0, 0, EAST), (2, 0, EAST)], items=EAST_END_TARGET, walls=CORRIDOR)
    plan = reference_plan(spec)
    record = solve(spec)

    # Robot 0 cannot pass robot 1, so robot 1 walks under the target and robot 0 climbs onto it.
    assert (plan.supporter, plan.collector) == (1, 0)
    assert record.success and record.stats.steps == 4
    assert record.actions[-1][0] == Action.CLIMB


def test_the_collector_waits_for_the_supporter_to_clear_the_corridor():
    # Robot 0 is ahead but faces the wrong way. Robot 1 is ready first and must wait behind it.
    spec = grid([(1, 0, WEST), (0, 0, NORTH)], items=EAST_END_TARGET, walls=CORRIDOR)
    plan = reference_plan(spec)
    record = solve(spec)

    assert (plan.supporter, plan.collector) == (0, 1)
    assert (len(plan.supporter_actions), len(plan.collector_actions)) == (5, 4)
    waits = sum(joint[1] == Action.STAY for joint in record.actions)
    assert record.success and record.stats.steps == 7 and waits == 2
    assert record.events[0].support_chain == (0,)


def test_a_robot_that_cannot_reach_the_target_is_left_out():
    spec = grid([(0, 0, EAST), (2, 0, EAST), (4, 4, SOUTH)], items=EAST_END_TARGET, walls=CORRIDOR)
    record = solve(spec)

    assert record.success
    assert {record.events[0].collector, *record.events[0].support_chain} == {0, 1}
    assert final_robots(record)[2] == spec.robots[2]


def test_planning_refuses_what_it_does_not_cover():
    higher = grid([(0, 0, NORTH), (1, 0, NORTH), (2, 0, NORTH)], items=[Item(0, 2, 2, 3, target=True)], levels=4)
    stacked = grid([(0, 0, NORTH), (0, 0, NORTH, 1)], items=[Item(0, 2, 2, 1, target=True)])
    for spec in (higher, stacked):
        with pytest.raises(NotImplementedError):
            reference_plan(spec)


# --------------------------------------------- a tower of three (scenario C)

HIGH_TARGET = [Item(0, 2, 2, 2, target=True)]


def test_three_robots_build_a_tower_and_the_top_one_collects():
    """Phase 4b: from the ground, a base walks beneath the target, a middle climbs onto it, and the third climbs to the top."""
    spec = grid([(0, 0, NORTH), (4, 0, NORTH), (0, 4, EAST)], items=HIGH_TARGET, levels=3)
    plan = reference_plan(spec)
    assert len({plan.supporter, plan.middle, plan.collector}) == 3 and plan.mover is None
    record = solve(spec)
    (event,) = record.events
    assert record.success and (event.collector, event.support_chain, event.height) == (plan.collector, (plan.middle, plan.supporter), 2)
    assert record.stats.steps == plan.bound == len(plan.supporter_actions) + len(plan.middle_actions) + len(plan.collector_actions) + 2
    heights = {robot.z: index for index, robot in enumerate(final_robots(record))}
    assert heights == {0: plan.supporter, 1: plan.middle, 2: plan.collector}  # one column, three levels
    assert all((robot.x, robot.y) == (2, 2) for robot in final_robots(record))
    assert replay(record).events == record.events


def test_a_high_pickup_needs_both_supporters():
    """Removing either supporter prevents the pickup: without a middle the climb ends one level short, and without a base it cannot start."""
    base, beside, other = (2, 2, NORTH), (1, 2, EAST), (2, 1, NORTH)  # beneath the target, and two robots facing that cell
    env = WarehouseEnv(grid([base, beside], items=HIGH_TARGET, levels=3)).reset()
    result = env.step((Action.STAY, Action.CLIMB))
    assert result.outcomes[1].ok and env.robots[1].z == 1 and not result.events  # on the base, below the target
    assert reference_plan(env.spec) is None  # two robots have no plan for a high target

    env = WarehouseEnv(grid([beside, other, (4, 4, NORTH)], items=HIGH_TARGET, levels=3)).reset()
    result = env.step((Action.CLIMB, Action.STAY, Action.STAY))
    assert result.outcomes[0].reason == "no_supporter" and not result.events  # nobody stands beneath the target

    env = WarehouseEnv(grid([base, beside, other], items=HIGH_TARGET, levels=3)).reset()
    env.step((Action.STAY, Action.CLIMB, Action.STAY))
    left = env.step((Action.FORWARD, Action.STAY, Action.CLIMB))  # the base tries to walk off under its load
    assert left.outcomes[2].reason == "supporter_not_holding" and not left.events and not left.outcomes[0].ok
    done = env.step((Action.STAY, Action.STAY, Action.CLIMB))
    assert [(event.collector, event.support_chain) for event in done.events] == [(2, (1, 0))]


def test_the_script_collects_the_high_item_on_every_eligible_validation_map():
    found = sample_maps(TASK_C, "validation", 60, seed=3)
    assert found.counts["ineligible"] > 0 or found.counts["drawn"] >= 60
    for spec in found.maps:
        plan, record = reference_plan(spec), solve(spec)
        (event,) = record.events
        assert record.success and event.target and event.height == 2
        assert len({event.collector, *event.support_chain}) == 3  # a collector and two distinct supporters
        assert record.stats.steps == plan.bound <= spec.max_steps // 2
        assert {reference_plan(image).bound for image in symmetries(spec)} == {plan.bound}  # the same length in every mirror image


# ------------------------------------------------- one pair at a time (scenario B)

PAIRS = ((0, 1), (0, 2), (1, 2))
# A corridor along y = 0 that opens to the rest of the map only through the cell (2, 1).
POCKET = [(0, 1), (1, 1), (3, 1), (4, 1)]
WEST_END_TARGET = [Item(0, 0, 0, 1, target=True)]


def test_every_pair_with_a_plan_makes_the_pickup_itself():
    kinds = {"stays": 0, "steps aside": 0, "no plan": 0}
    for spec in sample_maps(TASK_B, "validation", 150, seed=3).maps:
        plans = [pair_plan(spec, pair) for pair in PAIRS]
        assert any(plan is not None and plan.mover is None for plan in plans)  # the reference pair
        for pair, plan in zip(PAIRS, plans):
            if plan is None:
                kinds["no plan"] += 1
                continue
            kinds["stays" if plan.mover is None else "steps aside"] += 1
            record = solve(spec, plan=plan)
            event = record.events[0]

            assert record.success and record.stats.steps <= plan.bound
            assert {event.collector, *event.support_chain} == set(pair) and len(event.support_chain) == 1
    assert kinds["stays"] > 400 and kinds["steps aside"] > 0  # both kinds of plan were exercised


def test_a_third_robot_in_the_way_steps_into_the_side_pocket():
    # Robot 0 stands between the pair and the target. The pair can only pass once it has moved.
    spec = grid([(1, 0, EAST), (3, 0, WEST), (4, 0, WEST)], items=WEST_END_TARGET, walls=POCKET)
    plan = pair_plan(spec, (1, 2))
    record = solve(spec, plan=plan)

    assert (plan.mover, plan.supporter, plan.collector) == (0, 1, 2)
    assert plan.mover_actions == (Action.FORWARD, Action.TURN_LEFT, Action.FORWARD)  # into (2, 1)
    assert plan.bound == 10 and record.success and record.stats.steps <= 10
    assert (record.events[0].collector, record.events[0].support_chain) == (2, (1,))
    assert final_robots(record)[0].cell == (2, 1, 0)


def test_a_pair_that_cannot_get_past_has_no_plan():
    sealed = [(x, 1) for x in range(5)]  # the same corridor without the side pocket
    spec = grid([(1, 0, EAST), (3, 0, WEST), (4, 0, WEST)], items=WEST_END_TARGET, walls=sealed)

    assert pair_plan(spec, (1, 2)) is None
    assert pair_plan(spec, (0, 1)).mover is None  # the robot in the way simply takes part
    assert solve(spec).success


def test_a_robot_on_the_route_is_usually_the_better_partner():
    spec = grid([(1, 0, EAST), (3, 0, WEST), (4, 0, WEST)], items=WEST_END_TARGET, walls=POCKET)
    layout = classify(spec)

    # Robot 0 blocks robots 1 and 2, but it is nearer the target than either, so the
    # best-placed pair includes it and the layout does not count as obstructed.
    assert layout.best_pairs == ((0, 1),)
    assert (layout.clear, layout.blocked, layout.obstructed) == (6, 6, False)


def test_a_layout_is_obstructed_when_the_best_pair_must_go_around():
    # Robot 2 stands on the cell the collector needs and faces away from the target.
    spec = grid([(2, 1, NORTH), (0, 2, EAST), (1, 2, WEST)], items=[Item(0, 2, 2, 1, target=True)])
    layout = classify(spec)

    assert layout.best_pairs == ((0, 1),)
    assert (layout.clear, layout.blocked, layout.obstructed) == (3, 8, True)
    assert pair_plan(spec, (0, 1)).bound == 8  # the pair goes around the robot that stays put


def test_layouts_do_not_depend_on_robot_numbering_or_orientation():
    for spec in sample_maps(TASK_B, "train", 40, seed=6).maps:
        layout = classify(spec)
        relabelled = classify(replace(spec, robots=(spec.robots[2], spec.robots[0], spec.robots[1])))
        new_index = {2: 0, 0: 1, 1: 2}

        assert {tuple(sorted(new_index[i] for i in pair)) for pair in layout.best_pairs} == set(relabelled.best_pairs)
        for image in [replace(spec, robots=(spec.robots[2], spec.robots[0], spec.robots[1]))] + symmetries(spec):
            other = classify(image)
            assert (other.clear, other.blocked, len(other.best_pairs)) == (layout.clear, layout.blocked, len(layout.best_pairs))


def test_layouts_apply_to_three_robots_and_a_mid_level_target():
    two = grid([(0, 0, NORTH), (1, 0, NORTH)], items=[Item(0, 2, 2, 1, target=True)])
    ground = grid([(0, 0, NORTH), (1, 0, NORTH), (4, 4, NORTH)], items=[Item(0, 2, 2, 0, target=True)])
    assert classify(two) is None and classify(ground) is None


def test_the_script_finishes_a_tower_that_is_partly_built():
    """A curriculum start: the planned base, or the base and the middle, begin in the target's column."""
    for spec in sample_maps(TASK_C, "validation", 40, 4).maps:
        plan = reference_plan(spec)
        column = (spec.target.x, spec.target.y)
        for placed in (1, 2):
            start = prebuilt_start(spec, placed)
            assert start.robots[plan.supporter].cell == (*column, 0)
            assert start.robots[plan.middle].cell == ((*column, 1) if placed == 2 else spec.robots[plan.middle].cell)
            assert start.robots[plan.collector] == spec.robots[plan.collector]
            assert [robot.heading for robot in start.robots] == [robot.heading for robot in spec.robots]
            assert (start.walls, start.items, start.max_steps, start.levels) == (spec.walls, spec.items, spec.max_steps, spec.levels)
            record = solve(start, plan=plan)  # the robots still on the ground walk their planned routes and climb
            (event,) = record.events
            assert record.success and (event.collector, event.support_chain) == (plan.collector, (plan.middle, plan.supporter))
            walked = len(plan.collector_actions) + 1 + (len(plan.middle_actions) + 1 if placed == 1 else 0)
            assert record.stats.steps == walked
        assert prebuilt_start(spec, 0) == spec
        with pytest.raises(ValueError):
            prebuilt_start(spec, 3)


def test_a_prebuilt_start_is_refused_where_it_has_no_meaning():
    spec = grid([(0, 0, NORTH), (4, 0, NORTH), (0, 4, EAST)], items=[Item(0, 2, 2, 1, target=True)])
    plan = reference_plan(spec)
    assert prebuilt_start(spec, 1).robots[plan.supporter].cell == (2, 2, 0)  # a mid-level target has a base
    with pytest.raises(ValueError):
        prebuilt_start(spec, 2)  # and no middle: that cell holds the item
    walled_in = grid([(0, 0, NORTH), (4, 0, NORTH)], items=HIGH_TARGET, levels=3)
    with pytest.raises(ValueError):
        prebuilt_start(walled_in, 1)  # two robots have no plan for a high target
