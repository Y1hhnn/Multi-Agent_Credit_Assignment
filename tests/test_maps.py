"""Map validation, generation, eligibility and symmetry-aware splits."""

from dataclasses import replace

import numpy as np
import pytest

from helpers import EAST, NORTH, grid
from warehouse import (
    SOLO,
    TASK_A,
    TASK_B,
    TASK_C,
    Item,
    MapSpec,
    Robot,
    WarehouseEnv,
    canonical_key,
    draw_map,
    is_eligible,
    layout_key,
    prebuilt_start,
    reference_plan,
    sample_maps,
    split_of,
    symmetries,
)

from warehouse.maps import MapStream

TASKS = [SOLO, TASK_A, TASK_B]


# --------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "robots, items, walls",
    [
        ([(0, 0, NORTH), (0, 0, EAST)], None, ()),  # two robots in one cell
        ([(1, 1, NORTH)], None, [(1, 1)]),  # robot inside a wall
        ([(0, 0, NORTH, 1)], None, ()),  # unsupported elevated robot
        ([(0, 0, NORTH)], [Item(0, 0, 0, 0, target=True)], ()),  # robot on an item
        ([(0, 0, NORTH)], [Item(0, 1, 1, 0), Item(1, 2, 2, 0)], ()),  # no target
        ([(0, 0, NORTH)], [Item(0, 1, 1, 0, True), Item(1, 2, 2, 0, True)], ()),  # two targets
        ([(0, 0, NORTH)], [Item(0, 1, 1, 5, target=True)], ()),  # item above the grid
        ([(9, 0, NORTH)], None, ()),  # robot outside the grid
    ],
)
def test_invalid_maps_are_rejected(robots, items, walls):
    with pytest.raises(ValueError):
        grid(robots, items=items, walls=walls)


def test_the_environment_runs_the_map_it_was_given():
    """The new environment has no hidden settings: its limits and layout are exactly the map's."""
    spec = sample_maps(TASK_B, "train", 1, seed=4).maps[0]
    env = WarehouseEnv(spec).reset()

    assert env.spec == spec and tuple(env.robots) == spec.robots
    assert MapSpec.from_dict(spec.to_dict()) == spec
    assert (spec.task, spec.levels, spec.max_steps) == (TASK_B.name, TASK_B.levels, TASK_B.max_steps)
    assert (spec.size_x, spec.size_y, len(spec.robots)) == (TASK_B.size_x, TASK_B.size_y, TASK_B.robots)
    assert len(spec.walls) == round(TASK_B.wall_density * TASK_B.size_x * TASK_B.size_y)
    assert spec.target.z == TASK_B.target_level and len(spec.items) == 1


# --------------------------------------------------------------- generation


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_sampling_depends_only_on_its_arguments(task):
    first = sample_maps(task, "train", 20, seed=11)
    np.random.seed(123)  # the global generator must not matter
    np.random.random(1000)
    second = sample_maps(task, "train", 20, seed=11)
    other = sample_maps(task, "train", 20, seed=12)

    assert first.maps == second.maps and first.counts == second.counts
    assert first.maps != other.maps


def test_draws_from_one_generator_do_not_disturb_another():
    a, b = np.random.default_rng(1), np.random.default_rng(1)
    first = draw_map(TASK_A, a)
    draw_map(TASK_B, np.random.default_rng(99))  # an unrelated environment drawing its own maps
    assert draw_map(TASK_A, b) == first


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_sampled_maps_are_eligible_distinct_and_in_their_split(task):
    result = sample_maps(task, "validation", 60, seed=3)

    assert len(result.maps) == 60
    assert all(is_eligible(spec) and split_of(spec) == "validation" for spec in result.maps)
    assert len({canonical_key(spec) for spec in result.maps}) == 60
    counts = result.counts
    assert counts["drawn"] == 60 + counts["ineligible"] + counts["other_split"] + counts["duplicate"]


# -------------------------------------------------------------- eligibility


def test_a_target_above_a_wall_is_ineligible():
    spec = grid([(0, 0, NORTH), (1, 0, NORTH)], items=[Item(0, 2, 2, 1, target=True)], walls=[(2, 2)])
    assert reference_plan(spec) is None and not is_eligible(spec)


def test_a_mid_level_target_needs_two_robots_that_can_reach_it():
    walls = [(1, 0), (1, 1), (0, 1)]  # seals the corner cell (0, 0)
    sealed = grid([(0, 0, NORTH), (3, 3, NORTH)], items=[Item(0, 2, 2, 1, target=True)], walls=walls)
    open_map = replace(sealed, walls=frozenset())
    alone = grid([(3, 3, NORTH)], items=[Item(0, 2, 2, 1, target=True)])

    assert not is_eligible(sealed)
    assert is_eligible(open_map)
    assert not is_eligible(alone)


def test_a_plan_that_needs_too_much_of_the_step_limit_is_ineligible():
    spec = grid([(0, 0, NORTH), (4, 0, NORTH)], items=[Item(0, 2, 4, 1, target=True)], max_steps=100)
    bound = reference_plan(spec).bound

    assert is_eligible(replace(spec, max_steps=2 * bound))
    assert not is_eligible(replace(spec, max_steps=2 * bound - 1))


# ----------------------------------------------------------------- symmetry


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_mirror_images_share_a_key_a_split_and_a_plan_length(task):
    rng = np.random.default_rng(5)
    for spec in sample_maps(task, "train", 25, seed=8).maps:
        images = symmetries(spec)
        assert len(images) == 8
        shuffled = replace(spec, robots=tuple(spec.robots[i] for i in rng.permutation(len(spec.robots))))

        assert {canonical_key(image) for image in images + [shuffled]} == {canonical_key(spec)}
        assert {split_of(image) for image in images} == {split_of(spec)}
        assert {reference_plan(image).bound for image in images} == {reference_plan(spec).bound}


def test_a_layout_keeps_its_key_when_its_robots_move_and_under_every_symmetry():
    maps = sample_maps(TASK_B, "validation", 40, seed=8).maps
    for spec in maps[:15]:
        turned = replace(spec, robots=tuple(replace(robot, heading=(robot.heading + 1) % 4) for robot in spec.robots))
        assert canonical_key(turned) != canonical_key(spec)  # another start on the same walls and target
        assert {layout_key(image) for image in symmetries(spec) + [turned]} == {layout_key(spec)}
        assert layout_key(replace(spec, max_steps=spec.max_steps + 1)) != layout_key(spec)
    assert len({layout_key(spec) for spec in maps}) == len(maps)  # other walls or another target give another key


def test_a_quarter_turn_moves_cells_and_headings_together():
    spec = MapSpec(3, 2, 2, frozenset({(2, 0)}), (Robot(0, 0, 0, EAST),), (Item(0, 2, 1, 0, True),), 10)
    turned = symmetries(spec)[1]

    # (x, y) -> (size_y - 1 - y, x): the grid becomes 2 x 3 and east becomes north.
    assert (turned.size_x, turned.size_y) == (2, 3)
    assert turned.walls == frozenset({(1, 2)})
    assert turned.robots == (Robot(1, 0, 0, NORTH),)
    assert turned.target.cell == (0, 2, 0)


def test_splits_are_disjoint_up_to_symmetry():
    keys = {}
    for split in ("train", "validation", "test"):
        maps = sample_maps(TASK_A, split, 150, seed=21).maps
        keys[split] = {canonical_key(image) for spec in maps for image in symmetries(spec)}

    assert not keys["train"] & keys["validation"]
    assert not keys["train"] & keys["test"]
    assert not keys["validation"] & keys["test"]


def test_every_split_receives_maps():
    drawn = [draw_map(TASK_A, np.random.default_rng([0, index])) for index in range(600)]
    shares = {name: sum(split_of(spec) == name for spec in drawn) / len(drawn) for name in ("train", "validation", "test")}

    assert abs(shares["train"] - 0.6) < 0.08
    assert abs(shares["validation"] - 0.2) < 0.08
    assert abs(shares["test"] - 0.2) < 0.08


def test_a_stream_can_start_with_part_of_the_tower_built():
    """A prebuilt start is the stream's own map with robots lifted into the column, so the maps and the draw count are unchanged."""
    plain, built = MapStream(TASK_C, "train", 5), MapStream(TASK_C, "train", 5)
    for _ in range(20):
        spec, start = plain.next(1), built.next(1, 2)
        assert start == prebuilt_start(spec, 2) and plain.draws == built.draws
        assert sorted(robot.z for robot in start.robots) == [0, 0, 1]
        WarehouseEnv(start).reset()  # a valid start: the middle stands on the base
    assert built.next(None, 1) == prebuilt_start(plain.next(None), 1)
