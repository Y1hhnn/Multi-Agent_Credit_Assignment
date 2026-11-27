"""Observations: the actor's egocentric view and the centralized critic's input."""

from dataclasses import replace

import numpy as np
import pytest

from helpers import EAST, NORTH, SOUTH, WEST, grid, quarter_turn
from warehouse import SOLO, TASK_A, TASK_B, Item, Robot, sample_maps
from warehouse.obs import actor_dim, critic_dim, observe

CHANNELS = 4  # per window cell on a two-level grid: blocked, robot at z=0, robot at z=1, target column
AHEAD = 7  # index of the window cell directly in front of the robot
WINDOW = 25 * CHANNELS
OPEN_TARGET = [Item(0, 3, 3, 1, target=True)]


@pytest.mark.parametrize("task", [SOLO, TASK_A, TASK_B], ids=lambda task: task.name)
def test_sizes_match_and_values_are_bounded(task):
    for spec in sample_maps(task, "train", 20, seed=1).maps:
        actor, critic = observe(spec, spec.robots)

        assert len(actor) == len(critic) == task.robots
        assert all(len(row) == actor_dim(spec) for row in actor)
        assert all(len(row) == critic_dim(spec) for row in critic)
        assert all(row[: actor_dim(spec)] == view for row, view in zip(critic, actor))
        assert np.abs(np.asarray(critic)).max() <= 1.0
        assert observe(spec, spec.robots, with_critic=False) == (actor, [])


def test_rotating_the_map_leaves_every_view_unchanged():
    for spec in sample_maps(TASK_B, "train", 20, seed=2).maps:
        views, _ = observe(spec, spec.robots)
        turned = spec
        for _ in range(3):
            turned = quarter_turn(turned)
            assert observe(turned, turned.robots)[0] == views


def test_a_forward_climb_looks_the_same_from_every_side():
    centre = [Item(0, 2, 2, 1, target=True)]
    approaches = [((1, 2), EAST), ((2, 1), NORTH), ((3, 2), WEST), ((2, 3), SOUTH)]
    views = []
    for (x, y), heading in approaches:
        spec = grid([(x, y, heading), (2, 2, NORTH)], items=centre)
        views.append(observe(spec, spec.robots)[0][0])

    assert all(view[: WINDOW + 5] == views[0][: WINDOW + 5] for view in views)  # window, own state, target
    cell = views[0][AHEAD * CHANNELS : (AHEAD + 1) * CHANNELS]
    assert cell == [0.0, 1.0, 0.0, 1.0]  # a ground robot under the target, directly ahead
    assert views[0][WINDOW + 2 : WINDOW + 5] == [0.0, 1 / 4, 1.0]  # target: 0 right, 1 ahead, 1 up


def test_the_view_holds_no_robot_index():
    rng = np.random.default_rng(0)
    for spec in sample_maps(TASK_B, "train", 20, seed=3).maps:
        actor, critic = observe(spec, spec.robots)
        order = [int(i) for i in rng.permutation(3)]
        shuffled = replace(spec, robots=tuple(spec.robots[i] for i in order))
        actor_2, critic_2 = observe(shuffled, shuffled.robots)

        assert actor_2 == [actor[i] for i in order]
        assert critic_2 == [critic[i] for i in order]


def test_the_actor_sees_its_window_and_the_critic_sees_the_team():
    """A distant change reaches the critic of robot 0 without touching robot 0's own observation."""
    base = grid([(0, 0, NORTH), (6, 6, NORTH)], items=OPEN_TARGET, size=7)
    actor, critic = observe(base, base.robots)

    def changed(spec):
        new_actor, new_critic = observe(spec, spec.robots)
        return new_actor[0] != actor[0], new_critic[0] != critic[0]

    far_turn = replace(base, robots=(base.robots[0], Robot(6, 6, 0, WEST)))
    far_wall = replace(base, walls=frozenset({(5, 0)}))
    near_wall = replace(base, walls=frozenset({(2, 0)}))
    assert changed(far_turn) == (False, True)  # a distant teammate turns
    assert changed(far_wall) == (False, True)  # a wall outside the 5 x 5 window
    assert changed(near_wall) == (True, True)  # a wall inside it

    # A teammate inside the window: its heading is visible to the actor.
    close = grid([(0, 0, NORTH), (1, 1, NORTH)], items=OPEN_TARGET, size=7)
    turned = replace(close, robots=(close.robots[0], Robot(1, 1, 0, WEST)))
    assert observe(close, close.robots)[0][0] != observe(turned, turned.robots)[0][0]


def test_teammates_are_listed_nearest_first_in_the_robots_frame():
    spec = grid([(0, 0, NORTH), (0, 3, EAST), (1, 0, NORTH)], items=OPEN_TARGET, size=7)
    view = observe(spec, spec.robots)[0][0]
    first, second = view[WINDOW + 5 : WINDOW + 13], view[WINDOW + 13 : WINDOW + 21]

    # Robot 2 is one cell to the right. Facing north, east is to the right. It faces the same way.
    assert first == [1 / 6, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    # Robot 1 is three cells ahead, outside the window, so its heading is hidden.
    assert second == [0.0, 3 / 6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_own_height_and_load_are_reported():
    spec = grid([(2, 2, NORTH), (2, 2, EAST, 1)], items=OPEN_TARGET)
    (base, top), _ = observe(spec, spec.robots)

    assert base[WINDOW : WINDOW + 2] == [0.0, 1.0]  # on the ground, carrying a robot
    assert top[WINDOW : WINDOW + 2] == [1.0, 0.0]  # on top, carrying nothing
    centre = 12 * CHANNELS
    assert base[centre : centre + CHANNELS] == [0.0, 0.0, 1.0, 0.0]  # the other robot is above
    assert top[centre : centre + CHANNELS] == [0.0, 1.0, 0.0, 0.0]  # the other robot is below
