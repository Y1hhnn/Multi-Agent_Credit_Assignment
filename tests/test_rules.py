"""Movement rules: conflicts, support, climbing and descent."""

import numpy as np
import pytest

from helpers import CLIMB, DESCEND, EAST, FORWARD, LEFT, NORTH, RIGHT, SOUTH, STAY, WEST, cells, grid, started
from warehouse import Item, MapSpec, Robot, WarehouseEnv


def reasons(env):
    return [outcome.reason for outcome in env.outcomes]


# ---------------------------------------------------------------- conflicts


def test_two_robots_cannot_enter_the_same_empty_cell():
    env = started(grid([(0, 2, EAST), (2, 2, WEST)]))
    env.step([FORWARD, FORWARD])

    assert cells(env) == [(0, 2, 0), (2, 2, 0)]
    assert reasons(env) == ["conflict", "conflict"]
    assert [outcome.blocked_by for outcome in env.outcomes] == [1, 0]


def test_two_robots_cannot_climb_the_same_column():
    env = started(grid([(2, 2, NORTH), (1, 2, EAST), (3, 2, WEST)]))
    env.step([STAY, CLIMB, CLIMB])

    assert cells(env) == [(2, 2, 0), (1, 2, 0), (3, 2, 0)]
    assert reasons(env) == ["", "conflict", "conflict"]


def test_two_robots_cannot_swap_cells():
    env = started(grid([(1, 2, EAST), (2, 2, WEST)]))
    env.step([FORWARD, FORWARD])

    assert cells(env) == [(1, 2, 0), (2, 2, 0)]
    assert reasons(env) == ["swap", "swap"]


def test_a_robot_may_follow_into_a_cell_being_vacated():
    env = started(grid([(1, 2, EAST), (2, 2, EAST)]))
    env.step([FORWARD, FORWARD])
    assert cells(env) == [(2, 2, 0), (3, 2, 0)]


def test_a_blocked_leader_blocks_the_robots_behind_it():
    # Robot 2 faces the east edge, so robots 1 and 0 behind it cannot advance either.
    env = started(grid([(2, 2, EAST), (3, 2, EAST), (4, 2, EAST)]))
    env.step([FORWARD, FORWARD, FORWARD])

    assert cells(env) == [(2, 2, 0), (3, 2, 0), (4, 2, 0)]
    assert reasons(env) == ["occupied", "occupied", "out_of_bounds"]
    assert [outcome.blocked_by for outcome in env.outcomes] == [1, 2, None]


def test_walls_and_edges_stop_a_robot():
    env = started(grid([(0, 0, WEST), (2, 2, NORTH)], walls=[(2, 3)]))
    env.step([FORWARD, FORWARD])

    assert cells(env) == [(0, 0, 0), (2, 2, 0)]
    assert reasons(env) == ["out_of_bounds", "wall"]


def test_turning_changes_heading_only():
    env = started(grid([(2, 2, NORTH), (0, 0, NORTH)]))
    env.step([RIGHT, LEFT])
    assert [(r.cell, r.heading) for r in env.robots] == [((2, 2, 0), EAST), ((0, 0, 0), WEST)]


# ---------------------------------------------------------------- climbing


def test_a_ground_robot_climbs_onto_a_stationary_teammate():
    env = started(grid([(2, 2, NORTH), (1, 2, EAST)]))
    env.step([STAY, CLIMB])

    assert cells(env) == [(2, 2, 0), (2, 2, 1)]
    assert env.stats.climbs == 1 and env.stats.stack_formations == 1


def test_the_supporter_may_turn_while_being_climbed():
    env = started(grid([(2, 2, NORTH), (1, 2, EAST)]))
    env.step([LEFT, CLIMB])
    assert cells(env) == [(2, 2, 0), (2, 2, 1)]


@pytest.mark.parametrize("supporter_action", [FORWARD, CLIMB, DESCEND])
def test_climb_fails_when_the_supporter_does_not_hold(supporter_action):
    # The supporter faces a wall, so its own move fails too. It still did not hold position.
    env = started(grid([(2, 2, NORTH), (1, 2, EAST)], walls=[(2, 3)]))
    env.step([supporter_action, CLIMB])

    assert cells(env) == [(2, 2, 0), (1, 2, 0)]
    assert env.outcomes[1].reason == "supporter_not_holding" and env.outcomes[1].blocked_by == 0


def test_climb_needs_a_robot_ahead():
    env = started(grid([(2, 2, NORTH), (0, 0, EAST)]))
    env.step([STAY, CLIMB])
    assert cells(env)[1] == (0, 0, 0) and env.outcomes[1].reason == "no_supporter"


def test_a_two_level_grid_has_no_room_for_a_third_robot_on_a_stack():
    env = started(grid([(2, 2, NORTH), (2, 2, NORTH, 1), (1, 2, EAST)], levels=2))
    env.step([STAY, STAY, CLIMB])

    assert cells(env)[2] == (1, 2, 0)
    assert env.outcomes[2].reason == "column_full"


def test_a_three_level_grid_lets_a_ground_robot_climb_a_two_robot_stack():
    env = started(grid([(2, 2, NORTH), (2, 2, NORTH, 1), (1, 2, EAST)], levels=3))
    env.step([STAY, STAY, CLIMB])

    assert cells(env)[2] == (2, 2, 2)
    assert env.stats.climbs == 1 and env.stats.stack_formations == 0


# ------------------------------------------------------- support and descent


@pytest.mark.parametrize("action", [FORWARD, CLIMB, DESCEND])
def test_a_supporting_robot_cannot_move(action):
    env = started(grid([(2, 2, EAST), (2, 2, NORTH, 1)]))
    env.step([action, STAY])

    assert cells(env) == [(2, 2, 0), (2, 2, 1)]
    assert env.outcomes[0].reason == "supporting" and env.outcomes[0].blocked_by == 1


def test_a_supporting_robot_can_turn():
    env = started(grid([(2, 2, EAST), (2, 2, NORTH, 1)]))
    env.step([RIGHT, STAY])
    assert env.robots[0].heading == SOUTH and cells(env) == [(2, 2, 0), (2, 2, 1)]


@pytest.mark.parametrize("action", [FORWARD, CLIMB])
def test_an_elevated_robot_cannot_walk_or_climb(action):
    env = started(grid([(2, 2, NORTH), (2, 2, EAST, 1), (3, 2, NORTH)]))
    env.step([STAY, action, STAY])

    assert cells(env)[1] == (2, 2, 1)
    assert env.outcomes[1].reason == "elevated"


def test_the_top_robot_steps_down_to_the_ground_cell_it_faces():
    env = started(grid([(2, 2, NORTH), (2, 2, EAST, 1)]))
    env.step([STAY, DESCEND])

    assert cells(env) == [(2, 2, 0), (3, 2, 0)]
    assert env.stats.descents == 1


@pytest.mark.parametrize(
    "blocker, walls, reason",
    [((3, 2, NORTH), (), "occupied"), (None, [(3, 2)], "wall")],
)
def test_descent_needs_an_empty_ground_cell(blocker, walls, reason):
    robots = [(2, 2, NORTH), (2, 2, EAST, 1)] + ([blocker] if blocker else [])
    env = started(grid(robots, walls=walls))
    env.step([STAY, DESCEND] + [STAY] * (len(robots) - 2))

    assert cells(env)[1] == (2, 2, 1)
    assert env.outcomes[1].reason == reason


def test_descent_off_the_grid_fails():
    env = started(grid([(4, 2, NORTH), (4, 2, EAST, 1)]))
    env.step([STAY, DESCEND])
    assert cells(env)[1] == (4, 2, 1) and env.outcomes[1].reason == "out_of_bounds"


def test_descend_on_the_ground_does_nothing():
    env = started(grid([(2, 2, NORTH)]))
    env.step([DESCEND])
    assert cells(env) == [(2, 2, 0)] and env.outcomes[0].reason == "on_ground"


def test_the_legacy_floating_sequence_fails_at_its_second_step():
    # PLAN.md defect 3: a robot walked onto a column whose base left in the same step.
    env = started(grid([(1, 2, EAST), (0, 2, EAST), (2, 2, EAST)], size=6, levels=3))  # E, W, D
    env.step([STAY, CLIMB, STAY])
    assert cells(env)[1] == (1, 2, 1)

    env.step([STAY, FORWARD, FORWARD])
    assert cells(env) == [(1, 2, 0), (1, 2, 1), (3, 2, 0)]
    assert env.outcomes[1].reason == "elevated"


# ---------------------------------------------------- termination and signals


def test_target_pickup_terminates_and_timeout_truncates():
    spec = grid([(0, 0, EAST)], items=[Item(0, 2, 0, 0, target=True)], max_steps=3)

    env = started(spec)
    env.step([FORWARD])
    result = env.step([FORWARD])
    assert (result.terminated, result.truncated) == (True, False)
    assert env.stats.success and not env.stats.timed_out

    env = started(spec)
    results = [env.step([STAY]) for _ in range(3)]
    assert [(r.terminated, r.truncated) for r in results] == [(False, False), (False, False), (False, True)]
    assert env.stats.timed_out and not env.stats.success


def test_a_pickup_on_the_last_allowed_step_is_a_success():
    env = started(grid([(0, 0, EAST)], items=[Item(0, 2, 0, 0, target=True)], max_steps=2))
    env.step([FORWARD])
    result = env.step([FORWARD])
    assert (result.terminated, result.truncated) == (True, False)


def test_stepping_a_finished_or_unreset_episode_is_an_error():
    spec = grid([(0, 0, EAST)], max_steps=1)
    with pytest.raises(RuntimeError):
        WarehouseEnv(spec).step([STAY])

    env = started(spec)
    env.step([STAY])
    with pytest.raises(RuntimeError):
        env.step([STAY])
    with pytest.raises(ValueError):
        started(spec).step([STAY, STAY])


# ------------------------------------------------------------ robot symmetry


def test_outcomes_do_not_depend_on_robot_order():
    """Relabelling the robots relabels the result. No rule breaks a tie by robot index."""
    rng = np.random.default_rng(7)
    for _ in range(300):
        size, levels = 4, 3
        order = rng.permutation(size * size)[:3]
        robots = tuple(Robot(int(c) // size, int(c) % size, 0, int(rng.integers(4))) for c in order)
        items = (Item(0, 0, 0, levels - 1, target=True),)
        spec = MapSpec(size, size, levels, frozenset(), robots, items, 40)
        perm = [int(p) for p in rng.permutation(3)]
        shuffled = MapSpec(size, size, levels, frozenset(), tuple(robots[p] for p in perm), items, 40)

        first, second = started(spec), started(shuffled)
        for _ in range(40):
            actions = [int(a) for a in rng.integers(0, 6, size=3)]
            first.step(actions)
            second.step([actions[p] for p in perm])
            assert [first.robots[p] for p in perm] == second.robots
            assert [first.outcomes[p].ok for p in perm] == [outcome.ok for outcome in second.outcomes]
            assert [first.outcomes[p].reason for p in perm] == [outcome.reason for outcome in second.outcomes]
            assert first.done == second.done
            if first.done:
                break
