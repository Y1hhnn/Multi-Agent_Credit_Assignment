"""State invariants under long runs of random actions."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from warehouse import Action, Item, Task, WarehouseEnv, draw_map

# Small, crowded maps make climbs, descents and conflicts frequent. The last two are the plan's sizes.
CONFIGS = [
    Task("dense-2", robots=2, target_level=1, size_x=3, size_y=3, wall_density=0.0, max_steps=60),
    Task("dense-3", robots=3, target_level=1, size_x=4, size_y=4, wall_density=0.1, max_steps=60),
    Task("tower-3", robots=3, target_level=2, size_x=3, size_y=3, levels=3, wall_density=0.0, max_steps=80),
    Task("A", robots=2, target_level=1),
    Task("B", robots=3, target_level=1),
]
STEPS_PER_CONFIG = 24_000  # 120,000 steps in total


def with_extra_items(spec, rng):
    """Add up to three non-target ground items on free cells that hold neither a robot nor the target."""
    taken = {(robot.x, robot.y) for robot in spec.robots} | {(spec.target.x, spec.target.y)}
    free = [
        (x, y)
        for x in range(spec.size_x)
        for y in range(spec.size_y)
        if spec.free(x, y) and (x, y) not in taken
    ]
    picks = rng.permutation(len(free))[:3]
    extra = tuple(Item(1 + n, free[i][0], free[i][1], 0) for n, i in enumerate(picks))
    return replace(spec, items=spec.items + extra)


def check_invariants(env, before, actions):
    spec = env.spec
    cells = [robot.cell for robot in env.robots]

    assert len(set(cells)) == len(cells), "two robots share a cell"
    for x, y, z in cells:
        assert spec.free(x, y) and 0 <= z < spec.levels, "a robot left the grid or entered a wall"
        assert z == 0 or (x, y, z - 1) in cells, "an elevated robot is unsupported"

    collected = [event.item_id for event in env.events]
    assert len(collected) == len(set(collected)) == len(env.collected), "an item was collected twice"
    assert env.stats.pickups == len(collected) == sum(env.stats.pickups_by_robot)

    for index, outcome in enumerate(env.outcomes):
        moved = before[index].cell != cells[index]
        assert outcome.action == actions[index]
        assert moved == (outcome.ok and outcome.action in (Action.FORWARD, Action.CLIMB, Action.DESCEND))
    assert not (env.terminated and env.truncated)


@pytest.mark.parametrize("task", CONFIGS, ids=lambda task: task.name)
def test_invariants_hold_under_random_actions(task):
    rng = np.random.default_rng(2026)
    seen = Counter()
    steps = 0
    while steps < STEPS_PER_CONFIG:
        env = WarehouseEnv(with_extra_items(draw_map(task, rng), rng)).reset()
        while not env.done:
            before = list(env.robots)
            actions = [int(a) for a in rng.integers(0, 6, size=task.robots)]
            result = env.step(actions)
            steps += 1
            check_invariants(env, before, actions)

            seen.update(outcome.reason for outcome in result.outcomes if not outcome.ok)
            seen["pickup"] += len(result.events)
            seen["cooperative"] += sum(event.cooperative for event in result.events)
            seen["top"] = max(seen["top"], max(robot.z for robot in env.robots))
        seen["climbs"] += env.stats.climbs
        seen["descents"] += env.stats.descents
        seen["success"] += env.stats.success
        seen["timeout"] += env.stats.timed_out

    # The run must actually exercise the rules it is meant to protect.
    for name in ("climbs", "descents", "pickup", "conflict", "swap", "occupied", "supporting", "elevated", "timeout"):
        assert seen[name] > 0, f"{task.name} never produced: {name}"
    if task.name.startswith(("dense", "tower")):
        assert seen["cooperative"] > 0 and seen["success"] > 0
    assert seen["top"] == (2 if task.levels == 3 else 1)
