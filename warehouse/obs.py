"""Observations: what each robot's policy sees, and what the centralized critic sees.

The actor's observation is written in the robot's own frame, so "forward" always means the
same thing. It holds no robot index, no absolute position and no clock.

Actor layout, per robot:
    5 x 5 window, rows from two cells ahead to two cells behind, columns left to right.
        Per cell: blocked, another robot at each height level, target column.
    Own height, and whether another robot stands on this one.
    Target offset: right, forward, up.
    Each teammate, nearest first: right, forward, up, inside-window flag, relative heading
        (one-hot, zero outside the window).

Critic layout, per focal robot:
    The focal robot's actor observation, then in the map's frame:
    every robot (focal first, teammates in the same order): x, y, height, heading one-hot,
        supporting flag, elevated flag; the target's x, y, height; the wall map.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from .core import DIRECTIONS, MapSpec, Robot

VIEW = 2  # cells visible in each direction: a 5 x 5 window
TEAMMATE_FEATURES = 8
ROBOT_STATE_FEATURES = 9


def actor_dim(spec: MapSpec) -> int:
    window = (2 * VIEW + 1) ** 2 * (spec.levels + 2)
    return window + 2 + 3 + TEAMMATE_FEATURES * (len(spec.robots) - 1)


def critic_dim(spec: MapSpec) -> int:
    return actor_dim(spec) + ROBOT_STATE_FEATURES * len(spec.robots) + 3 + spec.size_x * spec.size_y


def observe(
    spec: MapSpec, robots: Sequence[Robot], with_critic: bool = True
) -> Tuple[List[List[float]], List[List[float]]]:
    """Return (actor observations, critic observations), one row per robot.

    With ``with_critic=False`` the second list is empty, which is all that acting needs.
    """
    levels = spec.levels
    occupied = {robot.cell: index for index, robot in enumerate(robots)}
    span = max(spec.size_x, spec.size_y, 2) - 1
    rise = max(levels - 1, 1)
    target = spec.target
    walls = [float((x, y) in spec.walls) for x in range(spec.size_x) for y in range(spec.size_y)]
    scene = [target.x / max(spec.size_x - 1, 1), target.y / max(spec.size_y - 1, 1), target.z / rise] + walls

    def state(robot: Robot) -> List[float]:
        heading = [0.0] * 4
        heading[robot.heading] = 1.0
        return [
            robot.x / max(spec.size_x - 1, 1),
            robot.y / max(spec.size_y - 1, 1),
            robot.z / rise,
            *heading,
            float((robot.x, robot.y, robot.z + 1) in occupied),
            float(robot.z > 0),
        ]

    actor_rows, critic_rows = [], []
    for index, me in enumerate(robots):
        fx, fy = DIRECTIONS[me.heading]
        rx, ry = DIRECTIONS[(me.heading + 1) % 4]
        row: List[float] = []

        for forward in range(VIEW, -VIEW - 1, -1):
            for right in range(-VIEW, VIEW + 1):
                x = me.x + right * rx + forward * fx
                y = me.y + right * ry + forward * fy
                row.append(0.0 if spec.free(x, y) else 1.0)
                for z in range(levels):
                    other = occupied.get((x, y, z))
                    row.append(1.0 if other is not None and other != index else 0.0)
                row.append(1.0 if (x, y) == (target.x, target.y) else 0.0)

        row.append(me.z / rise)
        row.append(float((me.x, me.y, me.z + 1) in occupied))

        dx, dy = target.x - me.x, target.y - me.y
        row += [(dx * rx + dy * ry) / span, (dx * fx + dy * fy) / span, (target.z - me.z) / rise]

        # Teammates in an order fixed by geometry alone: nearest first, then the one further
        # ahead, then the one further left. Robot indices never enter the observation.
        mates = []
        for other_index, other in enumerate(robots):
            if other_index == index:
                continue
            dx, dy = other.x - me.x, other.y - me.y
            right, forward, up = dx * rx + dy * ry, dx * fx + dy * fy, other.z - me.z
            mates.append((abs(right) + abs(forward), abs(up), -forward, right, up, other_index))
        mates.sort()
        for _, _, neg_forward, right, up, other_index in mates:
            visible = abs(right) <= VIEW and abs(neg_forward) <= VIEW
            heading = [0.0] * 4
            if visible:
                heading[(robots[other_index].heading - me.heading) % 4] = 1.0
            row += [right / span, -neg_forward / span, up / rise, float(visible), *heading]

        actor_rows.append(row)
        if with_critic:
            ordered = [me] + [robots[other_index] for *_, other_index in mates]
            critic_rows.append(row + [value for robot in ordered for value in state(robot)] + scene)
    return actor_rows, critic_rows
