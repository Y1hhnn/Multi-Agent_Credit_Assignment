"""Shared helpers for the environment tests."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from warehouse import Action, Item, MapSpec, PickupEvent, Robot, WarehouseEnv

FIXTURES = Path(__file__).parent / "fixtures"
NORTH, EAST, SOUTH, WEST = range(4)
STAY, FORWARD, CLIMB, DESCEND, LEFT, RIGHT = Action


@dataclass
class Case:
    spec: MapSpec
    actions: List[Tuple[int, ...]]
    events: List[PickupEvent]
    steps: int


def load_case(name: str) -> Case:
    data = json.loads((FIXTURES / f"{name}.json").read_text())
    return Case(
        spec=MapSpec.from_dict(data["map"]),
        actions=[tuple(joint) for joint in data["actions"]],
        events=[PickupEvent.from_dict(event) for event in data["expected_events"]],
        steps=data["expected_steps"],
    )


def grid(
    robots: Sequence[tuple],
    items: Optional[Sequence[Item]] = None,
    size: int = 5,
    levels: int = 2,
    walls: Sequence[Tuple[int, int]] = (),
    max_steps: int = 30,
) -> MapSpec:
    """Build a small open map. Robots are (x, y, heading) or (x, y, heading, z).

    Without ``items`` the map gets one out-of-the-way target on the top level of the far corner.
    """
    if items is None:
        items = [Item(0, size - 1, size - 1, levels - 1, target=True)]
    placed = tuple(Robot(r[0], r[1], r[3] if len(r) > 3 else 0, r[2]) for r in robots)
    return MapSpec(size, size, levels, frozenset(walls), placed, tuple(items), max_steps, "test")


def started(spec: MapSpec) -> WarehouseEnv:
    return WarehouseEnv(spec).reset()


def cells(env: WarehouseEnv) -> List[Tuple[int, int, int]]:
    return [robot.cell for robot in env.robots]


def quarter_turn(spec: MapSpec) -> MapSpec:
    """Rotate a map a quarter turn, keeping the order of its robots and items."""
    move = lambda x, y: (spec.size_y - 1 - y, x)
    return MapSpec(
        spec.size_y,
        spec.size_x,
        spec.levels,
        frozenset(move(x, y) for x, y in spec.walls),
        tuple(Robot(*move(r.x, r.y), r.z, (r.heading - 1) % 4) for r in spec.robots),
        tuple(Item(i.id, *move(i.x, i.y), i.z, i.target) for i in spec.items),
        spec.max_steps,
        spec.task,
    )
