"""Random maps, the eligibility rule, and train/validation/test splits that respect grid symmetry."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from .core import Item, MapSpec, Robot
from .script import reference_plan


@dataclass(frozen=True)
class Task:
    """A family of maps. Sizes, wall density and the step limit are provisional until Phase 3 freezes them."""

    name: str
    robots: int
    target_level: int
    size_x: int = 7
    size_y: int = 7
    levels: int = 2
    wall_density: float = 0.15
    max_steps: int = 100


SOLO = Task("solo", robots=1, target_level=0)
TASK_A = Task("A", robots=2, target_level=1)
TASK_B = Task("B", robots=3, target_level=1)
TASK_C = Task("C", robots=3, target_level=2, levels=3)  # a tower of three: base, middle and the collector on top
TASKS = {task.name: task for task in (SOLO, TASK_A, TASK_B, TASK_C)}

#: Share of the step limit the reference plan may use on an eligible map.
ELIGIBLE_BUDGET_SHARE = 0.5

#: Split boundaries on a 0-99 hash bucket: train < 60 <= validation < 80 <= test.
SPLIT_BOUNDS = (("train", 60), ("validation", 80), ("test", 100))


def draw_map(task: Task, rng: np.random.Generator, spawn_radius: Optional[int] = None) -> MapSpec:
    """Draw one map. It may be ineligible; ``sample_maps`` and ``MapStream`` filter.

    With ``spawn_radius`` the robots start within that many cells of the target's column, counting
    diagonal steps as one. This is the "start closer" setting used by a training curriculum.
    """
    cells = [(x, y) for x in range(task.size_x) for y in range(task.size_y)]
    order = rng.permutation(len(cells))
    wall_count = int(round(task.wall_density * len(cells)))
    walls = frozenset(cells[i] for i in order[:wall_count])
    free = [cells[i] for i in order[wall_count:]]
    if len(free) < task.robots + 1:
        raise ValueError("the wall density leaves too few free cells")

    # The target sits above (or on) a free cell. Robots start on other free cells, clear of items.
    target_cell = free[0]
    target = Item(0, target_cell[0], target_cell[1], task.target_level, target=True)
    spawn_pool = free[1:] if task.target_level == 0 else free
    if spawn_radius is not None:
        reach = lambda cell: max(abs(cell[0] - target_cell[0]), abs(cell[1] - target_cell[1]))
        near = [cell for cell in spawn_pool if reach(cell) <= spawn_radius]
        # Too few cells that close: fall back to the nearest ones.
        spawn_pool = near if len(near) >= task.robots else sorted(spawn_pool, key=reach)[: task.robots]
    spawn_order = rng.permutation(len(spawn_pool))[: task.robots]
    headings = rng.integers(0, 4, size=task.robots)
    robots = tuple(
        Robot(spawn_pool[i][0], spawn_pool[i][1], 0, int(heading)) for i, heading in zip(spawn_order, headings)
    )
    return MapSpec(task.size_x, task.size_y, task.levels, walls, robots, (target,), task.max_steps, task.name)


def prebuilt_start(spec: MapSpec, placed: int) -> MapSpec:
    """The same map with part of the tower already standing beneath the target, for a training curriculum.

    The reference plan names the base and, for a high target, the middle. The first ``placed`` of
    them start in the target's column: the base on the ground and the middle on its back. Every
    other robot starts where the map put it, and its planned route to the column still holds,
    because that route passes nobody but the robots now in the tower. A plan in which a robot
    first steps out of the way has no such start.
    """
    plan = reference_plan(spec)
    if plan is None or plan.mover is not None or not 0 <= placed <= spec.target.z:
        raise ValueError(f"{placed} robots cannot be placed beneath this target")
    robots = list(spec.robots)
    for level, index in enumerate((plan.supporter, plan.middle)[:placed]):
        robots[index] = Robot(spec.target.x, spec.target.y, level, robots[index].heading)
    return replace(spec, robots=tuple(robots))


def is_eligible(spec: MapSpec) -> bool:
    """Decide whether a map counts toward the success-rate denominator.

    A map is eligible when enough robots can reach the target's column to collect it, and the
    reference plan, with the robots moving one after the other, fits within a fixed share of
    the step limit. Both are computed from shortest paths on the map alone.
    """
    plan = reference_plan(spec)
    return plan is not None and plan.bound <= ELIGIBLE_BUDGET_SHARE * spec.max_steps


# --------------------------------------------------------------- symmetry


def _transform(spec: MapSpec, rotations: int, mirror: bool) -> tuple:
    """Describe the map after mirroring in x and rotating a quarter turn ``rotations`` times."""
    size_x, size_y = spec.size_x, spec.size_y

    def move(x: int, y: int, heading: int = 0) -> Tuple[int, int, int]:
        sx = size_x
        sy = size_y
        if mirror:
            x, heading = sx - 1 - x, (-heading) % 4
        for _ in range(rotations):
            x, y, heading = sy - 1 - y, x, (heading - 1) % 4
            sx, sy = sy, sx
        return x, y, heading

    out_x, out_y = (size_x, size_y) if rotations % 2 == 0 else (size_y, size_x)
    walls = tuple(sorted(move(x, y)[:2] for x, y in spec.walls))
    robots = tuple(sorted((x, y, r.z, h) for r in spec.robots for x, y, h in [move(r.x, r.y, r.heading)]))
    items = tuple(sorted((x, y, i.z, i.target) for i in spec.items for x, y, _ in [move(i.x, i.y)]))
    return (out_x, out_y, spec.levels, spec.max_steps, walls, robots, items)


def symmetries(spec: MapSpec) -> List[MapSpec]:
    """The eight rotations and reflections of a map, as maps."""
    result = []
    for mirror in (False, True):
        for rotations in range(4):
            size_x, size_y, levels, max_steps, walls, robots, items = _transform(spec, rotations, mirror)
            result.append(
                MapSpec(
                    size_x,
                    size_y,
                    levels,
                    frozenset(walls),
                    tuple(Robot(x, y, z, heading) for x, y, z, heading in robots),
                    tuple(Item(index, x, y, z, target) for index, (x, y, z, target) in enumerate(items)),
                    max_steps,
                    spec.task,
                )
            )
    return result


def canonical_key(spec: MapSpec) -> str:
    """Identify a map up to rotation, reflection and the order of its robots and items."""
    smallest = min(_transform(spec, rotations, mirror) for mirror in (False, True) for rotations in range(4))
    return hashlib.sha256(repr(smallest).encode()).hexdigest()


def layout_key(spec: MapSpec) -> str:
    """Identify a map's layout, its walls and items without its robots, up to rotation and reflection.

    Two maps with the same layout key are one template with different starts. A start that is
    rebuilt on a map, as a contest start is, keeps the map's layout key and loses its canonical key.
    """
    described = (_transform(spec, rotations, mirror) for mirror in (False, True) for rotations in range(4))
    smallest = min((size_x, size_y, levels, steps, walls, items) for size_x, size_y, levels, steps, walls, _, items in described)
    return hashlib.sha256(repr(smallest).encode()).hexdigest()


def split_of(spec: MapSpec) -> str:
    """Assign a map to a split from its canonical key, so its mirror images land in the same split."""
    bucket = int(canonical_key(spec)[:8], 16) % 100
    return next(name for name, bound in SPLIT_BOUNDS if bucket < bound)


# --------------------------------------------------------------- sampling


@dataclass
class MapSet:
    """Eligible, distinct maps of one split, with the counts that define the denominator."""

    task: str
    split: str
    seed: int
    maps: List[MapSpec] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=lambda: dict(drawn=0, ineligible=0, other_split=0, duplicate=0))


def sample_maps(task: Task, split: str, count: int, seed: int = 0) -> MapSet:
    """Collect ``count`` eligible maps of a split. The result depends only on the arguments."""
    if split not in {name for name, _ in SPLIT_BOUNDS}:
        raise ValueError(f"unknown split {split!r}")
    result = MapSet(task.name, split, seed)
    seen = set()
    index = 0
    while len(result.maps) < count:
        # One independent generator per draw. Nothing reads NumPy's global state.
        spec = draw_map(task, np.random.default_rng([seed, index]))
        index += 1
        result.counts["drawn"] += 1
        if not is_eligible(spec):
            result.counts["ineligible"] += 1
            continue
        key = canonical_key(spec)
        if split_of(spec) != split:
            result.counts["other_split"] += 1
        elif key in seen:
            result.counts["duplicate"] += 1
        else:
            seen.add(key)
            result.maps.append(spec)
    return result


class MapStream:
    """An endless supply of eligible maps from one split, for training.

    The stream's whole state is the number of draws made so far, so a run can save it and
    resume with exactly the maps it would have seen.
    """

    def __init__(self, task: Task, split: str, seed: int, stream: int = 0, draws: int = 0):
        self.task = task
        self.split = split
        self.seed = seed
        self.stream = stream
        self.draws = draws

    def next(self, spawn_radius: Optional[int] = None, prebuilt: int = 0) -> MapSpec:
        """The next eligible map. With ``prebuilt`` that many robots of the tower start in place (see ``prebuilt_start``)."""
        while True:
            rng = np.random.default_rng([self.seed, self.stream, self.draws])
            self.draws += 1
            spec = draw_map(self.task, rng, spawn_radius)
            if split_of(spec) == self.split and is_eligible(spec):  # the cheaper test first
                return prebuilt_start(spec, prebuilt) if prebuilt else spec


class FixedMap:
    """A stream that always returns the same map. Used for the single-map learning check."""

    def __init__(self, spec: MapSpec):
        self.spec = spec
        self.draws = 0

    def next(self, spawn_radius: Optional[int] = None, prebuilt: int = 0) -> MapSpec:
        self.draws += 1
        return self.spec
