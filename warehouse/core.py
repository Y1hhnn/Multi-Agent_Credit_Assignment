"""Rules of the warehouse grid: robots, items, six actions, simultaneous-move resolution and pickup events.

The environment is deterministic. All randomness lives in map generation (``warehouse.maps``),
which takes an explicit generator, so parallel environments never share random state.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple


class Action(IntEnum):
    STAY = 0
    FORWARD = 1
    CLIMB = 2
    DESCEND = 3
    TURN_LEFT = 4
    TURN_RIGHT = 5


#: Actions that keep a robot in its cell. A robot being climbed on must choose one of these.
HOLD = frozenset({Action.STAY, Action.TURN_LEFT, Action.TURN_RIGHT})

#: Heading index -> (dx, dy). Turning right adds one: north, east, south, west.
DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))

Cell = Tuple[int, int, int]


@dataclass(frozen=True)
class Robot:
    x: int
    y: int
    z: int = 0
    heading: int = 0

    @property
    def cell(self) -> Cell:
        return (self.x, self.y, self.z)


@dataclass(frozen=True)
class Item:
    id: int
    x: int
    y: int
    z: int = 0
    target: bool = False

    @property
    def cell(self) -> Cell:
        return (self.x, self.y, self.z)


@dataclass(frozen=True)
class MapSpec:
    """Initial state and limits of one episode. ``levels`` is the number of height levels (2 for A and B)."""

    size_x: int
    size_y: int
    levels: int
    walls: FrozenSet[Tuple[int, int]]
    robots: Tuple[Robot, ...]
    items: Tuple[Item, ...]
    max_steps: int
    task: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "walls", frozenset(tuple(w) for w in self.walls))
        object.__setattr__(self, "robots", tuple(self.robots))
        object.__setattr__(self, "items", tuple(sorted(self.items, key=lambda item: item.id)))
        self._validate()

    def _validate(self) -> None:
        if min(self.size_x, self.size_y, self.levels, self.max_steps) < 1:
            raise ValueError("sizes, levels and max_steps must be positive")
        if not self.robots:
            raise ValueError("a map needs at least one robot")
        for wall in self.walls:
            if not self.in_bounds(*wall):
                raise ValueError(f"wall {wall} is outside the grid")
        cells = {robot.cell for robot in self.robots}
        if len(cells) != len(self.robots):
            raise ValueError("two robots start in the same cell")
        for robot in self.robots:
            if not self.free(robot.x, robot.y) or not 0 <= robot.z < self.levels or robot.heading not in range(4):
                raise ValueError(f"invalid robot start {robot}")
            if robot.z > 0 and (robot.x, robot.y, robot.z - 1) not in cells:
                raise ValueError(f"robot {robot} starts unsupported")
        if len({item.id for item in self.items}) != len(self.items):
            raise ValueError("item ids must be unique")
        if len({item.cell for item in self.items}) != len(self.items):
            raise ValueError("two items share a cell")
        for item in self.items:
            if not self.in_bounds(item.x, item.y) or not 0 <= item.z < self.levels:
                raise ValueError(f"item {item} is outside the grid")
            if item.cell in cells:
                raise ValueError(f"a robot starts on item {item.id}")
        if sum(item.target for item in self.items) != 1:
            raise ValueError("a map needs exactly one target item")

    @property
    def target(self) -> Item:
        return next(item for item in self.items if item.target)

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.size_x and 0 <= y < self.size_y

    def free(self, x: int, y: int) -> bool:
        """True when a robot can stand on the ground at (x, y)."""
        return self.in_bounds(x, y) and (x, y) not in self.walls

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "size_x": self.size_x,
            "size_y": self.size_y,
            "levels": self.levels,
            "max_steps": self.max_steps,
            "walls": sorted(list(wall) for wall in self.walls),
            "robots": [{"x": r.x, "y": r.y, "z": r.z, "heading": r.heading} for r in self.robots],
            "items": [{"id": i.id, "x": i.x, "y": i.y, "z": i.z, "target": i.target} for i in self.items],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MapSpec":
        return cls(
            size_x=data["size_x"],
            size_y=data["size_y"],
            levels=data["levels"],
            walls=frozenset(tuple(wall) for wall in data["walls"]),
            robots=tuple(Robot(**robot) for robot in data["robots"]),
            items=tuple(Item(**item) for item in data["items"]),
            max_steps=data["max_steps"],
            task=data.get("task", ""),
        )


@dataclass(frozen=True)
class PickupEvent:
    """One collected item. ``support_chain`` lists the robots beneath the collector, top to bottom."""

    episode: int
    step: int
    item_id: int
    height: int
    collector: int
    support_chain: Tuple[int, ...]
    target: bool

    @property
    def cooperative(self) -> bool:
        return bool(self.support_chain)

    def to_dict(self) -> dict:
        return {
            "episode": self.episode,
            "step": self.step,
            "item_id": self.item_id,
            "height": self.height,
            "collector": self.collector,
            "support_chain": list(self.support_chain),
            "target": self.target,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PickupEvent":
        return cls(**{**data, "support_chain": tuple(data["support_chain"])})


@dataclass(frozen=True)
class Outcome:
    """What happened to one robot's action. ``blocked_by`` names the robot responsible for a failure, if any."""

    action: Action
    ok: bool
    reason: str = ""
    blocked_by: Optional[int] = None


@dataclass(frozen=True)
class StepResult:
    events: Tuple[PickupEvent, ...]
    outcomes: Tuple[Outcome, ...]
    terminated: bool
    truncated: bool


@dataclass
class EpisodeStats:
    """Per-episode counters. Stacks, stacked time and cooperative pickups are counted separately."""

    episode: int
    robots: int
    steps: int = 0
    pickups: int = 0
    cooperative_pickups: int = 0
    pickups_by_robot: List[int] = field(default_factory=list)
    climbs: int = 0
    descents: int = 0
    stack_formations: int = 0  # successful climbs onto a ground-level robot
    stacked_steps: int = 0  # steps that end with at least one elevated robot
    success: bool = False
    timed_out: bool = False

    def __post_init__(self) -> None:
        if not self.pickups_by_robot:
            self.pickups_by_robot = [0] * self.robots


class WarehouseEnv:
    """Deterministic multi-robot grid. Call ``reset`` before the first ``step``."""

    def __init__(self, spec: MapSpec):
        self.spec = spec
        self.episode = -1
        self.robots: List[Robot] = []
        self.collected: set = set()
        self.events: List[PickupEvent] = []
        self.outcomes: Tuple[Outcome, ...] = ()
        self.stats = EpisodeStats(episode=-1, robots=len(spec.robots))
        self.terminated = False
        self.truncated = False

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    @property
    def steps(self) -> int:
        return self.stats.steps

    def reset(self, spec: Optional[MapSpec] = None, episode: Optional[int] = None) -> "WarehouseEnv":
        if spec is not None:
            self.spec = spec
        self.episode = self.episode + 1 if episode is None else episode
        self.robots = list(self.spec.robots)
        self.collected = set()
        self.events = []
        self.outcomes = ()
        self.stats = EpisodeStats(episode=self.episode, robots=len(self.robots))
        self.terminated = False
        self.truncated = False
        return self

    def get_state(self) -> dict:
        """The running episode as plain data, enough to continue it after a restart."""
        return {
            "map": self.spec.to_dict(),
            "episode": self.episode,
            "robots": [[robot.x, robot.y, robot.z, robot.heading] for robot in self.robots],
            "collected": sorted(self.collected),
            "events": [event.to_dict() for event in self.events],
            "stats": asdict(self.stats),
            "terminated": self.terminated,
            "truncated": self.truncated,
        }

    def set_state(self, state: dict) -> "WarehouseEnv":
        self.spec = MapSpec.from_dict(state["map"])
        self.episode = state["episode"]
        self.robots = [Robot(x, y, z, heading) for x, y, z, heading in state["robots"]]
        self.collected = set(state["collected"])
        self.events = [PickupEvent.from_dict(event) for event in state["events"]]
        self.outcomes = ()
        self.stats = EpisodeStats(**state["stats"])
        self.terminated = state["terminated"]
        self.truncated = state["truncated"]
        return self

    # ------------------------------------------------------------------ step

    def step(self, actions: Sequence[int]) -> StepResult:
        if self.episode < 0:
            raise RuntimeError("call reset() before step()")
        if self.done:
            raise RuntimeError("the episode is over; call reset()")
        if len(actions) != len(self.robots):
            raise ValueError(f"expected {len(self.robots)} actions, got {len(actions)}")
        actions = [Action(action) for action in actions]
        occupied: Dict[Cell, int] = {robot.cell: index for index, robot in enumerate(self.robots)}

        # 1. Each moving robot proposes one destination, judged against the state before the step.
        targets: Dict[int, Cell] = {}
        failures: Dict[int, Tuple[str, Optional[int]]] = {}
        for index, action in enumerate(actions):
            if action in HOLD:
                continue
            reason, blocker, target = self._propose(index, action, actions, occupied)
            if target is None:
                failures[index] = (reason, blocker)
            else:
                targets[index] = target

        # 2. Moves into the same cell all fail, and two robots may not exchange cells.
        #    Failures are collected before any is applied, so robot order cannot matter.
        claims: Dict[Cell, List[int]] = defaultdict(list)
        for index, target in targets.items():
            claims[target].append(index)
        rejected: Dict[int, Tuple[str, Optional[int]]] = {}
        for group in claims.values():
            if len(group) > 1:
                for index in group:
                    other = next(j for j in group if j != index) if len(group) == 2 else None
                    rejected[index] = ("conflict", other)
        for index, target in targets.items():
            other = occupied.get(target)
            if other is not None and targets.get(other) == self.robots[index].cell:
                rejected[index] = ("swap", other)
        for index, failure in rejected.items():
            failures[index] = failure
            del targets[index]

        # 3. A move into an occupied cell succeeds only if the occupant leaves it this step.
        changed = True
        while changed:
            changed = False
            for index, target in list(targets.items()):
                occupant = occupied.get(target)
                if occupant is not None and occupant not in targets:
                    failures[index] = ("occupied", occupant)
                    del targets[index]
                    changed = True

        # 4. Apply moves and turns.
        stats = self.stats
        for index, action in enumerate(actions):
            robot = self.robots[index]
            if action == Action.TURN_LEFT:
                self.robots[index] = Robot(robot.x, robot.y, robot.z, (robot.heading - 1) % 4)
            elif action == Action.TURN_RIGHT:
                self.robots[index] = Robot(robot.x, robot.y, robot.z, (robot.heading + 1) % 4)
            elif index in targets:
                x, y, z = targets[index]
                self.robots[index] = Robot(x, y, z, robot.heading)
                if action == Action.CLIMB:
                    stats.climbs += 1
                    stats.stack_formations += int(z == 1)
                elif action == Action.DESCEND:
                    stats.descents += 1
        stats.steps += 1
        stats.stacked_steps += int(any(robot.z > 0 for robot in self.robots))

        # 5. Pickups, then termination and truncation.
        events = self._collect()
        if any(event.target for event in events):
            self.terminated = True
            stats.success = True
        elif stats.steps >= self.spec.max_steps:
            self.truncated = True
            stats.timed_out = True

        self.outcomes = tuple(
            Outcome(action, index not in failures, *failures.get(index, ("", None)))
            for index, action in enumerate(actions)
        )
        return StepResult(events, self.outcomes, self.terminated, self.truncated)

    def _propose(
        self, index: int, action: Action, actions: Sequence[Action], occupied: Dict[Cell, int]
    ) -> Tuple[str, Optional[int], Optional[Cell]]:
        """Return (failure reason, blocking robot, destination). The destination is None on failure."""
        robot = self.robots[index]
        above = occupied.get((robot.x, robot.y, robot.z + 1))
        if above is not None:
            return "supporting", above, None
        dx, dy = DIRECTIONS[robot.heading]
        fx, fy = robot.x + dx, robot.y + dy

        if action == Action.DESCEND:
            if robot.z == 0:
                return "on_ground", None, None
            return self._ground_cell(fx, fy)
        if robot.z > 0:
            return "elevated", None, None
        if action == Action.FORWARD:
            return self._ground_cell(fx, fy)

        # CLIMB: onto the first empty cell above the column ahead, while every robot in it holds.
        column: List[int] = []
        while (fx, fy, len(column)) in occupied:
            column.append(occupied[(fx, fy, len(column))])
        if not column:
            return "no_supporter", None, None
        if len(column) >= self.spec.levels:
            return "column_full", column[-1], None
        for supporter in column:
            if actions[supporter] not in HOLD:
                return "supporter_not_holding", supporter, None
        return "", None, (fx, fy, len(column))

    def _ground_cell(self, x: int, y: int) -> Tuple[str, Optional[int], Optional[Cell]]:
        if not self.spec.in_bounds(x, y):
            return "out_of_bounds", None, None
        if (x, y) in self.spec.walls:
            return "wall", None, None
        return "", None, (x, y, 0)

    def _collect(self) -> Tuple[PickupEvent, ...]:
        position = {robot.cell: index for index, robot in enumerate(self.robots)}
        events = []
        for item in self.spec.items:
            collector = position.get(item.cell)
            if collector is None or item.id in self.collected:
                continue
            chain = tuple(position[(item.x, item.y, z)] for z in range(item.z - 1, -1, -1))
            event = PickupEvent(self.episode, self.stats.steps, item.id, item.z, collector, chain, item.target)
            self.collected.add(item.id)
            self.events.append(event)
            self.stats.pickups += 1
            self.stats.cooperative_pickups += int(event.cooperative)
            self.stats.pickups_by_robot[collector] += 1
            events.append(event)
        return tuple(events)


# ---------------------------------------------------------------- episodes


@dataclass(frozen=True)
class EpisodeRecord:
    """Everything needed to replay an episode and to count it once in an evaluation."""

    spec: MapSpec
    episode: int
    actions: Tuple[Tuple[int, ...], ...]
    events: Tuple[PickupEvent, ...]
    stats: EpisodeStats

    @property
    def success(self) -> bool:
        return self.stats.success

    def to_dict(self) -> dict:
        return {
            "map": self.spec.to_dict(),
            "episode": self.episode,
            "actions": [list(joint) for joint in self.actions],
            "events": [event.to_dict() for event in self.events],
            "success": self.success,
            "steps": self.stats.steps,
        }


Policy = Callable[[WarehouseEnv], Sequence[int]]


def run_episode(spec: MapSpec, policy: Policy, episode: int = 0) -> EpisodeRecord:
    """Run one episode to termination or to the step limit. ``policy(env)`` returns one action per robot."""
    env = WarehouseEnv(spec).reset(episode=episode)
    actions = []
    while not env.done:
        joint = tuple(int(action) for action in policy(env))
        env.step(joint)
        actions.append(joint)
    return EpisodeRecord(spec, episode, tuple(actions), tuple(env.events), env.stats)


def play(spec: MapSpec, actions: Sequence[Sequence[int]], episode: int = 0) -> EpisodeRecord:
    """Play a fixed list of joint actions, then hold still until the episode ends."""
    queue = [tuple(joint) for joint in actions]
    hold = (int(Action.STAY),) * len(spec.robots)
    return run_episode(spec, lambda env: queue[env.steps] if env.steps < len(queue) else hold, episode)


def replay(record: EpisodeRecord) -> EpisodeRecord:
    """Re-run a recorded episode from its map and actions."""
    return play(record.spec, record.actions, record.episode)


def success_rate(records: Sequence[EpisodeRecord]) -> float:
    """Fraction of episodes that collected the target. Timed-out episodes stay in the denominator."""
    if not records:
        raise ValueError("no episodes to score")
    return sum(record.success for record in records) / len(records)
