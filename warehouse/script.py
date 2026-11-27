"""Scripted reference solutions: shortest-path planning and a policy that executes a plan.

The reference picks the pair of robots with the shortest plan and leaves any other robot where
it starts. Such a plan exists whenever two robots can reach the cell under the target, because
the two nearest robots always qualify:

* the nearest robot's shortest path cannot contain another robot, which would then be nearer;
* the same holds for the next-nearest robot among the rest, and its path only meets the
  supporter's cell at the very end, so it can stop on the cell before it.

``pair_plan`` plans for one chosen pair. When the third robot stands in that pair's way, it
first moves to the nearest cell that lets them through. ``classify`` uses the same plans to
say whether a three-robot layout starts out obstructed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import AbstractSet, Dict, FrozenSet, List, Optional, Sequence, Tuple

from .core import DIRECTIONS, Action, EpisodeRecord, MapSpec, Robot, WarehouseEnv, run_episode

Ground = Tuple[int, int]
Pose = Tuple[int, int, int]  # x, y, heading
Search = Dict[Pose, Optional[Tuple[Pose, Action]]]


def search(spec: MapSpec, start: Robot, blocked: AbstractSet[Ground] = frozenset()) -> Search:
    """Breadth-first search over ground poses. Maps every reachable pose to the step that reached it."""
    origin: Pose = (start.x, start.y, start.heading)
    parent: Search = {origin: None}
    queue = deque([origin])
    while queue:
        pose = queue.popleft()
        x, y, heading = pose
        dx, dy = DIRECTIONS[heading]
        ahead = (x + dx, y + dy)
        moves = [
            ((x, y, (heading - 1) % 4), Action.TURN_LEFT),
            ((x, y, (heading + 1) % 4), Action.TURN_RIGHT),
        ]
        if spec.free(*ahead) and ahead not in blocked:
            moves.insert(0, ((ahead[0], ahead[1], heading), Action.FORWARD))
        for nxt, action in moves:
            if nxt not in parent:
                parent[nxt] = (pose, action)
                queue.append(nxt)
    return parent


def actions_to(found: Search, pose: Pose) -> Tuple[Action, ...]:
    actions: List[Action] = []
    while found[pose] is not None:
        pose, action = found[pose]
        actions.append(action)
    return tuple(reversed(actions))


def shortest_actions(
    spec: MapSpec, start: Robot, goals: AbstractSet[Pose], blocked: AbstractSet[Ground] = frozenset()
) -> Optional[Tuple[Action, ...]]:
    """Fewest turn and forward actions that take a ground robot from ``start`` to any pose in ``goals``."""
    found = search(spec, start, blocked)
    for pose in found:  # poses are stored in the order the search reached them, nearest first
        if pose in goals:
            return actions_to(found, pose)
    return None


def path_cells(start: Robot, actions: Sequence[Action]) -> List[Ground]:
    """Ground cells a robot occupies while executing ``actions``, starting with its current cell."""
    x, y, heading = start.x, start.y, start.heading
    cells = [(x, y)]
    for action in actions:
        if action == Action.TURN_LEFT:
            heading = (heading - 1) % 4
        elif action == Action.TURN_RIGHT:
            heading = (heading + 1) % 4
        elif action == Action.FORWARD:
            x, y = x + DIRECTIONS[heading][0], y + DIRECTIONS[heading][1]
            cells.append((x, y))
    return cells


@dataclass(frozen=True)
class Plan:
    """Who does what. ``bound`` is the length of the plan when the robots move one after the other.

    ``mover`` is a robot outside the pickup that first steps aside with ``mover_actions``.
    A high pickup also has a ``middle``: the robot that walks up to the supporter with
    ``middle_actions``, climbs onto it and holds while the collector climbs past it to the top.
    """

    collector: int
    supporter: Optional[int]
    collector_actions: Tuple[Action, ...]
    supporter_actions: Tuple[Action, ...] = ()
    mover: Optional[int] = None
    mover_actions: Tuple[Action, ...] = ()
    middle: Optional[int] = None
    middle_actions: Tuple[Action, ...] = ()

    @property
    def bound(self) -> int:
        climbs = (self.supporter is not None) + (self.middle is not None)  # one climb for each robot that leaves the ground
        return len(self.mover_actions) + len(self.supporter_actions) + len(self.middle_actions) + len(self.collector_actions) + climbs

    @property
    def order(self) -> tuple:
        """Sort key: shortest first, then by role indices so that ties resolve the same way every time."""
        return (self.bound, self.collector, -1 if self.supporter is None else self.supporter, -1 if self.middle is None else self.middle)


def _check_plannable(spec: MapSpec) -> None:
    if spec.target.z > 2:
        raise NotImplementedError("targets above the third level are not planned")
    if any(robot.z > 0 for robot in spec.robots):
        raise NotImplementedError("plans start with every robot on the ground")


def role_plans(spec: MapSpec, robots: Sequence[int], obstacles: AbstractSet[Ground] = frozenset()) -> List[Plan]:
    """Every plan in which only ``robots`` take roles, around ``obstacles`` that never move.

    Robots that are neither listed nor represented by an obstacle are treated as absent. For a
    high target the robots move one after the other: the supporter walks beneath the target,
    the middle walks up to it and climbs, and the collector walks up and climbs to the top.
    Each walks around the robots that are still on the ground where it finds them.
    """
    _check_plannable(spec)
    target = spec.target
    base = (target.x, target.y)
    if not spec.free(*base) or base in obstacles:
        return []
    starts = {index: (spec.robots[index].x, spec.robots[index].y) for index in robots}
    on_base = frozenset((base[0], base[1], heading) for heading in range(4))
    # A collector of a mid-level item stops next to the base, facing it.
    facing_base = frozenset((base[0] - dx, base[1] - dy, heading) for heading, (dx, dy) in enumerate(DIRECTIONS))

    plans: List[Plan] = []
    for mover in robots:
        others = frozenset(cell for index, cell in starts.items() if index != mover)
        to_base = shortest_actions(spec, spec.robots[mover], on_base, others | obstacles)
        if to_base is None:
            continue
        if target.z == 0:
            plans.append(Plan(mover, None, to_base))
            continue
        if target.z == 2:
            for middle in robots:
                for collector in robots:
                    if len({mover, middle, collector}) < 3:
                        continue
                    # The middle walks while the collector still stands at its start. The collector walks last, past nobody.
                    second = shortest_actions(spec, spec.robots[middle], facing_base, obstacles | {base, starts[collector]})
                    third = shortest_actions(spec, spec.robots[collector], facing_base, obstacles | {base})
                    if second is not None and third is not None:
                        plans.append(Plan(collector, mover, third, to_base, middle=middle, middle_actions=second))
            continue
        for collector in robots:
            if collector == mover:
                continue
            waiting = frozenset(cell for index, cell in starts.items() if index not in (mover, collector))
            approach = shortest_actions(spec, spec.robots[collector], facing_base, waiting | obstacles | {base})
            if approach is not None:
                plans.append(Plan(collector, mover, approach, to_base))
    return plans


def reference_plan(spec: MapSpec) -> Optional[Plan]:
    """The shortest plan over every assignment of roles. Robots without a role stay where they start.

    Taking the minimum makes the plan length the same for every mirror image of a map. Returns
    None when no supported route to the target exists.
    """
    plans = role_plans(spec, range(len(spec.robots)))
    return min(plans, key=lambda plan: plan.order) if plans else None


def _starts(spec: MapSpec, robots: Sequence[int]) -> FrozenSet[Ground]:
    return frozenset((spec.robots[index].x, spec.robots[index].y) for index in robots)


def pair_plan(spec: MapSpec, pair: Sequence[int]) -> Optional[Plan]:
    """A plan in which exactly this pair makes the pickup.

    It is the shortest plan with every other robot standing still. If the pair cannot get past
    a third robot, that robot first moves to the cell that makes the whole plan shortest.
    Returns None when the pair cannot make the pickup either way.
    """
    others = [index for index in range(len(spec.robots)) if index not in pair]
    plans = role_plans(spec, pair, _starts(spec, others))
    if plans or len(others) != 1:
        return min(plans, key=lambda plan: plan.order) if plans else None

    mover = others[0]
    found = search(spec, spec.robots[mover], _starts(spec, pair))
    parking: Dict[Ground, Tuple[Action, ...]] = {}
    for pose in sorted(found):
        actions = actions_to(found, pose)
        if pose[:2] not in parking or len(actions) < len(parking[pose[:2]]):
            parking[pose[:2]] = actions
    best: Optional[Plan] = None
    for cell, actions in sorted(parking.items(), key=lambda item: (len(item[1]), item[0])):
        if best is not None and len(actions) + 1 >= best.bound:
            break  # no cell this far away can give a shorter plan
        for plan in role_plans(spec, pair, frozenset({cell})):
            moved = Plan(plan.collector, plan.supporter, plan.collector_actions, plan.supporter_actions, mover, actions)
            if best is None or moved.order < best.order:
                best = moved
    return best


@dataclass(frozen=True)
class Layout:
    """How a three-robot map starts out.

    ``best_pairs`` are the pairs with the shortest plan when the remaining robot is taken off
    the map, and ``clear`` is that plan's length. ``blocked`` is the shortest of their plans
    with the remaining robot standing still at its start (None when none of them can get past).
    """

    best_pairs: Tuple[Tuple[int, int], ...]
    clear: int
    blocked: Optional[int]

    @property
    def obstructed(self) -> bool:
        return self.blocked is None or self.blocked > self.clear


def classify(spec: MapSpec) -> Optional[Layout]:
    """Find the best-placed pairs and say whether the remaining robot starts in their way.

    A layout is obstructed when every best-placed pair's plan is longer, or impossible, with
    its remaining robot standing still. Listing every tied pair keeps the answer independent of
    how the robots are numbered. Returns None for maps this does not apply to: other than three
    robots, a ground-level target, or no pair with a plan.
    """
    if len(spec.robots) != 3 or spec.target.z != 1:
        return None
    options = []
    for third in range(3):
        pair = tuple(index for index in range(3) if index != third)
        plans = role_plans(spec, pair)
        if plans:
            options.append((min(plan.bound for plan in plans), pair, third))
    if not options:
        return None
    clear = min(length for length, _, _ in options)
    best = [(pair, third) for length, pair, third in sorted(options) if length == clear]
    blocked = [plan.bound for pair, third in best for plan in role_plans(spec, pair, _starts(spec, [third]))]
    return Layout(tuple(pair for pair, _ in best), clear, min(blocked) if blocked else None)


class ScriptedPolicy:
    """Execute a plan with the supporter and collector moving at once.

    A robot that has to step aside does so first, while the others wait. After that the
    supporter never waits, and the collector waits rather than enter a cell the supporter
    still has to pass through, so the two never contest a cell and neither can block the other.

    With ``together`` the robot that steps aside moves at the same time as the pair. A move the
    environment refuses is tried again on the next step. That is faster when it works and can
    stall when two robots meet head on, so the follow-up's route timing tries both ways.

    A high pickup is executed one robot at a time, as it was planned: the supporter, then the
    middle with its climb, then the collector with its climb. The robots already in the tower
    stay, which is how they hold. Given the plan of the ground map, the policy also plays that
    map's prebuilt starts, where the supporter or both supporters begin in the tower.
    """

    def __init__(self, spec: MapSpec, plan: Optional[Plan] = None, together: bool = False):
        plan = reference_plan(spec) if plan is None else plan
        if plan is None:
            raise ValueError("the map has no reference plan")
        self.plan = plan
        self.together = together
        self._queues = {plan.collector: deque(plan.collector_actions)}
        if plan.supporter is not None:
            self._queues[plan.supporter] = deque(plan.supporter_actions)
        if plan.mover is not None:
            self._queues[plan.mover] = deque(plan.mover_actions)
        if plan.middle is not None:
            self._queues[plan.middle] = deque(plan.middle_actions)
        # A supporter or middle that starts in its place in the tower (a prebuilt start) has nowhere to walk.
        column = (spec.target.x, spec.target.y)
        for level, index in enumerate((plan.supporter, plan.middle)):
            if index is not None and spec.robots[index].cell == (*column, level):
                self._queues[index].clear()
        self._issued: FrozenSet[int] = frozenset()

    def __call__(self, env: WarehouseEnv) -> List[Action]:
        # Advance each queue only when the action it issued last step succeeded.
        for index in self._issued:
            if env.outcomes[index].ok:
                self._queues[index].popleft()

        plan = self.plan
        actions = [Action.STAY] * len(env.robots)
        if plan.middle is not None:  # a high pickup: one robot at a time
            self._issued = frozenset()
            for index, climbs in ((plan.supporter, False), (plan.middle, True), (plan.collector, True)):
                if self._queues[index]:
                    actions[index] = self._queues[index][0]
                    self._issued = frozenset({index})
                    break
                if climbs and env.robots[index].z == 0:
                    actions[index] = Action.CLIMB
                    break
            return actions
        issued = set()
        if plan.mover is not None and self._queues[plan.mover]:
            actions[plan.mover] = self._queues[plan.mover][0]
            issued.add(plan.mover)
            if not self.together:
                self._issued = frozenset(issued)
                return actions

        reserved: AbstractSet[Ground] = frozenset()
        if plan.supporter is not None:
            queue = self._queues[plan.supporter]
            reserved = frozenset(path_cells(env.robots[plan.supporter], queue))
            if queue:
                actions[plan.supporter] = queue[0]
                issued.add(plan.supporter)

        queue = self._queues[plan.collector]
        robot = env.robots[plan.collector]
        if queue:
            dx, dy = DIRECTIONS[robot.heading]
            if queue[0] != Action.FORWARD or (robot.x + dx, robot.y + dy) not in reserved:
                actions[plan.collector] = queue[0]
                issued.add(plan.collector)
        elif plan.supporter is not None and not self._queues[plan.supporter]:
            actions[plan.collector] = Action.CLIMB
        self._issued = frozenset(issued)
        return actions


def solve(spec: MapSpec, episode: int = 0, plan: Optional[Plan] = None, together: bool = False) -> EpisodeRecord:
    """Run a scripted plan on a map. The default is the reference plan."""
    return run_episode(spec, ScriptedPolicy(spec, plan, together), episode)
