"""Starts that offer a choice, and what the robots then did with it (PLAN.md, Scenario B follow-up, Stage 1).

    contest   two robots can take the same role on the same step. In a supporter contest the cell
              beneath the target is empty and both stand next to it, facing it. In a collector
              contest a third robot already stands there and both face it.
    route     a focal robot stands on the ground route of its two teammates. It can step aside and
              let them finish (yield), or take a role itself (join).

Everything here reads a map or a recorded episode. A label is fixed before any policy acts and is
never part of an observation. ``contest_trace`` and ``route_trace`` then say what the robots did.

Route times are the joint steps of scripted plans replayed in the environment. They are legal
solutions and upper bounds on the shortest time. A plan with a robot that steps aside is played
both ways, with that robot moving first and with it moving at once with the pair, and the
quicker one counts. A plan never climbs over a robot that is standing still, which the rules
allow at the same cost as walking through an empty cell. ``pickup_floor`` gives the matching
lower bound, which no legal play can beat. Where a replayed route meets its floor it is proved
shortest.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import DIRECTIONS, Action, EpisodeRecord, MapSpec, Robot, WarehouseEnv
from .script import Ground, Plan, actions_to, pair_plan, path_cells, role_plans, search, shortest_actions, solve

SUPPORTER, COLLECTOR = "supporter", "collector"
WINDOW = 8  # joint steps, the window PLAN.md proposes for H2 and H3
NEAR_EQUAL = 1  # routes that differ by at most this many joint steps count as costing nearly the same


def base_cell(spec: MapSpec) -> Ground:
    """The ground cell beneath the target."""
    return (spec.target.x, spec.target.y)


def faces(robot: Robot, cell: Ground) -> bool:
    """True for a ground robot whose next cell ahead is ``cell``."""
    dx, dy = DIRECTIONS[robot.heading]
    return robot.z == 0 and (robot.x + dx, robot.y + dy) == cell


# ---------------------------------------------------------------- contests


@dataclass(frozen=True)
class Contest:
    """Two or more robots that could each take ``role`` now if the others waited."""

    role: str
    contestants: Tuple[int, ...]
    supporter: Optional[int] = None  # the robot already beneath the target, in a collector contest

    @property
    def action(self) -> Action:
        """What taking the role means here: entering beneath the target, or climbing onto the supporter."""
        return Action.FORWARD if self.role == SUPPORTER else Action.CLIMB


def contest_at(spec: MapSpec, robots: Sequence[Robot]) -> Optional[Contest]:
    """The contest open in a state, if any. It depends on positions and headings only."""
    base = base_cell(spec)
    carrying = {(robot.x, robot.y) for robot in robots if robot.z > 0}  # a robot with another on its back cannot move
    facing = tuple(index for index, robot in enumerate(robots) if faces(robot, base) and (robot.x, robot.y) not in carrying)
    if len(facing) < 2:
        return None
    under = [index for index, robot in enumerate(robots) if (robot.x, robot.y) == base]
    if not under:
        return Contest(SUPPORTER, facing)
    return Contest(COLLECTOR, facing, under[0]) if len(under) == 1 else None


def contest_start(spec: MapSpec, role: str, rng: np.random.Generator) -> Optional[MapSpec]:
    """Rebuild a three-robot map's start as a contest for ``role``, keeping its walls and target.

    Two robots, chosen at random, are placed on two free cells next to the cell beneath the
    target, facing it. In a collector contest the remaining robot stands beneath the target. In
    a supporter contest it keeps its place, which must leave exactly two contestants. Returns
    None when the layout does not allow it.
    """
    if role not in (SUPPORTER, COLLECTOR):
        raise ValueError(f"unknown role {role!r}")
    base = base_cell(spec)
    beside = [
        (base[0] - dx, base[1] - dy, heading)
        for heading, (dx, dy) in enumerate(DIRECTIONS)
        if spec.free(base[0] - dx, base[1] - dy)
    ]
    if len(spec.robots) != 3 or len(beside) < 2:
        return None
    order = [int(index) for index in rng.permutation(3)]  # which robots contest is drawn, never read off their numbers
    places = [beside[int(index)] for index in rng.permutation(len(beside))[:2]]
    robots = list(spec.robots)
    for index, (x, y, heading) in zip(order, places):
        robots[index] = Robot(x, y, 0, heading)
    third = spec.robots[order[2]]
    if role == COLLECTOR:
        robots[order[2]] = Robot(base[0], base[1], 0, third.heading)
    elif (third.x, third.y) in {base, places[0][:2], places[1][:2]} or faces(third, base):
        return None
    return MapSpec(spec.size_x, spec.size_y, spec.levels, spec.walls, tuple(robots), spec.items, spec.max_steps, spec.task)


def contest_trace(record: EpisodeRecord, window: int = WINDOW) -> dict:
    """Replay an episode and label what happened to the contests in its first ``window`` joint steps.

    A step counts toward the contest that is open in the state before it. ``conflicts`` are the
    steps on which two or more contestants tried to take the role and the environment refused
    every one of them as a conflict. ``simultaneous`` counts such steps whatever reason it gave:
    a climb is refused as ``supporter_not_holding`` before conflicts are resolved. On ``waits``
    a contest was open and nobody tried. The cell beneath the target is ``vacated`` on the step
    it goes from holding a ground robot to holding none.
    """
    spec = record.spec
    base = (*base_cell(spec), 0)
    env = WarehouseEnv(spec).reset(episode=record.episode)
    opened = contest_at(spec, env.robots)
    conflicts = simultaneous = solo = waits = 0
    under = any(robot.cell == base for robot in env.robots)
    entered = 0 if under else None  # the step after which a robot first stood beneath the target
    vacated = None
    for step, joint in enumerate(record.actions, start=1):
        contest = contest_at(spec, env.robots)
        result = env.step(joint)
        was_under, under = under, any(robot.cell == base for robot in env.robots)
        if under and entered is None:
            entered = step
        if was_under and not under and vacated is None:
            vacated = step
        if step > window or contest is None:
            continue
        trying = [index for index in contest.contestants if joint[index] == contest.action]
        if len(trying) >= 2:
            simultaneous += 1
            conflicts += all(result.outcomes[index].reason == "conflict" for index in trying)
        elif trying:
            solo += 1
        else:
            waits += 1
    return {
        "role": None if opened is None else opened.role,
        "conflicts": conflicts,
        "conflict_label": ("none", "single")[conflicts] if conflicts < 2 else "repeated",
        "simultaneous": simultaneous,
        "solo_attempts": solo,
        "waits": waits,
        "entered_at": entered,
        "vacated_at": vacated,
        "left": vacated is not None and vacated <= window,
        "held_until_pickup": record.success and vacated is None,
        "success": record.success,
        "steps": record.stats.steps,
    }


def contest_tally(record: EpisodeRecord, window: Optional[int] = None) -> dict:
    """Replay an episode and count, for each role, the steps on which its contest was open and how they went.

    ``contest_trace`` counts the contests of both roles together. This keeps them apart, and
    without a ``window`` it reads the whole episode, as an ordinary map needs: there a contest
    can open at any step. ``open`` counts the steps before which the role's contest was open.
    ``conflicts`` counts those on which two or more contestants tried and were all refused as a
    conflict, and ``simultaneous`` those on which two or more tried, whatever reason the
    environment gave. ``left`` says whether the cell beneath the target went from holding a
    ground robot to holding none. With a ``window``, only the first so many joint steps count.
    """
    spec = record.spec
    base = (*base_cell(spec), 0)
    env = WarehouseEnv(spec).reset(episode=record.episode)
    tally = {name: {SUPPORTER: 0, COLLECTOR: 0} for name in ("open", "conflicts", "simultaneous")}
    under, left = any(robot.cell == base for robot in env.robots), False
    for joint in record.actions[:window]:
        contest = contest_at(spec, env.robots)
        result = env.step(joint)
        was_under, under = under, any(robot.cell == base for robot in env.robots)
        left = left or (was_under and not under)
        if contest is None:
            continue
        trying = [index for index in contest.contestants if joint[index] == contest.action]
        tally["open"][contest.role] += 1
        if len(trying) >= 2:
            tally["simultaneous"][contest.role] += 1
            tally["conflicts"][contest.role] += all(result.outcomes[index].reason == "conflict" for index in trying)
    return {**tally, "left": left}


# ------------------------------------------------------------------ routes


@dataclass(frozen=True)
class RouteChoice:
    """One focal robot's two ways to a pickup, each a scripted plan with its replayed length."""

    focal: int
    yield_plan: Plan
    join_plan: Plan
    yield_steps: int
    join_steps: int
    yield_floor: int  # no pickup by the other two, however they play, takes fewer joint steps than this
    join_floor: int  # the same for a pickup in which the focal robot takes a role

    @property
    def proved(self) -> bool:
        """Both replayed routes meet their floors, so both times and their difference are exact."""
        return self.yield_steps == self.yield_floor and self.join_steps == self.join_floor

    @property
    def difference(self) -> int:
        """Joint steps that joining saves over yielding. Negative when yielding is the faster route."""
        return self.yield_steps - self.join_steps

    @property
    def least_difference(self) -> int:
        """The smallest the difference could be under any legal play by the other two.

        The true difference between a pickup without the focal robot and the scripted join
        route lies between this and ``difference``. Zero or more proves that leaving the
        pickup to the others cannot beat this join route.
        """
        return self.yield_floor - self.join_steps


def _cells(spec: MapSpec, robots: Sequence[int]) -> frozenset:
    return frozenset((spec.robots[index].x, spec.robots[index].y) for index in robots)


def reaches_target(spec: MapSpec, index: int) -> bool:
    """Whether a robot could walk to the cell beneath the target with the map to itself."""
    base = base_cell(spec)
    return any(pose[:2] == base for pose in search(spec, spec.robots[index]))


def pickup_floor(spec: MapSpec, pair: Sequence[int]) -> Optional[int]:
    """A lower bound on the joint steps in which this pair can make the pickup, under any legal play.

    Each robot needs at least its own shortest walk with the map to itself, and the climb is one
    more step. Climbing onto a robot and stepping down beyond it moves one cell per step, as
    walking does, so no route over another robot is shorter. Returns None when neither
    assignment of the two roles can reach its places.
    """
    base = base_cell(spec)
    under = frozenset((base[0], base[1], heading) for heading in range(4))
    beside = frozenset((base[0] - dx, base[1] - dy, heading) for heading, (dx, dy) in enumerate(DIRECTIONS))
    times = []
    for supporter, collector in permutations(pair):
        support = shortest_actions(spec, spec.robots[supporter], under)
        approach = shortest_actions(spec, spec.robots[collector], beside)
        if support is not None and approach is not None:
            times.append(max(len(support), len(approach)) + 1)
    return min(times) if times else None


def replayed_steps(spec: MapSpec, plan: Plan) -> Optional[int]:
    """Joint steps the plan takes in the environment, or None unless its own pair makes the pickup.

    A plan with a robot that steps aside is played with that robot moving first and with it
    moving at once with the pair. Both are legal, and the quicker one counts.
    """
    times = []
    for together in (False, True) if plan.mover is not None else (False,):
        record = solve(spec, plan=plan, together=together)
        pickup = next((event for event in record.events if event.target), None)
        if pickup is not None and (pickup.collector, *pickup.support_chain) == (plan.collector, plan.supporter):
            times.append(record.stats.steps)
    return min(times) if times else None


def _shortest(spec: MapSpec, plans: Sequence[Plan]) -> Optional[Tuple[int, Plan]]:
    """The plan that replays in the fewest joint steps. Ties go to the shorter sequential plan."""
    timed = [(steps, plan.order, plan) for plan in plans for steps in [replayed_steps(spec, plan)] if steps is not None]
    return min(timed, key=lambda item: item[:2])[::2] if timed else None


def is_in_the_way(spec: MapSpec, focal: int) -> bool:
    """Whether the focal robot's cell lengthens or cuts off the ground route of the other two."""
    pair = [index for index in range(len(spec.robots)) if index != focal]
    clear = [plan.bound for plan in role_plans(spec, pair)]
    if not clear:
        return False
    blocked = [plan.bound for plan in role_plans(spec, pair, _cells(spec, [focal]))]
    return not blocked or min(blocked) > min(clear)


def yield_route(spec: MapSpec, focal: int) -> Optional[Tuple[int, Plan]]:
    """The focal robot steps aside, a teammate crosses the cell it left, and the other two make the pickup."""
    pair = [index for index in range(len(spec.robots)) if index != focal]
    start = (spec.robots[focal].x, spec.robots[focal].y)
    found = search(spec, spec.robots[focal], _cells(spec, pair))
    parking: Dict[Ground, tuple] = {}
    for pose in sorted(found):
        actions = actions_to(found, pose)
        if pose[:2] != start and (pose[:2] not in parking or len(actions) < len(parking[pose[:2]])):
            parking[pose[:2]] = actions
    best: Optional[Tuple[int, Plan]] = None
    for cell, actions in sorted(parking.items(), key=lambda item: (len(item[1]), item[0])):
        if best is not None and len(actions) + 1 >= best[0]:
            break  # stepping this far aside already takes as long as the best route found
        crossing = [
            Plan(plan.collector, plan.supporter, plan.collector_actions, plan.supporter_actions, focal, actions)
            for plan in role_plans(spec, pair, frozenset({cell}))
            if start in path_cells(spec.robots[plan.collector], plan.collector_actions)
            or start in path_cells(spec.robots[plan.supporter], plan.supporter_actions)
        ]
        found_here = _shortest(spec, crossing)
        if found_here is not None and (best is None or (found_here[0], found_here[1].order) < (best[0], best[1].order)):
            best = found_here
    return best


def join_route(spec: MapSpec, focal: int) -> Optional[Tuple[int, Plan]]:
    """The shortest scripted pickup in which the focal robot collects or supports."""
    plans: List[Plan] = []
    for teammate in range(len(spec.robots)):
        if teammate == focal:
            continue
        rest = [index for index in range(len(spec.robots)) if index not in (focal, teammate)]
        standing = role_plans(spec, (focal, teammate), _cells(spec, rest))
        if standing:
            plans.extend(standing)
        else:  # the robot left out is in this pair's way and steps aside first
            moved = pair_plan(spec, (focal, teammate))
            plans.extend([] if moved is None else [moved])
    return _shortest(spec, plans)


def route_choices(spec: MapSpec) -> List[RouteChoice]:
    """Every focal robot of a three-robot map that has both a yield route and a join route."""
    if len(spec.robots) != 3 or spec.target.z != 1 or not all(reaches_target(spec, index) for index in range(3)):
        return []
    choices = []
    for focal in range(3):
        if not is_in_the_way(spec, focal):
            continue
        yielding, joining = yield_route(spec, focal), join_route(spec, focal)
        if yielding is not None and joining is not None:
            others = [index for index in range(3) if index != focal]
            with_focal = [floor for floor in (pickup_floor(spec, (focal, teammate)) for teammate in others) if floor is not None]
            choices.append(
                RouteChoice(focal, yielding[1], joining[1], yielding[0], joining[0], pickup_floor(spec, others), min(with_focal))
            )
    return choices


def route_class(choices: Sequence[RouteChoice], near: int = NEAR_EQUAL) -> str:
    """Sort a map by its focal robots: ``none``, ``near_equal``, ``join_faster``, ``yield_faster`` or ``mixed``.

    ``near_equal`` needs every focal robot's two routes within ``near`` joint steps of each other.
    """
    if not choices:
        return "none"
    join = any(choice.difference > near for choice in choices)
    yielding = any(choice.difference < -near for choice in choices)
    if join and yielding:
        return "mixed"
    return "join_faster" if join else "yield_faster" if yielding else "near_equal"


def _steps_to(spec: MapSpec, cell: Ground) -> Dict[Ground, int]:
    """Walking distance from every free cell to ``cell``, with the map empty of robots."""
    distance = {cell: 0}
    queue = deque([cell])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS:
            ahead = (x + dx, y + dy)
            if spec.free(*ahead) and ahead not in distance:
                distance[ahead] = distance[(x, y)] + 1
                queue.append(ahead)
    return distance


def route_trace(record: EpisodeRecord, focal: int) -> dict:
    """Replay an episode and label what the focal robot and its teammates did about the cell it started on.

    ``outcome`` is ``filled`` when the focal robot collected or supported, ``off_stack`` when its
    two teammates made the pickup, and ``none`` without a pickup. How the teammates got by is
    reported beside it:

    * ``passed_through``: after the focal robot had left its cell and before it came back, a
      teammate entered the cell and went on to a cell nearer the target, or made the pickup from it.
    * ``passed_over``: a teammate climbed onto the focal robot away from the target and stepped
      down nearer the target.
    * ``yield_sequence``: the focal robot left, a teammate passed through, and the two teammates
      made the pickup. This is the sequence first proposed for H1.
    * ``unused_opening``: the focal robot left its cell, no teammate passed through, and it took
      no role either.

    The focal robot ``attempted`` a role when it stood beneath the target or tried to climb
    toward it. An attempt without a pickup that includes it is a ``failed_attempt``, whether the
    episode timed out or the two teammates made the pickup. That is the outcome H1 counts.
    """
    spec = record.spec
    base = base_cell(spec)
    home = (spec.robots[focal].x, spec.robots[focal].y)
    nearer = _steps_to(spec, base)
    mates = [index for index in range(len(spec.robots)) if index != focal]
    env = WarehouseEnv(spec).reset(episode=record.episode)
    vacated = None
    through = over = False
    attempted = home == base
    entered_from: Dict[int, Ground] = {}  # a teammate on the focal robot's starting cell, and where it came from
    climbed_from: Dict[int, Ground] = {}  # a teammate on the focal robot's back, and where it came from
    for step, joint in enumerate(record.actions, start=1):
        before = list(env.robots)
        env.step(joint)
        me = env.robots[focal]
        attempted = attempted or (me.x, me.y) == base or (faces(before[focal], base) and joint[focal] == Action.CLIMB)
        if vacated is None and (me.x, me.y) != home:
            vacated = step
        for mate in mates:
            was, now = (before[mate].x, before[mate].y), (env.robots[mate].x, env.robots[mate].y)
            if now == home and was != home and (me.x, me.y) != home:
                entered_from[mate] = was
            elif mate in entered_from and now != home:
                through = through or nearer.get(now, math.inf) < nearer.get(entered_from.pop(mate), math.inf)
            riding = env.robots[mate].z == 1 and now == (me.x, me.y) and now != base
            if riding and was != now:
                climbed_from[mate] = was
            elif mate in climbed_from and not riding:
                over = over or nearer.get(now, math.inf) < nearer.get(climbed_from.pop(mate), math.inf)

    pickup = next((event for event in env.events if event.target), None)
    pair = () if pickup is None else (pickup.collector, *pickup.support_chain)
    role = "collector" if pair[:1] == (focal,) else "supporter" if focal in pair[1:] else None
    through = through or any(mate in pair for mate in entered_from)  # it made the pickup from the cell the focal robot left
    off_stack = pickup is not None and role is None
    return {
        "outcome": "filled" if role else "off_stack" if off_stack else "none",
        "focal_role": role,
        "off_stack_pickup": off_stack,
        "vacated_at": vacated,
        "passed_through": through,
        "passed_over": over,
        "yield_sequence": off_stack and vacated is not None and through,
        "unused_opening": vacated is not None and not through and role is None,
        "attempted": attempted,
        "failed_attempt": attempted and role is None,
        "success": record.success,
        "steps": record.stats.steps,
    }
