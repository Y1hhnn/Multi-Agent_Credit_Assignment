"""Reading episodes after the fact: milestones on the way to a pickup, learning-curve area, baseline bounds.

Milestones of a mid-level pickup, each recorded as the first step at which it holds:

    near_target   a robot is within one cell of the target's column
    supporter     a robot stands under the target
    rendezvous    a robot stands under the target and another stands next to it
    pickup        a robot climbed onto the supporter and collected the target

A failed episode is labelled with the first milestone it never reached. When the robots met
and still failed, ``detail`` says how: the supporter walked away, a climb was refused, or
nobody tried to climb.

Every trace also counts the moves that failed because another robot was in the way, and, on
three-robot maps, records which robots took part and whether they were a best-placed pair.
The last part of the module holds the pilot rules of PLAN.md: the formal training horizon
and the formal seed count.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import optimize, stats

from .core import DIRECTIONS, Action, EpisodeRecord, MapSpec, Robot, WarehouseEnv
from .script import classify

MILESTONES = ("near_target", "supporter", "rendezvous", "pickup")
IN_THE_WAY = ("occupied", "conflict", "swap")  # reasons a move fails because of another robot
HEADING_MARKS = "^>v<"  # north, east, south, west


def trace(record: EpisodeRecord) -> dict:
    """Replay an episode and report its milestones and, if it failed, where it broke down."""
    spec = record.spec
    target = spec.target
    if target.z != 1:
        raise ValueError("milestones are defined for mid-level targets")
    base = (target.x, target.y, 0)
    env = WarehouseEnv(spec).reset(episode=record.episode)
    first: Dict[str, Optional[int]] = {name: None for name in MILESTONES}
    refused = Counter()  # climbs toward the supporter that the rules rejected, by reason
    blocked = []  # (robot whose move failed, robot in its way or None) for every such move
    supporter_left = 0  # times the robot under the target moved away after the robots had met
    stacks_elsewhere = 0

    def note(step: int, picked_up: bool) -> bool:
        """Record the milestones that hold in the current state. Returns whether a robot is under the target."""
        robots = env.robots
        under = any(robot.cell == base for robot in robots)
        beside = any(robot.z == 0 and abs(robot.x - target.x) + abs(robot.y - target.y) == 1 for robot in robots)
        holds = {
            "near_target": any(max(abs(r.x - target.x), abs(r.y - target.y)) <= 1 for r in robots),
            "supporter": under,
            "rendezvous": under and beside,
            "pickup": picked_up,
        }
        for name in MILESTONES:
            if first[name] is None and holds[name]:
                first[name] = step
        return under

    supported = note(0, False)  # the starting positions may already satisfy some milestones
    for step, joint in enumerate(record.actions, start=1):
        before = list(env.robots)
        had_met = first["rendezvous"] is not None
        result = env.step(joint)
        for index, outcome in enumerate(result.outcomes):
            if outcome.reason in IN_THE_WAY:
                blocked.append((index, outcome.blocked_by))
            if outcome.action != Action.CLIMB:
                continue
            dx, dy = DIRECTIONS[before[index].heading]
            toward_base = (before[index].x + dx, before[index].y + dy, 0) == base and before[index].z == 0
            if outcome.ok and not toward_base:
                stacks_elsewhere += 1
            elif not outcome.ok and toward_base and outcome.reason != "no_supporter":
                refused[outcome.reason] += 1

        under = note(step, result.terminated)
        if supported and not under and had_met:
            supporter_left += 1
        supported = under

    success = first["pickup"] is not None
    first_missed = None if success else next(name for name in MILESTONES if first[name] is None)
    detail = None
    if first_missed == "pickup":
        if supporter_left:
            detail = "supporter left"
        elif refused:
            detail = "climb refused: " + refused.most_common(1)[0][0]
        else:
            detail = "no climb attempted"
    result = {
        "success": success,
        "steps": env.stats.steps,
        "first": first,
        "first_missed": first_missed,
        "detail": detail,
        "supporter_left": supporter_left,
        "refused_climbs": dict(refused),
        "stacks_elsewhere": stacks_elsewhere,
        "blocked_moves": len(blocked),
    }
    if len(spec.robots) == 3:
        layout = classify(spec)
        result["obstructed_start"] = layout.obstructed
        pickup = next((event for event in env.events if event.target), None)
        if pickup is not None:
            collector, supporter = pickup.collector, pickup.support_chain[0]
            third = next(index for index in range(3) if index not in (collector, supporter))
            result.update(
                collector=collector,
                supporter=supporter,
                third=third,
                used_best_pair=tuple(sorted((collector, supporter))) in layout.best_pairs,
                third_blocked_pair=sum(by == third and robot != third for robot, by in blocked),
                pair_blocked_third=sum(robot == third and by is not None for robot, by in blocked),
            )
    return result


def summarize(records: Sequence[EpisodeRecord]) -> dict:
    """Aggregate a set of evaluation episodes: success, milestone rates and failure breakdown."""
    traces = [trace(record) for record in records]
    count = len(traces)
    solved = [t for t in traces if t["success"]]
    met = [t for t in traces if t["first"]["rendezvous"] is not None]
    failures = Counter(
        t["first_missed"] if t["detail"] is None else f"{t['first_missed']}: {t['detail']}"
        for t in traces
        if not t["success"]
    )
    return {
        "episodes": count,
        "success": len(solved) / count,
        "reached": {name: sum(t["first"][name] is not None for t in traces) / count for name in MILESTONES},
        "pickup_given_rendezvous": sum(t["success"] for t in met) / len(met) if met else None,
        "mean_steps_when_solved": sum(t["steps"] for t in solved) / len(solved) if solved else None,
        "failures": dict(failures.most_common()),
        "supporter_left_episodes": sum(t["supporter_left"] > 0 for t in traces) / count,
        "stacks_elsewhere_per_episode": sum(t["stacks_elsewhere"] for t in traces) / count,
        "blocked_moves_per_episode": sum(t["blocked_moves"] for t in traces) / count,
        **_three_robot_summary(traces, solved),
    }


def _three_robot_summary(traces: Sequence[dict], solved: Sequence[dict]) -> dict:
    """Who took part, for three-robot maps. Empty for other maps."""
    if not traces or "obstructed_start" not in traces[0]:
        return {}
    pickups = max(len(solved), 1)
    return {
        "obstructed_starts": sum(t["obstructed_start"] for t in traces),
        "used_best_pair": sum(t["used_best_pair"] for t in solved) / pickups if solved else None,
        "third_blocked_pair_per_pickup": sum(t["third_blocked_pair"] for t in solved) / pickups if solved else None,
        "pair_blocked_third_per_pickup": sum(t["pair_blocked_third"] for t in solved) / pickups if solved else None,
    }


def steps_relative_to(records: Sequence[EpisodeRecord], reference: Sequence[EpisodeRecord]) -> Optional[float]:
    """Mean ratio of steps taken to the reference's steps, over maps both solved."""
    ratios = [
        record.stats.steps / other.stats.steps
        for record, other in zip(records, reference)
        if record.success and other.success
    ]
    return sum(ratios) / len(ratios) if ratios else None


def learning_auc(steps: Sequence[int], success: Sequence[float], budget: Optional[int] = None) -> float:
    """Area under the validation success curve by the trapezoidal rule, divided by the budget.

    The checkpoints must start at step zero and end at the budget. A value of 0.05 is an
    average five-point success rate over training.
    """
    budget = steps[-1] if budget is None else budget
    if steps[0] != 0 or steps[-1] != budget or list(steps) != sorted(set(steps)):
        raise ValueError("checkpoints must run from step zero to the budget in increasing order")
    area = sum((b - a) * (y0 + y1) / 2 for a, b, y0, y1 in zip(steps, steps[1:], success, success[1:]))
    return area / budget


def binomial_upper(successes: int, trials: int, confidence: float = 0.95) -> float:
    """Upper end of the two-sided Clopper-Pearson interval for a success probability."""
    if successes >= trials:
        return 1.0
    tail = (1 - confidence) / 2
    cdf = lambda p: sum(math.comb(trials, k) * p**k * (1 - p) ** (trials - k) for k in range(successes + 1))
    low, high = successes / trials, 1.0
    for _ in range(60):  # the bound is the p at which seeing this few successes has probability `tail`
        middle = (low + high) / 2
        low, high = (middle, high) if cdf(middle) > tail else (low, middle)
    return high


def render(spec: MapSpec, robots: Sequence[Robot]) -> str:
    """Draw the map as text, north at the top. Robots show their heading; capitals are elevated.

    ``#`` wall, ``T`` target column, ``^ > v <`` a ground robot, ``A`` a stack of two or more.
    """
    target = spec.target
    lines = []
    for y in range(spec.size_y - 1, -1, -1):
        row = []
        for x in range(spec.size_x):
            here = [robot for robot in robots if (robot.x, robot.y) == (x, y)]
            if (x, y) in spec.walls:
                row.append("#")
            elif len(here) > 1:
                row.append("A")
            elif here:
                row.append(HEADING_MARKS[here[0].heading])
            elif (x, y) == (target.x, target.y):
                row.append("T")
            else:
                row.append(".")
        lines.append(" ".join(row))
    return "\n".join(lines)


def render_episode(record: EpisodeRecord, limit: int = 40) -> str:
    """The first ``limit`` steps of an episode as a sequence of text maps with the actions taken."""
    env = WarehouseEnv(record.spec).reset(episode=record.episode)
    frames = ["start\n" + render(env.spec, env.robots)]
    for step, joint in enumerate(record.actions[:limit], start=1):
        result = env.step(joint)
        moves = ", ".join(
            f"robot {i}: {Action(a).name.lower()}" + ("" if outcome.ok else f" (refused: {outcome.reason})")
            for i, (a, outcome) in enumerate(zip(joint, result.outcomes))
        )
        frames.append(f"step {step}  {moves}\n" + render(env.spec, env.robots))
    return "\n\n".join(frames)


# ------------------------------------------------------------- pilot rules

#: Formal seeds per arm, and the largest paired standard deviation each count can resolve.
SEED_COUNT_LIMITS = ((10, 0.039), (15, 0.051), (20, 0.061))


def sd_limit(seeds: int, intervals: int, gain: float = 0.05, power: float = 0.8) -> float:
    """The largest paired standard deviation that a seed count can afford.

    At that standard deviation, a true difference ``gain`` beyond a margin puts the lower bound
    of a two-sided Student-t interval above the margin with probability ``power``. The interval
    is one of ``intervals`` that share 95% coverage by the Bonferroni adjustment.
    ``SEED_COUNT_LIMITS`` holds these values for the four intervals of Phase 5.
    """
    critical = float(stats.t.ppf(1 - 0.05 / (2 * intervals), seeds - 1))
    shift = optimize.brentq(lambda value: stats.nct.sf(critical, seeds - 1, value) - power, 0.0, 50.0)
    return gain * math.sqrt(seeds) / shift


def paired_sd(first: Sequence[float], second: Sequence[float]) -> float:
    """Sample standard deviation of the differences between two arms matched by seed."""
    differences = [a - b for a, b in zip(first, second)]
    mean = sum(differences) / len(differences)
    return math.sqrt(sum((d - mean) ** 2 for d in differences) / (len(differences) - 1))


def pooled_paired_sd(table: Dict[str, Sequence[float]]) -> float:
    """One paired standard deviation for all arms, from a table of arm by seed values.

    Fits an effect for each arm and each seed and returns the square root of twice the
    residual mean square, which has (arms - 1)(seeds - 1) degrees of freedom.
    """
    arms = list(table)
    seeds = len(table[arms[0]])
    grand = sum(sum(table[arm]) for arm in arms) / (len(arms) * seeds)
    arm_mean = {arm: sum(table[arm]) / seeds for arm in arms}
    seed_mean = [sum(table[arm][s] for arm in arms) / len(arms) for s in range(seeds)]
    residual = sum(
        (table[arm][s] - arm_mean[arm] - seed_mean[s] + grand) ** 2 for arm in arms for s in range(seeds)
    )
    return math.sqrt(2 * residual / ((len(arms) - 1) * (seeds - 1)))


def formal_seed_count(sds: Dict[str, float]) -> dict:
    """Choose one seed count for every arm from the largest of the contrast standard deviations."""
    largest = max(sds.values())
    count = next((seeds for seeds, limit in SEED_COUNT_LIMITS if largest <= limit), SEED_COUNT_LIMITS[-1][0])
    cap = SEED_COUNT_LIMITS[-1][1]
    return {
        "seeds_per_arm": count,
        "largest_sd": largest,
        "underpowered": sorted(name for name, sd in sds.items() if sd > cap),
    }


def formal_horizon(
    curves: Dict[str, Sequence[tuple]], pilot_budget: int, interval: int, margin: float = 0.05, factor: float = 1.5
) -> dict:
    """Choose the common formal training horizon from each arm's median pilot curve.

    For each arm, find the first checkpoint within ``margin`` of that arm's peak. Skip an arm
    whose peak is at most ``margin`` above its first checkpoint. The horizon is ``factor``
    times the latest of the remaining steps, rounded up to a whole checkpoint interval. If
    every arm is skipped, it is the pilot budget.
    """
    levelled, skipped = {}, []
    for arm, curve in curves.items():
        values = [value for _, value in curve]
        peak = max(values)
        if peak - values[0] <= margin:
            skipped.append(arm)
            continue
        levelled[arm] = next(step for step, value in curve if value >= peak - margin - 1e-9)
    if not levelled:
        return {"horizon": pilot_budget, "levelled_at": {}, "skipped": skipped}
    latest = max(levelled.values())
    horizon = math.ceil(factor * latest / interval) * interval
    return {"horizon": horizon, "levelled_at": levelled, "skipped": skipped}


# ------------------------------------------------------ formal comparisons

#: Each of the four decision intervals is two-sided at this level, which gives 95% coverage
#: for the family by the Bonferroni adjustment.
DECISION_LEVEL = 1 - 0.05 / 4


def paired_interval(differences: Sequence[float], level: float = DECISION_LEVEL) -> dict:
    """Mean and two-sided Student-t interval of the differences between two arms matched by seed."""
    count = len(differences)
    mean = sum(differences) / count
    sd = math.sqrt(sum((d - mean) ** 2 for d in differences) / (count - 1))
    half = float(stats.t.ppf(1 - (1 - level) / 2, count - 1)) * sd / math.sqrt(count)
    return {"seeds": count, "mean": mean, "sd": sd, "lower": mean - half, "upper": mean + half, "level": level}


def judge(interval: dict, boundary: float) -> str:
    """Compare an interval with a required boundary.

    ``supported`` when the whole interval lies above the boundary, ``against`` when it lies
    wholly below, and ``inconclusive`` when it straddles or touches it.
    """
    if interval["lower"] > boundary:
        return "supported"
    if interval["upper"] < boundary:
        return "against"
    return "inconclusive"


def judge_all(verdicts: Sequence[str]) -> str:
    """Combine required outcomes: every one must be supported, and any one against settles it."""
    if any(verdict == "against" for verdict in verdicts):
        return "against"
    return "supported" if all(verdict == "supported" for verdict in verdicts) else "inconclusive"


def bootstrap_intervals(
    differences: Dict[str, Sequence[float]], level: float = DECISION_LEVEL, resamples: int = 10_000, seed: int = 0
) -> Dict[str, dict]:
    """Percentile intervals from resampling whole seed indices, the same draw for every contrast.

    A sensitivity check beside the Student-t intervals. Percentile intervals are too narrow
    with few seeds, so decisions never rest on them.
    """
    names = list(differences)
    table = np.asarray([differences[name] for name in names], dtype=float)  # contrast by seed index
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, table.shape[1], size=(resamples, table.shape[1]))
    means = table[:, picks].mean(axis=2)  # contrast by resample
    tail = (1 - level) / 2
    return {
        name: {"lower": float(np.quantile(means[i], tail)), "upper": float(np.quantile(means[i], 1 - tail)), "level": level}
        for i, name in enumerate(names)
    }
