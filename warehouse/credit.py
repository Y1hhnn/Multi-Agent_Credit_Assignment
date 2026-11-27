"""Credit assignment: how the six reward units of a target pickup are shared among the robots.

Every rule reads the roles from the pickup event after the robots have acted. Every rule pays
exactly ``TEAM_REWARD`` in total for a target pickup and nothing at any other time.

    implicit            equal shares for the whole team                       2 / 2 / 2
    contributor         equal shares for the collector and its support chain  3 / 3 / 0
    explicit            four to the collector, two split along the chain      4 / 2 / 0
    fixed               0.7 explicit + 0.3 implicit                           3.4 / 2 / 0.6
    adaptive            the same blend with a weight set by training success
    supporter           two to the collector, four split along the chain      2 / 4 / 0
    supporter_fixed     0.7 supporter + 0.3 implicit                          2 / 3.4 / 0.6
    supporter_adaptive  that blend with a weight set by training success
    supporter_annealed  supporter_adaptive, with its weight tapered to zero    2 / 2 / 2 from 240,000 steps

(Payouts shown as collector / supporter / third robot in scenario B.)

The first five are the arms of Phase 5. A fixed blend can be given another constant weight,
which is how the exploratory control at 0.3 (2.6 / 2 / 1.4) is trained. The last three are the
supporter arms of the Scenario B follow-up. The supporter premium mirrors the explicit split,
and each supporter blend mirrors the blend of the same weight: the collector's and the
supporter's pay are exchanged and the third robot's is unchanged. Both adaptive blends follow
the same rule for the weight.

The annealed arm is the experiment proposed in PLAN.md after the follow-up. An episode that
resets at environment step ``t`` is paid at ``anneal_factor(t)`` times the adaptive weight: all
of it through 120,000 steps, a share that falls linearly to nothing at 240,000, and the implicit
split from then on. Until the taper starts it is supporter_adaptive exactly.

Scenario C has premiums of its own, because a high pickup has two supporters and every robot is
a contributor. A premium starts from equal shares for the collector and its chain and moves one
unit between the collector and the chain:

    collector_premium            one unit from the chain to the collector     3 / 1.5 / 1.5
    supporter_premium            one unit from the collector to the chain     1 / 2.5 / 2.5
    collector_premium_fixed      0.7 collector premium + 0.3 implicit         2.7 / 1.65 / 1.65
    supporter_premium_fixed      0.7 supporter premium + 0.3 implicit         1.3 / 2.35 / 2.35
    collector_premium_adaptive   that blend with a weight set by training success
    supporter_premium_adaptive   the same in the supporter's direction
    supporter_premium_annealed   supporter_premium_adaptive, tapered as above  2 / 2 / 2 from 240,000 steps

(Payouts shown as top / middle / base in scenario C.)

With one supporter the premiums equal the explicit and the supporter split, 4 / 2 and 2 / 4.
With two, those older rules pay 4 / 1 / 1 and 2 / 2 / 2, so neither moves one unit. The
blends, the adaptive weight and the taper follow the rules above without change.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from .core import PickupEvent

TEAM_REWARD = 6.0
COLLECTOR_SHARE = 4.0  # the collector's pay under the explicit split
SUPPORTER_SHARE = 4.0  # what the support chain shares under the supporter premium
PREMIUM_UNITS = 1.0  # what a scenario C premium moves between the collector and its chain
METHODS = (
    "implicit", "contributor", "explicit", "fixed", "adaptive",
    "supporter", "supporter_fixed", "supporter_adaptive", "supporter_annealed",
    "collector_premium", "supporter_premium", "collector_premium_fixed", "supporter_premium_fixed",
    "collector_premium_adaptive", "supporter_premium_adaptive", "supporter_premium_annealed",
)  # fmt: skip
TOWER_METHODS = METHODS[9:]  # the premiums of scenario C and their blends
FIXED_BLENDS = ("fixed", "supporter_fixed", "collector_premium_fixed", "supporter_premium_fixed")  # a constant weight on the premium split
ADAPTIVE_BLENDS = (
    "adaptive", "supporter_adaptive", "supporter_annealed",
    "collector_premium_adaptive", "supporter_premium_adaptive", "supporter_premium_annealed",
)  # a weight set by training success  # fmt: skip
SUPPORTER_BLENDS = ("supporter_fixed", "supporter_adaptive", "supporter_annealed")  # the premium split is the supporter's
ANNEALED = "supporter_annealed"
ANNEALED_BLENDS = (ANNEALED, "supporter_premium_annealed")  # the adaptive weight is tapered to zero
ANNEAL_HOLD = 120_000  # environment steps through which the annealed arm keeps its whole adaptive weight
ANNEAL_ZERO = 240_000  # the step from which it pays the implicit split

INITIAL_WEIGHT = 0.7  # weight on the explicit split
WEIGHT_SLOPE = 0.4  # the weight falls by this much as block success goes from 0 to 1
BLOCK_EPISODES = 100


def implicit_split(event: PickupEvent, robots: int) -> List[float]:
    return [TEAM_REWARD / robots] * robots


def contributor_split(event: PickupEvent, robots: int) -> List[float]:
    members = (event.collector, *event.support_chain)
    payouts = [0.0] * robots
    for robot in members:
        payouts[robot] = TEAM_REWARD / len(members)
    return payouts


def explicit_split(event: PickupEvent, robots: int) -> List[float]:
    payouts = [0.0] * robots
    if not event.support_chain:  # a solo collector keeps everything
        payouts[event.collector] = TEAM_REWARD
        return payouts
    payouts[event.collector] = COLLECTOR_SHARE
    for robot in event.support_chain:
        payouts[robot] = (TEAM_REWARD - COLLECTOR_SHARE) / len(event.support_chain)
    return payouts


def supporter_split(event: PickupEvent, robots: int) -> List[float]:
    payouts = [0.0] * robots
    if not event.support_chain:  # a solo collector keeps everything
        payouts[event.collector] = TEAM_REWARD
        return payouts
    payouts[event.collector] = TEAM_REWARD - SUPPORTER_SHARE
    for robot in event.support_chain:
        payouts[robot] = SUPPORTER_SHARE / len(event.support_chain)
    return payouts


def premium_split(event: PickupEvent, robots: int, units: float) -> List[float]:
    """Equal shares for the collector and its chain, with ``units`` moved from the chain to the collector.

    A negative number moves them from the collector to the chain. The chain's robots share the change equally.
    """
    payouts = contributor_split(event, robots)
    if event.support_chain:  # a solo collector keeps everything
        payouts[event.collector] += units
        for robot in event.support_chain:
            payouts[robot] -= units / len(event.support_chain)
    return payouts


def collector_premium_split(event: PickupEvent, robots: int) -> List[float]:
    return premium_split(event, robots, PREMIUM_UNITS)


def supporter_premium_split(event: PickupEvent, robots: int) -> List[float]:
    return premium_split(event, robots, -PREMIUM_UNITS)


#: The split a method pays outright.
PURE_SPLITS = {
    "implicit": implicit_split,
    "contributor": contributor_split,
    "explicit": explicit_split,
    "supporter": supporter_split,
    "collector_premium": collector_premium_split,
    "supporter_premium": supporter_premium_split,
}
#: The premium split a blend mixes with the implicit split.
BLENDED_SPLITS = {
    "fixed": explicit_split,
    "adaptive": explicit_split,
    **{method: supporter_split for method in SUPPORTER_BLENDS},
    "collector_premium_fixed": collector_premium_split,
    "collector_premium_adaptive": collector_premium_split,
    "supporter_premium_fixed": supporter_premium_split,
    "supporter_premium_adaptive": supporter_premium_split,
    "supporter_premium_annealed": supporter_premium_split,
}


def anneal_factor(env_steps: int) -> float:
    """The share of its adaptive weight that an episode of the annealed arm keeps when it resets at ``env_steps``."""
    return min(1.0, max(0.0, (ANNEAL_ZERO - env_steps) / (ANNEAL_ZERO - ANNEAL_HOLD)))


def mixture_split(event: PickupEvent, robots: int, weight: float, premium=explicit_split) -> List[float]:
    """``weight`` on a premium split, the collector's unless told otherwise, and the rest on the implicit split."""
    paid, implicit = premium(event, robots), implicit_split(event, robots)
    return [weight * p + (1.0 - weight) * i for p, i in zip(paid, implicit)]


class AdaptiveController:
    """Sets the weight on the premium split from training success, one block of completed episodes at a time.

    After every ``BLOCK_EPISODES`` completed training episodes, with ``p`` the fraction that
    collected the target (timeouts count as failures), the weight becomes
    ``INITIAL_WEIGHT - WEIGHT_SLOPE * p``. The new weight applies to episodes that start
    afterwards. An episode keeps the weight it was given at reset.
    """

    def __init__(self) -> None:
        self.weight = INITIAL_WEIGHT
        self.completed = 0  # episodes in the current, unfinished block
        self.successes = 0
        self.blocks = 0

    def record(self, success: bool) -> None:
        self.completed += 1
        self.successes += int(success)
        if self.completed == BLOCK_EPISODES:
            self.weight = INITIAL_WEIGHT - WEIGHT_SLOPE * self.successes / BLOCK_EPISODES
            self.completed = 0
            self.successes = 0
            self.blocks += 1

    def state_dict(self) -> Dict[str, float]:
        return {"weight": self.weight, "completed": self.completed, "successes": self.successes, "blocks": self.blocks}

    def load_state_dict(self, state: Dict[str, float]) -> None:
        self.weight = float(state["weight"])
        self.completed = int(state["completed"])
        self.successes = int(state["successes"])
        self.blocks = int(state["blocks"])


class Allocator:
    """One credit assignment method, with any state it carries between episodes."""

    def __init__(self, method: str, fixed_weight: float = INITIAL_WEIGHT):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        if not 0.0 <= fixed_weight <= 1.0:
            raise ValueError(f"the fixed weight must lie between 0 and 1, not {fixed_weight}")
        self.method = method
        self.fixed_weight = fixed_weight  # read by the fixed blends only
        self.controller = AdaptiveController() if method in ADAPTIVE_BLENDS else None

    def episode_weight(self, env_steps: int = 0) -> Optional[float]:
        """The weight on the premium split for an episode that starts now. None for methods without a blend.

        ``env_steps`` is the training step at which the episode resets. Only the annealed arms read it.
        """
        if self.method in FIXED_BLENDS:
            return self.fixed_weight
        if self.method in ANNEALED_BLENDS:
            return anneal_factor(env_steps) * self.controller.weight
        if self.method in ADAPTIVE_BLENDS:
            return self.controller.weight
        return None

    def payouts(self, events: Sequence[PickupEvent], robots: int, weight: Optional[float] = None) -> List[float]:
        """Rewards for one step. ``weight`` is the value ``episode_weight`` gave at the episode's reset."""
        total = [0.0] * robots
        for event in events:
            if not event.target:
                continue
            if self.method in PURE_SPLITS:
                share = PURE_SPLITS[self.method](event, robots)
            else:
                if weight is None:
                    raise ValueError(f"the {self.method} method needs the episode's weight")
                share = mixture_split(event, robots, weight, BLENDED_SPLITS[self.method])
            total = [t + s for t, s in zip(total, share)]
        return total

    def episode_finished(self, success: bool) -> None:
        """Report a completed training episode. Never call this during evaluation."""
        if self.controller is not None:
            self.controller.record(success)

    def state_dict(self) -> dict:
        return {"method": self.method, "controller": None if self.controller is None else self.controller.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if state["method"] != self.method:
            raise ValueError(f"checkpoint is for method {state['method']!r}, not {self.method!r}")
        if self.controller is not None:
            self.controller.load_state_dict(state["controller"])
