"""Payout rules and the adaptive controller (the Phase 5 replay checks, run before any pilot)."""

import itertools

import numpy as np
import pytest

from helpers import EAST, NORTH, grid, load_case
from warehouse import Item, PickupEvent, play, solve
from warehouse.credit import ANNEAL_HOLD, ANNEAL_ZERO, BLOCK_EPISODES, METHODS, TEAM_REWARD, TOWER_METHODS, AdaptiveController, Allocator, anneal_factor
from warehouse.ppo import Rollout


def pickup(name):
    case = load_case(name)
    record = play(case.spec, case.actions)
    return record.events, len(case.spec.robots)


def pay(method, events, robots, weight=None):
    allocator = Allocator(method)
    return allocator.payouts(events, robots, allocator.episode_weight() if weight is None else weight)


# In the fixtures robot 1 collects and robot 0 supports. In B, robot 2 is the third robot.
B_EXPECTED = {
    "implicit": [2.0, 2.0, 2.0],
    "contributor": [3.0, 3.0, 0.0],
    "explicit": [2.0, 4.0, 0.0],
    "fixed": [2.0, 3.4, 0.6],
    "adaptive": [2.0, 3.4, 0.6],  # the adaptive weight starts at the fixed mixture's 0.7
    "supporter": [4.0, 2.0, 0.0],  # the follow-up's new arm: the explicit split with the roles exchanged
    "supporter_fixed": [3.4, 2.0, 0.6],  # the fixed mixture with the roles exchanged
    "supporter_adaptive": [3.4, 2.0, 0.6],  # it starts at the same weight as the adaptive arm
    "supporter_annealed": [3.4, 2.0, 0.6],  # and so does the annealed arm, whose taper has not begun at step zero
    # Scenario C's premiums move one unit from equal contributor shares. With one supporter that is the explicit and the supporter split.
    "collector_premium": [2.0, 4.0, 0.0],
    "supporter_premium": [4.0, 2.0, 0.0],
    "collector_premium_fixed": [2.0, 3.4, 0.6],
    "supporter_premium_fixed": [3.4, 2.0, 0.6],
    "collector_premium_adaptive": [2.0, 3.4, 0.6],
    "supporter_premium_adaptive": [3.4, 2.0, 0.6],
    "supporter_premium_annealed": [3.4, 2.0, 0.6],
}
# The scenario C pickup, as top / middle / base (PLAN.md, "Compare reward schedules"). Blends start at weight 0.7.
C_EXPECTED = {
    "implicit": [2.0, 2.0, 2.0],
    "contributor": [2.0, 2.0, 2.0],
    "collector_premium": [3.0, 1.5, 1.5],
    "supporter_premium": [1.0, 2.5, 2.5],
    "collector_premium_fixed": [2.7, 1.65, 1.65],
    "supporter_premium_fixed": [1.3, 2.35, 2.35],
    "collector_premium_adaptive": [2.7, 1.65, 1.65],
    "supporter_premium_adaptive": [1.3, 2.35, 2.35],
    "supporter_premium_annealed": [1.3, 2.35, 2.35],
}
A_EXPECTED = {"implicit": [3.0, 3.0], "explicit": [2.0, 4.0], "supporter": [4.0, 2.0]}


@pytest.mark.parametrize("method", METHODS)
def test_the_b_pickup_pays_what_the_plan_says(method):
    events, robots = pickup("b_mid_pickup")
    assert pay(method, events, robots) == pytest.approx(B_EXPECTED[method])


@pytest.mark.parametrize("method", ["implicit", "explicit", "supporter"])
def test_the_a_pickup_pays_what_the_plan_says(method):
    events, robots = pickup("a_mid_pickup")
    assert pay(method, events, robots) == pytest.approx(A_EXPECTED[method])


def test_adaptive_payouts_follow_the_episode_weight():
    events, robots = pickup("b_mid_pickup")
    assert pay("adaptive", events, robots, weight=0.3) == pytest.approx([2.0, 2.6, 1.4])
    assert pay("adaptive", events, robots, weight=0.5) == pytest.approx([2.0, 3.0, 1.0])


@pytest.mark.parametrize("method", METHODS)
def test_every_rule_pays_six_units_whoever_takes_which_role(method):
    for robots in (2, 3):
        for collector, supporter in itertools.permutations(range(robots), 2):
            event = PickupEvent(0, 5, 0, 1, collector, (supporter,), True)
            payouts = pay(method, [event], robots, weight=0.45)
            assert sum(payouts) == pytest.approx(TEAM_REWARD)

            # Exchanging the two roles exchanges their payouts and leaves everyone else's alone.
            swapped = pay(method, [PickupEvent(0, 5, 0, 1, supporter, (collector,), True)], robots, weight=0.45)
            expected = list(payouts)
            expected[collector], expected[supporter] = payouts[supporter], payouts[collector]
            assert swapped == pytest.approx(expected)


@pytest.mark.parametrize("method", METHODS)
def test_nothing_is_paid_without_a_target_pickup(method):
    other_item = PickupEvent(0, 3, 7, 0, 1, (), False)
    assert pay(method, [], 3) == [0.0, 0.0, 0.0]
    assert pay(method, [other_item], 3) == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("method", METHODS)
def test_a_solo_collector_receives_the_whole_reward_when_alone(method):
    assert pay(method, [PickupEvent(0, 3, 0, 0, 0, (), True)], 1) == pytest.approx([6.0])


def test_a_two_robot_support_chain_shares_the_supporter_pay():
    event = PickupEvent(0, 9, 0, 2, 2, (1, 0), True)  # the scenario C pickup
    assert pay("explicit", [event], 3) == pytest.approx([1.0, 1.0, 4.0])
    assert pay("contributor", [event], 3) == pytest.approx([2.0, 2.0, 2.0])
    assert pay("fixed", [event], 3) == pytest.approx([1.3, 1.3, 3.4])
    assert pay("supporter", [event], 3) == pytest.approx([2.0, 2.0, 2.0])


def test_the_supporter_premium_mirrors_the_collector_premium():
    """Same six units, same zero for the third robot, and the two roles' pay exchanged."""
    for collector, supporter in itertools.permutations(range(3), 2):
        event = PickupEvent(0, 5, 0, 1, collector, (supporter,), True)
        explicit, mirrored = pay("explicit", [event], 3), pay("supporter", [event], 3)
        assert mirrored[collector] == explicit[supporter] == 2.0
        assert mirrored[supporter] == explicit[collector] == 4.0
        assert sum(mirrored) == pytest.approx(TEAM_REWARD) and sorted(mirrored)[0] == 0.0
    assert Allocator("supporter").episode_weight() is None  # no blend, so no weight to carry


@pytest.mark.parametrize("weight, premium, off_stack", [(0.0, 2.0, 2.0), (0.3, 2.6, 1.4), (0.7, 3.4, 0.6), (1.0, 4.0, 0.0)])
def test_the_supporter_blends_mirror_the_collector_blends(weight, premium, off_stack):
    """PLAN.md's ten-arm table: at one weight the two directions differ only in which role is paid more."""
    for collector, supporter in itertools.permutations(range(3), 2):
        event, third = PickupEvent(0, 5, 0, 1, collector, (supporter,), True), 3 - collector - supporter
        for blend, mirrored in (("fixed", "supporter_fixed"), ("adaptive", "supporter_adaptive")):
            to_collector = Allocator(blend, fixed_weight=weight).payouts([event], 3, weight)
            to_supporter = Allocator(mirrored, fixed_weight=weight).payouts([event], 3, weight)
            assert [to_collector[robot] for robot in (collector, supporter, third)] == pytest.approx([premium, 2.0, off_stack])
            assert [to_supporter[robot] for robot in (collector, supporter, third)] == pytest.approx([2.0, premium, off_stack])
    assert Allocator("supporter_fixed", fixed_weight=weight).episode_weight() == weight


def test_both_adaptive_blends_follow_one_rule_for_the_weight():
    """The block update and the reset rule: the same outcomes give both directions the same weights."""
    events, robots = pickup("b_mid_pickup")
    collector, mirrored = Allocator("adaptive"), Allocator("supporter_adaptive", fixed_weight=0.3)
    started_with = mirrored.episode_weight()
    assert started_with == collector.episode_weight() == 0.7  # the constant weight is not read
    outcomes = [bool(flag) for flag in np.random.default_rng(1).random(3 * BLOCK_EPISODES + 40) < 0.6]
    for outcome in outcomes:
        collector.episode_finished(outcome)
        mirrored.episode_finished(outcome)
        assert mirrored.episode_weight() == collector.episode_weight()
    assert mirrored.state_dict()["controller"] == collector.state_dict()["controller"] and mirrored.controller.blocks == 3
    assert mirrored.episode_weight() == pytest.approx(0.7 - 0.4 * sum(outcomes[200:300]) / BLOCK_EPISODES)

    # An episode that reset before the blocks closed is still paid at the weight it started with.
    assert mirrored.payouts(events, robots, started_with) == pytest.approx(B_EXPECTED["supporter_adaptive"])
    with pytest.raises(ValueError):
        collector.load_state_dict(mirrored.state_dict())  # a checkpoint belongs to one direction


def test_the_annealed_arm_is_supporter_adaptive_until_the_taper_and_equal_team_after_it():
    """PLAN.md's proposed schedule: the whole adaptive weight to 120,000 steps, a linear taper, 2 / 2 / 2 from 240,000."""
    assert (ANNEAL_HOLD, ANNEAL_ZERO) == (120_000, 240_000)
    assert [anneal_factor(step) for step in (0, 119_984, 120_000)] == [1.0, 1.0, 1.0]
    assert anneal_factor(180_000) == pytest.approx(0.5) and anneal_factor(210_000) == pytest.approx(0.25)
    assert [anneal_factor(step) for step in (240_000, 240_016, 1_000_000)] == [0.0, 0.0, 0.0]

    events, robots = pickup("b_mid_pickup")
    annealed, adaptive = Allocator("supporter_annealed"), Allocator("supporter_adaptive")
    outcomes = [bool(flag) for flag in np.random.default_rng(2).random(2 * BLOCK_EPISODES + 30) < 0.5]
    for outcome in outcomes:  # the controller follows the adaptive rule, whatever the step
        annealed.episode_finished(outcome)
        adaptive.episode_finished(outcome)
    weight = adaptive.episode_weight()
    assert weight not in (0.7, 0.3) and annealed.state_dict()["controller"] == adaptive.state_dict()["controller"]
    for step in (0, 60_000, 120_000):  # exactly the adaptive arm's weight and pay
        assert annealed.episode_weight(step) == weight
        assert annealed.payouts(events, robots, annealed.episode_weight(step)) == adaptive.payouts(events, robots, weight)
    assert annealed.episode_weight(180_000) == pytest.approx(weight / 2)
    halfway = annealed.payouts(events, robots, annealed.episode_weight(180_000))
    assert halfway == pytest.approx([2 + weight, 2.0, 2 - weight]) and sum(halfway) == pytest.approx(TEAM_REWARD)
    for step in (240_000, 500_000):
        assert annealed.episode_weight(step) == 0.0
        assert annealed.payouts(events, robots, annealed.episode_weight(step)) == pytest.approx(B_EXPECTED["implicit"])
    assert adaptive.episode_weight(500_000) == weight  # no other method reads the step


# ------------------------------------------------------------- scenario C


def test_the_c_pickup_pays_what_the_plan_says():
    """A scripted high pickup from the ground, replayed through every rule the C comparison uses."""
    spec = grid([(0, 0, NORTH), (4, 0, NORTH), (0, 4, EAST)], items=[Item(0, 2, 2, 2, target=True)], levels=3)
    record = solve(spec)
    (event,) = record.events
    top, (middle, base) = event.collector, event.support_chain
    assert set(C_EXPECTED) == {"implicit", "contributor", *TOWER_METHODS} and len({top, middle, base}) == 3
    for method, expected in C_EXPECTED.items():
        payouts = pay(method, record.events, 3)
        assert [payouts[robot] for robot in (top, middle, base)] == pytest.approx(expected), method
        assert sum(payouts) == pytest.approx(TEAM_REWARD)
        assert pay(method, [], 3) == [0.0, 0.0, 0.0]  # and nothing on the steps before the pickup


@pytest.mark.parametrize("method", C_EXPECTED)
def test_c_payouts_follow_the_roles(method):
    for top, middle, base in itertools.permutations(range(3)):
        payouts = pay(method, [PickupEvent(0, 9, 0, 2, top, (middle, base), True)], 3)
        assert [payouts[robot] for robot in (top, middle, base)] == pytest.approx(C_EXPECTED[method])


@pytest.mark.parametrize("weight", [0.0, 0.3, 0.45, 0.7, 1.0])
def test_a_c_blend_moves_one_unit_times_its_weight(weight):
    """At one weight the two directions move the same amount between the top and its two supporters, in opposite directions."""
    event = PickupEvent(0, 9, 0, 2, 2, (1, 0), True)
    for kind in ("fixed", "adaptive", "annealed"):
        to_supporter = Allocator(f"supporter_premium_{kind}", fixed_weight=weight).payouts([event], 3, weight)
        assert to_supporter == pytest.approx([2 + weight / 2, 2 + weight / 2, 2 - weight])
        if kind != "annealed":
            to_collector = Allocator(f"collector_premium_{kind}", fixed_weight=weight).payouts([event], 3, weight)
            assert to_collector == pytest.approx([2 - weight / 2, 2 - weight / 2, 2 + weight])
            assert [a + b for a, b in zip(to_collector, to_supporter)] == pytest.approx([4.0, 4.0, 4.0])
    assert Allocator("collector_premium_fixed", fixed_weight=weight).episode_weight() == weight
    assert Allocator("collector_premium").episode_weight() is None and Allocator("supporter_premium").episode_weight() is None


def test_with_one_supporter_the_c_premiums_are_the_b_rules():
    """The premiums generalize B's: 4 / 2 and 2 / 4 with one supporter, at every weight of a blend."""
    pairs = {"collector_premium": "explicit", "supporter_premium": "supporter", "collector_premium_fixed": "fixed", "supporter_premium_fixed": "supporter_fixed"}
    for robots in (2, 3):
        for collector, supporter in itertools.permutations(range(robots), 2):
            event = PickupEvent(0, 5, 0, 1, collector, (supporter,), True)
            for new, old in pairs.items():
                for weight in (0.0, 0.3, 0.7, 1.0):
                    assert pay(new, [event], robots, weight) == pytest.approx(pay(old, [event], robots, weight))
    # With two supporters the older rules do not move one unit.
    high = PickupEvent(0, 9, 0, 2, 2, (1, 0), True)
    assert pay("explicit", [high], 3) == pytest.approx([1.0, 1.0, 4.0]) and pay("supporter", [high], 3) == pytest.approx([2.0, 2.0, 2.0])


def test_the_c_adaptive_blends_and_the_annealed_arm_follow_the_b_rules_for_the_weight():
    event = PickupEvent(0, 9, 0, 2, 2, (1, 0), True)
    reference = Allocator("supporter_adaptive")
    arms = {name: Allocator(name) for name in ("collector_premium_adaptive", "supporter_premium_adaptive", "supporter_premium_annealed")}
    for outcome in [bool(flag) for flag in np.random.default_rng(3).random(2 * BLOCK_EPISODES + 30) < 0.8]:
        reference.episode_finished(outcome)
        for allocator in arms.values():
            allocator.episode_finished(outcome)
    weight = reference.episode_weight()
    assert weight not in (0.7, 0.3)
    for name, allocator in arms.items():
        assert allocator.state_dict()["controller"] == reference.state_dict()["controller"] and allocator.episode_weight() == weight
    annealed, adaptive = arms["supporter_premium_annealed"], arms["supporter_premium_adaptive"]
    for step in (0, 60_000, 120_000):  # the adaptive arm exactly, until the taper starts
        assert annealed.episode_weight(step) == weight
        assert annealed.payouts([event], 3, annealed.episode_weight(step)) == adaptive.payouts([event], 3, weight)
    assert annealed.episode_weight(180_000) == pytest.approx(weight / 2)
    assert annealed.payouts([event], 3, annealed.episode_weight(180_000)) == pytest.approx([2 + weight / 4, 2 + weight / 4, 2 - weight / 2])
    for step in (240_000, 1_000_000):  # equal team pay from the end of the taper
        assert annealed.episode_weight(step) == 0.0
        assert annealed.payouts([event], 3, 0.0) == pytest.approx([2.0, 2.0, 2.0])
    assert adaptive.episode_weight(1_000_000) == weight


def test_mixtures_need_the_episode_weight_and_unknown_methods_are_refused():
    events, robots = pickup("b_mid_pickup")
    with pytest.raises(ValueError):
        Allocator("fixed").payouts(events, robots, None)
    with pytest.raises(ValueError):
        Allocator("equal")


@pytest.mark.parametrize("method", METHODS)
def test_payouts_reach_the_advantages_unchanged(method):
    """One terminal step with a zero critic: each raw advantage equals that robot's payout."""
    events, robots = pickup("b_mid_pickup")
    payouts = pay(method, events, robots)
    rollout = Rollout(steps=1, envs=1, robots=robots, actor_dim=1, critic_dim=1)
    rollout.rewards[0, 0] = payouts
    rollout.ended[0, 0] = True

    advantages, returns = rollout.advantages(gamma=0.99, gae_lambda=0.95)
    assert advantages[0, 0] == pytest.approx(payouts)
    assert returns[0, 0] == pytest.approx(payouts)
    assert rollout.rewards.sum() == pytest.approx(TEAM_REWARD)


# --------------------------------------------------------------- controller


def run_block(controller, successes, episodes=BLOCK_EPISODES):
    for index in range(episodes):
        controller.record(index < successes)


@pytest.mark.parametrize("successes, weight", [(0, 0.7), (50, 0.5), (100, 0.3)])
def test_a_full_block_sets_the_next_weight(successes, weight):
    controller = AdaptiveController()
    run_block(controller, successes)
    assert controller.weight == pytest.approx(weight)
    assert (controller.completed, controller.successes, controller.blocks) == (0, 0, 1)


def test_a_partial_block_leaves_the_weight_alone():
    controller = AdaptiveController()
    run_block(controller, successes=99, episodes=99)
    assert controller.weight == 0.7 and controller.completed == 99

    controller.record(True)  # the hundredth episode closes the block
    assert controller.weight == pytest.approx(0.3)


def test_blocks_do_not_overlap():
    controller = AdaptiveController()
    run_block(controller, 100)  # weight 0.3
    run_block(controller, 0)  # the next block is judged on its own
    assert controller.weight == pytest.approx(0.7) and controller.blocks == 2


def test_an_episode_keeps_the_weight_it_started_with():
    events, robots = pickup("b_mid_pickup")
    allocator = Allocator("adaptive")
    started_with = allocator.episode_weight()  # an episode resets now, at 0.7
    for _ in range(BLOCK_EPISODES):  # other environments finish a whole block meanwhile
        allocator.episode_finished(True)

    assert allocator.episode_weight() == pytest.approx(0.3)  # episodes starting now
    assert allocator.payouts(events, robots, started_with) == pytest.approx([2.0, 3.4, 0.6])
    assert allocator.payouts(events, robots, allocator.episode_weight()) == pytest.approx([2.0, 2.6, 1.4])


def test_the_fixed_control_never_moves():
    allocator = Allocator("fixed")
    for _ in range(3 * BLOCK_EPISODES):
        allocator.episode_finished(True)
    assert allocator.episode_weight() == 0.7 and allocator.controller is None


def test_the_fixed_weight_can_be_set_for_a_control():
    events, robots = pickup("b_mid_pickup")
    control = Allocator("fixed", fixed_weight=0.3)
    for _ in range(3 * BLOCK_EPISODES):
        control.episode_finished(True)
    assert control.episode_weight() == 0.3 and control.controller is None
    assert control.payouts(events, robots, control.episode_weight()) == pytest.approx([2.0, 2.6, 1.4])

    # The two ends of the family are the implicit and the explicit split.
    at = lambda weight: Allocator("fixed", fixed_weight=weight).payouts(events, robots, weight)
    assert at(0.0) == pytest.approx(B_EXPECTED["implicit"]) and at(1.0) == pytest.approx(B_EXPECTED["explicit"])

    # Only the fixed blends read it.
    assert Allocator("adaptive", fixed_weight=0.3).episode_weight() == 0.7
    assert Allocator("implicit", fixed_weight=0.3).episode_weight() is None
    for outside in (-0.1, 1.2):
        with pytest.raises(ValueError):
            Allocator("fixed", fixed_weight=outside)


def test_a_saved_controller_resumes_mid_block():
    rng = np.random.default_rng(0)
    outcomes = [bool(flag) for flag in rng.random(450) < 0.6]

    reference = Allocator("adaptive")
    weights = []
    for outcome in outcomes:
        weights.append(reference.episode_weight())
        reference.episode_finished(outcome)

    first = Allocator("adaptive")
    for outcome in outcomes[:237]:  # stop inside the third block
        first.episode_finished(outcome)
    resumed = Allocator("adaptive")
    resumed.load_state_dict(first.state_dict())
    resumed_weights = []
    for outcome in outcomes[237:]:
        resumed_weights.append(resumed.episode_weight())
        resumed.episode_finished(outcome)

    assert resumed_weights == weights[237:]
    assert resumed.state_dict() == reference.state_dict()
    assert len(set(weights)) > 2  # the weight really moved during the reference run
    with pytest.raises(ValueError):
        Allocator("fixed").load_state_dict(first.state_dict())
