"""Pickup events, episode counters, stack counters, determinism and the success-rate denominator."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from helpers import CLIMB, DESCEND, EAST, FORWARD, LEFT, NORTH, RIGHT, STAY, WEST, grid, started
from warehouse import TASK_B, Item, play, replay, run_episode, sample_maps, solve, success_rate


def random_policy(seed):
    rng = np.random.default_rng(seed)
    return lambda env: rng.integers(0, 6, size=len(env.robots))


# ------------------------------------------------------------------ pickups


def test_a_non_target_item_then_the_target_gives_an_episode_count_of_two():
    spec = grid([(0, 0, EAST)], items=[Item(0, 1, 0, 0), Item(1, 3, 0, 0, target=True)])
    record = play(spec, [(FORWARD,), (FORWARD,), (FORWARD,)])

    assert [(e.item_id, e.step, e.target) for e in record.events] == [(0, 1, False), (1, 3, True)]
    assert record.stats.pickups == 2 and record.stats.pickups_by_robot == [2]
    assert record.stats.cooperative_pickups == 0
    assert record.success and record.stats.steps == 3


def test_a_collected_item_is_not_collected_again():
    spec = grid([(0, 0, EAST)], items=[Item(0, 1, 0, 0), Item(1, 4, 4, 0, target=True)])
    env = started(spec)
    # Walk onto the item, turn around, walk off, turn around and walk back onto its cell.
    for action in [FORWARD, RIGHT, RIGHT, FORWARD, LEFT, LEFT, FORWARD]:
        env.step([action])

    assert env.robots[0].cell == (1, 0, 0)
    assert len(env.events) == 1 and env.stats.pickups == 1 and env.collected == {0}


def test_a_mid_level_pickup_records_height_collector_and_support_chain():
    spec = grid([(2, 2, NORTH), (1, 2, EAST)], items=[Item(5, 2, 2, 1, target=True)])
    event = play(spec, [(STAY, CLIMB)]).events[0]

    assert (event.item_id, event.height, event.collector, event.support_chain) == (5, 1, 1, (0,))
    assert event.cooperative and event.target and event.step == 1 and event.episode == 0


def test_a_high_level_pickup_orders_the_support_chain_from_the_top_down():
    spec = grid([(2, 2, NORTH), (1, 2, EAST), (3, 2, WEST)], items=[Item(0, 2, 2, 2, target=True)], levels=3)
    event = play(spec, [(STAY, CLIMB, STAY), (STAY, STAY, CLIMB)]).events[0]
    assert (event.collector, event.support_chain, event.height) == (2, (1, 0), 2)


def test_events_carry_the_episode_index():
    spec = grid([(0, 0, EAST)], items=[Item(0, 1, 0, 0, target=True)])
    env = started(spec)
    first = env.step([FORWARD]).events[0]
    env.reset()
    second = env.step([FORWARD]).events[0]
    assert (first.episode, second.episode) == (0, 1)


# ------------------------------------------------------------ stack counters


def test_robots_waiting_apart_form_no_stack():
    env = started(grid([(0, 0, NORTH), (2, 2, NORTH), (4, 0, NORTH)]))
    for _ in range(5):
        env.step([STAY, STAY, STAY])
    assert (env.stats.stack_formations, env.stats.stacked_steps, env.stats.climbs) == (0, 0, 0)


def test_form_hold_dismantle_and_rebuild_a_tower():
    env = started(grid([(2, 2, WEST), (1, 2, EAST)]))
    env.step([STAY, CLIMB])  # form
    for _ in range(5):  # hold
        env.step([STAY, STAY])
    assert (env.stats.stack_formations, env.stats.stacked_steps) == (1, 6)

    env.step([STAY, DESCEND])  # dismantle: the top robot steps down to (3, 2)
    assert env.robots[1].cell == (3, 2, 0)
    assert (env.stats.descents, env.stats.stacked_steps) == (1, 6)

    env.step([STAY, LEFT])
    env.step([STAY, LEFT])  # now facing west, toward the base
    env.step([STAY, CLIMB])  # rebuild
    assert env.robots[1].cell == (2, 2, 1)
    assert (env.stats.stack_formations, env.stats.climbs, env.stats.stacked_steps) == (2, 2, 7)
    assert env.stats.pickups == 0  # stacking alone is not a pickup


# --------------------------------------------------------------- determinism


def test_same_seed_and_actions_give_an_identical_event_log():
    for seed in range(20):
        spec = sample_maps(TASK_B, "train", 1, seed=seed).maps[0]
        first = run_episode(spec, random_policy(seed))
        second = run_episode(spec, random_policy(seed))

        assert first.actions == second.actions
        assert first.events == second.events and first.stats == second.stats
        assert replay(first).events == first.events


def _digest() -> str:
    """Fingerprint of sampled maps, scripted episodes and random episodes."""
    parts = []
    for seed in range(5):
        for spec in sample_maps(TASK_B, "validation", 5, seed=seed).maps:
            parts.append(spec.to_dict())
            parts.append(solve(spec).to_dict())
            parts.append(run_episode(spec, random_policy(seed)).to_dict())
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def test_results_do_not_depend_on_the_python_hash_seed():
    root = Path(__file__).resolve().parent.parent
    code = "import sys; sys.path[:0] = ['tests', '.']; from test_events import _digest; print(_digest())"
    digests = set()
    for hash_seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, check=True, capture_output=True, text=True)
        digests.add(out.stdout.strip())
    assert digests == {_digest()}


# ------------------------------------------------------------- success rate


def test_timed_out_episodes_stay_in_the_denominator():
    spec = grid([(0, 0, EAST)], items=[Item(0, 2, 0, 0, target=True)], max_steps=4)
    solved = play(spec, [(FORWARD,), (FORWARD,)])
    timed_out = play(spec, [])

    assert solved.success and not timed_out.success
    assert timed_out.stats.timed_out and timed_out.stats.steps == 4
    assert success_rate([solved, timed_out, timed_out, timed_out]) == 0.25
