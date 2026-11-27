"""Fixed scenarios: a solo ground pickup, the scenario A pickup, and the same pickup with a third robot."""

from dataclasses import replace

import pytest

from helpers import load_case
from warehouse import MapSpec, play, replay, solve

CASES = ["solo_ground", "g2_solo", "a_mid_pickup", "b_mid_pickup"]


@pytest.mark.parametrize("name", CASES)
def test_script_produces_the_expected_events(name):
    case = load_case(name)
    record = play(case.spec, case.actions)

    assert record.success
    assert record.stats.steps == case.steps
    assert list(record.events) == case.events


@pytest.mark.parametrize("name", CASES)
def test_fixture_survives_a_json_round_trip(name):
    spec = load_case(name).spec
    assert MapSpec.from_dict(spec.to_dict()) == spec


@pytest.mark.parametrize("name", ["a_mid_pickup", "b_mid_pickup"])
def test_mid_level_pickup_fails_without_the_supporter(name):
    case = load_case(name)
    supporter = case.events[0].support_chain[0]
    spec = replace(case.spec, robots=tuple(r for i, r in enumerate(case.spec.robots) if i != supporter))
    actions = [tuple(a for i, a in enumerate(joint) if i != supporter) for joint in case.actions]

    record = play(spec, actions)

    assert not record.success
    assert record.events == ()
    assert record.stats.timed_out and record.stats.steps == spec.max_steps


def test_b_pickup_names_a_collector_a_supporter_and_a_bystander():
    case = load_case("b_mid_pickup")
    event = play(case.spec, case.actions).events[0]

    roles = {event.collector, *event.support_chain}
    assert len(event.support_chain) == 1 and len(roles) == 2
    assert set(range(3)) - roles == {2}


@pytest.mark.parametrize("name", CASES)
def test_pickup_is_counted_once_everywhere(name):
    case = load_case(name)
    record = play(case.spec, case.actions)
    collector = case.events[0].collector

    assert len(record.events) == 1  # event log
    assert record.stats.pickups == 1  # episode count
    assert record.stats.pickups_by_robot[collector] == 1  # collector count
    assert sum(record.stats.pickups_by_robot) == 1
    assert record.stats.cooperative_pickups == int(bool(case.events[0].support_chain))
    again = replay(record)  # replay count
    assert again.events == record.events and again.stats == record.stats


@pytest.mark.parametrize("name", CASES)
def test_reference_script_solves_the_fixture(name):
    case = load_case(name)
    record = solve(case.spec)
    assert record.success and record.stats.steps <= case.steps
