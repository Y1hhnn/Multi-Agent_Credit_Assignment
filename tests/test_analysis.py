"""Milestones, failure labels, learning-curve area, the baseline bound and the text renderer."""

import pytest

from helpers import CLIMB, EAST, FORWARD, LEFT, NORTH, RIGHT, SOUTH, STAY, WEST, grid, load_case
from warehouse import TASK_A, TASK_B, Item, play, sample_maps, solve
from warehouse.analysis import (
    DECISION_LEVEL,
    SEED_COUNT_LIMITS,
    binomial_upper,
    bootstrap_intervals,
    judge,
    judge_all,
    paired_interval,
    formal_horizon,
    formal_seed_count,
    learning_auc,
    paired_sd,
    pooled_paired_sd,
    render,
    render_episode,
    sd_limit,
    steps_relative_to,
    summarize,
    trace,
)
from warehouse.batch import read_metrics, selected_checkpoint, train_command, validation_curve

TARGET = [Item(0, 2, 2, 1, target=True)]


def episode(robots, actions, max_steps=12, size=5):
    return play(grid(robots, items=TARGET, max_steps=max_steps, size=size), actions)


# --------------------------------------------------------------- milestones


def test_the_scenario_a_fixture_passes_every_milestone_in_order():
    case = load_case("a_mid_pickup")
    result = trace(play(case.spec, case.actions))

    # Robot 0 reaches the cell under the target at step 3; robot 1 is already next to it.
    assert result["first"] == {"near_target": 2, "supporter": 3, "rendezvous": 3, "pickup": 4}
    assert result["success"] and result["first_missed"] is None and result["detail"] is None
    assert (result["supporter_left"], result["refused_climbs"], result["stacks_elsewhere"]) == (0, {}, 0)


def test_milestones_that_hold_at_the_start_count_from_step_zero():
    result = trace(episode([(2, 2, NORTH), (1, 2, EAST)], [(STAY, CLIMB)]))
    assert result["first"] == {"near_target": 0, "supporter": 0, "rendezvous": 0, "pickup": 1}


def test_robots_that_stay_far_away_miss_the_first_milestone():
    result = trace(episode([(0, 0, SOUTH), (6, 6, NORTH)], [], size=7))
    assert not result["success"] and result["first_missed"] == "near_target"
    assert result["steps"] == 12  # played to the step limit


def test_a_robot_near_the_target_without_a_supporter():
    result = trace(episode([(1, 1, NORTH), (4, 4, NORTH)], []))
    assert (result["first"]["near_target"], result["first_missed"]) == (0, "supporter")


def test_a_supporter_waiting_alone_misses_the_rendezvous():
    result = trace(episode([(2, 2, NORTH), (4, 4, NORTH)], []))
    assert (result["first"]["supporter"], result["first_missed"]) == (0, "rendezvous")


def test_robots_that_meet_and_never_try_to_climb():
    result = trace(episode([(2, 2, NORTH), (1, 2, NORTH)], []))  # the collector faces the wrong way
    assert (result["first_missed"], result["detail"]) == ("pickup", "no climb attempted")


def test_a_supporter_that_walks_away_after_the_robots_met():
    result = trace(episode([(2, 2, NORTH), (1, 2, EAST)], [(FORWARD, STAY), (STAY, STAY)]))
    assert (result["first_missed"], result["detail"]) == ("pickup", "supporter left")
    assert result["supporter_left"] == 1


def test_a_climb_refused_because_the_supporter_did_not_hold():
    # The supporter faces a wall and keeps pushing against it, so every climb is refused.
    spec = grid([(2, 2, NORTH), (1, 2, EAST)], items=TARGET, walls=[(2, 3)], max_steps=6)
    result = trace(play(spec, [(FORWARD, CLIMB)] * 6))

    assert (result["first_missed"], result["detail"]) == ("pickup", "climb refused: supporter_not_holding")
    assert result["refused_climbs"] == {"supporter_not_holding": 6} and result["supporter_left"] == 0


def test_a_stack_built_in_the_wrong_place_is_counted():
    result = trace(episode([(0, 0, NORTH), (1, 0, WEST)], [(STAY, CLIMB)]))
    assert result["stacks_elsewhere"] == 1 and result["first_missed"] == "near_target"


def test_milestones_need_a_mid_level_target():
    with pytest.raises(ValueError):
        trace(play(load_case("solo_ground").spec, []))


# ---------------------------------------------------------------- summaries


def test_summary_of_solved_and_failed_episodes():
    solved = episode([(2, 2, NORTH), (1, 2, EAST)], [(STAY, CLIMB)])
    met = episode([(2, 2, NORTH), (1, 2, NORTH)], [])
    apart = episode([(0, 0, SOUTH), (6, 6, NORTH)], [], size=7)
    summary = summarize([solved, solved, met, apart])

    assert summary["episodes"] == 4 and summary["success"] == 0.5
    assert summary["reached"] == {"near_target": 0.75, "supporter": 0.75, "rendezvous": 0.75, "pickup": 0.5}
    assert summary["pickup_given_rendezvous"] == pytest.approx(2 / 3)
    assert summary["mean_steps_when_solved"] == 1.0
    assert summary["failures"] == {"pickup: no climb attempted": 1, "near_target": 1}


def test_the_script_reaches_every_milestone_on_sampled_maps():
    for task in (TASK_A, TASK_B):
        records = [solve(spec) for spec in sample_maps(task, "validation", 50, seed=2).maps]
        summary = summarize(records)
        assert summary["success"] == 1.0 and summary["failures"] == {}
        assert summary["pickup_given_rendezvous"] == 1.0
        assert steps_relative_to(records, records) == 1.0


def test_steps_are_compared_only_on_maps_both_policies_solved():
    spec = grid([(2, 2, NORTH), (1, 2, NORTH)], items=TARGET)
    quick = play(spec, [(STAY, RIGHT), (STAY, CLIMB)])  # 2 steps
    slow = play(spec, [(STAY, STAY), (STAY, STAY), (STAY, RIGHT), (STAY, CLIMB)])  # 4 steps
    failed = play(spec, [])

    assert steps_relative_to([slow, slow], [quick, failed]) == 2.0
    assert steps_relative_to([failed], [quick]) is None


# --------------------------------------------------------- curves and bounds


def test_auc_is_the_average_success_over_training():
    assert learning_auc([0, 100], [0.0, 1.0]) == pytest.approx(0.5)
    assert learning_auc([0, 50, 100], [0.0, 1.0, 1.0]) == pytest.approx(0.75)
    assert learning_auc([0, 50, 100], [0.2, 0.2, 0.2]) == pytest.approx(0.2)
    # Shifting a curve up by five points raises the area by 0.05.
    base, steps = [0.0, 0.3, 0.6, 0.9], [0, 100, 200, 300]
    assert learning_auc(steps, [v + 0.05 for v in base]) - learning_auc(steps, base) == pytest.approx(0.05)


@pytest.mark.parametrize("steps", [[10, 100], [0, 50], [0, 60, 40, 100]])
def test_auc_needs_checkpoints_from_zero_to_the_budget(steps):
    with pytest.raises(ValueError):
        learning_auc(steps, [0.0] * len(steps), budget=100)


def test_the_binomial_upper_bound_matches_known_values():
    assert binomial_upper(0, 100) == pytest.approx(1 - 0.025 ** (1 / 100), abs=1e-9)  # exact for zero successes
    assert binomial_upper(1, 100) == pytest.approx(0.0545, abs=5e-4)
    assert binomial_upper(5, 100) == pytest.approx(0.1128, abs=5e-4)
    assert binomial_upper(100, 100) == 1.0
    assert binomial_upper(0, 200) < binomial_upper(0, 100)


# ---------------------------------------------------------------- rendering


def test_the_map_is_drawn_with_north_at_the_top():
    spec = grid([(0, 0, EAST), (2, 1, NORTH), (2, 1, WEST, 1)], items=[Item(0, 1, 2, 1, target=True)], walls=[(2, 2)], size=3)
    assert render(spec, spec.robots) == ". T #\n. . A\n> . ."


def test_an_episode_is_drawn_step_by_step():
    text = render_episode(episode([(2, 2, NORTH), (1, 2, NORTH)], [(FORWARD, LEFT), (STAY, CLIMB)], max_steps=2))
    frames = text.split("\n\n")

    assert len(frames) == 3 and frames[0].startswith("start")
    assert "robot 0: forward" in frames[1] and "robot 1: turn_left" in frames[1]
    assert "robot 1: climb (refused: no_supporter)" in frames[2]


# ------------------------------------------------------- roles and blocking


def test_the_b_fixture_names_its_roles_and_a_best_placed_pair():
    case = load_case("b_mid_pickup")
    result = trace(play(case.spec, case.actions))

    assert (result["collector"], result["supporter"], result["third"]) == (1, 0, 2)
    assert result["used_best_pair"] and not result["obstructed_start"]
    assert (result["blocked_moves"], result["third_blocked_pair"], result["pair_blocked_third"]) == (0, 0, 0)


def test_moves_stopped_by_another_robot_are_counted():
    # Robot 2 stands where the collector wants to go. The collector pushes twice, then goes around.
    spec = grid([(2, 2, NORTH), (0, 2, EAST), (1, 2, EAST)], items=TARGET, max_steps=20)
    around = [RIGHT, FORWARD, LEFT, FORWARD, FORWARD, LEFT, CLIMB]  # via (0, 1), (1, 1), (2, 1)
    actions = [(STAY, FORWARD, STAY)] * 2 + [(STAY, move, STAY) for move in around]
    result = trace(play(spec, actions))

    assert result["success"] and (result["collector"], result["supporter"], result["third"]) == (1, 0, 2)
    assert (result["blocked_moves"], result["third_blocked_pair"], result["pair_blocked_third"]) == (2, 2, 0)
    assert not result["used_best_pair"]  # robot 2, next to the target and facing it, was better placed

    summary = summarize([play(spec, actions)])
    assert summary["blocked_moves_per_episode"] == 2.0 and summary["third_blocked_pair_per_pickup"] == 2.0
    assert summary["used_best_pair"] == 0.0 and summary["obstructed_starts"] == 0


def test_two_robot_summaries_have_no_three_robot_fields():
    summary = summarize([episode([(2, 2, NORTH), (1, 2, EAST)], [(STAY, CLIMB)])])
    assert "used_best_pair" not in summary and summary["blocked_moves_per_episode"] == 0.0


# -------------------------------------------------------------- pilot rules


def test_paired_sd_is_the_spread_of_the_differences():
    assert paired_sd([0.5, 0.6, 0.7], [0.4, 0.5, 0.6]) == pytest.approx(0.0)  # a constant gap has no spread
    assert paired_sd([0.5, 0.6, 0.7], [0.5, 0.5, 0.5]) == pytest.approx(0.1)


def test_the_pooled_sd_removes_arm_and_seed_effects():
    additive = {"a": [0.1, 0.2, 0.4], "b": [0.3, 0.4, 0.6], "c": [0.0, 0.1, 0.3]}
    assert pooled_paired_sd(additive) == pytest.approx(0.0, abs=1e-9)

    # With two arms the pooled value is exactly the paired standard deviation.
    first, second = [0.52, 0.61, 0.48, 0.70], [0.45, 0.66, 0.40, 0.59]
    assert pooled_paired_sd({"x": first, "y": second}) == pytest.approx(paired_sd(first, second))


@pytest.mark.parametrize(
    "largest, seeds, underpowered",
    [(0.012, 10, []), (0.039, 10, []), (0.0391, 15, []), (0.051, 15, []), (0.06, 20, []), (0.08, 20, ["H2 AUC"])],
)
def test_the_seed_count_follows_the_largest_paired_sd(largest, seeds, underpowered):
    chosen = formal_seed_count({"H1a AUC": 0.01, "H1b AUC": 0.005, "H2 AUC": largest, "H2 final success": 0.002})
    assert (chosen["seeds_per_arm"], chosen["underpowered"]) == (seeds, underpowered)
    assert chosen["largest_sd"] == largest


def test_the_seed_count_limits_follow_from_the_power_rule():
    """Phase 4a's table for four intervals, and the two limits PLAN.md gives for the follow-up's three."""
    assert [(seeds, round(sd_limit(seeds, intervals=4), 3)) for seeds, _ in SEED_COUNT_LIMITS] == list(SEED_COUNT_LIMITS)
    assert [round(sd_limit(seeds, intervals=3), 3) for seeds in (20, 40)] == [0.064, 0.094]
    assert sd_limit(20, intervals=3, gain=0.10) == pytest.approx(2 * sd_limit(20, intervals=3))  # it scales with the gain


def test_the_horizon_is_one_and_a_half_times_the_latest_levelling_off():
    steps = [0, 20_000, 40_000, 60_000, 80_000, 100_000]
    curves = {
        "fast": list(zip(steps, [0.0, 0.92, 0.95, 0.97, 0.96, 0.97])),  # within 5 points of 0.97 at 20,000
        "slow": list(zip(steps, [0.0, 0.10, 0.50, 0.88, 0.92, 0.90])),  # within 5 points of 0.92 at 60,000
        "flat": list(zip(steps, [0.02, 0.03, 0.05, 0.04, 0.06, 0.07])),  # never rises 5 points: skipped
    }
    rule = formal_horizon(curves, pilot_budget=100_000, interval=20_000)

    assert rule["levelled_at"] == {"fast": 20_000, "slow": 60_000} and rule["skipped"] == ["flat"]
    assert rule["horizon"] == 100_000  # 1.5 x 60,000 = 90,000, rounded up to a whole checkpoint interval


def test_the_horizon_falls_back_to_the_pilot_budget_and_can_exceed_it():
    steps = [0, 20_000, 40_000, 60_000]
    flat = {"only": list(zip(steps, [0.0, 0.01, 0.02, 0.05]))}
    late = {"only": list(zip(steps, [0.0, 0.1, 0.3, 0.9]))}

    assert formal_horizon(flat, pilot_budget=60_000, interval=20_000)["horizon"] == 60_000
    assert formal_horizon(late, pilot_budget=60_000, interval=20_000)["horizon"] == 100_000  # 90,000 rounded up


# ------------------------------------------------------------ batch helpers


def test_training_commands_start_or_resume_a_run(tmp_path):
    out = tmp_path / "run"
    command = train_command(out, task="B", method="fixed", seed=101, steps=1000, num_envs=16, curriculum=[[0, 1]])

    assert command[1:5] == ["-m", "warehouse.train", "--out", str(out)]
    assert command[5:] == ["--task", "B", "--method", "fixed", "--seed", "101", "--steps", "1000", "--num-envs", "16", "--curriculum", "[[0, 1]]"]
    out.mkdir()
    (out / "config.json").write_text("{}")
    assert train_command(out, task="B")[3:] == ["--out", str(out), "--resume"]


def test_curves_and_checkpoint_selection_read_the_metrics_log(tmp_path):
    rows = [
        {"kind": "eval", "env_steps": 0, "success": 0.0},
        {"kind": "update", "env_steps": 2000},
        {"kind": "eval", "env_steps": 20_000, "success": 0.8},
        {"kind": "eval", "env_steps": 40_000, "success": 0.9},
        {"kind": "eval", "env_steps": 60_000, "success": 0.9},
    ]
    (tmp_path / "metrics.jsonl").write_text("".join(__import__("json").dumps(row) + "\n" for row in rows))

    assert len(read_metrics(tmp_path, "update")) == 1
    assert validation_curve(tmp_path) == [(0, 0.0), (20_000, 0.8), (40_000, 0.9), (60_000, 0.9)]
    assert validation_curve(tmp_path, budget=20_000) == [(0, 0.0), (20_000, 0.8)]
    assert selected_checkpoint(validation_curve(tmp_path)) == (40_000, 0.9)  # the earliest of the best


# ------------------------------------------------------ formal comparisons


def test_four_intervals_at_the_decision_level_cover_ninety_five_percent_together():
    assert DECISION_LEVEL == pytest.approx(0.9875)
    assert 4 * (1 - DECISION_LEVEL) == pytest.approx(0.05)


def test_the_paired_interval_matches_a_hand_calculation():
    differences = [0.10, 0.14, 0.06, 0.12, 0.08]  # mean 0.10, sample SD 0.0316
    interval = paired_interval(differences, level=0.95)

    # t(0.975, 4 degrees of freedom) = 2.776, so the half-width is 2.776 x 0.0316 / sqrt(5) = 0.0393.
    assert (interval["seeds"], interval["level"]) == (5, 0.95)
    assert interval["mean"] == pytest.approx(0.10) and interval["sd"] == pytest.approx(0.031623, abs=1e-6)
    assert (interval["lower"], interval["upper"]) == pytest.approx((0.10 - 0.03926, 0.10 + 0.03926), abs=1e-4)
    wider = paired_interval(differences)  # the decision level is stricter than 95%
    assert wider["lower"] < interval["lower"] and wider["upper"] > interval["upper"]


def test_the_interval_narrows_as_seeds_are_added():
    forty = paired_interval([0.10 + 0.06 * ((i % 5) - 2) / 2 for i in range(40)])
    assert forty["mean"] == pytest.approx(0.10)
    assert (forty["upper"] - forty["lower"]) / 2 == pytest.approx(0.42 * forty["sd"], rel=0.02)  # about 0.42 SD


@pytest.mark.parametrize(
    "lower, upper, verdict",
    [(0.06, 0.12, "supported"), (0.05, 0.12, "inconclusive"), (0.01, 0.09, "inconclusive"), (-0.03, 0.05, "inconclusive"), (-0.03, 0.04, "against")],
)
def test_an_interval_is_judged_against_its_boundary(lower, upper, verdict):
    assert judge({"lower": lower, "upper": upper}, boundary=0.05) == verdict


def test_h2_needs_both_of_its_outcomes():
    assert judge_all(["supported", "supported"]) == "supported"
    assert judge_all(["supported", "inconclusive"]) == "inconclusive"
    assert judge_all(["inconclusive", "against"]) == "against"  # one contradicted outcome settles it
    assert judge_all(["supported", "against"]) == "against"


def test_the_bootstrap_resamples_seed_indices_jointly_and_reproducibly():
    differences = {"a": [0.10, 0.14, 0.06, 0.12, 0.08, 0.11, 0.09, 0.13], "b": [0.0, 0.2, -0.2, 0.1, -0.1, 0.05, -0.05, 0.0]}
    first, again = bootstrap_intervals(differences, level=0.95), bootstrap_intervals(differences, level=0.95)
    student = paired_interval(differences["a"], level=0.95)

    assert first == again
    assert first["a"]["lower"] < 0.10 < first["a"]["upper"] and first["b"]["lower"] < 0.0 < first["b"]["upper"]
    assert first["a"]["upper"] - first["a"]["lower"] < student["upper"] - student["lower"]  # narrower with few seeds
    # A contrast keeps its interval whatever other contrasts are resampled with it.
    assert bootstrap_intervals({"a": differences["a"]}, level=0.95)["a"] == first["a"]
