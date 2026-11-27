"""The training loop: counters, schedules, methods, checkpoints, resumption and evaluation."""

import json
import os
import subprocess
from dataclasses import replace

import numpy as np
import pytest
import torch

from helpers import FIXTURES
from warehouse import TASK_A, TASK_B, Task, sample_maps
from warehouse import credit
from warehouse.credit import METHODS
from warehouse.evaluate import evaluate_run
from warehouse.evaluate import main as evaluate_main
from warehouse.maps import TASKS
from warehouse.ppo import ActorCritic
from warehouse.obs import actor_dim, critic_dim
from warehouse.train import TrainConfig, Trainer, code_revision, evaluate, load_policy, main, train

G2_MAP = str(FIXTURES / "g2_solo.json")


@pytest.fixture
def tiny(monkeypatch):
    """A two-robot task small enough that random play completes pickups within a few hundred steps."""
    task = Task("tiny", robots=2, target_level=1, size_x=3, size_y=3, wall_density=0.0, max_steps=20)
    monkeypatch.setitem(TASKS, "tiny", task)
    return task


def config(out, **overrides):
    settings = dict(task="tiny", seed=3, total_steps=1024, num_envs=4, rollout_steps=64, eval_maps=20, out_dir=str(out))
    settings.update(overrides)
    return TrainConfig(**settings)


def metrics(out, kind):
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    return [row for row in rows if row["kind"] == kind]


def weights_of(out):
    return torch.load(out / "checkpoint.pt", weights_only=True)["model"]


# ----------------------------------------------------------------- counters


def test_a_short_run_makes_the_expected_updates(tiny, tmp_path):
    summary = train(config(tmp_path / "run", epochs=2, minibatches=2), quiet=True)
    updates = metrics(tmp_path / "run", "update")

    assert summary["env_steps"] == 1024 and summary["rollouts"] == 4 and summary["finished"]
    assert summary["optimizer_steps"] == 4 * 2 * 2  # rollouts x epochs x minibatches
    assert summary["samples_seen"] == 1024 * 2 * 2  # environment steps x robots x epochs
    assert [row["env_steps"] for row in updates] == [256, 512, 768, 1024]
    for name in ("entropy", "value_loss", "approx_kl", "clip_fraction", "policy_loss"):
        assert all(np.isfinite(row[name]) for row in updates)

    initial = Trainer(config(tmp_path / "unused")).model.state_dict()
    trained = weights_of(tmp_path / "run")
    assert all(not torch.equal(initial[name], trained[name]) for name in initial)


def test_reusing_samples_does_not_count_as_environment_steps(tiny, tmp_path):
    once = train(config(tmp_path / "once", epochs=1), quiet=True)
    four = train(config(tmp_path / "four", epochs=4), quiet=True)

    assert once["env_steps"] == four["env_steps"] == 1024
    assert four["optimizer_steps"] == 4 * once["optimizer_steps"]
    assert four["samples_seen"] == 4 * once["samples_seen"]


def test_the_final_partial_rollout_is_processed(tiny, tmp_path):
    summary = train(config(tmp_path / "run", total_steps=1001), quiet=True)
    updates = metrics(tmp_path / "run", "update")

    # Three full rollouts of 256 steps, then 59 vector steps: the budget rounded up to whole vector steps.
    assert [row["env_steps"] for row in updates] == [256, 512, 768, 1004]
    assert summary["rollouts"] == 4 and summary["finished"]


def test_schedules_follow_environment_steps(tiny, tmp_path):
    settings = config(
        tmp_path / "run",
        entropy_start=0.02,
        entropy_end=0.0,
        entropy_steps=512,
        curriculum=[[0, 1], [512, None]],
    )
    assert [settings.entropy_coef(step) for step in (0, 256, 512, 5000)] == pytest.approx([0.02, 0.01, 0.0, 0.0])
    assert [settings.spawn_radius(step) for step in (0, 511, 512, 5000)] == [1, 1, None, None]

    # While the radius is 1, every robot starts next to (or under) the target.
    trainer = Trainer(settings)
    for env in trainer.envs:
        target = env.spec.target
        assert all(max(abs(r.x - target.x), abs(r.y - target.y)) <= 1 for r in env.spec.robots)

    # Every reset asks for the radius of the stage in force at that step.
    asked = []
    for stream in trainer.streams:
        stream.next = lambda radius=None, prebuilt=0, draw=stream.next: asked.append((trainer.env_steps, radius)) or draw(radius, prebuilt)
    trainer.collect(200)  # 800 environment steps, across the stage boundary at 512
    assert all(radius == (1 if step < 512 else None) for step, radius in asked)
    assert {radius for _, radius in asked} == {1, None}

    train(settings, quiet=True)
    updates = metrics(tmp_path / "run", "update")
    assert [row["entropy_coef"] for row in updates] == pytest.approx([0.02, 0.01, 0.0, 0.0])
    assert [row["spawn_radius"] for row in updates] == [1, 1, None, None]


def test_a_curriculum_stage_can_start_with_the_tower_built(tmp_path):
    """Scenario C: a stage's third entry places that many robots of the tower, and evaluation always starts on the ground."""
    settings = config(tmp_path / "run", task="C", curriculum=[[0, 1, 2], [256, 2, 1], [512, None]], eval_interval=512)
    assert [settings.prebuilt(step) for step in (0, 255, 256, 511, 512, 5000)] == [2, 2, 1, 1, 0, 0]
    assert [settings.spawn_radius(step) for step in (0, 256, 512)] == [1, 2, None]
    assert config(tmp_path / "other").prebuilt(0) == 0 and config(tmp_path / "other", curriculum=[[0, 1]]).prebuilt(0) == 0

    trainer = Trainer(settings)
    assert all(sorted(robot.z for robot in env.spec.robots) == [0, 0, 1] for env in trainer.envs)
    assert all(robot.z == 0 for spec in trainer.eval_maps for robot in spec.robots)

    asked = []
    for stream in trainer.streams:
        stream.next = lambda radius=None, prebuilt=0, draw=stream.next: asked.append((trainer.env_steps, radius, prebuilt)) or draw(radius, prebuilt)
    trainer.collect(200)  # 800 environment steps, across both stage boundaries
    stage_of = lambda step: (1, 2) if step < 256 else (2, 1) if step < 512 else (None, 0)
    assert asked and all((radius, prebuilt) == stage_of(step) for step, radius, prebuilt in asked)


def test_evaluations_cover_the_start_the_grid_and_the_end(tiny, tmp_path):
    train(config(tmp_path / "run", total_steps=1280, eval_interval=512), quiet=True)
    evaluations = metrics(tmp_path / "run", "eval")

    assert [row["env_steps"] for row in evaluations] == [0, 512, 1024, 1280]
    assert all(row["maps"] == 20 and 0.0 <= row["success"] <= 1.0 for row in evaluations)
    saved = sorted(path.name for path in (tmp_path / "run" / "policies").iterdir())
    assert saved == [f"step_{step:09d}.pt" for step in (0, 512, 1024, 1280)]


def test_collection_bootstraps_time_limits_and_zeroes_terminations(tiny, tmp_path):
    trainer = Trainer(config(tmp_path / "run"))
    with torch.no_grad():  # a critic that values every state at 5
        trainer.model.critic[4].weight.zero_()
        trainer.model.critic[4].bias.fill_(5.0)
    rollout, episodes = trainer.collect(1500)

    paid = rollout.rewards.sum(-1) > 0  # a target pickup, which ends the episode for good
    timed_out = rollout.ended & ~paid
    assert paid.sum() >= 3 and timed_out.sum() >= 100 and episodes["successes"] == paid.sum()
    assert (rollout.ended[paid]).all()
    assert (rollout.next_values[paid] == 0.0).all()  # nothing follows a true termination
    assert (rollout.next_values[timed_out] == 5.0).all()  # a time limit bootstraps from the final state
    assert (rollout.next_values[~rollout.ended] == 5.0).all()  # otherwise the next state's value
    assert trainer.env_steps == 1500 * 4 and (rollout.values == 5.0).all()


def test_running_episodes_keep_their_weight_when_the_controller_moves(tiny, tmp_path):
    trainer = Trainer(config(tmp_path / "run", method="adaptive"))
    seen = []
    payouts = trainer.allocator.payouts
    trainer.allocator.payouts = lambda events, robots, weight: seen.append(weight) or payouts(events, robots, weight)
    trainer.allocator.controller.weight = 0.3  # a block closes: episodes that start from now on get 0.3

    trainer.collect(45)  # longer than two episodes, shorter than a block
    for env_index in range(4):
        weights = seen[env_index::4]
        first_episode = weights.index(0.3)
        assert 1 <= first_episode <= tiny.max_steps
        assert weights[:first_episode] == [0.7] * first_episode  # the running episode kept its weight
        assert set(weights[first_episode:]) == {0.3}


def test_the_annealed_arm_is_the_supporter_adaptive_run_until_its_taper_starts(tiny, tmp_path, monkeypatch):
    """PLAN.md's check on the annealed rule: with one seed the two runs are the same run while the factor is one."""
    adaptive, annealed = tmp_path / "adaptive", tmp_path / "annealed"
    train(config(adaptive, method="supporter_adaptive"), quiet=True)
    train(config(annealed, method="supporter_annealed"), quiet=True)  # 1,024 steps end long before step 120,000
    assert metrics(annealed, "update") == metrics(adaptive, "update") and metrics(annealed, "eval") == metrics(adaptive, "eval")
    assert all(torch.equal(a, b) for a, b in zip(weights_of(annealed).values(), weights_of(adaptive).values()))

    monkeypatch.setattr(credit, "ANNEAL_HOLD", 256)  # the first rollout of four, then a taper to nothing at step 768
    monkeypatch.setattr(credit, "ANNEAL_ZERO", 768)
    tapered = tmp_path / "tapered"
    train(config(tapered, method="supporter_annealed"), quiet=True)
    rows, reference = metrics(tapered, "update"), metrics(adaptive, "update")
    assert [row["env_steps"] for row in rows] == [256, 512, 768, 1024] and rows[0] == reference[0]
    assert rows[1]["explicit_weight"] == pytest.approx(reference[1]["explicit_weight"] / 2)  # halfway down at step 512
    assert rows[2]["explicit_weight"] == rows[3]["explicit_weight"] == 0.0  # equal team pay from the end of the taper
    assert not all(torch.equal(a, b) for a, b in zip(weights_of(tapered).values(), weights_of(adaptive).values()))


# ------------------------------------------------------------------ methods


def test_each_method_gets_its_own_mechanism_and_directory(tiny, tmp_path):
    for method in METHODS:
        out = tmp_path / method
        train(config(out, method=method, total_steps=512), quiet=True)
        described = json.loads((out / "config.json").read_text())
        weight = metrics(out, "update")[-1]["explicit_weight"]

        assert described["config"]["method"] == method
        assert Trainer(config(tmp_path / "unused", method=method)).allocator.method == method
        assert (weight is None) == (method in credit.PURE_SPLITS)  # only a blend carries a weight
        assert {"commit", "dirty", "untracked"} <= set(described["revision"])
        assert described["config"]["seed"] == 3 and "validation" in described["maps"]
    assert len({str(tmp_path / method) for method in METHODS}) == len(METHODS)

    with pytest.raises(FileExistsError):
        train(config(tmp_path / "implicit"), quiet=True)
    with pytest.raises(ValueError):
        Trainer(config(tmp_path / "unused", method="equal"))


def test_the_revision_tells_changed_code_from_files_git_does_not_track(tmp_path, monkeypatch):
    # Git settings of the machine, such as a global ignore list, stay out of this.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git = lambda *args: subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args], cwd=tmp_path, check=True, capture_output=True
    )
    assert code_revision(tmp_path) == {"commit": None, "dirty": None, "untracked": None}  # not a repository yet

    git("init")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", "code.py")
    git("commit", "-m", "first")
    clean = code_revision(tmp_path)
    assert len(clean["commit"]) == 40 and clean["dirty"] is False and clean["untracked"] == []

    # New files are named and do not mark the code as changed. A folder of them is one entry.
    (tmp_path / "notes.md").write_text("a note\n")
    (tmp_path / "output").mkdir()
    for name in ("one.json", "two.json"):
        (tmp_path / "output" / name).write_text("{}\n")
    assert code_revision(tmp_path) == {**clean, "untracked": ["notes.md", "output/"]}

    # An edit to a tracked file does, whether or not it is staged.
    (tmp_path / "code.py").write_text("x = 2\n")
    assert code_revision(tmp_path) == {**clean, "dirty": True, "untracked": ["notes.md", "output/"]}
    git("add", "code.py")
    assert code_revision(tmp_path)["dirty"] is True

    # So does a new file once it is staged: it is then part of what would be committed.
    git("commit", "-m", "second")
    git("add", "notes.md")
    assert code_revision(tmp_path)["dirty"] is True and code_revision(tmp_path)["untracked"] == ["output/"]


def test_a_fixed_weight_is_recorded_survives_a_resume_and_reaches_only_the_fixed_method(tiny, tmp_path, capsys):
    same = lambda a, b: (tmp_path / a / "metrics.jsonl").read_text() == (tmp_path / b / "metrics.jsonl").read_text()

    # Naming the default changes nothing, so the five arms train as they did before the option existed.
    train(config(tmp_path / "default", method="fixed", total_steps=2048), quiet=True)
    train(config(tmp_path / "named", method="fixed", fixed_weight=0.7, total_steps=2048), quiet=True)
    assert same("default", "named")
    assert json.loads((tmp_path / "default" / "config.json").read_text())["config"]["fixed_weight"] == 0.7

    # A control at 0.3, interrupted and resumed by a caller that does not repeat the weight.
    out = tmp_path / "control"
    train(config(out, method="fixed", fixed_weight=0.3, total_steps=1024), quiet=True)
    train(config(out, total_steps=2048), resume=True, quiet=True)
    assert json.loads((out / "config.json").read_text())["config"]["fixed_weight"] == 0.3
    assert {row["explicit_weight"] for row in metrics(out, "update")} == {0.3}
    assert torch.load(out / "checkpoint.pt", weights_only=True)["weights"] == [0.3] * 4
    first, second = weights_of(tmp_path / "default"), weights_of(out)
    assert any(not torch.equal(first[name], second[name]) for name in first)

    # Other methods ignore it.
    train(config(tmp_path / "implicit"), quiet=True)
    train(config(tmp_path / "implicit_weighted", fixed_weight=0.3), quiet=True)
    assert same("implicit", "implicit_weighted")

    arguments = "--task tiny --method fixed --fixed-weight 0.3 --seed 3 --steps 256 --num-envs 4 --rollout-steps 64 --eval-maps 20"
    assert main(["--out", str(tmp_path / "cli"), *arguments.split()]) == 0
    capsys.readouterr()
    assert {row["explicit_weight"] for row in metrics(tmp_path / "cli", "update")} == {0.3}
    with pytest.raises(ValueError):
        Trainer(config(tmp_path / "unused", method="fixed", fixed_weight=1.5))


def test_runs_with_the_same_seed_are_identical(tiny, tmp_path):
    train(config(tmp_path / "a", method="explicit"), quiet=True)
    train(config(tmp_path / "b", method="explicit"), quiet=True)

    assert (tmp_path / "a" / "metrics.jsonl").read_text() == (tmp_path / "b" / "metrics.jsonl").read_text()
    first, second = weights_of(tmp_path / "a"), weights_of(tmp_path / "b")
    assert all(torch.equal(first[name], second[name]) for name in first)


def test_methods_share_their_starting_point_and_then_diverge(tiny, tmp_path):
    """Runs paired by seed start from the same network and maps. Only the reward differs."""
    implicit = Trainer(config(tmp_path / "a", method="implicit"))
    explicit = Trainer(config(tmp_path / "b", method="explicit"))
    assert all(torch.equal(a, b) for a, b in zip(implicit.model.parameters(), explicit.model.parameters()))
    assert [env.spec for env in implicit.envs] == [env.spec for env in explicit.envs]

    train(config(tmp_path / "implicit", method="implicit", total_steps=2048), quiet=True)
    train(config(tmp_path / "explicit", method="explicit", total_steps=2048), quiet=True)
    first, second = weights_of(tmp_path / "implicit"), weights_of(tmp_path / "explicit")
    assert any(not torch.equal(first[name], second[name]) for name in first)


# ---------------------------------------------------- checkpoints and resume


def test_a_saved_policy_reloads_for_evaluation(tiny, tmp_path):
    out = tmp_path / "run"
    train(config(out), quiet=True)
    maps = sample_maps(tiny, "validation", 20).maps
    trainer = Trainer(config(tmp_path / "unused"))
    trainer.model.load_state_dict(weights_of(out))

    reloaded = evaluate(load_policy(str(out)), maps, seed=0)
    direct = evaluate(trainer.model, maps, seed=0)
    assert [r.actions for r in reloaded] == [r.actions for r in direct]

    logged = metrics(out, "eval")[-1]
    scored = evaluate_run(str(out), "validation", maps=20, seed=0)
    assert scored["success"] == logged["success"] and scored["maps"] == 20
    assert evaluate_run(str(out), maps=20, step=0)["policy_step"] == 0


def test_a_resumed_run_matches_an_uninterrupted_one(tiny, tmp_path):
    settings = dict(method="adaptive", total_steps=4096, rollout_steps=32, eval_interval=1024, checkpoint_interval=3)
    train(config(tmp_path / "full", **settings), quiet=True)

    out = tmp_path / "resumed"
    partial = train(config(out, **settings), stop_after=1500, quiet=True)
    assert not partial["finished"] and 1500 <= partial["env_steps"] < 4096
    stopped = torch.load(out / "checkpoint.pt", weights_only=True)
    assert 0 < stopped["allocator"]["controller"]["completed"] < 100  # the restart falls inside a block ...
    assert any(env["stats"]["steps"] > 0 for env in stopped["envs"])  # ... and inside running episodes
    with open(out / "metrics.jsonl", "a") as handle:  # a line logged after the last checkpoint, then a crash
        handle.write(json.dumps({"kind": "update", "env_steps": -1}) + "\n")
    resumed = train(config(out, **settings), resume=True, quiet=True)
    assert resumed["finished"] and resumed["env_steps"] == 4096

    assert (out / "metrics.jsonl").read_text() == (tmp_path / "full" / "metrics.jsonl").read_text()
    full = torch.load(tmp_path / "full" / "checkpoint.pt", weights_only=True)
    again = torch.load(out / "checkpoint.pt", weights_only=True)
    assert all(torch.equal(full["model"][name], again["model"][name]) for name in full["model"])
    assert torch.equal(full["generator"], again["generator"])
    for name in ("counters", "allocator", "weights", "envs", "stream_draws"):
        assert full[name] == again[name], name

    # The check only means something if the adaptive weight moved after the restart.
    weights = [row["explicit_weight"] for row in metrics(out, "update")]
    assert len(set(weights)) >= 3 and min(weights) < 0.69
    assert full["allocator"]["controller"]["blocks"] >= 2


def test_resuming_keeps_the_saved_budget_unless_a_larger_one_is_given(tiny, tmp_path):
    out = tmp_path / "run"
    train(config(out, total_steps=512), quiet=True)

    same = train(config(out, total_steps=0), resume=True, quiet=True)
    assert same["env_steps"] == 512 and same["rollouts"] == 2
    longer = train(config(out, total_steps=1024), resume=True, quiet=True)
    assert longer["env_steps"] == 1024 and longer["rollouts"] == 4


def test_evaluation_does_not_feed_the_controller(tiny, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    trainer = Trainer(config(out, method="adaptive"))
    before = trainer.allocator.state_dict()
    trainer._evaluate()
    assert trainer.allocator.state_dict() == before and trainer.env_steps == 0


# ----------------------------------------------------------------- symmetry


@pytest.mark.parametrize("task, order", [(TASK_A, [1, 0]), (TASK_B, [2, 0, 1])], ids=["A", "B"])
def test_exchanging_robots_and_their_streams_exchanges_the_episode(task, order):
    """The shared actor has no robot index, so relabelling the robots relabels the episode."""
    maps = sample_maps(task, "validation", 25, seed=4).maps
    torch.manual_seed(0)
    model = ActorCritic(actor_dim(maps[0]), critic_dim(maps[0]))
    with torch.no_grad():
        model.actor[4].weight.mul_(100)  # a strongly input-dependent policy makes the test sharper

    shuffled = [replace(spec, robots=tuple(spec.robots[i] for i in order)) for spec in maps]
    plain = evaluate(model, maps, seed=9)
    moved = evaluate(model, shuffled, seed=9, stream_ids=[order] * len(maps))

    for first, second in zip(plain, moved):
        assert [tuple(joint[i] for i in order) for joint in first.actions] == list(second.actions)
        assert first.stats.steps == second.stats.steps and first.success == second.success
        assert [order[e.collector] for e in second.events] == [e.collector for e in first.events]
    assert len({record.actions for record in plain}) > 20  # the episodes are not all alike


def test_evaluation_streams_are_fixed_by_the_seed(tiny, tmp_path):
    maps = sample_maps(tiny, "validation", 20).maps
    torch.manual_seed(0)
    model = ActorCritic(actor_dim(maps[0]), critic_dim(maps[0]))

    first, again, other = evaluate(model, maps, seed=1), evaluate(model, maps, seed=1), evaluate(model, maps, seed=2)
    assert [r.actions for r in first] == [r.actions for r in again]
    assert [r.actions for r in first] != [r.actions for r in other]
    # Each map's episode does not depend on which other maps are evaluated with it.
    assert evaluate(model, maps[:1], seed=1)[0].actions == first[0].actions
    greedy = evaluate(model, maps, seed=1, greedy=True)
    assert [r.actions for r in greedy] == [r.actions for r in evaluate(model, maps, seed=2, greedy=True)]


# ------------------------------------------------------- learning and the CLI


def test_one_robot_learns_the_fixed_ground_pickup(tmp_path):
    """Gate G2 in miniature: 30,000 steps on the fixed map."""
    out = tmp_path / "g2"
    train(TrainConfig(map_file=G2_MAP, seed=0, total_steps=30_000, out_dir=str(out)), quiet=True)
    start, end = metrics(out, "eval")[0], metrics(out, "eval")[-1]

    assert start["success"] < 0.3
    assert end["success"] >= 0.9
    assert evaluate_run(str(out), maps=100, seed=1)["success"] >= 0.9


def test_the_command_line_trains_resumes_and_evaluates(tmp_path, capsys):
    out = str(tmp_path / "cli")
    arguments = ["--out", out, "--map", G2_MAP, "--steps", "512", "--num-envs", "4", "--rollout-steps", "64"]
    assert main(arguments + ["--eval-maps", "10", "--entropy", "0.02", "0.0", "400"]) == 0
    saved = json.loads((tmp_path / "cli" / "config.json").read_text())["config"]
    assert (saved["total_steps"], saved["entropy_steps"], saved["map_file"]) == (512, 400, G2_MAP)

    capsys.readouterr()
    assert main(["--out", out, "--resume"]) == 0  # nothing left to do: the saved budget is kept
    assert json.loads(capsys.readouterr().out)["env_steps"] == 512

    assert evaluate_main(["--run", out, "--maps", "10", "--greedy"]) == 0
    assert json.loads(capsys.readouterr().out)["actions"] == "greedy"
    with pytest.raises(SystemExit):
        evaluate_main(["--run", out, "--split", "test"])
