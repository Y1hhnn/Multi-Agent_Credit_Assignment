"""Training entry point: collect rollouts from parallel environments, update with PPO, evaluate, checkpoint.

    python -m warehouse.train --task A --method implicit --seed 0 --steps 1000000 --out runs/A/implicit/seed0
    python -m warehouse.train --out runs/A/implicit/seed0 --resume

One environment step is one joint action by all robots on one map. Every schedule below is
written in absolute environment steps, so changing the budget does not rescale it.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from .core import EpisodeRecord, MapSpec, WarehouseEnv
from .credit import INITIAL_WEIGHT, METHODS, Allocator
from .maps import TASKS, FixedMap, MapStream, sample_maps
from .obs import actor_dim, critic_dim, observe
from .ppo import NUM_ACTIONS, ActorCritic, PPOConfig, Rollout, ppo_update


@dataclass
class TrainConfig:
    task: str = "A"  # solo, A or B. Ignored when map_file is set.
    method: str = "implicit"
    fixed_weight: float = INITIAL_WEIGHT  # the constant weight of the two fixed blends; other methods ignore it
    seed: int = 0
    total_steps: int = 1_000_000
    out_dir: str = ""
    map_file: Optional[str] = None  # train and evaluate on this one map
    # collection
    num_envs: int = 16
    rollout_steps: int = 128
    # optimization
    learning_rate: float = 3e-4
    hidden: int = 128
    init: str = "standard"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    # The entropy coefficient moves linearly from start to end over entropy_steps, then stays.
    entropy_start: float = 0.01
    entropy_end: float = 0.01
    entropy_steps: int = 0
    # Training starts: [[first_step, spawn_radius], ...]. A radius of None means anywhere on the map.
    # A stage may add a third entry: how many robots of the tower start in place beneath the target.
    curriculum: List[List[Optional[int]]] = field(default_factory=list)
    # evaluation on validation maps, at the start, every eval_interval steps and at the end
    eval_interval: int = 0
    eval_maps: int = 100
    eval_seed: int = 0
    checkpoint_interval: int = 10  # rollouts between resumable checkpoints

    def ppo(self) -> PPOConfig:
        return PPOConfig(
            self.gamma, self.gae_lambda, self.clip, self.epochs, self.minibatches, self.value_coef, self.max_grad_norm
        )

    def entropy_coef(self, env_steps: int) -> float:
        if self.entropy_steps <= 0:
            return self.entropy_start
        progress = min(env_steps / self.entropy_steps, 1.0)
        return self.entropy_start + (self.entropy_end - self.entropy_start) * progress

    def stage(self, env_steps: int) -> List[Optional[int]]:
        """The curriculum stage in force: [first_step, spawn_radius] or [first_step, spawn_radius, prebuilt]."""
        current: List[Optional[int]] = [0, None]
        for stage in self.curriculum:
            if env_steps >= stage[0]:
                current = stage
        return current

    def spawn_radius(self, env_steps: int) -> Optional[int]:
        return self.stage(env_steps)[1]

    def prebuilt(self, env_steps: int) -> int:
        stage = self.stage(env_steps)
        return stage[2] if len(stage) > 2 else 0


def load_map(path: str) -> MapSpec:
    """Read a map from JSON. Accepts a bare map or a fixture file with a ``map`` entry."""
    data = json.loads(Path(path).read_text())
    return MapSpec.from_dict(data.get("map", data))


def code_revision(root: Optional[Path] = None) -> dict:
    """The commit the code ran from, and what differed from it.

    ``dirty`` says that a tracked file differs from the commit, staged or not. Files git does not track are named
    under ``untracked`` instead, as git prints them, so a folder of new files is one entry. A record without that
    entry was written when ``dirty`` counted untracked files too.
    """
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "untracked": None}
    lines = status.stdout.splitlines()
    untracked = sorted(line[3:] for line in lines if line.startswith("?? "))
    return {"commit": commit.stdout.strip(), "dirty": len(untracked) < len(lines), "untracked": untracked}


# --------------------------------------------------------------- evaluation


def evaluate(
    model: ActorCritic,
    maps: Sequence[MapSpec],
    seed: int = 0,
    greedy: bool = False,
    stream_ids: Optional[Sequence[Sequence[int]]] = None,
) -> List[EpisodeRecord]:
    """Run the policy once on each map and return the episodes.

    Robot ``i`` on map ``k`` samples from its own stream, seeded by ``(seed, k, i)``, so two
    policies evaluated with the same arguments face the same random draws. ``stream_ids``
    replaces ``i`` and exists for symmetry tests. Evaluation reads no rewards and reports
    nothing to the credit assignment controller.
    """
    envs = [WarehouseEnv(spec).reset(episode=index) for index, spec in enumerate(maps)]
    ids = stream_ids or [range(len(spec.robots)) for spec in maps]
    streams = [[np.random.default_rng([seed, index, robot]) for robot in ids[index]] for index in range(len(maps))]
    actions: List[list] = [[] for _ in maps]
    active = list(range(len(maps)))
    # Single precision gives last-digit differences that depend on which rows share a batch.
    # Double precision makes those too small to change a sampled action in practice.
    actor = copy.deepcopy(model.actor).double()
    while active:
        rows = [observe(envs[index].spec, envs[index].robots, with_critic=False)[0] for index in active]
        with torch.no_grad():
            logits = actor(torch.as_tensor(np.asarray(rows, np.float64)))
            if greedy:
                chosen = logits.argmax(-1).numpy()
            else:
                cdf = torch.softmax(logits, -1).cumsum(-1).numpy()
        for row, index in enumerate(active):
            if greedy:
                joint = tuple(int(action) for action in chosen[row])
            else:
                draws = [stream.random() for stream in streams[index]]
                joint = tuple(
                    min(int(np.searchsorted(cdf[row, robot], draw, side="right")), NUM_ACTIONS - 1)
                    for robot, draw in enumerate(draws)
                )
            envs[index].step(joint)
            actions[index].append(joint)
        active = [index for index in active if not envs[index].done]
    return [
        EpisodeRecord(spec, index, tuple(actions[index]), tuple(envs[index].events), envs[index].stats)
        for index, spec in enumerate(maps)
    ]


# ------------------------------------------------------------------ trainer


class Trainer:
    def __init__(self, config: TrainConfig):
        if config.method not in METHODS:
            raise ValueError(f"unknown method {config.method!r}")
        self.config = config
        self.out = Path(config.out_dir)
        self.allocator = Allocator(config.method, config.fixed_weight)

        if config.map_file:
            spec = load_map(config.map_file)
            self.streams = [FixedMap(spec) for _ in range(config.num_envs)]
            self.eval_maps = [spec] * config.eval_maps
        else:
            task = TASKS[config.task]
            self.streams = [MapStream(task, "train", config.seed, stream=n) for n in range(config.num_envs)]
            self.eval_maps = sample_maps(task, "validation", config.eval_maps, config.eval_seed).maps

        radius, prebuilt = config.spawn_radius(0), config.prebuilt(0)
        self.envs = [WarehouseEnv(stream.next(radius, prebuilt)).reset() for stream in self.streams]
        self.weights: List[Optional[float]] = [self.allocator.episode_weight() for _ in self.envs]
        first = self.envs[0].spec
        self.robots = len(first.robots)
        self.actor_dim, self.critic_dim = actor_dim(first), critic_dim(first)

        torch.manual_seed(config.seed)  # network initialization
        self.model = ActorCritic(self.actor_dim, self.critic_dim, config.hidden, config.init)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate, eps=1e-5)
        self.generator = torch.Generator().manual_seed(config.seed)  # action sampling and minibatch order

        self.env_steps = 0  # joint actions, summed over environments
        self.rollouts = 0
        self.optimizer_steps = 0
        self.samples_seen = 0  # robot-steps passed through the optimizer, counting every epoch
        self.episodes = 0
        self.next_eval = 0
        self.last_eval_step = -1
        self.metrics_lines = 0

    # ---------------------------------------------------------- collection

    def _observe(self):
        actor_rows, critic_rows = zip(*(observe(env.spec, env.robots) for env in self.envs))
        return np.asarray(actor_rows, np.float32), np.asarray(critic_rows, np.float32)

    def collect(self, steps: int) -> tuple:
        config, envs = self.config, self.envs
        rollout = Rollout(steps, len(envs), self.robots, self.actor_dim, self.critic_dim)
        finished = successes = length = 0
        for t in range(steps):
            obs, critic_obs = self._observe()
            with torch.no_grad():
                logits = self.model.logits(torch.as_tensor(obs))
                values = self.model.value(torch.as_tensor(critic_obs)).numpy()
                probabilities = torch.softmax(logits, -1)
                actions = torch.multinomial(probabilities.view(-1, NUM_ACTIONS), 1, generator=self.generator)
                actions = actions.view(len(envs), self.robots)
                log_probs = torch.log_softmax(logits, -1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            rollout.obs[t], rollout.critic_obs[t] = obs, critic_obs
            rollout.actions[t], rollout.log_probs[t], rollout.values[t] = actions.numpy(), log_probs.numpy(), values
            if t > 0:
                carried = ~rollout.ended[t - 1]
                rollout.next_values[t - 1][carried] = values[carried]

            joint = actions.tolist()
            truncated = []
            for n, env in enumerate(envs):
                result = env.step(joint[n])
                rollout.rewards[t, n] = self.allocator.payouts(result.events, self.robots, self.weights[n])
                rollout.ended[t, n] = env.done
                if result.truncated:
                    truncated.append(n)
            if truncated:
                # The time limit is not part of the task: bootstrap from the value of the final state.
                final = [observe(envs[n].spec, envs[n].robots)[1] for n in truncated]
                with torch.no_grad():
                    rollout.next_values[t, truncated] = self.model.value(torch.as_tensor(np.asarray(final, np.float32))).numpy()
            self.env_steps += len(envs)

            # Completed episodes are reported in environment order, and only then reset in the same order.
            ended = [n for n, env in enumerate(envs) if env.done]
            for n in ended:
                self.allocator.episode_finished(envs[n].stats.success)
                finished += 1
                successes += int(envs[n].stats.success)
                length += envs[n].stats.steps
            radius, prebuilt = config.spawn_radius(self.env_steps), config.prebuilt(self.env_steps)
            for n in ended:
                envs[n].reset(self.streams[n].next(radius, prebuilt))
                self.weights[n] = self.allocator.episode_weight(self.env_steps)

        _, critic_obs = self._observe()
        with torch.no_grad():
            last = self.model.value(torch.as_tensor(critic_obs)).numpy()
        carried = ~rollout.ended[steps - 1]
        rollout.next_values[steps - 1][carried] = last[carried]
        self.episodes += finished
        return rollout, {"episodes": finished, "successes": successes, "length": length}

    # ------------------------------------------------------------ logging

    def _log(self, row: dict) -> None:
        with open(self.out / "metrics.jsonl", "a") as handle:
            handle.write(json.dumps(row) + "\n")
        self.metrics_lines += 1

    def _evaluate(self) -> dict:
        records = evaluate(self.model, self.eval_maps, self.config.eval_seed)
        solved = [record for record in records if record.success]
        row = {
            "kind": "eval",
            "env_steps": self.env_steps,
            "maps": len(records),
            "success": len(solved) / len(records),
            "mean_steps_when_solved": sum(r.stats.steps for r in solved) / len(solved) if solved else None,
        }
        self._log(row)
        policies = self.out / "policies"
        policies.mkdir(exist_ok=True)
        torch.save(self.model.state_dict(), policies / f"step_{self.env_steps:09d}.pt")
        self.last_eval_step = self.env_steps
        return row

    # --------------------------------------------------------- checkpoints

    def save(self) -> None:
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "generator": self.generator.get_state(),
            "allocator": self.allocator.state_dict(),
            "weights": self.weights,
            "envs": [env.get_state() for env in self.envs],
            "stream_draws": [stream.draws for stream in self.streams],
            "counters": {
                name: getattr(self, name)
                for name in (
                    "env_steps",
                    "rollouts",
                    "optimizer_steps",
                    "samples_seen",
                    "episodes",
                    "next_eval",
                    "last_eval_step",
                    "metrics_lines",
                )
            },
        }
        temporary = self.out / "checkpoint.pt.tmp"
        torch.save(state, temporary)
        temporary.replace(self.out / "checkpoint.pt")

    def load(self) -> None:
        state = torch.load(self.out / "checkpoint.pt", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.generator.set_state(state["generator"])
        self.allocator.load_state_dict(state["allocator"])
        self.weights = list(state["weights"])
        for env, env_state in zip(self.envs, state["envs"]):
            env.set_state(env_state)
        for stream, draws in zip(self.streams, state["stream_draws"]):
            stream.draws = draws
        for name, value in state["counters"].items():
            setattr(self, name, value)
        # Drop metrics written after this checkpoint, so a resumed run does not log them twice.
        path = self.out / "metrics.jsonl"
        lines = path.read_text().splitlines(keepends=True) if path.exists() else []
        path.write_text("".join(lines[: self.metrics_lines]))

    # ----------------------------------------------------------------- run

    def run(self, stop_after: Optional[int] = None, quiet: bool = False) -> dict:
        """Train until the step budget is spent, or until ``stop_after`` steps to imitate an interruption."""
        config = self.config
        started, steps_at_start = time.time(), self.env_steps
        if self.env_steps == 0 and self.last_eval_step < 0:
            self._evaluate()
            self.next_eval = config.eval_interval
            self.save()

        while self.env_steps < config.total_steps:
            remaining = config.total_steps - self.env_steps
            steps = min(config.rollout_steps, math.ceil(remaining / config.num_envs))  # the last rollout may be short
            entropy_coef = config.entropy_coef(self.env_steps)
            radius = config.spawn_radius(self.env_steps)
            rollout, episodes = self.collect(steps)
            stats = ppo_update(self.model, self.optimizer, rollout, config.ppo(), entropy_coef, self.generator)
            self.rollouts += 1
            self.optimizer_steps += stats.pop("optimizer_steps")
            self.samples_seen += stats.pop("samples") * config.epochs

            count = episodes["episodes"]
            self._log(
                {
                    "kind": "update",
                    "env_steps": self.env_steps,
                    "rollouts": self.rollouts,
                    "optimizer_steps": self.optimizer_steps,
                    "samples_seen": self.samples_seen,
                    "episodes": self.episodes,
                    "train_success": episodes["successes"] / count if count else None,
                    "train_episode_steps": episodes["length"] / count if count else None,
                    "entropy_coef": entropy_coef,
                    "spawn_radius": radius,
                    "explicit_weight": self.allocator.episode_weight(self.env_steps),
                    **stats,
                }
            )
            done = self.env_steps >= config.total_steps
            if done or (config.eval_interval > 0 and self.env_steps >= self.next_eval):
                row = self._evaluate()
                while config.eval_interval > 0 and self.next_eval <= self.env_steps:
                    self.next_eval += config.eval_interval
                if not quiet:
                    rate = (self.env_steps - steps_at_start) / max(time.time() - started, 1e-9)
                    print(f"step {self.env_steps:>9,}  validation success {row['success']:.3f}  {rate:,.0f} steps/s", flush=True)
            interrupted = stop_after is not None and self.env_steps >= stop_after and not done
            if done or interrupted or self.rollouts % config.checkpoint_interval == 0:
                self.save()
            if interrupted:
                break

        seconds = time.time() - started
        return {
            "env_steps": self.env_steps,
            "rollouts": self.rollouts,
            "optimizer_steps": self.optimizer_steps,
            "samples_seen": self.samples_seen,
            "episodes": self.episodes,
            "seconds": seconds,
            "steps_per_second": (self.env_steps - steps_at_start) / max(seconds, 1e-9),
            "finished": self.env_steps >= config.total_steps,
        }


def train(config: TrainConfig, resume: bool = False, stop_after: Optional[int] = None, quiet: bool = False) -> dict:
    """Run or resume one training run. The command line and notebooks both call this."""
    torch.set_num_threads(1)  # small networks are fastest on one thread, and seeds can then run side by side
    out = Path(config.out_dir)
    if resume:
        # The saved configuration is authoritative. Only a larger step budget is taken from the caller.
        saved = json.loads((out / "config.json").read_text())["config"]
        saved["total_steps"] = max(saved["total_steps"], config.total_steps)
        config = TrainConfig(**saved)
        trainer = Trainer(config)
        trainer.load()
    else:
        if (out / "config.json").exists():
            raise FileExistsError(f"{out} already holds a run; pass resume=True or choose another directory")
        out.mkdir(parents=True, exist_ok=True)
        trainer = Trainer(config)
        described = {
            "config": asdict(config),
            "revision": code_revision(),
            "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
            "robots": trainer.robots,
            "actor_dim": trainer.actor_dim,
            "critic_dim": trainer.critic_dim,
            "maps": {
                "training": "one fixed map" if config.map_file else f"train split, stream seed {config.seed}",
                "validation": "the same fixed map"
                if config.map_file
                else f"validation split, {config.eval_maps} maps, seed {config.eval_seed}",
            },
        }
        (out / "config.json").write_text(json.dumps(described, indent=2) + "\n")
    summary = trainer.run(stop_after=stop_after, quiet=quiet)
    if summary["finished"]:
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def load_policy(run_dir: str, step: Optional[int] = None) -> ActorCritic:
    """Rebuild a run's networks and load a saved policy: the latest one, or the one saved at ``step``."""
    run = Path(run_dir)
    described = json.loads((run / "config.json").read_text())
    config = described["config"]
    model = ActorCritic(described["actor_dim"], described["critic_dim"], config["hidden"], config["init"])
    saved = sorted((run / "policies").glob("step_*.pt"))
    path = saved[-1] if step is None else run / "policies" / f"step_{step:09d}.pt"
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


def main(argv: Optional[Sequence[str]] = None) -> int:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train one policy with one credit assignment method.")
    parser.add_argument("--out", required=True, help="output directory for this run")
    parser.add_argument("--resume", action="store_true", help="continue the run saved in --out")
    parser.add_argument("--task", choices=sorted(TASKS), default=defaults.task)
    parser.add_argument("--map", dest="map_file", help="train on one fixed map (JSON) instead of a task")
    parser.add_argument("--method", choices=METHODS, default=defaults.method)
    parser.add_argument(
        "--fixed-weight",
        type=float,
        default=defaults.fixed_weight,
        help=f"constant weight on the premium split for --method fixed or supporter_fixed (default {defaults.fixed_weight})",
    )
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--steps",
        dest="total_steps",
        type=int,
        help=f"environment-step budget (default {defaults.total_steps:,}; with --resume, the saved budget)",
    )
    parser.add_argument("--num-envs", type=int, default=defaults.num_envs)
    parser.add_argument("--rollout-steps", type=int, default=defaults.rollout_steps)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--entropy", type=float, nargs=3, metavar=("START", "END", "STEPS"), help="entropy schedule")
    parser.add_argument("--init", choices=("standard", "legacy"), default=defaults.init)
    parser.add_argument("--curriculum", type=json.loads, default=[], help='e.g. "[[0, 1], [200000, null]]"; a third entry places that many robots of the tower')
    parser.add_argument("--eval-interval", type=int, default=defaults.eval_interval)
    parser.add_argument("--eval-maps", type=int, default=defaults.eval_maps)
    args = vars(parser.parse_args(argv))

    resume = args.pop("resume")
    entropy = args.pop("entropy")
    if args["total_steps"] is None:
        args["total_steps"] = 0 if resume else defaults.total_steps
    config = TrainConfig(out_dir=args.pop("out"), **args)
    if entropy:
        config.entropy_start, config.entropy_end, config.entropy_steps = entropy[0], entropy[1], int(entropy[2])
    summary = train(config, resume=resume)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
