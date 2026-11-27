"""PPO with a shared actor and a centralized critic: networks, rollout storage, GAE and the update.

Arrays keep three leading dimensions throughout: time, environment, robot. Advantages are
computed along each environment's own timeline before anything is shuffled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn

NUM_ACTIONS = 6


def _layer(inputs: int, outputs: int, gain: float) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def mlp(inputs: int, outputs: int, hidden: int, head_gain: float, init: str = "standard") -> nn.Sequential:
    """Two tanh hidden layers. ``init="legacy"`` reproduces the old gain of 0.01 on every layer."""
    if init not in ("standard", "legacy"):
        raise ValueError(f"unknown init {init!r}")
    body_gain = float(np.sqrt(2)) if init == "standard" else 0.01
    head_gain = head_gain if init == "standard" else 0.01
    return nn.Sequential(
        _layer(inputs, hidden, body_gain),
        nn.Tanh(),
        _layer(hidden, hidden, body_gain),
        nn.Tanh(),
        _layer(hidden, outputs, head_gain),
    )


class ActorCritic(nn.Module):
    """One actor shared by every robot, and one critic that scores the team state for a focal robot."""

    def __init__(self, actor_dim: int, critic_dim: int, hidden: int = 128, init: str = "standard"):
        super().__init__()
        self.actor = mlp(actor_dim, NUM_ACTIONS, hidden, head_gain=0.01, init=init)
        self.critic = mlp(critic_dim, 1, hidden, head_gain=1.0, init=init)

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)


class Rollout:
    """Storage for ``steps`` vector steps of ``envs`` environments with ``robots`` robots each."""

    def __init__(self, steps: int, envs: int, robots: int, actor_dim: int, critic_dim: int):
        shape = (steps, envs, robots)
        self.steps, self.envs, self.robots = shape
        self.obs = np.zeros(shape + (actor_dim,), np.float32)
        self.critic_obs = np.zeros(shape + (critic_dim,), np.float32)
        self.actions = np.zeros(shape, np.int64)
        self.log_probs = np.zeros(shape, np.float32)
        self.values = np.zeros(shape, np.float32)
        self.rewards = np.zeros(shape, np.float32)
        # Value of the state that follows each step: zero after a true termination, the critic's
        # value of the final state after a time-limit truncation, otherwise the next step's value.
        self.next_values = np.zeros(shape, np.float32)
        # True where an episode ended at this step, for either reason. The recursion stops there.
        self.ended = np.zeros((steps, envs), bool)

    def advantages(self, gamma: float, gae_lambda: float) -> Tuple[np.ndarray, np.ndarray]:
        """Generalized advantage estimates and returns, each shaped (time, environment, robot)."""
        advantages = np.zeros_like(self.rewards)
        running = np.zeros((self.envs, self.robots), np.float32)
        for t in reversed(range(self.steps)):
            delta = self.rewards[t] + gamma * self.next_values[t] - self.values[t]
            running = delta + gamma * gae_lambda * (~self.ended[t])[:, None] * running
            advantages[t] = running
        return advantages, advantages + self.values


def joint_normalize(advantages: np.ndarray) -> np.ndarray:
    """Standardize advantages with one mean and one deviation for the whole batch of all robots.

    Normalizing each robot separately would rescale every robot's signal to the same size and
    could cancel the reward split under test.
    """
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    config: PPOConfig,
    entropy_coef: float,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Run the PPO epochs on one rollout. Returns averages over every minibatch of the update."""
    advantages, returns = rollout.advantages(config.gamma, config.gae_lambda)
    normalized = joint_normalize(advantages).reshape(-1)

    flat = lambda array: torch.as_tensor(array.reshape((-1,) + array.shape[3:]))
    obs, critic_obs = flat(rollout.obs), flat(rollout.critic_obs)
    actions, old_log_probs = flat(rollout.actions), flat(rollout.log_probs)
    advantages_t, returns_t = torch.as_tensor(normalized), flat(returns)
    values = rollout.values.reshape(-1)

    size = obs.shape[0]
    batch = max(size // config.minibatches, 1)
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0}
    updates = 0
    for _ in range(config.epochs):
        order = torch.randperm(size, generator=generator)
        for start in range(0, size - batch + 1, batch):
            index = order[start : start + batch]
            distribution = torch.distributions.Categorical(logits=model.logits(obs[index]))
            log_probs = distribution.log_prob(actions[index])
            log_ratio = log_probs - old_log_probs[index]
            ratio = log_ratio.exp()
            advantage = advantages_t[index]

            policy_loss = -torch.min(ratio * advantage, ratio.clamp(1 - config.clip, 1 + config.clip) * advantage).mean()
            value_loss = 0.5 * (model.value(critic_obs[index]) - returns_t[index]).pow(2).mean()
            entropy = distribution.entropy().mean()
            loss = policy_loss - entropy_coef * entropy + config.value_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                totals["policy_loss"] += policy_loss.item()
                totals["value_loss"] += value_loss.item()
                totals["entropy"] += entropy.item()
                totals["approx_kl"] += ((ratio - 1) - log_ratio).mean().item()
                totals["clip_fraction"] += ((ratio - 1).abs() > config.clip).float().mean().item()
            updates += 1

    stats = {name: total / max(updates, 1) for name, total in totals.items()}
    variance = float(np.var(returns))
    stats["explained_variance"] = None if variance == 0 else 1 - float(np.var(returns.reshape(-1) - values)) / variance
    stats["optimizer_steps"] = updates
    stats["samples"] = size
    return stats
