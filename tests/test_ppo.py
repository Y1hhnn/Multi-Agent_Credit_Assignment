"""Advantage estimation, network initialization and the PPO update."""

import math

import numpy as np
import pytest
import torch

from warehouse.ppo import NUM_ACTIONS, ActorCritic, PPOConfig, Rollout, joint_normalize, ppo_update


def empty(steps, envs, robots=1):
    return Rollout(steps, envs, robots, actor_dim=4, critic_dim=6)


# ---------------------------------------------------------------------- GAE


def test_two_environments_keep_their_own_returns():
    """Final rewards of 10 and 100, zero values, no discounting: every step returns 10 or 100."""
    rollout = empty(steps=5, envs=2)
    rollout.rewards[4, 0, 0], rollout.rewards[4, 1, 0] = 10.0, 100.0
    rollout.ended[4] = True

    advantages, returns = rollout.advantages(gamma=1.0, gae_lambda=1.0)
    assert returns[:, 0, 0].tolist() == [10.0] * 5
    assert returns[:, 1, 0].tolist() == [100.0] * 5
    assert np.array_equal(advantages, returns)  # the values are zero


def test_a_time_limit_bootstraps_from_the_final_state_value():
    rollout = empty(steps=4, envs=1)
    rollout.ended[1, 0] = True  # the episode is cut off after step 1 ...
    rollout.next_values[1, 0, 0] = 5.0  # ... in a state the critic values at 5
    rollout.rewards[3, 0, 0] = 50.0  # the next episode pays later
    rollout.ended[3, 0] = True

    _, returns = rollout.advantages(gamma=0.9, gae_lambda=1.0)
    assert returns[:, 0, 0] == pytest.approx([0.9 * 0.9 * 5.0, 0.9 * 5.0, 0.9 * 50.0, 50.0])


def test_a_true_termination_has_zero_value_and_stops_the_recursion():
    rollout = empty(steps=3, envs=1)
    rollout.rewards[0, 0, 0] = 1.0
    rollout.ended[0, 0] = True  # terminated: next_values stays zero
    rollout.values[1:, 0, 0] = 7.0  # the next episode looks valuable
    rollout.next_values[1, 0, 0] = 7.0
    rollout.next_values[2, 0, 0] = 7.0

    advantages, returns = rollout.advantages(gamma=0.99, gae_lambda=0.95)
    assert returns[0, 0, 0] == pytest.approx(1.0)
    assert advantages[0, 0, 0] == pytest.approx(1.0)


def test_each_robot_keeps_its_own_reward():
    rollout = empty(steps=2, envs=1, robots=3)
    rollout.rewards[1, 0] = [4.0, 2.0, 0.0]
    rollout.ended[1, 0] = True

    _, returns = rollout.advantages(gamma=1.0, gae_lambda=1.0)
    assert returns[:, 0].tolist() == [[4.0, 2.0, 0.0], [4.0, 2.0, 0.0]]


def reference_gae(rewards, values, next_values, ended, gamma, lam):
    """Advantages computed one episode segment at a time, straight from the definition."""
    steps = len(rewards)
    advantages = np.zeros(steps)
    start = 0
    while start < steps:
        stop = start
        while stop < steps - 1 and not ended[stop]:
            stop += 1
        deltas = [rewards[t] + gamma * next_values[t] - values[t] for t in range(start, stop + 1)]
        for t in range(start, stop + 1):
            advantages[t] = sum((gamma * lam) ** (k - t) * deltas[k - start] for k in range(t, stop + 1))
        start = stop + 1
    return advantages


def test_gae_matches_a_direct_computation_on_random_rollouts():
    rng = np.random.default_rng(0)
    for _ in range(20):
        steps, envs, robots = 40, 3, 2
        rollout = empty(steps, envs, robots)
        rollout.rewards[:] = rng.normal(size=(steps, envs, robots))
        rollout.values[:] = rng.normal(size=(steps, envs, robots))
        rollout.ended[:] = rng.random((steps, envs)) < 0.15
        terminated = rng.random((steps, envs)) < 0.5
        for t in range(steps):
            for n in range(envs):
                if rollout.ended[t, n]:  # zero after termination, a bootstrap value after truncation
                    rollout.next_values[t, n] = 0.0 if terminated[t, n] else rng.normal(size=robots)
                elif t + 1 < steps:
                    rollout.next_values[t, n] = rollout.values[t + 1, n]
                else:
                    rollout.next_values[t, n] = rng.normal(size=robots)

        gamma, lam = 0.97, 0.9
        advantages, returns = rollout.advantages(gamma, lam)
        for n in range(envs):
            for robot in range(robots):
                expected = reference_gae(
                    rollout.rewards[:, n, robot],
                    rollout.values[:, n, robot],
                    rollout.next_values[:, n, robot],
                    rollout.ended[:, n],
                    gamma,
                    lam,
                )
                assert advantages[:, n, robot] == pytest.approx(expected, abs=1e-4)
        assert returns == pytest.approx(advantages + rollout.values, abs=1e-5)


def test_normalization_uses_one_scale_for_all_robots():
    advantages = np.zeros((10, 2, 2), np.float32)
    advantages[..., 0], advantages[..., 1] = 1.0, 3.0  # robot 1 always earns the larger advantage

    normalized = joint_normalize(advantages)
    assert normalized[..., 0] == pytest.approx(-1.0, abs=1e-5)
    assert normalized[..., 1] == pytest.approx(1.0, abs=1e-5)  # the difference between robots survives
    assert normalized.mean() == pytest.approx(0.0, abs=1e-6)


# ----------------------------------------------------------- initialization


def test_standard_initialization_uses_the_planned_gains():
    torch.manual_seed(0)
    model = ActorCritic(actor_dim=113, critic_dim=183)

    def gains(layer):  # every singular value of an orthogonal layer equals its gain
        values = torch.linalg.svdvals(layer.weight.detach())
        return values.min().item(), values.max().item()

    for layer, gain in [
        (model.actor[0], math.sqrt(2)),
        (model.actor[2], math.sqrt(2)),
        (model.actor[4], 0.01),
        (model.critic[0], math.sqrt(2)),
        (model.critic[2], math.sqrt(2)),
        (model.critic[4], 1.0),
    ]:
        assert gains(layer) == pytest.approx((gain, gain), rel=1e-4)
    assert all(layer.bias.abs().max() == 0 for layer in (*model.actor, *model.critic) if hasattr(layer, "bias"))


def test_the_initial_policy_is_near_uniform_but_reads_its_input():
    torch.manual_seed(0)
    obs, critic_obs = torch.rand(64, 113), torch.rand(64, 183)

    standard = ActorCritic(113, 183)
    probabilities = torch.softmax(standard.logits(obs), -1)
    assert (probabilities - 1 / NUM_ACTIONS).abs().max() < 0.01
    assert (probabilities.max(0).values - probabilities.min(0).values).max() > 1e-4
    assert standard.value(critic_obs).std() > 0.1

    # The legacy gain of 0.01 on every layer makes the policy and the value ignore the input.
    legacy = ActorCritic(113, 183, init="legacy")
    probabilities = torch.softmax(legacy.logits(obs), -1)
    assert (probabilities.max(0).values - probabilities.min(0).values).max() < 1e-6
    assert legacy.value(critic_obs).std() < 1e-5


def test_initial_gradients_reach_the_first_layer():
    torch.manual_seed(0)
    obs, critic_obs = torch.rand(64, 113), torch.rand(64, 183)

    def first_layer_gradients(init):
        model = ActorCritic(113, 183, init=init)
        actions = torch.randint(0, NUM_ACTIONS, (64,))
        log_prob = torch.distributions.Categorical(logits=model.logits(obs)).log_prob(actions)
        (-(log_prob * torch.randn(64)).mean() + model.value(critic_obs).pow(2).mean()).backward()
        return model.actor[0].weight.grad.norm().item(), model.critic[0].weight.grad.norm().item()

    standard, legacy = first_layer_gradients("standard"), first_layer_gradients("legacy")
    assert standard[0] > 10 * legacy[0] and standard[1] > 10 * legacy[1]


# ------------------------------------------------------------------- update


def filled_rollout(seed=0, steps=16, envs=4, robots=2, actor_dim=10, critic_dim=14):
    rng = np.random.default_rng(seed)
    rollout = Rollout(steps, envs, robots, actor_dim, critic_dim)
    rollout.obs[:] = rng.random(rollout.obs.shape)
    rollout.critic_obs[:] = rng.random(rollout.critic_obs.shape)
    rollout.actions[:] = rng.integers(0, NUM_ACTIONS, rollout.actions.shape)
    rollout.log_probs[:] = math.log(1 / NUM_ACTIONS)
    rollout.rewards[:] = rng.random(rollout.rewards.shape)
    rollout.ended[-1] = True
    return rollout


def test_an_update_takes_the_expected_number_of_optimizer_steps():
    torch.manual_seed(0)
    model = ActorCritic(10, 14)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    config = PPOConfig(epochs=3, minibatches=4)

    stats = ppo_update(model, optimizer, filled_rollout(), config, 0.01, torch.Generator().manual_seed(0))

    assert stats["optimizer_steps"] == 12
    assert stats["samples"] == 16 * 4 * 2  # steps x environments x robots
    assert all(not torch.equal(old, new) for old, new in zip(before, model.parameters()))
    for name in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "explained_variance"):
        assert math.isfinite(stats[name])
    assert stats["entropy"] == pytest.approx(math.log(NUM_ACTIONS), abs=0.01)  # still close to uniform


def test_an_update_is_reproducible():
    def run():
        torch.manual_seed(1)
        model = ActorCritic(10, 14)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        stats = ppo_update(model, optimizer, filled_rollout(), PPOConfig(), 0.01, torch.Generator().manual_seed(5))
        return stats, [parameter.detach().clone() for parameter in model.parameters()]

    (stats_1, weights_1), (stats_2, weights_2) = run(), run()
    assert stats_1 == stats_2
    assert all(torch.equal(a, b) for a, b in zip(weights_1, weights_2))
