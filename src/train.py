"""PPO training loop for CartPole-v1 (Algorithm 1, Schulman et al. 2017).

At each iteration we:
  1. Collect a fixed-length rollout of `n_steps` transitions from each of
     `n_envs` parallel environments, using the *current* policy
     (theta_old at the start of the iteration).
  2. Compute GAE advantages and returns from the rollout.
  3. Run K epochs of minibatch Adam updates on the clipped surrogate
     objective, re-using the same rollout data (this is what makes PPO
     sample-efficient relative to vanilla policy gradient / TRPO, while
     the clipping keeps each of those K epochs from moving theta so far
     from theta_old that the importance-sampling ratio becomes invalid).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import gymnasium as gym
from gymnasium.vector import AutoresetMode

from src.model import ActorCritic
from src.ppo import PPO, PPOConfig, compute_gae


def make_vector_env(env_id: str, n_envs: int, seed: int = 0) -> gym.vector.VectorEnv:
    def make(rank: int):
        def _thunk():
            env = gym.make(env_id)
            env = gym.wrappers.RecordEpisodeStatistics(env)
            env.reset(seed=seed + rank)
            env.action_space.seed(seed + rank)
            return env
        return _thunk

    # SAME_STEP: when an episode ends, the env resets inside that same `step` call.
    # Gymnasium >= 1.0 defaults to NEXT_STEP, which instead spends the *following* step
    # on the reset: it ignores the action, returns reward 0, and would add one bogus
    # (terminal obs, ignored action) transition per episode to the rollout buffer.
    return gym.vector.SyncVectorEnv(
        [make(i) for i in range(n_envs)], autoreset_mode=AutoresetMode.SAME_STEP
    )


def bootstrap_time_limits(reward, terminated, truncated, final_obs, model: ActorCritic, gamma: float):
    """Add gamma * V(final state) to the last reward of every episode cut off by a time limit.

    CartPole-v1 stops at 500 steps. That is a truncation, not a failure: the pole is still
    up, so the return must bootstrap from V(final state) rather than from 0. Folding the
    bootstrap into the reward lets `compute_gae` treat every episode boundary the same way.
    """
    cut = np.logical_and(truncated, np.logical_not(terminated))
    if not cut.any():
        return reward
    last = torch.as_tensor(np.stack([final_obs[i] for i in np.flatnonzero(cut)]), dtype=torch.float32)
    with torch.no_grad():
        _, values = model.forward(last)
    reward = np.array(reward, dtype=np.float32)
    reward[cut] += gamma * values.numpy()
    return reward


@dataclass
class TrainConfig:
    env_id: str = "CartPole-v1"
    n_envs: int = 8
    n_steps: int = 128          # rollout length per env, per iteration
    total_timesteps: int = 150_000
    seed: int = 0
    ppo: PPOConfig = field(default_factory=PPOConfig)
    log_every: int = 1
    # Linearly decay the Adam learning rate from ppo.learning_rate down to 0
    # over the course of training. This is standard practice in PPO
    # implementations (used in the paper's own Atari experiments) and
    # noticeably reduces late-training instability/policy collapse: as the
    # policy approaches a near-optimal deterministic behaviour, large steps
    # become more likely to overshoot rather than improve it.
    anneal_lr: bool = True
    # Multiply rewards by this before computing advantages (reported returns stay raw).
    # None means 1 - gamma, which maps discounted returns into [0, max reward]. The critic
    # starts near 0 and moves in small steps, so targets of order 1 are quick to fit while
    # unscaled CartPole returns (up to ~100) are not: 30 rollouts in, the unscaled critic
    # still predicts only about half the actual return.
    reward_scale: float | None = None


@dataclass
class TrainResult:
    episode_returns: list[float]       # every completed episode's return
    episode_timesteps: list[int]       # global timestep at which that episode finished
    iteration_mean_returns: list[float]  # mean return of episodes completed within each iteration (NaN-skippable)
    iteration_timesteps: list[int]
    model: ActorCritic
    ppo: PPO


def train(config: TrainConfig | None = None, verbose: bool = True) -> TrainResult:
    cfg = config or TrainConfig()
    # Seed both the global numpy RNG (used by np.random.shuffle in PPO.update's
    # minibatching) and torch, for run-to-run reproducibility given the same seed.
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    envs = make_vector_env(cfg.env_id, cfg.n_envs, seed=cfg.seed)
    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.n

    model = ActorCritic(obs_dim, act_dim)
    ppo = PPO(model, cfg.ppo)

    obs, _ = envs.reset(seed=cfg.seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)

    reward_scale = 1.0 - cfg.ppo.gamma if cfg.reward_scale is None else cfg.reward_scale
    n_iterations = cfg.total_timesteps // (cfg.n_envs * cfg.n_steps)
    global_step = 0

    all_returns: list[float] = []
    all_return_steps: list[int] = []
    iter_mean_returns: list[float] = []
    iter_steps: list[int] = []

    for iteration in range(1, n_iterations + 1):
        if cfg.anneal_lr:
            frac = 1.0 - (iteration - 1) / n_iterations
            ppo.set_learning_rate(frac * cfg.ppo.learning_rate)

        # --- buffers for this rollout ---
        b_obs = np.zeros((cfg.n_steps, cfg.n_envs, obs_dim), dtype=np.float32)
        b_actions = np.zeros((cfg.n_steps, cfg.n_envs), dtype=np.int64)
        b_log_probs = np.zeros((cfg.n_steps, cfg.n_envs), dtype=np.float32)
        b_values = np.zeros((cfg.n_steps, cfg.n_envs), dtype=np.float32)
        b_rewards = np.zeros((cfg.n_steps, cfg.n_envs), dtype=np.float32)
        b_dones = np.zeros((cfg.n_steps, cfg.n_envs), dtype=np.float32)

        iter_returns: list[float] = []

        for t in range(cfg.n_steps):
            with torch.no_grad():
                action, log_prob, value = model.act(obs)
            action_np = action.numpy()

            next_obs, reward, terminated, truncated, infos = envs.step(action_np)
            reward = np.asarray(reward, dtype=np.float32) * reward_scale
            done = np.logical_or(terminated, truncated).astype(np.float32)

            reward = bootstrap_time_limits(
                reward, terminated, truncated, infos.get("final_obs"), model, cfg.ppo.gamma
            )

            b_obs[t] = obs.numpy()
            b_actions[t] = action_np
            b_log_probs[t] = log_prob.numpy()
            b_values[t] = value.numpy()
            b_rewards[t] = reward
            b_dones[t] = done

            # With SAME_STEP autoreset, info from the step that ended an episode is under
            # "final_info" (the top level describes the freshly reset episode).
            if "final_info" in infos:
                finished = infos["final_info"]["_episode"]
                ep_returns = infos["final_info"]["episode"]["r"]
                for env_idx, is_finished in enumerate(finished):
                    if is_finished:
                        r = float(ep_returns[env_idx])
                        all_returns.append(r)
                        all_return_steps.append(global_step + (env_idx + 1))
                        iter_returns.append(r)

            obs = torch.as_tensor(next_obs, dtype=torch.float32)
            global_step += cfg.n_envs

        with torch.no_grad():
            _, last_values = model.forward(obs)
            last_values = last_values.numpy()

        advantages, returns = compute_gae(
            b_rewards, b_values, b_dones, last_values, cfg.ppo.gamma, cfg.ppo.gae_lambda
        )

        # Flatten (T, N, ...) -> (T*N, ...) for the update step.
        flat_obs = torch.as_tensor(b_obs.reshape(-1, obs_dim), dtype=torch.float32)
        flat_actions = torch.as_tensor(b_actions.reshape(-1), dtype=torch.int64)
        flat_log_probs = torch.as_tensor(b_log_probs.reshape(-1), dtype=torch.float32)
        flat_values = torch.as_tensor(b_values.reshape(-1), dtype=torch.float32)
        flat_advantages = torch.as_tensor(advantages.reshape(-1), dtype=torch.float32)
        flat_returns = torch.as_tensor(returns.reshape(-1), dtype=torch.float32)

        stats = ppo.update(
            flat_obs, flat_actions, flat_log_probs, flat_advantages, flat_returns, flat_values
        )

        if iter_returns:
            mean_ret = float(np.mean(iter_returns))
            iter_mean_returns.append(mean_ret)
            iter_steps.append(global_step)

        if verbose and (iteration % cfg.log_every == 0):
            mean_recent = np.mean(all_returns[-20:]) if all_returns else float("nan")
            print(
                f"iter {iteration:4d}/{n_iterations} | step {global_step:7d} | "
                f"mean_return(last20)={mean_recent:6.1f} | policy_loss={stats['policy_loss']:.4f} | "
                f"value_loss={stats['value_loss']:.4f} | entropy={stats['entropy']:.3f} | "
                f"approx_kl={stats['approx_kl']:.4f} | clip_frac={stats['clip_frac']:.2f}"
            )

        # Early stop once solved: CartPole-v1 is considered solved at a
        # 100-episode moving average >= 475 (per the Gymnasium leaderboard
        # convention). We check the last 20 completed episodes for a
        # slightly stricter, faster-to-detect signal.
        if len(all_returns) >= 20 and np.mean(all_returns[-20:]) >= 490:
            if verbose:
                print(f"Solved! mean_return(last20) >= 490 at step {global_step}. Stopping early.")
            break

    envs.close()
    return TrainResult(
        episode_returns=all_returns,
        episode_timesteps=all_return_steps,
        iteration_mean_returns=iter_mean_returns,
        iteration_timesteps=iter_steps,
        model=model,
        ppo=ppo,
    )


def evaluate(model: ActorCritic, env_id: str = "CartPole-v1", n_episodes: int = 10,
             deterministic: bool = True, seed: int = 1000) -> list[float]:
    """Run a handful of episodes with the trained policy and report returns."""
    env = gym.make(env_id)
    returns = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_return = 0.0
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action, _, _ = model.act(obs_t, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(int(action.item()))
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)
    env.close()
    return returns
