"""Core PPO machinery: GAE, the clipped surrogate objective, and the update step.

References
----------
- PPO paper: Schulman et al., 2017, "Proximal Policy Optimization Algorithms"
  https://arxiv.org/abs/1707.06347
  - Clipped surrogate objective: Equation 7.
  - Combined loss (policy + value + entropy): Equation 9.
  - Algorithm 1 (PPO with fixed-length trajectory segments, multiple actors).
- GAE paper (companion, assumed by PPO): Schulman et al., 2016,
  "High-Dimensional Continuous Control Using Generalized Advantage Estimation"
  https://arxiv.org/abs/1506.02438
  - GAE(gamma, lambda): Equation 11 / Equation 16 recursive form.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.model import ActorCritic


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation.

    Shapes: rewards, values, dones are (T, N) for T rollout steps and N
    parallel envs. `last_values` is (N,), the critic's estimate of the
    state *after* the final collected step (i.e. V(s_{T})), used to
    bootstrap the final advantage.

    Implements the recursive form from the GAE paper:
        delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
        A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}

    which telescopes into the exponentially-weighted sum of k-step
    TD-residuals A_t = sum_{l=0}^{T-t-1} (gamma*lambda)^l * delta_{t+l}
    (Eq. 11 in Schulman et al. 2016). `gae_lambda=1` recovers the
    (high-variance) Monte-Carlo advantage; `gae_lambda=0` recovers the
    (high-bias) one-step TD advantage A_t = delta_t.

    Returns:
        advantages: (T, N) array of GAE advantage estimates.
        returns: (T, N) array of value-function regression targets,
            returns = advantages + values (i.e. the standard "lambda-return").
    """
    T, N = rewards.shape
    advantages = np.zeros((T, N), dtype=np.float32)
    last_gae = np.zeros(N, dtype=np.float32)

    for t in reversed(range(T)):
        if t == T - 1:
            next_value = last_values
        else:
            next_value = values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        last_gae = delta + gamma * gae_lambda * not_done * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    n_epochs: int = 10
    n_minibatches: int = 4
    learning_rate: float = 3e-4
    normalize_advantages: bool = True
    clip_value_loss: bool = True
    # Stop taking further minibatch-epoch passes over a rollout early if the
    # approximate KL divergence between pi_theta and pi_theta_old exceeds this
    # threshold. This is a standard extra safety valve on top of the ratio
    # clipping (used e.g. in OpenAI Baselines / SB3's `target_kl`): clipping
    # bounds the *objective*'s sensitivity to an individual sample's ratio,
    # but with many epochs over the same batch the *aggregate* policy update
    # can still drift further than intended. Set to None to disable.
    target_kl: float | None = 0.02


class PPO:
    """Implements the PPO-Clip update rule (Algorithm 1 in Schulman et al. 2017)."""

    def __init__(self, model: ActorCritic, config: PPOConfig):
        self.model = model
        self.cfg = config
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
    ) -> dict:
        """Runs K epochs of minibatch Adam updates over one rollout batch.

        obs:            (B, obs_dim)
        actions:         (B,)
        old_log_probs:   (B,)  -- log pi_theta_old(a_t | s_t), fixed for this batch
        advantages:      (B,)  -- GAE estimates, computed with theta_old's value fn
        returns:         (B,)  -- GAE returns, the value-function regression target
        old_values:      (B,)  -- V_theta_old(s_t), used for the (optional) clipped value loss

        Returns a dict of diagnostics averaged over all minibatch updates,
        including the mean KL divergence and clip fraction (useful sanity
        checks: KL should stay small and the clip fraction moderate if the
        step size is well behaved).
        """
        cfg = self.cfg
        batch_size = obs.shape[0]
        minibatch_size = batch_size // cfg.n_minibatches
        indices = np.arange(batch_size)

        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}

        for epoch in range(cfg.n_epochs):
            np.random.shuffle(indices)
            epoch_kls = []
            for start in range(0, batch_size, minibatch_size):
                mb_idx = indices[start:start + minibatch_size]
                mb_idx_t = torch.as_tensor(mb_idx, dtype=torch.long)

                mb_obs = obs[mb_idx_t]
                mb_actions = actions[mb_idx_t]
                mb_old_log_probs = old_log_probs[mb_idx_t]
                mb_advantages = advantages[mb_idx_t]
                mb_returns = returns[mb_idx_t]
                mb_old_values = old_values[mb_idx_t]

                if cfg.normalize_advantages:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                new_log_probs, entropy, new_values = self.model.evaluate_actions(mb_obs, mb_actions)

                # --- Clipped surrogate objective, Eq. 7 in the PPO paper ---
                # r_t(theta) = pi_theta(a_t|s_t) / pi_theta_old(a_t|s_t), computed
                # in log-space for numerical stability: exp(new_log_prob - old_log_prob).
                log_ratio = new_log_probs - mb_old_log_probs
                ratio = torch.exp(log_ratio)

                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * mb_advantages
                # L^CLIP is a maximization objective in the paper; we minimize its
                # negative. The min() in Eq. 7 becomes a max() here after negation.
                policy_loss = -torch.min(surr1, surr2).mean()

                # --- Value function loss (squared-error, optionally clipped like
                # the original OpenAI baselines PPO implementation to keep the
                # value function from moving too far in one update, mirroring
                # the policy clipping) ---
                if cfg.clip_value_loss:
                    v_clipped = mb_old_values + torch.clamp(
                        new_values - mb_old_values, -cfg.clip_coef, cfg.clip_coef
                    )
                    v_loss_unclipped = (new_values - mb_returns) ** 2
                    v_loss_clipped = (v_clipped - mb_returns) ** 2
                    value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    value_loss = 0.5 * ((new_values - mb_returns) ** 2).mean()

                entropy_bonus = entropy.mean()

                # --- Combined loss, Eq. 9: L^CLIP+VF+S = L^CLIP - c1*L^VF + c2*S ---
                # (we minimize -L^CLIP + c1*L^VF - c2*S, the negation of Eq. 9)
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_bonus

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()  # low-variance KL estimator
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()

                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy_bonus.item())
                stats["approx_kl"].append(approx_kl)
                stats["clip_frac"].append(clip_frac)
                epoch_kls.append(approx_kl)

            if cfg.target_kl is not None and float(np.mean(epoch_kls)) > cfg.target_kl:
                # The policy has already moved further from theta_old than we're
                # comfortable with for this rollout; stop taking further epochs
                # over this (now somewhat stale) batch of data.
                break

        return {k: float(np.mean(v)) for k, v in stats.items()}

    def set_learning_rate(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr
