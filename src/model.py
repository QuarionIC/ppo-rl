"""Actor-critic network for PPO.

Design choice: we use two *separate* MLP trunks (one for the policy/actor,
one for the value function/critic) rather than a single shared trunk with
two heads. For a problem as small as CartPole this barely matters, but
separate networks avoid the well-known issue where the policy and value
losses fight over shared parameters (the "gradient interference" between
actor and critic objectives that the PPO paper sidesteps by using a joint
loss with a coefficient `c1`, see Section 5 / Equation 9). Keeping them
separate makes it trivial to change the value loss coefficient or even use
different learning rates without worrying about coupling.

The policy outputs the logits of a categorical distribution over the
discrete CartPole action space (push left / push right). The critic
outputs a single scalar state-value estimate V(s).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical


def _mlp(sizes: list[int], activation: type[nn.Module] = nn.Tanh) -> nn.Sequential:
    """Small helper to build an MLP with `activation` between hidden layers."""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate-trunk actor-critic for discrete action spaces.

    Attributes:
        actor: MLP mapping observation -> action logits.
        critic: MLP mapping observation -> scalar value estimate.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: tuple[int, ...] = (64, 64)):
        super().__init__()
        sizes = [obs_dim, *hidden_sizes]
        self.actor = _mlp([*sizes, act_dim])
        self.critic = _mlp([*sizes, 1])

        # Standard PPO initialization: small final-layer weights for the
        # policy head (near-uniform initial action distribution) and
        # orthogonal init elsewhere, as used in the original OpenAI
        # baselines PPO implementation.
        for module in (self.actor, self.critic):
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=1.4142135623730951)  # sqrt(2)
                    nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        """Returns the action distribution and the value estimate for `obs`."""
        logits = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        return Categorical(logits=logits), value

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        """Sample (or greedily pick) an action; return action, log-prob, value.

        Used during rollout collection (stochastic) and during evaluation
        (deterministic=True picks the argmax action).
        """
        dist, value = self.forward(obs)
        if deterministic:
            action = dist.probs.argmax(dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        """Recompute log-probs, entropy, and values for given (obs, action) pairs.

        Used during the PPO update: we need log pi_theta(a|s) for the
        *current* parameters theta, to compare against the log-prob stored
        at rollout time (log pi_theta_old(a|s)) for the ratio in the
        clipped objective.
        """
        dist, value = self.forward(obs)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value
