# PPO — Proximal Policy Optimization, from scratch

A from-scratch PyTorch implementation of **"Proximal Policy Optimization Algorithms"**
(Schulman, Wolski, Dhariwal, Radford, Klimov; OpenAI, 2017).
Paper: [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)

Trained on `CartPole-v1` from [Gymnasium](https://gymnasium.farama.org/). CPU-only — no GPU
required, and none used.

## Core idea

PPO is a policy-gradient method in the lineage of
[TRPO](https://arxiv.org/abs/1502.05477) (Trust Region Policy Optimization). Both methods start
from the same problem: naively maximizing the importance-sampled surrogate objective
$\hat{\mathbb{E}}_t[r_t(\theta)\hat{A}_t]$, where $r_t(\theta) = \pi_\theta(a_t|s_t) /
\pi_{\theta_{old}}(a_t|s_t)$, with unconstrained gradient steps tends to produce destructively
large policy updates once $r_t(\theta)$ drifts far from 1.

- **TRPO** enforces a hard KL-divergence trust region ($D_{KL}(\pi_{\theta_{old}},
  \pi_\theta) \le \delta$) via conjugate-gradient descent on a quadratic KL approximation plus a
  line search — effective, but complex and expensive per update.
- **PPO** replaces the hard constraint with a much simpler *clipped* surrogate objective
  (Equation 7 of the paper):

$$
L^{CLIP}(\theta) = \hat{\mathbb{E}}_t\!\left[\min\!\big(r_t(\theta)\hat{A}_t,\;\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\big)\right]
$$

Clipping removes the incentive to keep pushing $\pi_\theta$ away from $\pi_{\theta_{old}}$ once
the probability ratio leaves $[1-\epsilon, 1+\epsilon]$, without an explicit KL constraint or
second-order optimization — so PPO can be optimized with plain minibatch SGD/Adam, run for
multiple epochs over the same batch of rollout data, and scales to problems where TRPO's
per-step machinery is awkward (e.g. shared actor/critic parameters, recurrent policies).

See `main.ipynb` for the full derivation, tied to the paper's equations, plus the
Generalized Advantage Estimation (GAE) background from the companion paper (Schulman et al.,
2016, [arXiv:1506.02438](https://arxiv.org/abs/1506.02438)) that the PPO paper's experiments
assume.

## What's implemented

Everything below is implemented from scratch in `src/` (no `stable-baselines3`, no copied
reference implementation):

- **Actor-critic network** (`src/model.py`) — two small separate MLP trunks (64-64, `tanh`),
  one for the policy (categorical distribution over discrete actions) and one for the state
  value function, with PPO-standard orthogonal initialization.
- **Generalized Advantage Estimation** (`src/ppo.py::compute_gae`) — the $\gamma,\lambda$
  recursive advantage estimator from Schulman et al. 2016.
- **The clipped surrogate objective $L^{CLIP}$** (Eq. 7) and the combined loss
  $L^{CLIP+VF+S}$ (Eq. 9: clipped policy loss, value-function MSE loss, entropy bonus)
  (`src/ppo.py::PPO.update`).
- **The PPO training loop** (Algorithm 1) — fixed-length rollouts across multiple parallel
  environments, GAE, K epochs of minibatch Adam updates per rollout (`src/train.py::train`).
- Two standard stability extras used by most modern PPO implementations on top of what's in
  the paper: linear learning-rate annealing to 0, and early-stopping the epoch loop on a
  `target_kl` threshold.

## Project layout

```
src/
  model.py   — ActorCritic network (policy + value heads)
  ppo.py     — GAE, PPOConfig, PPO.update (the clipped-objective update rule)
  train.py   — rollout collection loop, train(), evaluate()
main.ipynb   — imports src/, explains the math, runs training, plots the learning
               curve, runs a qualitative post-training evaluation
```

## Setup

Requires [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

This installs PyTorch (CPU build, via the `pytorch-cpu` index pinned in `pyproject.toml`),
NumPy, Matplotlib, Gymnasium, and Jupyter/ipykernel into a project-local `.venv`.

## Run

```bash
# Re-run the notebook end-to-end and save outputs in place:
uv run jupyter execute --inplace main.ipynb

# ...or open it interactively:
uv run jupyter notebook main.ipynb

# ...or just train from the command line:
uv run python -c "from src.train import train; train()"
```

## Result

Training on `CartPole-v1` (8 parallel envs, 128-step rollouts, batch size 1024, up to 10
epochs/minibatch updates per rollout with `target_kl=0.02` early stopping, learning rate 3e-4
annealed to 0): the policy goes from a random-policy baseline return of ~20 to reliably hitting
the environment's maximum return of 500, both in the training rollouts (20-episode rolling mean
crosses the Gymnasium "solved" threshold of 475 and keeps climbing to ~497) and in fully
deterministic (argmax) post-training evaluation (10/10 episodes at exactly 500.0). This takes
on the order of $10^5$ environment steps and roughly 1-2 minutes on CPU. See `main.ipynb` for
the executed run, learning curve, and evaluation numbers.
