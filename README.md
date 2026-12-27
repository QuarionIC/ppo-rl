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
- Three standard stability extras used by most modern PPO implementations on top of what's in
  the paper: linear learning-rate annealing to 0, early-stopping the epoch loop on a
  `target_kl` threshold, and reward scaling so that the critic's targets are of order 1.

## Project layout

```
src/
  model.py   — ActorCritic network (policy + value heads)
  ppo.py     — GAE, PPOConfig, PPO.update (the clipped-objective update rule)
  train.py   — rollout collection loop, train(), evaluate()
scripts/evaluate_seeds.py — multi-seed reliability check
tests/       — GAE against the explicit sum, episode boundaries, time limits, an end-to-end solve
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

CartPole-v1, 8 parallel envs, 128-step rollouts, up to 10 epochs per rollout with `target_kl=0.02`,
learning rate 3e-4 annealed to 0, budget 150k environment steps, early stop once the last 20 training
episodes average 490. Eight seeds, each evaluated greedily on 30 fresh episodes:

| version | seeds reaching 490 in training | mean greedy return | worst seed (greedy) |
|---|---:|---:|---:|
| original | 3 / 8 | 468.6 | 312.8 |
| + correct episode boundaries | 4 / 8 | 466.5 | 262.7 |
| **+ reward scaling (current)** | **8 / 8** | **500.0** | **500.0** |

The current version needs 63k environment steps on average (38k to 92k), about 10 seconds per seed on
one CPU core. An independent check on 12 further seeds (8 to 19) also solved every one. Exact numbers vary
with machine and library versions (these used Gymnasium 1.4.0 and PyTorch 2.16).

```bash
uv run python -m scripts.evaluate_seeds                    # current version
uv run python -m scripts.evaluate_seeds --reward-scale 1   # second row
```

The first row is the code at commit `c1d8dcd`.

### What was wrong

An earlier version of this README claimed PPO "reliably" reached 500, based on one lucky seed.

- **Critic scale (this is what mattered).** Discounted CartPole returns approach 100, and the critic starts
  near 0. After 30 rollouts (31k steps, seeds 0 to 3) it still predicted about half the average return
  (12 against 24) and explained only 3% to 33% of its variance. Scaling rewards by `1 - gamma` puts returns in
  [0, 1]: at the same point the critic is within about 3% of the average return and explains 93% to 97% of
  the variance. Removing the value-loss clipping instead does not fix it.
- **Autoreset.** Gymnasium >= 1.0 spends the step after each episode on the reset, ignoring the action and
  returning reward 0. Those bogus transitions went into the rollout buffer.
- **Time limits.** Reaching step 500 was treated as failure (value 0) instead of bootstrapping from the
  critic's value of the final state.

The last two are correctness fixes. On their own, with unscaled rewards, they made no measurable difference.

## Tests

```bash
uv run --with pytest python -m pytest
```
