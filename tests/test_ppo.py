import numpy as np
import pytest
import torch

from src.model import ActorCritic
from src.ppo import compute_gae
from src.train import TrainConfig, bootstrap_time_limits, evaluate, make_vector_env, train


def test_gae_matches_the_explicit_sum():
    rng = np.random.default_rng(0)
    T, N, gamma, lam = 12, 3, 0.97, 0.9
    r, v = rng.normal(size=(T, N)), rng.normal(size=(T, N))
    d = (rng.random((T, N)) < 0.2).astype(float)
    last = rng.normal(size=N)
    adv, ret = compute_gae(r, v, d, last, gamma, lam)
    nxt = np.vstack([v[1:], last])
    delta = r + gamma * nxt * (1 - d) - v
    for n in range(N):
        for t in range(T):
            total, weight = 0.0, 1.0
            for k in range(t, T):
                total += weight * delta[k, n]
                if d[k, n]:
                    break
                weight *= gamma * lam
            assert adv[t, n] == pytest.approx(total, abs=1e-5)
    assert np.allclose(ret, adv + v, atol=1e-6)


def test_no_reset_transitions_in_the_rollout():
    """Every env step must be a real one: with NEXT_STEP autoreset, reward is 0 after a done."""
    envs = make_vector_env("CartPole-v1", 4, seed=0)
    envs.reset(seed=0)
    episodes = 0
    for _ in range(300):
        _, reward, term, trunc, infos = envs.step(np.ones(4, dtype=int))
        assert (reward == 1.0).all()
        episodes += int((term | trunc).sum())
        if (term | trunc).any():
            assert infos["final_info"]["_episode"].tolist() == (term | trunc).tolist()
    assert episodes > 50


def test_time_limit_exposes_the_final_observation():
    """An always-upright policy is truncated at 500 and must provide final_obs to bootstrap from."""
    envs = make_vector_env("CartPole-v1", 1, seed=0)
    obs, _ = envs.reset(seed=0)
    for t in range(500):
        x, xd, th, thd = obs[0]
        obs, _, term, trunc, infos = envs.step(np.array([int(th + 0.5 * thd + 0.01 * x + 0.05 * xd > 0)]))
        if term[0] or trunc[0]:
            break
    assert t == 499 and trunc[0] and not term[0]
    assert np.abs(infos["final_obs"][0]).max() > 0
    assert infos["final_info"]["episode"]["r"][0] == 500


def test_only_time_limits_are_bootstrapped():
    torch.manual_seed(0)
    model = ActorCritic(4, 2)
    final = np.random.default_rng(0).normal(size=(4, 4)).astype(np.float32)
    final_obs = np.array([None, final[1], final[2], final[3]], dtype=object)
    #                      running  fell    cut off  fell exactly at the limit
    terminated = np.array([False, True, False, True])
    truncated = np.array([False, False, True, True])
    reward = np.full(4, 0.01, dtype=np.float32)
    out = bootstrap_time_limits(reward, terminated, truncated, final_obs, model, gamma=0.99)
    value = model.forward(torch.as_tensor(final[2:3]))[1].item()
    assert out == pytest.approx([0.01, 0.01, 0.01 + 0.99 * value, 0.01], abs=1e-6)
    assert reward == pytest.approx([0.01] * 4)  # the input is not modified


def test_solves_cartpole():
    torch.set_num_threads(1)
    result = train(TrainConfig(seed=3), verbose=False)
    assert np.mean(evaluate(result.model, n_episodes=10)) >= 475
