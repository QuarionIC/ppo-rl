"""Train on several seeds and report how reliably PPO solves CartPole-v1.

One seed is not evidence in RL: run with `uv run python -m scripts.evaluate_seeds`.
"""
import argparse

import numpy as np
import torch

from src.train import TrainConfig, evaluate, train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=30, help="greedy evaluation episodes per seed")
    ap.add_argument("--reward-scale", type=float, default=None, help="default: 1 - gamma")
    a = ap.parse_args()
    torch.set_num_threads(1)  # faster than multi-threading at this model size
    rows = []
    for seed in range(a.seeds):
        r = train(TrainConfig(seed=seed, reward_scale=a.reward_scale), verbose=False)
        ev = evaluate(r.model, n_episodes=a.episodes, seed=5000)
        rows.append((np.mean(r.episode_returns[-20:]), r.iteration_timesteps[-1], np.mean(ev), min(ev)))
        print("seed %d | train return (last 20) %5.1f | env steps %6d | eval mean %5.1f | eval min %3.0f"
              % (seed, *rows[-1]), flush=True)
    t = np.array(rows)
    print(f"\nreached 490 in training: {(t[:, 0] >= 490).sum()}/{len(t)} seeds | "
          f"mean eval {t[:, 2].mean():.1f} | worst eval episode {t[:, 3].min():.0f}")
