"""
Train PPO over several seeds and evaluate each policy against a random-action baseline.

Evaluation episodes use reset seeds from 100000 up, which training never passes to the
environment. Small grids have few distinct layouts, so this is not a test of
generalisation to unseen layouts.

Usage (CPU):
    python project-b-game-agent/src/benchmark_ppo.py --env MiniGrid-Empty-5x5-v0 \
        --total_timesteps 51200 --seeds 0 1 2
"""

import argparse
import json
import tempfile
from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401  (registers MiniGrid envs)
import numpy as np
import torch
from train_ppo import train

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
EVAL_SEED = 100_000


def evaluate_policy(env_id: str, act: Callable[[np.ndarray], int], episodes: int) -> dict:
    """Run `episodes` episodes. An episode succeeds when the goal pays a positive reward."""
    env = minigrid.wrappers.ImgObsWrapper(gym.make(env_id))
    returns, lengths = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED + episode)
        total, steps, done = 0.0, 0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(act(obs))
            total += float(reward)
            steps += 1
            done = terminated or truncated
        returns.append(total)
        lengths.append(steps)
    env.close()
    return {
        "success_rate": round(float(np.mean([r > 0 for r in returns])), 4),
        "mean_return": round(float(np.mean(returns)), 4),
        "mean_length": round(float(np.mean(lengths)), 1),
    }


def random_policy(n_actions: int, seed: int) -> Callable:
    rng = np.random.default_rng(seed)
    return lambda _obs: int(rng.integers(n_actions))


def model_policy(model, greedy: bool) -> Callable:
    def act(obs: np.ndarray) -> int:
        with torch.no_grad():
            dist, _ = model(torch.from_numpy(obs).float().unsqueeze(0))
        return int(dist.logits.argmax() if greedy else dist.sample())

    return act


def summarise(runs: list[dict]) -> dict:
    return {
        key: {
            "mean": round(float(np.mean([r[key] for r in runs])), 4),
            "std": round(float(np.std([r[key] for r in runs])), 4),
        }
        for key in runs[0]
    }


def main(args):
    env = gym.make(args.env)
    n_actions = env.action_space.n
    env.close()
    result = {
        "env": args.env,
        "total_timesteps": args.total_timesteps,
        "seeds": args.seeds,
        "eval_episodes": args.episodes,
        "torch": torch.__version__,
        "device": "cpu",
        "random": evaluate_policy(args.env, random_policy(n_actions, 0), args.episodes),
    }
    sampled, greedy = [], []
    for seed in args.seeds:
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            model = train(argparse.Namespace(
                env=args.env, total_timesteps=args.total_timesteps, n_envs=8, n_steps=128,
                lr=2.5e-4, ent_coef=0.01, seed=seed, log_interval=10, save_interval=10_000,
                checkpoint_dir=checkpoint_dir,
            ))
        torch.manual_seed(seed)
        sampled.append(evaluate_policy(args.env, model_policy(model, greedy=False), args.episodes))
        greedy.append(evaluate_policy(args.env, model_policy(model, greedy=True), args.episodes))
    result["ppo_sampled"] = {"per_seed": sampled, "summary": summarise(sampled)}
    result["ppo_greedy"] = {"per_seed": greedy, "summary": summarise(greedy)}

    out = Path(args.output or RESULTS_DIR / f"{args.env}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="MiniGrid-Empty-5x5-v0")
    parser.add_argument("--total_timesteps", type=int, default=51_200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--output", default=None)
    main(parser.parse_args())
