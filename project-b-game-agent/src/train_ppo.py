"""
PPO Training on MiniGrid environments.

Trains an RL agent to navigate grid worlds and follow instructions.
Runs on CPU (RL is CPU-bound) — works perfectly on Mac Mini M4 Pro.

Usage:
    # Basic navigation
    python train_ppo.py --env MiniGrid-Empty-8x8-v0 --total_timesteps 500000

    # Door & key puzzle
    python train_ppo.py --env MiniGrid-DoorKey-6x6-v0 --total_timesteps 1000000

    # Multi-room navigation
    python train_ppo.py --env MiniGrid-MultiRoom-N4-S5-v0 --total_timesteps 2000000

    # Quick test (2 min)
    python train_ppo.py --env MiniGrid-Empty-5x5-v0 --total_timesteps 50000 --n_envs 4
"""

import argparse
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401 — registers MiniGrid envs
import numpy as np
import torch
import torch.nn.functional as F
from ppo_agent import ActorCritic, PPOConfig, RolloutBuffer


def make_env(env_id: str, seed: int):
    """Create a MiniGrid environment with proper wrappers."""

    def _init():
        env = gym.make(env_id, render_mode=None)
        env = minigrid.wrappers.ImgObsWrapper(env)  # Return image obs instead of dict
        env.reset(seed=seed)
        return env

    return _init


def train(args):
    config = PPOConfig(
        n_envs=args.n_envs,
        n_steps=args.n_steps,
        total_timesteps=args.total_timesteps,
        lr=args.lr,
        ent_coef=args.ent_coef,
    )

    device = "cpu"  # RL training is CPU-bound
    # --seed covers weights, action sampling, minibatch order and environment resets.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Environment: {args.env}")

    # Create vectorized environments
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env, seed=args.seed + i) for i in range(config.n_envs)],
        # The default (next-step) autoreset ignores the action on the step after an episode
        # ends, which would put a meaningless transition into the rollout buffer.
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )

    obs_shape = envs.single_observation_space.shape  # (7, 7, 3) for partial obs
    n_actions = envs.single_action_space.n
    print(f"Obs shape: {obs_shape} | Actions: {n_actions}")

    # Model
    model = ActorCritic(obs_shape, n_actions, use_language=False).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, eps=1e-5)

    # Rollout buffer
    buffer = RolloutBuffer(config.n_steps, config.n_envs, obs_shape, device)

    # Training
    n_updates = config.total_timesteps // (config.n_steps * config.n_envs)
    print(f"\nTraining: {config.total_timesteps:,} timesteps = {n_updates} updates")
    print(f"Rollout: {config.n_steps} steps x {config.n_envs} envs = {config.n_steps * config.n_envs} steps/rollout")
    print("-" * 60)

    obs, _ = envs.reset(seed=args.seed)
    obs = torch.from_numpy(obs).float().to(device)

    ep_returns = deque(maxlen=100)
    ep_lengths = deque(maxlen=100)
    current_returns = np.zeros(config.n_envs)
    current_lengths = np.zeros(config.n_envs)
    global_step = 0
    t0 = time.time()

    for update in range(1, n_updates + 1):
        # Learning rate annealing
        if config.anneal_lr:
            frac = 1.0 - (update - 1) / n_updates
            lr = config.lr * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # Collect rollout
        buffer.reset()
        for _ in range(config.n_steps):
            global_step += config.n_envs

            with torch.no_grad():
                action, log_prob, _, value = model.get_action_and_value(obs)

            # Step environment
            next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)

            # Track episode stats
            current_returns += reward
            current_lengths += 1
            for i, d in enumerate(done):
                if d:
                    ep_returns.append(current_returns[i])
                    ep_lengths.append(current_lengths[i])
                    current_returns[i] = 0
                    current_lengths[i] = 0

            buffer.add(
                obs=obs,
                action=action,
                log_prob=log_prob,
                reward=torch.from_numpy(reward).float().to(device),
                done=torch.from_numpy(done.astype(float)).float().to(device),
                value=value,
            )

            obs = torch.from_numpy(next_obs).float().to(device)

        # Compute GAE
        with torch.no_grad():
            _, last_value = model(obs)
        buffer.compute_gae(last_value, config.gamma, config.gae_lambda)

        # PPO update
        total_loss = 0
        total_pg_loss = 0
        total_vf_loss = 0
        total_entropy = 0
        n_batches = 0

        for _ in range(config.n_epochs):
            for batch in buffer.get_batches(config.batch_size):
                _, new_log_prob, entropy, new_value = model.get_action_and_value(
                    batch["obs"], action=batch["actions"]
                )

                # Normalize advantages
                adv = batch["advantages"]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                # Policy loss (clipped surrogate)
                ratio = torch.exp(new_log_prob - batch["old_log_probs"])
                pg_loss1 = -adv * ratio
                pg_loss2 = -adv * torch.clamp(ratio, 1 - config.clip_eps, 1 + config.clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                vf_loss = F.mse_loss(new_value, batch["returns"])

                # Entropy bonus
                ent_loss = entropy.mean()

                # Total loss
                loss = pg_loss + config.vf_coef * vf_loss - config.ent_coef * ent_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()

                total_loss += loss.item()
                total_pg_loss += pg_loss.item()
                total_vf_loss += vf_loss.item()
                total_entropy += ent_loss.item()
                n_batches += 1

        # Logging
        if update % args.log_interval == 0 or update == 1:
            elapsed = time.time() - t0
            sps = global_step / elapsed

            avg_return = np.mean(ep_returns) if ep_returns else 0
            avg_length = np.mean(ep_lengths) if ep_lengths else 0

            print(
                f"update {update:5d}/{n_updates} | "
                f"step {global_step:8,d} | "
                f"return {avg_return:7.2f} | "
                f"len {avg_length:6.1f} | "
                f"loss {total_loss/n_batches:.4f} | "
                f"entropy {total_entropy/n_batches:.3f} | "
                f"{sps:,.0f} sps"
            )

        # Save checkpoint
        if update % args.save_interval == 0:
            ckpt_path = checkpoint_dir / f"{args.env}_step{global_step}.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "env": args.env,
                    "step": global_step,
                    "avg_return": np.mean(ep_returns) if ep_returns else 0,
                },
                ckpt_path,
            )
            print(f"  Saved: {ckpt_path}")

    # Final save
    final_path = checkpoint_dir / f"{args.env}_final.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "env": args.env,
            "step": global_step,
            "avg_return": np.mean(ep_returns) if ep_returns else 0,
        },
        final_path,
    )

    elapsed = time.time() - t0
    avg_return = np.mean(ep_returns) if ep_returns else 0
    print(f"\nTraining complete in {elapsed:.0f}s")
    print(f"Final avg return: {avg_return:.2f}")
    print(f"Saved: {final_path}")

    envs.close()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="MiniGrid-Empty-8x8-v0")
    parser.add_argument("--total_timesteps", type=int, default=500_000)
    parser.add_argument("--n_envs", type=int, default=8)
    parser.add_argument("--n_steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--ent_coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval", type=int, default=5)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--checkpoint_dir", type=str, default="project-b-game-agent/checkpoints")
    args = parser.parse_args()
    train(args)
