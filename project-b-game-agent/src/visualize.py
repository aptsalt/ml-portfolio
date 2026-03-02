"""
Visualize a trained PPO agent playing MiniGrid.

Renders the agent in real-time or saves frames as GIF.

Usage:
    # Watch live
    python visualize.py --checkpoint checkpoints/MiniGrid-DoorKey-6x6-v0_final.pt --mode live

    # Save GIF
    python visualize.py --checkpoint checkpoints/MiniGrid-DoorKey-6x6-v0_final.pt --mode gif

    # Save frames as PNG
    python visualize.py --checkpoint checkpoints/MiniGrid-DoorKey-6x6-v0_final.pt --mode frames
"""

import argparse
import time
from pathlib import Path

import torch
import numpy as np
import gymnasium as gym
import minigrid  # noqa: F401
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import patches

from ppo_agent import ActorCritic


ACTION_NAMES = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]


def load_agent(checkpoint_path: str, device: str = "cpu"):
    """Load trained agent from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    env_id = ckpt["env"]
    config = ckpt["config"]

    # Create env to get obs/action shapes
    env = gym.make(env_id, render_mode="rgb_array")
    env = minigrid.wrappers.ImgObsWrapper(env)
    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    # Build model
    model = ActorCritic(obs_shape, n_actions, use_language=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    avg_return = ckpt.get("avg_return", "?")
    step = ckpt.get("step", "?")
    print(f"Loaded: {env_id} | step {step} | avg return {avg_return:.2f}")

    return model, env, env_id


def run_episode(model, env, device="cpu", max_steps=200):
    """Run one episode, collecting frames and actions."""
    obs, _ = env.reset()
    frames = [env.render()]
    actions = []
    rewards = []
    total_reward = 0

    for step in range(max_steps):
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(device)
        with torch.no_grad():
            dist, value = model(obs_tensor)
            action = dist.sample().item()

        obs, reward, terminated, truncated, info = env.step(action)
        frames.append(env.render())
        actions.append(ACTION_NAMES[action])
        rewards.append(reward)
        total_reward += reward

        if terminated or truncated:
            break

    return frames, actions, rewards, total_reward, step + 1


def visualize_live(model, env, device="cpu", n_episodes=5, delay=0.15):
    """Watch the agent play in real-time with matplotlib."""
    fig, (ax_game, ax_info) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2, 1]})
    plt.ion()

    for ep in range(n_episodes):
        frames, actions, rewards, total_reward, n_steps = run_episode(model, env, device)

        for i, frame in enumerate(frames):
            ax_game.clear()
            ax_game.imshow(frame)
            ax_game.set_title(f"Episode {ep+1} | Step {i}/{n_steps}", fontsize=14, fontweight="bold")
            ax_game.axis("off")

            # Info panel
            ax_info.clear()
            ax_info.axis("off")

            info_text = f"Episode: {ep+1}/{n_episodes}\n"
            info_text += f"Step: {i}/{n_steps}\n"
            info_text += f"Total Reward: {sum(rewards[:i]):.2f}\n\n"

            if i > 0 and i <= len(actions):
                info_text += f"Action: {actions[i-1]}\n"
                info_text += f"Reward: {rewards[i-1]:.2f}\n\n"

            # Recent action history
            info_text += "Recent Actions:\n"
            start = max(0, i - 8)
            for j in range(start, min(i, len(actions))):
                marker = "→" if j == i - 1 else " "
                info_text += f"  {marker} {j+1}. {actions[j]} ({rewards[j]:.2f})\n"

            ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                        fontsize=11, verticalalignment="top", fontfamily="monospace",
                        bbox=dict(boxstyle="round,pad=0.5", facecolor="#2F3236", edgecolor="#C6A86B", alpha=0.9),
                        color="#F4F1EA")
            ax_info.set_facecolor("#1a1a1a")

            plt.tight_layout()
            plt.pause(delay)

        print(f"Episode {ep+1}: reward={total_reward:.2f}, steps={n_steps}")

    plt.ioff()
    plt.show()


def save_gif(model, env, output_path: str, device="cpu", n_episodes=3, fps=5):
    """Save agent playing as an animated GIF."""
    all_frames = []

    for ep in range(n_episodes):
        frames, actions, rewards, total_reward, n_steps = run_episode(model, env, device)
        all_frames.extend(frames)
        # Add a few blank frames between episodes
        all_frames.extend([frames[-1]] * 5)
        print(f"Episode {ep+1}: reward={total_reward:.2f}, steps={n_steps}")

    # Create animation
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.axis("off")

    img = ax.imshow(all_frames[0])

    def update(i):
        img.set_data(all_frames[i])
        return [img]

    anim = animation.FuncAnimation(fig, update, frames=len(all_frames), interval=1000 // fps, blit=True)
    anim.save(output_path, writer="pillow", fps=fps)
    plt.close()
    print(f"Saved GIF: {output_path} ({len(all_frames)} frames)")


def save_frames(model, env, output_dir: str, device="cpu"):
    """Save individual episode frames as PNGs."""
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)

    frames, actions, rewards, total_reward, n_steps = run_episode(model, env, device)

    for i, frame in enumerate(frames):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(frame)
        action_label = actions[i] if i < len(actions) else "start"
        ax.set_title(f"Step {i} | Action: {action_label}", fontsize=12)
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(p / f"frame_{i:03d}.png", dpi=100, bbox_inches="tight")
        plt.close()

    print(f"Saved {len(frames)} frames to {output_dir}")
    print(f"Episode: reward={total_reward:.2f}, steps={n_steps}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mode", type=str, default="live", choices=["live", "gif", "frames"])
    parser.add_argument("--output", type=str, default="project-b-game-agent/agent_demo.gif")
    parser.add_argument("--n_episodes", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument("--fps", type=int, default=5)
    args = parser.parse_args()

    model, env, env_id = load_agent(args.checkpoint)

    if args.mode == "live":
        visualize_live(model, env, n_episodes=args.n_episodes, delay=args.delay)
    elif args.mode == "gif":
        save_gif(model, env, args.output, n_episodes=args.n_episodes, fps=args.fps)
    elif args.mode == "frames":
        save_frames(model, env, args.output.replace(".gif", "_frames"))
