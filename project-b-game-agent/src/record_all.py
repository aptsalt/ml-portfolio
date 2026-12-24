"""
Record GIFs for all trained MiniGrid agents.

Scans checkpoints/ for final or best models and generates demo GIFs.

Usage:
    python record_all.py
    python record_all.py --output_dir ../demos
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from visualize import load_agent, run_episode, save_gif


def find_best_checkpoints(checkpoint_dir: str) -> dict[str, Path]:
    """Find the best checkpoint for each environment."""
    p = Path(checkpoint_dir)
    if not p.exists():
        print(f"No checkpoint directory: {checkpoint_dir}")
        return {}

    envs = {}
    for f in sorted(p.glob("*.pt")):
        name = f.stem
        # Prefer final > highest step
        if "_final" in name:
            env_name = name.replace("_final", "")
            envs[env_name] = f
        elif "_step" in name:
            env_name = name.rsplit("_step", 1)[0]
            if env_name not in envs or "_final" not in envs[env_name].stem:
                # Keep highest step
                if env_name in envs:
                    existing_step = int(envs[env_name].stem.rsplit("_step", 1)[1])
                    new_step = int(name.rsplit("_step", 1)[1])
                    if new_step > existing_step:
                        envs[env_name] = f
                else:
                    envs[env_name] = f

    return envs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", default="../checkpoints")
    parser.add_argument("--output_dir", default="../demos")
    parser.add_argument("--n_episodes", type=int, default=3)
    parser.add_argument("--fps", type=int, default=5)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    envs = find_best_checkpoints(args.checkpoint_dir)

    if not envs:
        print("No checkpoints found!")
        return

    print(f"Found {len(envs)} trained environments:")
    for env_name, path in envs.items():
        print(f"  {env_name}: {path.name}")

    print()

    for env_name, ckpt_path in envs.items():
        print(f"--- Recording: {env_name} ---")
        model, env, env_id = load_agent(str(ckpt_path))

        # Run episodes and print stats
        total_rewards = []
        total_steps = []
        for ep in range(args.n_episodes):
            _, _, _, reward, steps = run_episode(model, env)
            total_rewards.append(reward)
            total_steps.append(steps)
            print(f"  Episode {ep+1}: reward={reward:.3f}, steps={steps}")

        avg_reward = sum(total_rewards) / len(total_rewards)
        avg_steps = sum(total_steps) / len(total_steps)
        print(f"  Average: reward={avg_reward:.3f}, steps={avg_steps:.1f}")

        # Save GIF
        gif_name = f"{env_name.lower().replace('-', '_')}.gif"
        gif_path = output / gif_name
        save_gif(model, env, str(gif_path), n_episodes=args.n_episodes, fps=args.fps)
        print()

    print(f"All demos saved to {output}/")


if __name__ == "__main__":
    main()
