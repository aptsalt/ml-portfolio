"""
Direct Preference Optimization (DPO) — Alignment from scratch.

Implements the DPO loss from Rafailov et al., 2023:
    L_DPO = -log(sigmoid(beta * (log_pi(y_w|x) - log_pi(y_l|x) - log_ref(y_w|x) + log_ref(y_l|x))))

Takes an SFT checkpoint (policy) and a frozen copy (reference) and trains
on preference pairs (chosen, rejected) without a separate reward model.

Usage:
    # Quick validation
    python dpo.py --checkpoint checkpoints/sft_final.pt --data data/prefs.jsonl --max_steps 500

    # Full training on RTX 4090
    python dpo.py --checkpoint checkpoints/sft_final.pt --data data/prefs.jsonl --max_steps 3000 --fp16 --device cuda
"""

import argparse
import copy
import math
import time
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from model import GPT


class PreferenceDataset(Dataset):
    """Dataset of (prompt, chosen_response, rejected_response) triples.

    Expected JSONL format:
        {"prompt": "...", "chosen": "...", "rejected": "..."}
    """

    def __init__(self, data_path: str, block_size: int, tokenizer):
        self.block_size = block_size
        self.tokenizer = tokenizer
        self.samples = []

        import json
        with open(data_path) as f:
            for line in f:
                item = json.loads(line)
                prompt = item["prompt"] if "prompt" in item else item.get("query", "")
                chosen = item["chosen"]
                rejected = item["rejected"]

                prompt_ids = tokenizer.encode(prompt)
                chosen_ids = tokenizer.encode(chosen)
                rejected_ids = tokenizer.encode(rejected)

                # Full sequences: prompt + response
                chosen_full = prompt_ids + chosen_ids
                rejected_full = prompt_ids + rejected_ids

                # Truncate to block_size
                if len(chosen_full) > block_size:
                    chosen_full = chosen_full[:block_size]
                if len(rejected_full) > block_size:
                    rejected_full = rejected_full[:block_size]

                if len(chosen_full) < 4 or len(rejected_full) < 4:
                    continue

                self.samples.append({
                    "chosen_ids": chosen_full,
                    "rejected_ids": rejected_full,
                    "prompt_len": len(prompt_ids),
                })

        print(f"DPO dataset: {len(self.samples)} preference pairs from {data_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        def pad_and_mask(ids, prompt_len):
            """Pad to block_size, create input/target/mask tensors."""
            length = len(ids)
            if length < self.block_size:
                ids = ids + [0] * (self.block_size - length)
            else:
                ids = ids[:self.block_size]
                length = self.block_size

            x = torch.tensor(ids[:-1], dtype=torch.long)
            y = torch.tensor(ids[1:], dtype=torch.long)

            # Loss mask: 1 for response tokens, 0 for prompt + padding
            mask = torch.zeros(self.block_size - 1, dtype=torch.float)
            response_start = max(0, prompt_len - 1)
            response_end = length - 1
            mask[response_start:response_end] = 1.0

            return x, y, mask

        chosen_x, chosen_y, chosen_mask = pad_and_mask(
            sample["chosen_ids"], sample["prompt_len"]
        )
        rejected_x, rejected_y, rejected_mask = pad_and_mask(
            sample["rejected_ids"], sample["prompt_len"]
        )

        return {
            "chosen_x": chosen_x,
            "chosen_y": chosen_y,
            "chosen_mask": chosen_mask,
            "rejected_x": rejected_x,
            "rejected_y": rejected_y,
            "rejected_mask": rejected_mask,
        }


def compute_log_probs(model, x, y, mask):
    """Compute per-token log probabilities for response tokens only.

    Returns sum of log probs over response tokens (masked).
    """
    logits, _ = model(x)
    log_probs = F.log_softmax(logits, dim=-1)

    # Gather log probs for target tokens
    token_log_probs = log_probs.gather(2, y.unsqueeze(-1)).squeeze(-1)

    # Mask: only count response tokens
    masked_log_probs = token_log_probs * mask

    # Sum per sequence
    return masked_log_probs.sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict]:
    """Compute DPO loss.

    L = -log(sigmoid(beta * (log_pi(chosen) - log_pi(rejected) - log_ref(chosen) + log_ref(rejected))))

    This is equivalent to:
    L = -log(sigmoid(beta * (pi_logratios - ref_logratios)))

    where logratios = log_prob(chosen) - log_prob(rejected)
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps

    logits = beta * (pi_logratios - ref_logratios)
    loss = -F.logsigmoid(logits).mean()

    # Metrics for logging
    with torch.no_grad():
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
        reward_margin = (chosen_rewards - rejected_rewards).mean()
        accuracy = (logits > 0).float().mean()

    metrics = {
        "loss": loss.item(),
        "reward_margin": reward_margin.item(),
        "accuracy": accuracy.item(),
        "chosen_reward": chosen_rewards.mean().item(),
        "rejected_reward": rejected_rewards.mean().item(),
    }

    return loss, metrics


def generate_sample_prefs(output_path: str, n_samples: int = 200):
    """Generate sample preference data for testing the pipeline."""
    import json

    prompts_and_pairs = [
        {
            "prompt": "Explain what a neural network is.",
            "chosen": "A neural network is a computational model inspired by biological neurons. It consists of layers of interconnected nodes that transform input data through weighted connections and activation functions to learn patterns.",
            "rejected": "A neural network is a type of AI.",
        },
        {
            "prompt": "What is gradient descent?",
            "chosen": "Gradient descent is an optimization algorithm that iteratively adjusts model parameters by moving in the direction of steepest decrease of the loss function. The step size is controlled by the learning rate.",
            "rejected": "Gradient descent makes models better by adjusting stuff.",
        },
        {
            "prompt": "Explain attention in transformers.",
            "chosen": "Attention computes a weighted sum of value vectors, where weights are determined by the compatibility between query and key vectors using scaled dot-product. This allows the model to focus on relevant parts of the input.",
            "rejected": "Attention is when the model pays attention to things.",
        },
        {
            "prompt": "What is overfitting?",
            "chosen": "Overfitting occurs when a model memorizes training data noise instead of learning generalizable patterns, resulting in high training accuracy but poor test performance. Regularization techniques like dropout and weight decay help prevent it.",
            "rejected": "Overfitting is bad for models.",
        },
        {
            "prompt": "Explain backpropagation.",
            "chosen": "Backpropagation computes gradients of the loss with respect to each parameter by applying the chain rule through the network, from output to input. These gradients are then used by the optimizer to update weights.",
            "rejected": "Backprop calculates stuff going backwards.",
        },
    ]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for i in range(n_samples):
            pair = prompts_and_pairs[i % len(prompts_and_pairs)]
            f.write(json.dumps(pair) + "\n")

    print(f"Generated {n_samples} sample preference pairs at {output_path}")
    return output_path


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine learning rate schedule with warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def train_dpo(args):
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"Device: {device}")

    ctx = nullcontext()
    if device == "cuda" and args.fp16:
        ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        print("Using mixed precision (FP16)")

    # Load SFT checkpoint as policy model
    print(f"Loading SFT checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ckpt["config"]

    policy_model = GPT(config).to(device)
    policy_model.load_state_dict(ckpt["model"])

    # Create frozen reference model (deep copy)
    ref_model = copy.deepcopy(policy_model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    print("Reference model created (frozen copy)")

    # Tokenizer
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    # Data
    data_path = args.data
    if data_path is None or not Path(data_path).exists():
        data_path = generate_sample_prefs("project-a-mini-llm/data/prefs_sample.jsonl")

    dataset = PreferenceDataset(data_path, config.block_size, enc)

    # Optimizer (only policy model)
    optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=args.max_lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    scaler = torch.amp.GradScaler("cuda") if device == "cuda" and args.fp16 else None

    # Training
    print(f"\nDPO training for {args.max_steps} steps (beta={args.beta})")
    print("-" * 60)

    policy_model.train()
    t0 = time.time()
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"loss": 0.0, "accuracy": 0.0, "reward_margin": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0}

    for step in range(args.max_steps):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Sample batch
        indices = torch.randint(0, len(dataset), (args.batch_size,))
        batch_list = [dataset[i] for i in indices]

        # Stack batch
        batch = {k: torch.stack([b[k] for b in batch_list]).to(device) for k in batch_list[0]}

        optimizer.zero_grad(set_to_none=True)

        with ctx:
            # Policy log probs
            policy_chosen_logps = compute_log_probs(
                policy_model, batch["chosen_x"], batch["chosen_y"], batch["chosen_mask"]
            )
            policy_rejected_logps = compute_log_probs(
                policy_model, batch["rejected_x"], batch["rejected_y"], batch["rejected_mask"]
            )

            # Reference log probs (no grad)
            with torch.no_grad():
                ref_chosen_logps = compute_log_probs(
                    ref_model, batch["chosen_x"], batch["chosen_y"], batch["chosen_mask"]
                )
                ref_rejected_logps = compute_log_probs(
                    ref_model, batch["rejected_x"], batch["rejected_y"], batch["rejected_mask"]
                )

            loss, metrics = dpo_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                ref_chosen_logps,
                ref_rejected_logps,
                beta=args.beta,
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), args.grad_clip)
            optimizer.step()

        if step % args.log_interval == 0:
            dt = time.time() - t0
            print(
                f"step {step:5d} | "
                f"loss {metrics['loss']:.4f} | "
                f"acc {metrics['accuracy']:.2f} | "
                f"margin {metrics['reward_margin']:.3f} | "
                f"lr {lr:.2e} | "
                f"{dt:.1f}s"
            )
            t0 = time.time()

        if step > 0 and step % args.save_interval == 0:
            torch.save(
                {
                    "model": policy_model.state_dict(),
                    "config": config,
                    "step": step,
                    "dpo_metrics": metrics,
                },
                ckpt_dir / "dpo_latest.pt",
            )

    # Final save
    torch.save(
        {
            "model": policy_model.state_dict(),
            "config": config,
            "step": args.max_steps,
            "dpo_metrics": metrics,
        },
        ckpt_dir / "dpo_final.pt",
    )
    print(f"\nDPO training complete.")
    print(f"Final accuracy: {metrics['accuracy']:.2f}, margin: {metrics['reward_margin']:.3f}")
    print(f"Saved: {ckpt_dir / 'dpo_final.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DPO Alignment Training")

    parser.add_argument("--checkpoint", type=str, required=True, help="SFT checkpoint path")
    parser.add_argument("--data", type=str, default=None, help="Preference data JSONL (or generates sample)")

    # DPO
    parser.add_argument("--beta", type=float, default=0.1, help="DPO temperature parameter")

    # Training
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--max_lr", type=float, default=5e-7)
    parser.add_argument("--min_lr", type=float, default=5e-8)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--fp16", action="store_true")

    # Logging
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=200)
    parser.add_argument("--ckpt_dir", type=str, default="project-a-mini-llm/checkpoints")

    args = parser.parse_args()
    train_dpo(args)
