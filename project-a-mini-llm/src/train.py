"""
Training script for GPT model.

Supports:
- MPS (Mac) for development/small experiments
- CUDA (RTX 4090) for real training
- Mixed precision, gradient checkpointing, gradient accumulation
- W&B logging
- Checkpoint saving/loading

Usage:
    # Tiny model on Mac (validation)
    python train.py --config tiny --dataset tinystories --device mps

    # GPT-2 Small on RTX 4090
    python train.py --config gpt2-small --dataset openwebtext --device cuda
"""

import os
import sys
import time
import math
import argparse
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import GPT, GPTConfig
from data import TextDataset, prepare_tinystories


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine learning rate schedule with warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def train(args):
    # Device setup
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"Device: {device}")

    # Mixed precision context
    dtype = torch.float32
    ctx = nullcontext()
    if device == "cuda" and args.fp16:
        dtype = torch.float16
        ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        print("Using mixed precision (FP16)")
    elif device == "mps":
        # MPS supports float32 best; float16 has limited op support
        dtype = torch.float32
        print("Using float32 (MPS)")

    # Model config
    configs = {
        "tiny": GPTConfig.tiny(),
        "small-16gb": GPTConfig.small_16gb(),
        "gpt2-small": GPTConfig.gpt2_small(),
        "gpt2-medium": GPTConfig.gpt2_medium(),
    }
    config = configs[args.config]
    config.block_size = args.block_size or config.block_size
    # Data is tokenized with tiktoken GPT-2 (vocab_size=50257) — override tiny config
    if args.dataset in ("tinystories", "openwebtext") and config.vocab_size != 50257:
        print(f"Overriding vocab_size {config.vocab_size} -> 50257 (tiktoken GPT-2)")
        config.vocab_size = 50257
    print(f"Config: {args.config} | {config.n_layer}L {config.n_head}H {config.n_embd}E | block_size={config.block_size}")

    # Data
    data_dir = Path(args.data_dir)
    train_path = data_dir / f"{args.dataset}_train.bin"
    val_path = data_dir / f"{args.dataset}_val.bin"

    if not train_path.exists():
        print(f"Data not found. Preparing {args.dataset}...")
        if args.dataset == "tinystories":
            prepare_tinystories(str(data_dir), config.block_size)
        else:
            print(f"Run: python data.py {args.dataset}")
            sys.exit(1)

    train_ds = TextDataset(str(train_path), config.block_size)
    val_ds = TextDataset(str(val_path), config.block_size)
    print(f"Train: {len(train_ds):,} samples | Val: {len(val_ds):,} samples")

    # Model
    model = GPT(config).to(device)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable = True
        print("Gradient checkpointing enabled")

    # Optimizer — AdamW with weight decay
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters() if p.dim() >= 2],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.dim() < 2],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.max_lr,
        betas=(0.9, 0.95),
        fused=device == "cuda",
    )

    # GradScaler for mixed precision on CUDA
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" and args.fp16 else None

    # W&B logging
    if args.wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"{args.config}-{args.dataset}",
            config=vars(args),
        )

    # Checkpoint loading
    start_step = 0
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        ckpt_path = ckpt_dir / "latest.pt"
        if ckpt_path.exists():
            print(f"Resuming from {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = ckpt["step"]
            print(f"Resumed at step {start_step}")

    # Training loop
    print(f"\nTraining for {args.max_steps} steps (batch={args.batch_size}, grad_accum={args.grad_accum})")
    print(f"Effective batch size: {args.batch_size * args.grad_accum * config.block_size:,} tokens")
    print("-" * 60)

    model.train()
    t0 = time.time()
    best_val_loss = float("inf")

    for step in range(start_step, args.max_steps):
        # Learning rate schedule
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(args.grad_accum):
            # Random sample from dataset
            idx = torch.randint(0, len(train_ds), (args.batch_size,))
            batch = [train_ds[i] for i in idx]
            x = torch.stack([b[0] for b in batch]).to(device)
            y = torch.stack([b[1] for b in batch]).to(device)

            with ctx:
                _, loss = model(x, y)
                loss = loss / args.grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_loss += loss.item()

        # Gradient clipping
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        # Step
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        # Logging
        if step % args.log_interval == 0:
            dt = time.time() - t0
            tokens_per_sec = (
                args.batch_size * args.grad_accum * config.block_size * args.log_interval / dt
                if dt > 0 else 0
            )
            print(
                f"step {step:6d} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                f"{tokens_per_sec:,.0f} tok/s | {dt:.1f}s"
            )
            if args.wandb:
                import wandb
                wandb.log({"train/loss": accum_loss, "train/lr": lr, "train/tokens_per_sec": tokens_per_sec}, step=step)
            t0 = time.time()

        # Validation
        if step > 0 and step % args.eval_interval == 0:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(args.eval_steps):
                    idx = torch.randint(0, len(val_ds), (args.batch_size,))
                    batch = [val_ds[i] for i in idx]
                    x = torch.stack([b[0] for b in batch]).to(device)
                    y = torch.stack([b[1] for b in batch]).to(device)
                    with ctx:
                        _, loss = model(x, y)
                    val_losses.append(loss.item())
            val_loss = sum(val_losses) / len(val_losses)
            print(f"  VAL loss: {val_loss:.4f} {'*BEST*' if val_loss < best_val_loss else ''}")

            if args.wandb:
                import wandb
                wandb.log({"val/loss": val_loss}, step=step)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {"model": model.state_dict(), "config": config, "step": step, "val_loss": val_loss},
                    ckpt_dir / "best.pt",
                )
            model.train()

        # Checkpoint
        if step > 0 and step % args.save_interval == 0:
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                ckpt_dir / "latest.pt",
            )

    # Final save
    torch.save(
        {"model": model.state_dict(), "config": config, "step": args.max_steps, "val_loss": best_val_loss},
        ckpt_dir / "final.pt",
    )
    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")

    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GPT model")

    # Model
    parser.add_argument("--config", type=str, default="tiny", choices=["tiny", "small-16gb", "gpt2-small", "gpt2-medium"])
    parser.add_argument("--block_size", type=int, default=None)

    # Data
    parser.add_argument("--dataset", type=str, default="tinystories")
    parser.add_argument("--data_dir", type=str, default="project-a-mini-llm/data")

    # Training
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--max_lr", type=float, default=6e-4)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")

    # Logging
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=250)
    parser.add_argument("--eval_steps", type=int, default=20)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--ckpt_dir", type=str, default="project-a-mini-llm/checkpoints")

    # W&B
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="mini-llm")
    parser.add_argument("--wandb_run_name", type=str, default=None)

    # Resume
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    train(args)
