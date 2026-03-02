"""
Supervised Fine-Tuning (SFT) for GPT model.

Takes a pretrained GPT checkpoint and fine-tunes on instruction-following data.
Uses the Alpaca instruction format:
    "Below is an instruction...### Instruction:\n{instruction}\n### Response:\n{response}"

Supports:
- Full fine-tuning or last-N layers only
- Instruction masking (only compute loss on response tokens)
- Cosine LR schedule with warmup

Usage:
    # Fine-tune tiny model (validation)
    python sft.py --checkpoint checkpoints/best.pt --dataset alpaca --max_steps 500

    # Fine-tune on RTX 4090
    python sft.py --checkpoint checkpoints/best.pt --dataset alpaca --max_steps 5000 --fp16 --device cuda
"""

import argparse
import math
import time
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from model import GPT


ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n{response}"
)

RESPONSE_MARKER = "### Response:\n"


class SFTDataset(Dataset):
    """Dataset for supervised fine-tuning on instruction data.

    Tokenizes instruction-response pairs and creates labels that mask
    the instruction prefix (loss computed only on response tokens).
    """

    def __init__(self, data_path: str, block_size: int, tokenizer):
        self.block_size = block_size
        self.tokenizer = tokenizer
        self.samples = []

        path = Path(data_path)
        if path.suffix == ".json":
            import json
            with open(path) as f:
                raw = json.load(f)
        elif path.suffix == ".jsonl":
            import json
            raw = []
            with open(path) as f:
                for line in f:
                    raw.append(json.loads(line))
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")

        for item in raw:
            instruction = item.get("instruction", "")
            inp = item.get("input", "")
            output = item.get("output", "")

            if inp:
                instruction = f"{instruction}\n{inp}"

            full_text = ALPACA_TEMPLATE.format(instruction=instruction, response=output)
            prompt_text = ALPACA_TEMPLATE.format(instruction=instruction, response="")

            full_ids = tokenizer.encode(full_text)
            prompt_ids = tokenizer.encode(prompt_text)

            if len(full_ids) > block_size:
                full_ids = full_ids[:block_size]

            if len(full_ids) < 4:
                continue

            self.samples.append({
                "input_ids": full_ids,
                "prompt_len": len(prompt_ids),
            })

        print(f"SFT dataset: {len(self.samples)} samples from {data_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        input_ids = sample["input_ids"]
        prompt_len = sample["prompt_len"]

        # Pad or truncate to block_size
        if len(input_ids) < self.block_size:
            pad_len = self.block_size - len(input_ids)
            input_ids = input_ids + [0] * pad_len
        else:
            input_ids = input_ids[: self.block_size]

        x = torch.tensor(input_ids[:-1], dtype=torch.long)
        y = torch.tensor(input_ids[1:], dtype=torch.long)

        # Mask loss on instruction tokens (set to -1 = ignore_index)
        y[: prompt_len - 1] = -1

        return x, y


def download_alpaca(data_dir: str) -> str:
    """Download Stanford Alpaca dataset."""
    import json
    from urllib.request import urlopen

    path = Path(data_dir) / "alpaca_data.json"
    if path.exists():
        print(f"Alpaca data already at {path}")
        return str(path)

    url = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
    print(f"Downloading Alpaca dataset from {url}...")
    Path(data_dir).mkdir(parents=True, exist_ok=True)

    response = urlopen(url)
    data = json.loads(response.read().decode())

    with open(path, "w") as f:
        json.dump(data, f)

    print(f"Saved {len(data)} examples to {path}")
    return str(path)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine learning rate schedule with warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def train_sft(args):
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"Device: {device}")

    # Mixed precision
    ctx = nullcontext()
    if device == "cuda" and args.fp16:
        ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        print("Using mixed precision (FP16)")

    # Load pretrained model
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ckpt["config"]
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded model (step {ckpt.get('step', '?')}, val_loss {ckpt.get('val_loss', '?')})")

    # Optionally freeze early layers
    if args.freeze_layers > 0:
        for i, block in enumerate(model.transformer["blocks"]):
            if i < args.freeze_layers:
                for param in block.parameters():
                    param.requires_grad = False
        n_frozen = sum(1 for param in model.parameters() if not param.requires_grad)
        n_total = sum(1 for _ in model.parameters())
        print(f"Frozen {args.freeze_layers} layers ({n_frozen}/{n_total} params frozen)")

    # Tokenizer (GPT-2 encoding for compatibility with pretrained model)
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    # Data
    data_dir = Path(args.data_dir)
    if args.dataset == "alpaca":
        data_path = download_alpaca(str(data_dir))
    else:
        data_path = args.dataset

    dataset = SFTDataset(data_path, config.block_size, enc)
    print(f"Dataset: {len(dataset)} samples, block_size={config.block_size}")

    # Optimizer
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.max_lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    scaler = torch.amp.GradScaler("cuda") if device == "cuda" and args.fp16 else None

    # Training
    print(f"\nSFT training for {args.max_steps} steps (batch={args.batch_size})")
    print("-" * 60)

    model.train()
    t0 = time.time()
    best_loss = float("inf")
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for step in range(args.max_steps):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Sample batch
        indices = torch.randint(0, len(dataset), (args.batch_size,))
        batch = [dataset[i] for i in indices]
        x = torch.stack([b[0] for b in batch]).to(device)
        y = torch.stack([b[1] for b in batch]).to(device)

        optimizer.zero_grad(set_to_none=True)

        with ctx:
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                ignore_index=-1,
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()

        if step % args.log_interval == 0:
            dt = time.time() - t0
            print(f"step {step:5d} | loss {loss.item():.4f} | lr {lr:.2e} | {dt:.1f}s")
            t0 = time.time()

            if loss.item() < best_loss:
                best_loss = loss.item()

        if step > 0 and step % args.save_interval == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "step": step,
                    "sft_loss": loss.item(),
                },
                ckpt_dir / "sft_latest.pt",
            )

    # Final save
    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "step": args.max_steps,
            "sft_loss": best_loss,
        },
        ckpt_dir / "sft_final.pt",
    )
    print(f"\nSFT complete. Best loss: {best_loss:.4f}")
    print(f"Saved: {ckpt_dir / 'sft_final.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning")

    # Model
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to pretrained checkpoint")
    parser.add_argument("--freeze_layers", type=int, default=0, help="Freeze first N transformer layers")

    # Data
    parser.add_argument("--dataset", type=str, default="alpaca", help="'alpaca' or path to custom JSONL")
    parser.add_argument("--data_dir", type=str, default="project-a-mini-llm/data")

    # Training
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--max_lr", type=float, default=2e-5)
    parser.add_argument("--min_lr", type=float, default=2e-6)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--fp16", action="store_true")

    # Logging
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--ckpt_dir", type=str, default="project-a-mini-llm/checkpoints")

    args = parser.parse_args()
    train_sft(args)
