"""
Generation script for trained GPT model.

Usage:
    python generate.py --checkpoint checkpoints/best.pt --prompt "Once upon a time"
"""

import argparse
import torch
import tiktoken
from model import GPT, GPTConfig


def generate(args):
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    config = ckpt["config"]
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    if "val_loss" in ckpt:
        print(f"Checkpoint val loss: {ckpt['val_loss']:.4f} (step {ckpt.get('step', '?')})")

    # Tokenizer
    enc = tiktoken.get_encoding("gpt2")

    # Encode prompt
    prompt_tokens = enc.encode(args.prompt)
    idx = torch.tensor([prompt_tokens], dtype=torch.long, device=device)

    print(f"\nPrompt: {args.prompt}")
    print("-" * 60)

    # Generate
    with torch.no_grad():
        for _ in range(args.num_samples):
            generated = model.generate(
                idx,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            text = enc.decode(generated[0].tolist())
            print(text)
            print("-" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    generate(args)
