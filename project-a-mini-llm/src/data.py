"""
Data pipeline for pre-training.

Supports:
- TinyStories (for quick validation)
- OpenWebText (for real GPT-2 reproduction)
- Any HuggingFace text dataset

Tokenizes, chunks into block_size sequences, and creates train/val splits.
"""

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """Memory-mapped dataset for efficient large-scale text training.

    Tokenizes text and stores as memory-mapped numpy array.
    Supports datasets larger than RAM via mmap.
    """

    def __init__(self, data_path: str, block_size: int):
        self.block_size = block_size

        # Load memory-mapped array
        self.data = np.memmap(data_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)

    def __len__(self) -> int:
        return self.n_tokens - self.block_size - 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.data[idx : idx + self.block_size].astype(np.int64))
        y = torch.from_numpy(
            self.data[idx + 1 : idx + 1 + self.block_size].astype(np.int64)
        )
        return x, y


def prepare_tinystories(data_dir: str = "data", block_size: int = 512):
    """Download and tokenize TinyStories dataset.

    Small dataset (~500MB) perfect for validating the pipeline.
    Trains in hours, not days.
    """
    import tiktoken
    from datasets import load_dataset

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    train_path = data_path / "tinystories_train.bin"
    val_path = data_path / "tinystories_val.bin"

    if train_path.exists() and val_path.exists():
        print(f"Data already prepared at {data_path}")
        return str(train_path), str(val_path)

    print("Downloading TinyStories dataset...")
    ds = load_dataset("roneneldan/TinyStories")

    enc = tiktoken.get_encoding("gpt2")

    def tokenize(split_name: str, output_path: Path):
        split = ds[split_name]
        n_samples = len(split)
        print(f"Tokenizing {split_name}: {n_samples} samples...")

        # Estimate total tokens for memmap allocation
        # TinyStories averages ~100 tokens per story
        est_tokens = n_samples * 120
        arr = np.memmap(str(output_path), dtype=np.uint16, mode="w+", shape=(est_tokens,))

        idx = 0
        for i, sample in enumerate(split):
            text = sample["text"]
            tokens = enc.encode_ordinary(text)
            tokens.append(enc.eot_token)  # End-of-text separator

            n = len(tokens)
            if idx + n > est_tokens:
                # Resize if needed
                est_tokens = int(est_tokens * 1.5)
                arr = np.memmap(
                    str(output_path), dtype=np.uint16, mode="r+", shape=(est_tokens,)
                )

            arr[idx : idx + n] = np.array(tokens, dtype=np.uint16)
            idx += n

            if (i + 1) % 50000 == 0:
                print(f"  {i+1}/{n_samples} ({idx:,} tokens)")

        # Truncate to actual size
        arr.flush()
        del arr  # release the mapping before shrinking the file
        os.truncate(output_path, idx * np.dtype(np.uint16).itemsize)

        print(f"  Done: {idx:,} tokens saved to {output_path}")
        return idx

    n_train = tokenize("train", train_path)
    n_val = tokenize("validation", val_path)

    print("\nDataset prepared:")
    print(f"  Train: {n_train:,} tokens ({n_train * 2 / 1e6:.1f} MB)")
    print(f"  Val:   {n_val:,} tokens ({n_val * 2 / 1e6:.1f} MB)")

    return str(train_path), str(val_path)


def prepare_openwebtext(data_dir: str = "data", block_size: int = 1024):
    """Download and tokenize OpenWebText dataset.

    Large dataset (~12GB text) for real GPT-2 reproduction.
    Use this on the RTX 4090 machine.
    """
    import tiktoken
    from datasets import load_dataset

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    train_path = data_path / "openwebtext_train.bin"
    val_path = data_path / "openwebtext_val.bin"

    if train_path.exists() and val_path.exists():
        print(f"Data already prepared at {data_path}")
        return str(train_path), str(val_path)

    print("Downloading OpenWebText (this will take a while)...")
    ds = load_dataset("Skylion007/openwebtext")  # parquet on the Hub, no loading script

    # Split: 99% train, 1% val
    split = ds["train"].train_test_split(test_size=0.01, seed=42)

    enc = tiktoken.get_encoding("gpt2")

    def tokenize(dataset, output_path: Path, name: str):
        n_samples = len(dataset)
        print(f"Tokenizing {name}: {n_samples} samples...")

        # OpenWebText: ~9B tokens total, ~90M per 1% val
        est_tokens = n_samples * 500  # ~500 tokens avg per document
        arr = np.memmap(str(output_path), dtype=np.uint16, mode="w+", shape=(est_tokens,))

        idx = 0
        for i, sample in enumerate(dataset):
            text = sample["text"]
            tokens = enc.encode_ordinary(text)
            tokens.append(enc.eot_token)

            n = len(tokens)
            if idx + n > est_tokens:
                est_tokens = int(est_tokens * 1.5)
                arr = np.memmap(
                    str(output_path), dtype=np.uint16, mode="r+", shape=(est_tokens,)
                )

            arr[idx : idx + n] = np.array(tokens, dtype=np.uint16)
            idx += n

            if (i + 1) % 100000 == 0:
                print(f"  {i+1}/{n_samples} ({idx:,} tokens)")

        arr.flush()
        del arr  # release the mapping before shrinking the file
        os.truncate(output_path, idx * np.dtype(np.uint16).itemsize)

        print(f"  Done: {idx:,} tokens saved to {output_path}")
        return idx

    n_train = tokenize(split["train"], train_path, "train")
    n_val = tokenize(split["test"], val_path, "val")

    print("\nDataset prepared:")
    print(f"  Train: {n_train:,} tokens ({n_train * 2 / 1e9:.1f} GB)")
    print(f"  Val:   {n_val:,} tokens ({n_val * 2 / 1e6:.1f} MB)")

    return str(train_path), str(val_path)


if __name__ == "__main__":
    import sys

    dataset = sys.argv[1] if len(sys.argv) > 1 else "tinystories"

    if dataset == "tinystories":
        train_path, val_path = prepare_tinystories("project-a-mini-llm/data")
    elif dataset == "openwebtext":
        train_path, val_path = prepare_openwebtext("project-a-mini-llm/data")
    else:
        print(f"Unknown dataset: {dataset}")
        sys.exit(1)

    # Quick validation
    ds = TextDataset(train_path, block_size=128)
    print(f"\nDataset length: {len(ds):,} samples")
    x, y = ds[0]
    print(f"Sample shape: x={x.shape}, y={y.shape}")
    print(f"First 10 tokens: {x[:10].tolist()}")
