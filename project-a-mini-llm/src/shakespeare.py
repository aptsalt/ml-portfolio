"""
Character-level language model on Tiny Shakespeare, trained from scratch on CPU.

Trains the GPT in model.py, measures unigram and bigram baselines on the same held-out
characters, and writes everything to a results JSON that report_shakespeare.py and the
README read from.

    python project-a-mini-llm/src/shakespeare.py            # all runs, four processes
    python project-a-mini-llm/src/shakespeare.py --sample   # text from the committed checkpoint
    python project-a-mini-llm/src/shakespeare.py --check    # rescore checkpoint and baselines, no training
"""

import argparse
import hashlib
import json
import math
import platform
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import torch
import torch.nn.functional as F
from model import GPT, GPTConfig
from train import get_lr

PROJECT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT / "data" / "tinyshakespeare.txt"
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
RESULTS_PATH = PROJECT / "results" / "shakespeare.json"
CHECKPOINT_PATH = PROJECT / "results" / "shakespeare_gpt.pt"

MODEL = {"n_layer": 4, "n_head": 4, "n_embd": 128, "dropout": 0.0}
TRAIN = {"steps": 3500, "tokens_per_step": 1024, "max_lr": 2e-3, "min_lr": 2e-4, "warmup": 100,
         "weight_decay": 0.1, "grad_clip": 1.0, "eval_every": 250}
# The first block size is the headline model; the others are the context-length ablation.
BLOCK_SIZES = (64, 16)
SEEDS = (0, 1)


def load_text() -> str:
    """Download Tiny Shakespeare once, then verify the cached copy."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    raw = DATA_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError(f"{DATA_PATH} does not match the expected SHA-256; delete it and rerun")
    return raw.decode("utf-8")


def split(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contiguous 90/5/5 train, validation and test split."""
    a, b = int(len(ids) * 0.90), int(len(ids) * 0.95)
    return ids[:a], ids[a:b], ids[b:]


def ngram_log_probs(train: torch.Tensor, vocab: int, order: int, k: float) -> torch.Tensor:
    """Add-k smoothed log probabilities: shape (vocab,) for unigram, (vocab, vocab) for bigram."""
    if order == 1:
        counts = torch.bincount(train, minlength=vocab).double()
    else:
        counts = torch.bincount(train[:-1] * vocab + train[1:], minlength=vocab * vocab).double()
        counts = counts.view(vocab, vocab)
    counts = counts + k
    return (counts / counts.sum(-1, keepdim=True)).log()


def ngram_bits(log_probs: torch.Tensor, data: torch.Tensor) -> float:
    """Bits per character over data[1:], the same targets the GPT is scored on."""
    picked = log_probs[data[1:]] if log_probs.dim() == 1 else log_probs[data[:-1], data[1:]]
    return -picked.mean().item() / math.log(2)


def baselines(train: torch.Tensor, val: torch.Tensor, test: torch.Tensor, vocab: int) -> dict:
    """Unigram and bigram, with the smoothing constant picked on validation."""
    out = {}
    for name, order in (("unigram", 1), ("bigram", 2)):
        k = min((0.01, 0.1, 0.5, 1.0), key=lambda k: ngram_bits(ngram_log_probs(train, vocab, order, k), val))
        log_probs = ngram_log_probs(train, vocab, order, k)
        out[name] = {"add_k": k, **scores(ngram_bits(log_probs, val), ngram_bits(log_probs, test))}
    return out


def scores(val_bits: float, test_bits: float) -> dict:
    return {"val_bits_per_char": val_bits, "test_bits_per_char": test_bits, "test_perplexity": 2**test_bits}


@torch.no_grad()
def gpt_bits(model: GPT, data: torch.Tensor, every: int = 1) -> float:
    """Bits per character over data[1:], each character scored once.

    Windows advance by half a block and only their second half is scored, so every character
    (after the first half block) is predicted from at least half a block of context. Without
    this, a short-context model is charged for the empty context at each window start.
    every > 1 scores every n-th window only (a fixed subset for the loss curve).
    """
    model.eval()
    block = model.config.block_size
    half = block // 2
    x, y = data[:-1], data[1:]
    first, _ = model(x[None, :half])
    losses = [F.cross_entropy(first[0], y[:half], reduction="none")]
    last_full = len(x) - block
    starts = torch.arange(0, last_full + 1, half * every)
    for chunk in starts.split(64):
        index = chunk[:, None] + torch.arange(block)
        logits, _ = model(x[index])
        losses.append(F.cross_entropy(logits[:, half:].flatten(0, 1), y[index[:, half:]].flatten(), reduction="none"))
    tail = (len(x) - half) % half
    if tail and every == 1:
        logits, _ = model(x[None, -block:])
        losses.append(F.cross_entropy(logits[0, -tail:], y[-tail:], reduction="none"))
    model.train()
    return torch.cat(losses).mean().item() / math.log(2)


def fit(train: torch.Tensor, val: torch.Tensor, config: GPTConfig, settings: dict, seed: int,
        label: str = "") -> tuple[GPT, list[dict]]:
    """Train one model for a fixed number of steps. The last step is the model that gets tested."""
    torch.manual_seed(seed)
    batches = torch.Generator().manual_seed(seed)
    model = GPT(config)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.dim() >= 2], "weight_decay": settings["weight_decay"]},
            {"params": [p for p in model.parameters() if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=settings["max_lr"],
        betas=(0.9, 0.95),
    )
    block = config.block_size
    batch_size = settings["tokens_per_step"] // block
    offsets = torch.arange(block)
    history, running, started = [], [], time.time()
    for step in range(settings["steps"]):
        lr = get_lr(step, settings["warmup"], settings["steps"], settings["max_lr"], settings["min_lr"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        starts = torch.randint(0, len(train) - block - 1, (batch_size, 1), generator=batches)
        _, loss = model(train[starts + offsets], train[starts + offsets + 1])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
        optimizer.step()
        running.append(loss.item() / math.log(2))
        done = step + 1
        if done == 1 or done % settings["eval_every"] == 0 or done == settings["steps"]:
            entry = {
                "step": done,
                "train_bits_per_char": sum(running) / len(running),
                "val_subset_bits_per_char": gpt_bits(model, val, every=4),
                "seconds": round(time.time() - started, 1),
            }
            history.append(entry)
            running = []
            print(label, json.dumps(entry), flush=True)
    return model, history


def encode(text: str) -> tuple[list[str], torch.Tensor]:
    chars = sorted(set(text))
    index = {c: i for i, c in enumerate(chars)}
    return chars, torch.tensor([index[c] for c in text])


def sample(model: GPT, chars: list[str], length: int = 400, seed: int = 0) -> str:
    torch.manual_seed(seed)
    model.eval()
    start = torch.tensor([[chars.index("\n")]])
    out = model.generate(start, max_new_tokens=length, temperature=0.8)
    return "".join(chars[i] for i in out[0, 1:].tolist())


def load_checkpoint() -> tuple[GPT, list[str]]:
    ckpt = torch.load(CHECKPOINT_PATH, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model, ckpt["chars"]


def check() -> None:
    """Rescore the committed checkpoint and the baselines against the results file."""
    results = json.loads(RESULTS_PATH.read_text())
    model, chars = load_checkpoint()
    corpus_chars, ids = encode(load_text())
    if chars != corpus_chars:
        raise SystemExit("checkpoint vocabulary does not match the corpus")
    train, val, test = split(ids)
    expected = {name: row["test_bits_per_char"] for name, row in results["baselines"].items()}
    expected["gpt"] = results["runs"][0]["test_bits_per_char"]
    measured = {name: row["test_bits_per_char"] for name, row in baselines(train, val, test, len(chars)).items()}
    measured["gpt"] = gpt_bits(model, test)
    for name, value in measured.items():
        print(f"{name}: {value:.4f} test bits per character (committed {expected[name]:.4f})")
    if any(abs(measured[name] - expected[name]) > 1e-3 for name in expected):
        raise SystemExit("measured values differ from the committed results")


def run_one(job: tuple[int, int]) -> dict:
    block, seed = job
    torch.set_num_threads(1)
    chars, ids = encode(load_text())
    train, val, test = split(ids)
    config = GPTConfig(vocab_size=len(chars), block_size=block, **MODEL)
    model, history = fit(train, val, config, TRAIN, seed, label=f"block={block} seed={seed}")
    run = {
        "block_size": block,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch_size": TRAIN["tokens_per_step"] // block,
        **scores(gpt_bits(model, val), gpt_bits(model, test)),
        "history": history,
    }
    if (block, seed) == (BLOCK_SIZES[0], SEEDS[0]):
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": asdict(config), "chars": chars}, CHECKPOINT_PATH)
        run["sample"] = sample(model, chars)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true", help="generate text from the committed checkpoint")
    parser.add_argument("--check", action="store_true", help="rescore the checkpoint and baselines, no training")
    parser.add_argument("--workers", type=int, default=4, help="runs trained at once, one thread each")
    args = parser.parse_args()

    if args.sample:
        print(sample(*load_checkpoint()))
        return
    if args.check:
        check()
        return

    torch.set_num_threads(1)
    started = time.time()
    chars, ids = encode(load_text())
    train, val, test = split(ids)
    jobs = [(block, seed) for block in BLOCK_SIZES for seed in SEEDS]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(run_one, jobs))
    results = {
        "command": "python project-a-mini-llm/src/shakespeare.py",
        "data": {
            "name": "Tiny Shakespeare",
            "url": DATA_URL,
            "sha256": DATA_SHA256,
            "characters": len(ids),
            "vocab_size": len(chars),
            "split": {"train": len(train), "validation": len(val), "test": len(test)},
        },
        "model": MODEL,
        "training": TRAIN,
        "environment": {"device": "cpu", "machine": platform.machine(), "torch": torch.__version__,
                        "threads_per_run": 1, "parallel_runs": args.workers,
                        "wall_seconds": round(time.time() - started)},
        "baselines": baselines(train, val, test, len(chars)),
        "runs": runs,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
