# ML Portfolio

[![CI](https://github.com/aptsalt/ml-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/aptsalt/ml-portfolio/actions/workflows/ci.yml)

Three learning projects: a GPT with SFT and DPO, a PPO agent for MiniGrid, and hybrid retrieval with feedback-driven fine-tuning. The model, training loops, DPO loss, PPO and rank fusion are written directly in PyTorch and Python. Tokenization for GPT training uses `tiktoken`, datasets come from Hugging Face `datasets`, and retrieval builds on `sentence-transformers`, FAISS and `rank-bm25`.

## Projects

### Project A: Mini LLM + DPO Alignment
**Skills:** Deep Learning, NLP, Transformers, Pre-training, Fine-tuning, DPO

- GPT decoder-only transformer in PyTorch (GPT-2 Small shape, about 124M parameters)
- Byte-level BPE tokenizer written from scratch as a standalone module (training uses `tiktoken`'s GPT-2 encoding)
- Pre-training on TinyStories
- Supervised fine-tuning (SFT) on 52K Alpaca instructions
- DPO alignment from scratch (no TRL dependency)
- Cosine LR schedule, gradient accumulation, mixed precision (FP16)

No checkpoints or training logs are committed, so this README quotes no training results. If `--data` points to a missing file, `dpo.py` writes a tiny sample set (five prompt pairs, repeated) that only checks the pipeline; accuracy on it says nothing about model quality.

```bash
# Validate pipeline (Mac, ~2 min)
python project-a-mini-llm/src/train.py --config tiny --dataset tinystories --max_steps 50

# Pre-training (NVIDIA GPU)
python project-a-mini-llm/src/train.py --config small-16gb --dataset tinystories --max_steps 10000 --fp16 --device cuda

# SFT on instruction data (downloads Alpaca)
python project-a-mini-llm/src/sft.py --checkpoint checkpoints/best.pt --dataset alpaca --max_steps 2000 --fp16

# DPO alignment
python project-a-mini-llm/src/dpo.py --checkpoint checkpoints/sft_final.pt --data data/prefs.jsonl --max_steps 500 --fp16

# Generate text
python project-a-mini-llm/src/generate.py --checkpoint checkpoints/dpo_final.pt --prompt "Once upon a time"
```

### Project B: PPO Game Agent
**Skills:** Reinforcement Learning, PPO, Actor-Critic, CNN

- PPO agent from scratch with GAE, clipped surrogate, entropy bonus
- CNN observation encoder for MiniGrid environments
- GRU instruction encoder for language-conditioned policies (implemented in `ActorCritic`, not used by `train_ppo.py`)
- Trains on CPU

Recorded runs of trained agents (checkpoints and training logs are not committed):

![DoorKey-6x6 Agent](project-b-game-agent/demos/doorkey_6x6_trained.gif)

*DoorKey-6x6: pick up the key, unlock the door, reach the goal.*

![MultiRoom-N2-S4 Agent](project-b-game-agent/demos/multiroom_n2s4_trained.gif)

*MultiRoom-N2-S4: cross connected rooms to the goal.*

```bash
# Quick training
python project-b-game-agent/src/train_ppo.py --env MiniGrid-Empty-5x5-v0 --total_timesteps 20000

# Medium training
python project-b-game-agent/src/train_ppo.py --env MiniGrid-MultiRoom-N2-S4-v0 --total_timesteps 500000

# Full training
python project-b-game-agent/src/train_ppo.py --env MiniGrid-DoorKey-6x6-v0 --total_timesteps 1000000

# Visualize trained agent
python project-b-game-agent/src/visualize.py --checkpoint project-b-game-agent/checkpoints/MiniGrid-DoorKey-6x6-v0_final.pt --mode gif
```

### Project C: Hybrid Retrieval with Feedback Learning
**Skills:** RAG, Hybrid Retrieval, BM25, FAISS, Sentence Transformers, DPO, Evaluation

- Hybrid retriever: BM25 + dense vectors + Reciprocal Rank Fusion
- Feedback collection system for DPO preference pair generation
- FAISS flat (exact) inner-product index
- Evaluation pipeline: MRR, NDCG@K, Recall@K, Precision@K
- DPO-style fine-tuning of the dense encoder on preference feedback
- Retrieval only: there is no answer-generation step

**Evaluation on the built-in toy set** (12 documents, 10 queries; from [`eval_results.json`](project-c-research-assistant/data/eval_results.json), too small to generalise from):

| Metric | BM25 | Dense | Hybrid |
|--------|------|-------|--------|
| MRR | 0.733 | 0.825 | **0.883** |
| NDCG@5 | 0.766 | 0.869 | **0.897** |
| Recall@3 | 0.800 | 0.900 | **1.000** |

```bash
python project-c-research-assistant/src/retriever.py       # Test retrieval
python project-c-research-assistant/src/evaluate.py        # Evaluate BM25 vs Dense vs Hybrid
python project-c-research-assistant/src/dpo_retriever.py   # DPO fine-tune retriever
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.12 or newer. Run all commands from the repository root.

## Tests

```bash
pip install ruff pytest
ruff check .
pytest
```

Tests that need PyTorch or FAISS are skipped when those are not installed. CI installs CPU-only PyTorch and also runs a short PPO training, the retrieval evaluation and one DPO retriever epoch.

## Hardware

Developed on a Mac Mini M4 Pro; GPU training on an RTX 4090 Laptop (16GB VRAM).

## Architecture

```
ml-portfolio/
├── project-a-mini-llm/
│   └── src/
│       ├── tokenizer.py    # BPE tokenizer from scratch
│       ├── model.py         # GPT transformer from scratch
│       ├── data.py          # Data pipeline (TinyStories, OpenWebText)
│       ├── train.py         # Training loop with mixed precision
│       ├── sft.py           # Supervised fine-tuning on instructions
│       ├── dpo.py           # DPO alignment from scratch
│       └── generate.py      # Text generation / inference
├── project-b-game-agent/
│   └── src/
│       ├── ppo_agent.py     # PPO + Actor-Critic from scratch
│       ├── train_ppo.py     # Training on MiniGrid environments
│       ├── visualize.py     # Agent visualization (live, GIF, frames)
│       └── record_all.py    # Batch recording of all trained agents
│   └── demos/               # Trained agent GIFs
├── project-c-research-assistant/
│   └── src/
│       ├── retriever.py     # Hybrid retrieval + feedback store
│       ├── evaluate.py      # Retrieval evaluation (MRR, NDCG, Recall)
│       └── dpo_retriever.py # DPO fine-tuning for dense retriever
├── tests/
├── pyproject.toml
└── requirements.txt
```
