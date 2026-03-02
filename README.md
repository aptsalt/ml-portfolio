# ML Portfolio — 3 Projects Covering the Full AI/ML Stack

Three production-grade projects demonstrating deep learning, reinforcement learning, LLM training, RAG, and evaluation — built from scratch in PyTorch.

## Projects

### Project A: Mini LLM From Scratch + RLHF Alignment
**Skills:** Deep Learning, NLP, Transformers, Pre-training, Fine-tuning, RLHF/DPO

- BPE tokenizer implemented from scratch
- GPT decoder-only transformer (125M-350M params) in pure PyTorch
- Pre-training on TinyStories / OpenWebText
- Supervised fine-tuning (SFT) + DPO alignment
- Cosine LR schedule, gradient checkpointing, mixed precision

```bash
# Validate pipeline (Mac, ~2 min)
python project-a-mini-llm/src/train.py --config tiny --dataset tinystories --max_steps 50

# Real training (RTX 4090, ~2-8 hours)
python project-a-mini-llm/src/train.py --config gpt2-small --dataset tinystories --max_steps 50000 --fp16 --device cuda
```

### Project B: Autonomous Game Agent with Language Interface
**Skills:** Reinforcement Learning, PPO, Actor-Critic, CNN, Language Conditioning

- PPO agent from scratch with GAE, clipped surrogate, entropy bonus
- CNN observation encoder for MiniGrid environments
- GRU-based instruction encoder for language-conditioned policies
- Trains on CPU (RL is CPU-bound) — works on any machine

```bash
# Quick training (~45 sec)
python project-b-game-agent/src/train_ppo.py --env MiniGrid-Empty-5x5-v0 --total_timesteps 20000

# Full training (~10 min)
python project-b-game-agent/src/train_ppo.py --env MiniGrid-DoorKey-6x6-v0 --total_timesteps 1000000
```

### Project C: AI Research Assistant with Feedback Learning
**Skills:** RAG, Hybrid Retrieval, BM25, FAISS, Sentence Transformers, DPO, Evaluation

- Hybrid retriever: BM25 + dense vectors + Reciprocal Rank Fusion
- Feedback collection system for DPO preference pair generation
- FAISS vector index for scalable similarity search

```bash
python project-c-research-assistant/src/retriever.py  # Test retrieval
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Hardware

Developed on Mac Mini M4 Pro (24GB). GPU training on RTX 4090 Laptop (16GB VRAM).

| Component | Mac Mini (dev) | RTX 4090 (training) |
|-----------|---------------|-------------------|
| Pre-training | Smoke tests | Full training |
| RL training | Full training | Full training |
| RAG pipeline | Full pipeline | Full pipeline |
| RLHF/DPO | N/A | Full alignment |

## Architecture

```
ml-portfolio/
├── project-a-mini-llm/
│   └── src/
│       ├── tokenizer.py    # BPE tokenizer from scratch
│       ├── model.py         # GPT transformer from scratch
│       ├── data.py          # Data pipeline (TinyStories, OpenWebText)
│       ├── train.py         # Training loop with mixed precision
│       └── generate.py      # Text generation / inference
├── project-b-game-agent/
│   └── src/
│       ├── ppo_agent.py     # PPO + Actor-Critic from scratch
│       └── train_ppo.py     # Training on MiniGrid environments
├── project-c-research-assistant/
│   └── src/
│       └── retriever.py     # Hybrid retrieval + feedback store
└── requirements.txt
```
