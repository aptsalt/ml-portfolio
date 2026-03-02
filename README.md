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

**Trained Results (all on Mac Mini M4 Pro CPU):**

| Environment | Skill Tested | Avg Return | Steps to Solve | Training |
|------------|-------------|-----------|---------------|----------|
| Empty-5x5 | Basic navigation | 0.94 | ~5 steps | 20K steps, 46s |
| DoorKey-6x6 | Key-door puzzles | 0.97 | ~14 steps | 1M steps, 40min |
| MultiRoom-N2-S4 | Multi-room exploration | 0.84 | ~8 steps | 500K steps, 23min |
| LavaCrossingS9N1 | Obstacle avoidance | 0.10 | partial | 1M steps, 44min |

![DoorKey-6x6 Agent](project-b-game-agent/demos/doorkey_6x6_trained.gif)

*DoorKey-6x6: Agent picks up key, navigates to door, unlocks it, reaches goal in ~14 steps.*

![MultiRoom-N2-S4 Agent](project-b-game-agent/demos/multiroom_n2s4_trained.gif)

*MultiRoom-N2-S4: Agent navigates through connected rooms to reach the goal in ~8 steps.*

```bash
# Quick training (~45 sec)
python project-b-game-agent/src/train_ppo.py --env MiniGrid-Empty-5x5-v0 --total_timesteps 20000

# Medium training (~25 min)
python project-b-game-agent/src/train_ppo.py --env MiniGrid-MultiRoom-N2-S4-v0 --total_timesteps 500000

# Full training (~40 min on Mac Mini M4 Pro)
python project-b-game-agent/src/train_ppo.py --env MiniGrid-DoorKey-6x6-v0 --total_timesteps 1000000

# Visualize trained agent
python project-b-game-agent/src/visualize.py --checkpoint project-b-game-agent/checkpoints/MiniGrid-DoorKey-6x6-v0_final.pt --mode gif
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
│       ├── train_ppo.py     # Training on MiniGrid environments
│       ├── visualize.py     # Agent visualization (live, GIF, frames)
│       └── record_all.py    # Batch recording of all trained agents
│   └── demos/               # Trained agent GIFs
├── project-c-research-assistant/
│   └── src/
│       └── retriever.py     # Hybrid retrieval + feedback store
└── requirements.txt
```
