# ML Portfolio

[![CI](https://github.com/aptsalt/ml-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/aptsalt/ml-portfolio/actions/workflows/ci.yml)

Three learning projects: a GPT with SFT and DPO, a PPO agent for MiniGrid, and hybrid retrieval with encoder fine-tuning. The model, training loops, DPO loss, PPO and rank fusion are written directly in PyTorch and Python. Tokenization for TinyStories training uses `tiktoken`, datasets come from Hugging Face `datasets`, and retrieval builds on `sentence-transformers`, FAISS and `rank-bm25`.

## Measured results

All run on CPU. The JSON files linked below are the source of every number.

- **Retrieval, BEIR SciFact, 300 held-out queries:** fine-tuning MiniLM on 657 training queries raises NDCG@10 from 0.645 to **0.703** (+0.058, 95% interval 0.036 to 0.081) and Recall@10 from 0.783 to **0.860**. [Details](#project-c-hybrid-retrieval-and-encoder-fine-tuning)
- **PPO, MiniGrid, 3 seeds, 200 evaluation episodes each:** DoorKey-5x5 is solved in every episode, against 6.5% for random actions. [Details](#project-b-ppo-game-agent)
- **Language model, Tiny Shakespeare, held-out text:** a 0.8M-parameter GPT trained from scratch reaches **2.42** bits per character, against 3.60 for a bigram model and 4.85 for a unigram model. [Details](#language-model)

## Projects

### Project A: Mini LLM + DPO Alignment
**Skills:** Deep Learning, NLP, Transformers, Pre-training, Fine-tuning, DPO

- GPT decoder-only transformer in PyTorch (configurable; the default is the GPT-2 Small shape, about 124M parameters, and the measured model below has 0.8M)
- Byte-level BPE tokenizer written from scratch as a standalone module (TinyStories training uses `tiktoken`'s GPT-2 encoding; the Shakespeare model works on characters)
- Pre-training scripts for TinyStories and Tiny Shakespeare
- Supervised fine-tuning (SFT) on 52K Alpaca instructions
- DPO alignment from scratch (no TRL dependency)
- Cosine LR schedule, gradient accumulation, mixed precision (FP16)

#### Language model

The GPT in [`model.py`](project-a-mini-llm/src/model.py), trained from random weights on Tiny Shakespeare, one character at a time. The text is split in order: first 90% for training, next 5% for validation, last 5% for test. The baselines are fitted on the same training text and scored on the same test characters. Lower is better.

<!-- shakespeare:start -->
- Unigram baseline: 4.850 bits per character (perplexity 28.85)
- Bigram baseline: 3.599 bits per character (perplexity 12.12)
- GPT, context 64, seed 0, committed checkpoint: 2.419 bits per character (perplexity 5.35)
- GPT, context 64, seed 1: 2.415 bits per character (perplexity 5.33)
- GPT, context 16, seed 0: 2.432 bits per character (perplexity 5.39)
- GPT, context 16, seed 1: 2.399 bits per character (perplexity 5.27)
<!-- shakespeare:end -->

![Validation loss by training step](project-a-mini-llm/results/shakespeare_loss.png)

What the numbers say:

- **The model learns far more than letter pairs.** It is about 1.2 bits per character better than the bigram baseline. Samples have speaker names, line breaks and many real words, but no sustained meaning.
- **Longer context did not help at this budget.** Contexts of 16 and 64 characters finish level: the gap between their averages is smaller than the gap between two seeds. The short model was ahead early and the long one caught up. Both saw the same number of characters per step, so the short model also got four times as many separate sequences per batch.
- **The test text is harder than the validation text** for every model, baselines included.

Limits: two seeds, one small corpus, one learning rate shared by both context lengths, and loss still falling slowly at the last step. Each run used one CPU thread, four runs at a time on a busy shared machine, and took between 20 and 25 minutes. The scores, training log, settings and a sample are in [`results/shakespeare.json`](project-a-mini-llm/results/shakespeare.json); the list above is generated from it and a test fails if they disagree.

```bash
python project-a-mini-llm/src/shakespeare.py            # train all four runs on CPU
python project-a-mini-llm/src/report_shakespeare.py     # redraw the figure, refresh the list above
python project-a-mini-llm/src/shakespeare.py --check    # rescore the committed checkpoint and baselines
python project-a-mini-llm/src/shakespeare.py --sample   # generate text
```

#### Model card: Shakespeare character GPT

- **Architecture:** 4 layers, 4 heads, width 128, context 64, tied input and output embeddings, 65-character vocabulary, 804,096 parameters
- **Training:** 3,500 steps of 1,024 characters (16 sequences of 64); AdamW, learning rate 2e-3 falling to 2e-4 on a cosine schedule after 100 warm-up steps, weight decay 0.1, no dropout, seed 0. The last step is the one kept; the test text was not used to choose it
- **Scoring:** each test character is predicted once, from the 32 to 63 characters before it (fewer only for the first 32)
- **Data:** [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), 1,115,394 characters from a subset of Shakespeare's works, checked by SHA-256. The plays are in the public domain; the char-rnn repository that distributes the file states an MIT licence. It is downloaded once and not committed
- **Weights:** [`results/shakespeare_gpt.pt`](project-a-mini-llm/results/shakespeare_gpt.pt), 3.3 MB
- **Intended use:** showing that the implementation trains and scoring it against simple baselines. Not a usable text generator, and not comparable with models that use other tokenizers or splits

#### TinyStories, SFT and DPO

No results are reported for these stages: no checkpoints or training logs from them are committed. If `--data` points to a missing file, `dpo.py` writes a tiny sample set (five prompt pairs, repeated) that only checks the pipeline; accuracy on it says nothing about model quality.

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

**Evaluation.** Three training seeds per environment, then 200 episodes per policy on reset seeds never passed to the environment in training. Actions are sampled from the policy; taking the most likely action gives nearly the same figures.

| Environment (steps) | Policy | Success | Mean return | Mean episode length |
|---|---|---|---|---|
| Empty-5x5 (51,200) | random | 36.0% | 0.176 | 84.4 |
| Empty-5x5 (51,200) | PPO | 100% | 0.955 ± 0.000 | 5.0 |
| DoorKey-5x5 (204,800) | random | 6.5% | 0.028 | 244.1 |
| DoorKey-5x5 (204,800) | PPO | 100% | 0.958 ± 0.002 | 11.6 |

± is the standard deviation across seeds. Sources: [Empty-5x5](project-b-game-agent/results/MiniGrid-Empty-5x5-v0.json), [DoorKey-5x5](project-b-game-agent/results/MiniGrid-DoorKey-5x5-v0.json). These grids are small and have few distinct layouts, so this shows that the implementation learns, not that the policy generalises.

```bash
python project-b-game-agent/src/benchmark_ppo.py --env MiniGrid-DoorKey-5x5-v0 --total_timesteps 204800
```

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

### Project C: Hybrid Retrieval and Encoder Fine-tuning
**Skills:** Hybrid Retrieval, BM25, FAISS, Sentence Transformers, Contrastive Fine-tuning, Evaluation

- Hybrid retriever: BM25 + dense vectors + Reciprocal Rank Fusion, FAISS flat (exact) inner-product index
- Metrics: MRR, NDCG@K, Recall@K, Precision@K
- Held-out benchmark with a fine-tuned encoder, paired bootstrap intervals and error analysis
- A separate script fine-tunes the encoder on preference feedback with a DPO-style loss
- Retrieval only: there is no answer-generation step

**BEIR SciFact**: 5,183 abstracts. The 807 training queries are split into 657 to fit and 150 to choose the epoch; the 300 test queries are used only for the report. Full output, including per-split metrics, is in [`results/scifact.json`](project-c-research-assistant/results/scifact.json).

| System (test) | NDCG@10 | Recall@10 | Recall@100 | MRR@10 |
|---|---|---|---|---|
| BM25, whitespace split (previous code) | 0.560 | 0.686 | 0.793 | 0.524 |
| BM25, word tokens | 0.652 | 0.774 | 0.873 | 0.619 |
| Dense, MiniLM | 0.645 | 0.783 | 0.925 | 0.605 |
| Hybrid RRF | 0.687 | 0.813 | 0.957 | 0.653 |
| Dense, MiniLM fine-tuned | 0.703 | 0.860 | 0.955 | 0.658 |
| Hybrid RRF, fine-tuned | 0.713 | 0.829 | 0.969 | 0.682 |

What the numbers say:

- **The tokenizer mattered more than fusion.** Splitting on whitespace left punctuation on words and cost BM25 0.09 NDCG@10 (0.57 to 0.62 on dev as well). The retriever now uses word tokens.
- **BM25 and the untrained encoder are tied** (difference 0.007, interval -0.031 to 0.044). Fusing them beats the encoder alone by 0.042 (0.013 to 0.071).
- **Fine-tuning is the clearest gain.** Against the untrained encoder, 60 test queries improve, 28 get worse and 212 are unchanged; queries with nothing relevant in the top 10 fall from 62 to 38. The largest regressions and gains are listed in the results file.
- **Fusion after fine-tuning is not a clear win.** It is slightly ahead of the fine-tuned encoder on test but behind it on dev (0.682 against 0.700 NDCG@10), and behind on Recall@10.

Limits: one fine-tuning seed, one dataset, abstracts indexed whole, and the best epoch was the last one tried.

```bash
python project-c-research-assistant/src/benchmark_scifact.py   # fine-tunes on CPU
python project-c-research-assistant/src/evaluate.py            # 12-document smoke set
python project-c-research-assistant/src/dpo_retriever.py       # DPO-style fine-tune on feedback
```

#### Model card: fine-tuned SciFact encoder

- **Base model:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0)
- **Training:** in-batch-negatives contrastive loss (InfoNCE, scale 20) on 747 (claim, relevant abstract) pairs; AdamW, learning rate 2e-5, batch 32, 3 epochs, 256 tokens, seed 42
- **Intended use:** studying retrieval fine-tuning on scientific claims. Not for judging whether a claim is true
- **Weights:** not committed; the benchmark recreates them

#### Data card: BEIR SciFact

- **Source:** [`BeIR/scifact`](https://huggingface.co/datasets/BeIR/scifact) and [`BeIR/scifact-qrels`](https://huggingface.co/datasets/BeIR/scifact-qrels), pinned by revision in the script; derived from [SciFact](https://github.com/allenai/scifact)
- **Content:** expert-written scientific claims and research abstracts, mostly biomedical; relevance is binary
- **Licence:** the Hugging Face card says CC BY-SA 4.0; the original project releases claims under CC BY 4.0 and abstracts under ODC-By 1.0
- **Known issue:** two test claims also appear, word for word, under different ids in train. Both are removed from training
- **Biases:** English only, one domain; an abstract not marked relevant may still be relevant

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

Tests that need PyTorch or FAISS are skipped when those are not installed. CI installs CPU-only PyTorch, runs the tests, checks that the untrained SciFact metrics still match the committed results, checks that PPO still solves Empty-5x5, and runs one DPO retriever epoch.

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
│       ├── benchmark_ppo.py # Multi-seed evaluation against random actions
│       ├── visualize.py     # Agent visualization (live, GIF, frames)
│       └── record_all.py    # Batch recording of all trained agents
│   └── demos/               # Trained agent GIFs
├── project-c-research-assistant/
│   └── src/
│       ├── retriever.py     # Hybrid retrieval + feedback store
│       ├── evaluate.py      # Retrieval evaluation (MRR, NDCG, Recall)
│       ├── benchmark_scifact.py # Held-out benchmark and fine-tuning
│       └── dpo_retriever.py # DPO fine-tuning for dense retriever
├── tests/
├── pyproject.toml
└── requirements.txt
```
