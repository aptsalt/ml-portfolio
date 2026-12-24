"""
DPO Training for Retriever — Fine-tune dense retriever using preference feedback.

Uses feedback from FeedbackStore to create preference pairs:
- Chosen: query-document pairs with high ratings
- Rejected: query-document pairs with low ratings

Trains the sentence-transformer encoder using a DPO-style contrastive loss,
pushing the model to rank preferred documents higher.

Reference: Rafailov et al., 2023 — applied to retriever fine-tuning.

Usage:
    python dpo_retriever.py --feedback_path data/feedback.jsonl
    python dpo_retriever.py --feedback_path data/feedback.jsonl --epochs 5 --lr 2e-5
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from retriever import Document, FeedbackStore
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import batch_to_device
from torch.utils.data import Dataset


class RetrieverPreferenceDataset(Dataset):
    """Dataset of (query, chosen_doc, rejected_doc) triples from feedback.

    For each query where we have both good and bad feedback,
    create contrastive pairs for DPO training.
    """

    def __init__(self, feedback_path: str, documents: list[Document], tokenizer_fn):
        self.tokenizer_fn = tokenizer_fn
        self.pairs = []

        store = FeedbackStore(feedback_path)
        preference_pairs = store.get_preference_pairs(threshold=3)

        for pair in preference_pairs:
            query = pair["query"]
            chosen_text = pair["chosen"]
            rejected_text = pair["rejected"]

            self.pairs.append({
                "query": query,
                "chosen": chosen_text,
                "rejected": rejected_text,
            })

        print(f"Retriever DPO dataset: {len(self.pairs)} preference pairs")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        return self.pairs[idx]


def contrastive_dpo_loss(
    query_emb: torch.Tensor,
    chosen_emb: torch.Tensor,
    rejected_emb: torch.Tensor,
    ref_query_emb: torch.Tensor,
    ref_chosen_emb: torch.Tensor,
    ref_rejected_emb: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict]:
    """DPO-style contrastive loss for retriever.

    Instead of log-probs, uses cosine similarity as the reward signal.

    L = -log(sigmoid(beta * ((sim(q,chosen) - sim(q,rejected)) - (sim_ref(q,chosen) - sim_ref(q,rejected)))))
    """
    # Policy similarities
    policy_chosen_sim = F.cosine_similarity(query_emb, chosen_emb, dim=-1)
    policy_rejected_sim = F.cosine_similarity(query_emb, rejected_emb, dim=-1)

    # Reference similarities
    ref_chosen_sim = F.cosine_similarity(ref_query_emb, ref_chosen_emb, dim=-1)
    ref_rejected_sim = F.cosine_similarity(ref_query_emb, ref_rejected_emb, dim=-1)

    # DPO logits
    policy_margin = policy_chosen_sim - policy_rejected_sim
    ref_margin = ref_chosen_sim - ref_rejected_sim

    logits = beta * (policy_margin - ref_margin)
    loss = -F.logsigmoid(logits).mean()

    with torch.no_grad():
        accuracy = (logits > 0).float().mean()
        avg_margin = policy_margin.mean()

    metrics = {
        "loss": loss.item(),
        "accuracy": accuracy.item(),
        "margin": avg_margin.item(),
        "chosen_sim": policy_chosen_sim.mean().item(),
        "rejected_sim": policy_rejected_sim.mean().item(),
    }

    return loss, metrics


def generate_synthetic_feedback(output_path: str, n_entries: int = 100):
    """Generate synthetic feedback data for testing the pipeline."""
    queries_and_responses = [
        ("How does self-attention work?",
         "Self-attention computes weighted sums of value vectors using query-key compatibility scores, enabling the model to focus on relevant parts of the input.",
         5),
        ("How does self-attention work?",
         "It's a type of attention.",
         1),
        ("What is RLHF?",
         "RLHF trains a reward model on human preferences, then uses PPO to optimize the language model policy against that reward signal.",
         5),
        ("What is RLHF?",
         "RLHF is reinforcement learning.",
         2),
        ("Explain backpropagation.",
         "Backpropagation computes gradients of the loss with respect to each weight by applying the chain rule recursively from the output layer to the input.",
         4),
        ("Explain backpropagation.",
         "It goes backwards through the network.",
         1),
        ("What is transfer learning?",
         "Transfer learning pre-trains a model on a large dataset, then fine-tunes it on a smaller target task, leveraging learned representations for better performance with less data.",
         5),
        ("What is transfer learning?",
         "Using a model trained on one thing for another thing.",
         2),
    ]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for i in range(n_entries):
            q, resp, rating = queries_and_responses[i % len(queries_and_responses)]
            entry = {"query": q, "doc_ids": ["1"], "response": resp, "rating": rating}
            f.write(json.dumps(entry) + "\n")

    print(f"Generated {n_entries} synthetic feedback entries at {output_path}")
    return output_path


def train_dpo_retriever(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load policy encoder (trainable)
    print(f"Loading encoder: {args.model}")
    policy_encoder = SentenceTransformer(args.model, device=device)

    # Load reference encoder (frozen)
    ref_encoder = SentenceTransformer(args.model, device=device)
    for param in ref_encoder.parameters():
        param.requires_grad = False
    ref_encoder.eval()
    print("Reference encoder created (frozen)")

    # Data
    feedback_path = args.feedback_path
    if not Path(feedback_path).exists():
        feedback_path = generate_synthetic_feedback(feedback_path)

    # Load preference pairs from feedback store
    store = FeedbackStore(feedback_path)
    pairs = store.get_preference_pairs(threshold=3)

    if len(pairs) == 0:
        print("No preference pairs found. Generating synthetic data...")
        feedback_path = generate_synthetic_feedback(feedback_path, n_entries=200)
        store = FeedbackStore(feedback_path)
        pairs = store.get_preference_pairs(threshold=3)

    print(f"Training on {len(pairs)} preference pairs")

    # Optimizer
    optimizer = torch.optim.AdamW(
        policy_encoder.parameters(),
        lr=args.lr,
        weight_decay=0.01,
    )

    # Training loop
    print(f"\nDPO retriever training for {args.epochs} epochs (beta={args.beta})")
    print("-" * 60)

    best_loss = float("inf")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        t0 = time.time()
        epoch_loss = 0.0
        epoch_acc = 0.0
        n_batches = 0

        # Shuffle pairs
        indices = np.random.permutation(len(pairs))

        for start in range(0, len(pairs), args.batch_size):
            batch_idx = indices[start:start + args.batch_size]
            batch_pairs = [pairs[i] for i in batch_idx]

            queries = [p["query"] for p in batch_pairs]
            chosen_texts = [p["chosen"] for p in batch_pairs]
            rejected_texts = [p["rejected"] for p in batch_pairs]

            # Encode with policy (trainable — use preprocess + forward for grad tracking)
            all_texts = queries + chosen_texts + rejected_texts
            features = batch_to_device(policy_encoder.preprocess(all_texts), device)
            embeddings = policy_encoder(features)["sentence_embedding"]
            embeddings = F.normalize(embeddings, p=2, dim=-1)

            n = len(queries)
            query_emb = embeddings[:n]
            chosen_emb = embeddings[n:2*n]
            rejected_emb = embeddings[2*n:]

            # Encode with reference (frozen, .encode() is fine here)
            with torch.no_grad():
                ref_query_emb = ref_encoder.encode(queries, convert_to_tensor=True, normalize_embeddings=True)
                ref_chosen_emb = ref_encoder.encode(chosen_texts, convert_to_tensor=True, normalize_embeddings=True)
                ref_rejected_emb = ref_encoder.encode(rejected_texts, convert_to_tensor=True, normalize_embeddings=True)

            loss, metrics = contrastive_dpo_loss(
                query_emb, chosen_emb, rejected_emb,
                ref_query_emb, ref_chosen_emb, ref_rejected_emb,
                beta=args.beta,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_encoder.parameters(), 1.0)
            optimizer.step()

            epoch_loss += metrics["loss"]
            epoch_acc += metrics["accuracy"]
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        avg_acc = epoch_acc / n_batches
        dt = time.time() - t0

        print(
            f"epoch {epoch+1}/{args.epochs} | "
            f"loss {avg_loss:.4f} | "
            f"acc {avg_acc:.2f} | "
            f"{dt:.1f}s"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            policy_encoder.save(str(output_dir / "best_retriever"))
            print(f"  Saved best model (loss={best_loss:.4f})")

    # Final save
    policy_encoder.save(str(output_dir / "final_retriever"))
    print(f"\nDPO retriever training complete. Best loss: {best_loss:.4f}")
    print(f"Model saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DPO Training for Retriever")

    parser.add_argument("--model", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--feedback_path", type=str, default="project-c-research-assistant/data/feedback.jsonl")
    parser.add_argument("--output_dir", type=str, default="project-c-research-assistant/checkpoints")

    # DPO
    parser.add_argument("--beta", type=float, default=0.1)

    # Training
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)

    args = parser.parse_args()
    train_dpo_retriever(args)
