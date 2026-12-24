"""
Retrieval Evaluation — Metrics and benchmarking for the hybrid retriever.

Implements:
- MRR (Mean Reciprocal Rank)
- NDCG@K (Normalized Discounted Cumulative Gain)
- Recall@K
- Precision@K
- Comparative evaluation: BM25 vs Dense vs Hybrid

Usage:
    python evaluate.py                    # Run on built-in eval set
    python evaluate.py --eval_data path   # Run on custom eval data
"""

import argparse
import json
import math
import time
from dataclasses import dataclass

import numpy as np
from retriever import Document, HybridRetriever


@dataclass
class EvalQuery:
    """A query with known relevant document IDs."""
    query: str
    relevant_ids: list[str]


def mrr(results_per_query: list[list[str]], relevant_per_query: list[set[str]]) -> float:
    """Mean Reciprocal Rank.

    For each query, find the rank of the first relevant document.
    MRR = mean(1/rank_of_first_relevant) across all queries.
    """
    reciprocal_ranks = []
    for results, relevant in zip(results_per_query, relevant_per_query, strict=True):
        rr = 0.0
        for rank, doc_id in enumerate(results, 1):
            if doc_id in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)
    return float(np.mean(reciprocal_ranks))


def ndcg_at_k(results_per_query: list[list[str]], relevant_per_query: list[set[str]], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K.

    Measures ranking quality: rewards relevant docs at higher positions.
    """
    ndcg_scores = []
    for results, relevant in zip(results_per_query, relevant_per_query, strict=True):
        # DCG
        dcg = 0.0
        for i, doc_id in enumerate(results[:k]):
            rel = 1.0 if doc_id in relevant else 0.0
            dcg += rel / math.log2(i + 2)  # i+2 because log2(1) = 0

        # Ideal DCG (all relevant docs ranked first)
        n_relevant = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(n_relevant))

        ndcg_scores.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(ndcg_scores))


def recall_at_k(results_per_query: list[list[str]], relevant_per_query: list[set[str]], k: int) -> float:
    """Recall@K — fraction of relevant docs found in top K results."""
    recalls = []
    for results, relevant in zip(results_per_query, relevant_per_query, strict=True):
        found = sum(1 for doc_id in results[:k] if doc_id in relevant)
        recalls.append(found / len(relevant) if relevant else 0.0)
    return float(np.mean(recalls))


def precision_at_k(results_per_query: list[list[str]], relevant_per_query: list[set[str]], k: int) -> float:
    """Precision@K — fraction of top K results that are relevant."""
    precisions = []
    for results, relevant in zip(results_per_query, relevant_per_query, strict=True):
        found = sum(1 for doc_id in results[:k] if doc_id in relevant)
        precisions.append(found / k)
    return float(np.mean(precisions))


# Built-in evaluation dataset — covers typical ML/AI research queries
EVAL_DOCUMENTS = [
    Document(id="1", text="Transformers use self-attention mechanisms to process sequences in parallel, unlike RNNs which process sequentially. The attention mechanism computes weighted sums of value vectors based on query-key compatibility.", title="Attention Is All You Need"),
    Document(id="2", text="BERT is a bidirectional transformer pre-trained on masked language modeling and next sentence prediction. It achieves state-of-the-art results on 11 NLP benchmarks.", title="BERT Paper"),
    Document(id="3", text="GPT-2 is a large transformer language model trained on WebText. It generates coherent text through autoregressive decoding and demonstrates zero-shot task transfer.", title="GPT-2 Paper"),
    Document(id="4", text="Reinforcement learning from human feedback (RLHF) aligns language models with human preferences using reward models trained on comparison data.", title="RLHF Overview"),
    Document(id="5", text="Retrieval-augmented generation (RAG) combines a retriever with a generator to ground language model outputs in retrieved evidence, reducing hallucination.", title="RAG Paper"),
    Document(id="6", text="Low-rank adaptation (LoRA) enables efficient fine-tuning by adding trainable low-rank matrices to frozen pre-trained weights, reducing trainable parameters by 10000x.", title="LoRA Paper"),
    Document(id="7", text="The mixture of experts (MoE) architecture uses a gating network to route inputs to specialized expert sub-networks, enabling sparse computation at scale.", title="MoE Architecture"),
    Document(id="8", text="Direct preference optimization (DPO) simplifies RLHF by treating alignment as a classification task on preference pairs, eliminating the need for a separate reward model.", title="DPO Paper"),
    Document(id="9", text="Flash Attention computes exact attention with O(N) memory instead of O(N^2) by tiling the computation and avoiding materializing the full attention matrix.", title="Flash Attention"),
    Document(id="10", text="Proximal Policy Optimization (PPO) is a policy gradient method that uses a clipped surrogate objective to prevent large policy updates, improving training stability.", title="PPO Algorithm"),
    Document(id="11", text="Byte Pair Encoding (BPE) is a subword tokenization algorithm that iteratively merges the most frequent character pairs to build a vocabulary.", title="BPE Tokenization"),
    Document(id="12", text="Contrastive learning trains encoders by pulling positive pairs together and pushing negative pairs apart in embedding space. SimCLR and CLIP are prominent examples.", title="Contrastive Learning"),
]

EVAL_QUERIES = [
    EvalQuery(query="How does self-attention work in transformers?", relevant_ids=["1", "9"]),
    EvalQuery(query="What is RLHF and how does it align language models?", relevant_ids=["4", "8"]),
    EvalQuery(query="efficient fine-tuning methods for large models", relevant_ids=["6"]),
    EvalQuery(query="How does RAG reduce hallucination?", relevant_ids=["5"]),
    EvalQuery(query="policy gradient reinforcement learning algorithms", relevant_ids=["10", "4"]),
    EvalQuery(query="subword tokenization for NLP", relevant_ids=["11"]),
    EvalQuery(query="scaling language models with sparse computation", relevant_ids=["7"]),
    EvalQuery(query="bidirectional pre-training for NLP", relevant_ids=["2"]),
    EvalQuery(query="autoregressive text generation", relevant_ids=["3"]),
    EvalQuery(query="learning representations without labels", relevant_ids=["12"]),
]


def evaluate_retriever(
    retriever: HybridRetriever,
    queries: list[EvalQuery],
    methods: list[str] = None,
    top_k: int = 5,
) -> dict[str, dict[str, float]]:
    """Run evaluation across retrieval methods.

    Returns dict of method -> metrics.
    """
    if methods is None:
        methods = ["bm25", "dense", "hybrid"]
    results = {}

    for method in methods:
        t0 = time.time()
        results_per_query = []
        relevant_per_query = []

        for eq in queries:
            search_results = retriever.search(eq.query, top_k=top_k, method=method)
            result_ids = [doc.id for doc, _ in search_results]
            results_per_query.append(result_ids)
            relevant_per_query.append(set(eq.relevant_ids))

        elapsed = time.time() - t0

        metrics = {
            "MRR": mrr(results_per_query, relevant_per_query),
            "NDCG@3": ndcg_at_k(results_per_query, relevant_per_query, 3),
            "NDCG@5": ndcg_at_k(results_per_query, relevant_per_query, 5),
            "Recall@3": recall_at_k(results_per_query, relevant_per_query, 3),
            "Recall@5": recall_at_k(results_per_query, relevant_per_query, 5),
            "Precision@3": precision_at_k(results_per_query, relevant_per_query, 3),
            "Precision@5": precision_at_k(results_per_query, relevant_per_query, 5),
            "Latency (ms)": elapsed / len(queries) * 1000,
        }

        results[method] = metrics

    return results


def print_results(results: dict[str, dict[str, float]]):
    """Pretty-print evaluation results as a comparison table."""
    methods = list(results.keys())
    metrics = list(results[methods[0]].keys())

    # Header
    col_width = 14
    header = f"{'Metric':<18}" + "".join(f"{m:>{col_width}}" for m in methods)
    print(header)
    print("-" * len(header))

    # Rows
    for metric in metrics:
        row = f"{metric:<18}"
        values = [results[m][metric] for m in methods]
        best_val = max(values) if "Latency" not in metric else min(values)

        for m in methods:
            val = results[m][metric]
            fmt = f"{val:>{col_width}.4f}" if "Latency" not in metric else f"{val:>{col_width}.1f}"
            if val == best_val:
                fmt = fmt.rstrip() + " *"
                fmt = f"{fmt:>{col_width + 2}}"
            row += fmt[:col_width + 2] if val == best_val else fmt
        print(row)


def main(args):
    print("Initializing retriever...")
    retriever = HybridRetriever(model_name=args.model)
    retriever.add_documents(EVAL_DOCUMENTS)

    queries = EVAL_QUERIES
    if args.eval_data:
        with open(args.eval_data) as f:
            raw = json.load(f)
        queries = [EvalQuery(**q) for q in raw]
        print(f"Loaded {len(queries)} queries from {args.eval_data}")

    print(f"\nEvaluating {len(queries)} queries (top_k={args.top_k})...")
    print("=" * 70)

    results = evaluate_retriever(retriever, queries, top_k=args.top_k)
    print_results(results)

    # Show sample results for qualitative inspection
    if args.show_samples > 0:
        print(f"\n{'=' * 70}")
        print("Sample results (hybrid, top 3):")
        print(f"{'=' * 70}")
        for eq in queries[: args.show_samples]:
            print(f"\nQuery: {eq.query}")
            print(f"  Relevant: {eq.relevant_ids}")
            search_results = retriever.search(eq.query, top_k=3, method="hybrid")
            for doc, score in search_results:
                marker = "HIT" if doc.id in eq.relevant_ids else "   "
                print(f"  [{marker}] [{score:.4f}] {doc.id}: {doc.title}")

    # Save results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--model", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--eval_data", type=str, default=None, help="Custom eval queries JSON")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--show_samples", type=int, default=3)
    parser.add_argument("--output", type=str, default=None, help="Save results JSON")
    args = parser.parse_args()
    main(args)
