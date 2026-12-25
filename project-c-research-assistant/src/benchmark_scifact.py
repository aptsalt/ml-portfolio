"""
Held-out retrieval benchmark on BEIR SciFact (5,183 abstracts).

Splits:
- train qrels (809 queries, minus any repeated in test) are shuffled with a fixed seed into a fit part and a dev part.
- test qrels (300 queries) are only used for the final report.

Systems: BM25 (the retriever's word tokenizer, and the whitespace split it used before),
dense MiniLM, hybrid RRF, and MiniLM fine-tuned on the fit part with an
in-batch-negatives contrastive loss. The number of epochs is picked on dev.

Usage (CPU):
    python project-c-research-assistant/src/benchmark_scifact.py
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from evaluate import mrr, ndcg_at_k, recall_at_k
from rank_bm25 import BM25Okapi
from retriever import Document, HybridRetriever
from sentence_transformers.util import batch_to_device

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATASET = "BeIR/scifact"
CORPUS_REVISION = "b3b5335604bf5ee3c4447671af975ea25143d4f5"
QRELS_REVISION = "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"
TOP_K = 100


def load_scifact():
    corpus = load_dataset(DATASET, "corpus", split="corpus", revision=CORPUS_REVISION)
    queries = load_dataset(DATASET, "queries", split="queries", revision=CORPUS_REVISION)
    docs = [Document(id=str(r["_id"]), text=f"{r['title']} {r['text']}", title=r["title"]) for r in corpus]
    query_text = {str(r["_id"]): r["text"] for r in queries}

    qrels = {}
    for split in ("train", "test"):
        relevant: dict[str, set[str]] = {}
        for r in load_dataset(f"{DATASET}-qrels", split=split, revision=QRELS_REVISION):
            if r["score"] > 0:
                relevant.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
        qrels[split] = relevant
    return docs, query_text, qrels


def split_fit_dev(train_qrels: dict, seed: int, dev_size: int = 150) -> tuple[list[str], list[str]]:
    """Deterministic fit/dev split of the training query ids."""
    ids = sorted(train_qrels, key=int)
    random.Random(seed).shuffle(ids)
    return ids[dev_size:], ids[:dev_size]


def drop_test_duplicates(train_qrels: dict, test_qrels: dict, query_text: dict) -> dict:
    """Remove training queries whose text also appears in the test split."""

    def norm(q):
        return " ".join(query_text[q].lower().split())

    test_texts = {norm(q) for q in test_qrels}
    return {q: docs for q, docs in train_qrels.items() if norm(q) not in test_texts}


def evaluate(rank, query_ids, query_text, relevant) -> tuple[dict, dict]:
    """Return mean metrics and per-query NDCG@10 for a `rank(query) -> doc ids` function."""
    ranked = [rank(query_text[q]) for q in query_ids]
    gold = [relevant[q] for q in query_ids]
    metrics = {
        "NDCG@10": ndcg_at_k(ranked, gold, 10),
        "Recall@10": recall_at_k(ranked, gold, 10),
        "Recall@100": recall_at_k(ranked, gold, 100),
        "MRR@10": mrr([r[:10] for r in ranked], gold),
    }
    per_query = {q: ndcg_at_k([r], [g], 10) for q, r, g in zip(query_ids, ranked, gold, strict=True)}
    return {k: round(v, 4) for k, v in metrics.items()}, per_query


def paired_bootstrap(a: dict, b: dict, seed: int, n: int = 10_000) -> dict:
    """95% interval for mean(b - a) over queries."""
    diff = np.array([b[q] - a[q] for q in a])
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean_diff": round(float(diff.mean()), 4), "ci95": [round(float(low), 4), round(float(high), 4)]}


def make_rankers(retriever: HybridRetriever) -> dict:
    ids = [d.id for d in retriever.documents]
    return {
        method: (lambda q, m=method: [d.id for d, _ in retriever.search(q, top_k=TOP_K, method=m)])
        for method in ("bm25", "dense", "hybrid")
    } | {"bm25_whitespace": bm25_whitespace_ranker(retriever.documents, ids)}


def bm25_whitespace_ranker(docs, ids):
    bm25 = BM25Okapi([d.text.lower().split() for d in docs])

    def rank(query: str) -> list[str]:
        scores = bm25.get_scores(query.lower().split())
        return [ids[i] for i in np.argsort(scores)[::-1][:TOP_K]]

    return rank


def train_one_epoch(model, optimizer, pairs, rng, batch_size: int) -> float:
    """InfoNCE over (query, positive abstract) pairs; other positives in the batch are negatives."""
    model.train()
    order = list(range(len(pairs)))
    rng.shuffle(order)
    losses = []
    for start in range(0, len(order) - batch_size + 1, batch_size):
        batch = [pairs[i] for i in order[start : start + batch_size]]
        embeddings = []
        for column in (0, 1):
            features = batch_to_device(model.tokenize([p[column] for p in batch]), model.device)
            embeddings.append(F.normalize(model(features)["sentence_embedding"], dim=-1))
        logits = embeddings[0] @ embeddings[1].T * 20.0
        # A document paired with two queries in one batch must not count as its own negative.
        doc_ids = [p[2] for p in batch]
        same_doc = torch.tensor([[x == y for y in doc_ids] for x in doc_ids])
        same_doc.fill_diagonal_(False)
        loss = F.cross_entropy(logits.masked_fill(same_doc, -1e9), torch.arange(len(batch)))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    return float(np.mean(losses))


def error_analysis(per_query_a, per_query_b, query_text, limit: int = 5) -> dict:
    def rows(ids):
        return [
            {"query": query_text[q], "before": round(per_query_a[q], 3), "after": round(per_query_b[q], 3)}
            for q in ids[:limit]
        ]

    delta = {q: per_query_b[q] - per_query_a[q] for q in per_query_a}
    ordered = sorted(delta, key=lambda q: (delta[q], int(q)))
    return {
        "improved": sum(d > 1e-9 for d in delta.values()),
        "worsened": sum(d < -1e-9 for d in delta.values()),
        "unchanged": sum(abs(d) <= 1e-9 for d in delta.values()),
        "zero_ndcg_before": sum(v == 0 for v in per_query_a.values()),
        "zero_ndcg_after": sum(v == 0 for v in per_query_b.values()),
        "largest_regressions": rows([q for q in ordered if delta[q] < 0]),
        "largest_gains": rows([q for q in ordered[::-1] if delta[q] > 0]),
    }


def check_against(test: dict, committed: dict, tolerance: float = 0.005) -> None:
    """Exit with an error if a recomputed test metric no longer matches the committed one."""
    moved = [
        f"{system} {name}: {committed[system][name]} -> {value}"
        for system, metrics in test.items()
        for name, value in metrics.items()
        if abs(value - committed[system][name]) > tolerance
    ]
    if moved:
        raise SystemExit("Retrieval metrics moved:\n" + "\n".join(moved))
    print(f"{len(test)} systems match the committed results")


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    docs, query_text, qrels = load_scifact()
    docs_by_id = {d.id: d for d in docs}
    # SciFact repeats a few claims under different ids across train and test.
    train_qrels = drop_test_duplicates(qrels["train"], qrels["test"], query_text)
    dropped = len(qrels["train"]) - len(train_qrels)
    qrels["train"] = train_qrels
    print(f"Dropped {dropped} training queries whose text is also a test query", flush=True)
    fit_ids, dev_ids = split_fit_dev(qrels["train"], args.seed)
    test_ids = sorted(qrels["test"], key=int)
    retriever = HybridRetriever(model_name=args.model)
    retriever.encoder.max_seq_length = args.max_seq_length
    retriever.add_documents(docs)

    results = {"test": {}, "dev": {}, "dev_by_epoch": []}
    per_query = {}
    for name, rank in make_rankers(retriever).items():
        results["dev"][name], _ = evaluate(rank, dev_ids, query_text, qrels["train"])
        results["test"][name], per_query[name] = evaluate(rank, test_ids, query_text, qrels["test"])
        print(name, results["test"][name], flush=True)

    if args.check:
        check_against(results["test"], json.loads(Path(args.output).read_text())["test"])
        return

    model = retriever.encoder
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    pairs = [
        (query_text[q], docs_by_id[d].text, d) for q in fit_ids for d in sorted(qrels["train"][q])
    ]
    dense = make_rankers(retriever)["dense"]
    dev_metrics, _ = evaluate(dense, dev_ids, query_text, qrels["train"])
    results["dev_by_epoch"].append({"epoch": 0, **dev_metrics})
    best_score, best_epoch, best_state = dev_metrics["NDCG@10"], 0, None
    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, optimizer, pairs, rng, args.batch_size)
        retriever.documents = []
        retriever.add_documents(docs)
        dense = make_rankers(retriever)["dense"]
        dev_metrics, _ = evaluate(dense, dev_ids, query_text, qrels["train"])
        results["dev_by_epoch"].append({"epoch": epoch, "loss": round(loss, 4), **dev_metrics})
        print("epoch", epoch, "loss", round(loss, 4), "dev", dev_metrics, flush=True)
        if dev_metrics["NDCG@10"] > best_score:
            best_score, best_epoch = dev_metrics["NDCG@10"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    retriever.documents = []
    retriever.add_documents(docs)
    rankers = make_rankers(retriever)
    for name in ("dense", "hybrid"):
        key = f"{name}_finetuned"
        results["dev"][key], _ = evaluate(rankers[name], dev_ids, query_text, qrels["train"])
        results["test"][key], per_query[key] = evaluate(rankers[name], test_ids, query_text, qrels["test"])
        print(key, results["test"][key], flush=True)

    results["config"] = {
        "dataset": DATASET,
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "selected_epoch": best_epoch,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_seq_length": args.max_seq_length,
        "corpus_docs": len(docs),
        "fit_queries": len(fit_ids),
        "fit_pairs": len(pairs),
        "dev_queries": len(dev_ids),
        "test_queries": len(test_ids),
        "torch": torch.__version__,
        "device": "cpu",
        "train_queries_dropped_as_test_duplicates": dropped,
    }
    results["ndcg10_vs_dense"] = {
        name: paired_bootstrap(per_query["dense"], values, args.seed)
        for name, values in per_query.items()
        if name != "dense"
    }
    results["error_analysis_dense_to_finetuned"] = error_analysis(
        per_query["dense"], per_query["dense_finetuned"], query_text
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_seq_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(RESULTS_DIR / "scifact.json"))
    parser.add_argument("--check", action="store_true", help="no training; verify the untrained results")
    main(parser.parse_args())
