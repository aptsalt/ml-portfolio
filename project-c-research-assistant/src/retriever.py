"""
Hybrid Retriever — BM25 + Dense Vector Search with Reciprocal Rank Fusion.

Combines:
- BM25 (sparse, keyword-based) for exact term matching
- Sentence Transformers (dense, semantic) for meaning-based matching
- RRF (Reciprocal Rank Fusion) to merge both ranking lists

Reference: Cormack et al., 2009 — "Reciprocal Rank Fusion"
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens for BM25, so "cells." and "cells" are the same term."""
    return re.findall(r"\w+", text.lower())


@dataclass
class Document:
    """A document chunk with metadata."""

    id: str
    text: str
    title: str = ""
    source: str = ""
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class HybridRetriever:
    """BM25 + Dense retrieval with Reciprocal Rank Fusion."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        rrf_k: int = 60,
    ):
        self.model_name = model_name
        self.rrf_k = rrf_k

        # Dense encoder
        print(f"Loading embedding model: {model_name}")
        self.encoder = SentenceTransformer(model_name)
        self.embed_dim = self.encoder.get_embedding_dimension()

        # Storage
        self.documents: list[Document] = []
        self.bm25: BM25Okapi | None = None
        self.index: faiss.IndexFlatIP | None = None

    def add_documents(self, documents: list[Document]):
        """Index documents for both BM25 and dense search."""
        self.documents.extend(documents)

        # BM25: tokenize all documents
        tokenized = [tokenize(doc.text) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized)

        # Dense: encode and build FAISS index
        texts = [doc.text for doc in self.documents]
        embeddings = self.encoder.encode(texts, show_progress_bar=True, normalize_embeddings=True)

        self.index = faiss.IndexFlatIP(self.embed_dim)
        self.index.add(embeddings.astype(np.float32))

        print(f"Indexed {len(self.documents)} documents (BM25 + FAISS)")

    def _bm25_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """BM25 keyword search."""
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def _dense_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Dense semantic search via FAISS."""
        query_emb = self.encoder.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.index.search(query_emb, top_k)
        return [(int(indices[0][i]), float(scores[0][i])) for i in range(len(indices[0]))]

    def _reciprocal_rank_fusion(
        self,
        bm25_results: list[tuple[int, float]],
        dense_results: list[tuple[int, float]],
        top_k: int,
    ) -> list[tuple[int, float]]:
        """Merge rankings using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank_i)) for each ranking list.
        Higher k = less emphasis on top positions.
        """
        rrf_scores: dict[int, float] = {}

        for rank, (doc_id, _) in enumerate(bm25_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (self.rrf_k + rank + 1)

        for rank, (doc_id, _) in enumerate(dense_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (self.rrf_k + rank + 1)

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 5,
        method: str = "hybrid",
    ) -> list[tuple[Document, float]]:
        """Search documents.

        Args:
            query: Search query
            top_k: Number of results to return
            method: "hybrid" (BM25+Dense+RRF), "bm25", or "dense"
        """
        if method == "bm25":
            results = self._bm25_search(query, top_k)
        elif method == "dense":
            results = self._dense_search(query, top_k)
        else:
            bm25_results = self._bm25_search(query, top_k * 2)
            dense_results = self._dense_search(query, top_k * 2)
            results = self._reciprocal_rank_fusion(bm25_results, dense_results, top_k)

        return [(self.documents[idx], score) for idx, score in results]

    def save(self, path: str):
        """Save index to disk."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)

        # Save documents
        docs_data = [
            {"id": d.id, "text": d.text, "title": d.title, "source": d.source, "metadata": d.metadata}
            for d in self.documents
        ]
        with open(p / "documents.json", "w") as f:
            json.dump(docs_data, f)

        # Save FAISS index
        faiss.write_index(self.index, str(p / "faiss.index"))

        print(f"Saved index to {path}")

    def load(self, path: str):
        """Load index from disk."""
        p = Path(path)

        with open(p / "documents.json") as f:
            docs_data = json.load(f)

        self.documents = [Document(**d) for d in docs_data]

        # Rebuild BM25
        tokenized = [tokenize(doc.text) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized)

        # Load FAISS
        self.index = faiss.read_index(str(p / "faiss.index"))

        print(f"Loaded {len(self.documents)} documents from {path}")


class FeedbackStore:
    """Store user feedback for RLHF/DPO training later.

    Saves (query, retrieved_docs, response, rating) tuples.
    """

    def __init__(self, path: str = "data/feedback.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, query: str, doc_ids: list[str], response: str, rating: int):
        """Store a feedback entry.

        Args:
            query: User's question
            doc_ids: IDs of retrieved documents used
            response: Generated answer
            rating: User rating (1-5 or thumbs up/down as 1/5)
        """
        entry = {
            "query": query,
            "doc_ids": doc_ids,
            "response": response,
            "rating": rating,
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def get_preference_pairs(self, threshold: int = 3) -> list[dict]:
        """Generate preference pairs for DPO training.

        Groups by query, creates (chosen, rejected) pairs where:
        - chosen = response with rating >= threshold
        - rejected = response with rating < threshold
        """
        # Group feedback by query
        from collections import defaultdict

        groups = defaultdict(list)
        with open(self.path) as f:
            for line in f:
                entry = json.loads(line)
                groups[entry["query"]].append(entry)

        pairs = []
        for query, entries in groups.items():
            good = [e for e in entries if e["rating"] >= threshold]
            bad = [e for e in entries if e["rating"] < threshold]

            for g in good:
                for b in bad:
                    pairs.append(
                        {
                            "query": query,
                            "chosen": g["response"],
                            "rejected": b["response"],
                        }
                    )

        return pairs

    def count(self) -> int:
        if not self.path.exists():
            return 0
        with open(self.path) as f:
            return sum(1 for _ in f)


if __name__ == "__main__":
    # Quick validation with sample documents
    docs = [
        Document(id="1", text="Transformers use self-attention mechanisms to process sequences in parallel, unlike RNNs which process sequentially.", title="Attention Is All You Need"),
        Document(id="2", text="BERT is a bidirectional transformer that is pre-trained on masked language modeling and next sentence prediction.", title="BERT Paper"),
        Document(id="3", text="GPT-2 is a large transformer language model trained on WebText. It generates coherent text through autoregressive decoding.", title="GPT-2 Paper"),
        Document(id="4", text="Reinforcement learning from human feedback (RLHF) aligns language models with human preferences using reward models trained on comparison data.", title="RLHF Overview"),
        Document(id="5", text="Retrieval-augmented generation (RAG) combines a retriever with a generator to ground language model outputs in retrieved evidence.", title="RAG Paper"),
        Document(id="6", text="Low-rank adaptation (LoRA) enables efficient fine-tuning by adding trainable low-rank matrices to frozen pre-trained weights.", title="LoRA Paper"),
        Document(id="7", text="The mixture of experts (MoE) architecture uses a gating network to route inputs to specialized expert sub-networks.", title="MoE Architecture"),
        Document(id="8", text="Direct preference optimization (DPO) simplifies RLHF by treating alignment as a classification task on preference pairs.", title="DPO Paper"),
    ]

    retriever = HybridRetriever(model_name="all-MiniLM-L6-v2")
    retriever.add_documents(docs)

    queries = [
        "How does attention work in transformers?",
        "What is RLHF and how does it align models?",
        "efficient fine-tuning methods",
    ]

    for query in queries:
        print(f"\nQuery: {query}")
        results = retriever.search(query, top_k=3)
        for doc, score in results:
            print(f"  [{score:.4f}] {doc.title}: {doc.text[:80]}...")

    # Test feedback store
    print("\n--- Feedback Store ---")
    store = FeedbackStore("project-c-research-assistant/data/feedback.jsonl")
    store.add("How does attention work?", ["1"], "Attention computes weighted sums...", 5)
    store.add("How does attention work?", ["1"], "Attention is a neural network...", 2)
    print(f"Feedback entries: {store.count()}")

    pairs = store.get_preference_pairs()
    print(f"Preference pairs: {len(pairs)}")
    if pairs:
        print(f"  Example: chosen='{pairs[0]['chosen'][:50]}...' rejected='{pairs[0]['rejected'][:50]}...'")
