#done by Gemini
import random
import time
from dataclasses import dataclass

from qdrant_client import models

from src.embedder import EmbeddingResult, HybridEmbedder
from src.logger import logger
from src.vector_storer import QdrantStore


@dataclass
class EvalMetrics:
    strategy: str
    recall_at_k: float
    mrr_at_k: float
    avg_latency_ms: float


def build_synthetic_cv_query(payload: dict) -> str:
    """Create a CV-style query from job fields without leaking the exact job title."""
    skills = str(payload.get("skills", "")).strip()
    experience = str(payload.get("experience", "")).strip()
    description = str(payload.get("description", "")).strip()

    # Skip the opening lines of description where the job title is usually repeated
    desc_slice = description[150:850] if len(description) > 250 else description

    parts = [
        f"Technical Skills: {skills}" if skills and skills != "N/A" else "",
        f"Experience: {experience}" if experience and experience != "N/A" else "",
        f"Relevant Work & Responsibilities: {desc_slice}" if desc_slice else "",
    ]
    return "\n".join(part for part in parts if part)[:2500]


def search_dense_only(
    store: QdrantStore, query_emb: EmbeddingResult, limit: int
) -> list[str]:
    points = store.client.query_points(
        collection_name=store.collection_name,
        query=query_emb.dense,
        using="dense",
        limit=limit,
        with_payload=False,
    ).points
    return [str(p.id) for p in points]


def search_sparse_only(
    store: QdrantStore, query_emb: EmbeddingResult, limit: int
) -> list[str]:
    points = store.client.query_points(
        collection_name=store.collection_name,
        query=models.SparseVector(
            indices=query_emb.sparse_indices,
            values=query_emb.sparse_values,
        ),
        using="sparse",
        limit=limit,
        with_payload=False,
    ).points
    return [str(p.id) for p in points]


def search_hybrid_ids(
    store: QdrantStore, query_emb: EmbeddingResult, limit: int
) -> list[str]:
    points = store.search_hybrid(query_emb=query_emb, limit=limit)
    return [str(p.id) for p in points]


def evaluate_strategy(
    name: str,
    search_fn,
    store: QdrantStore,
    dataset: list[tuple[str, EmbeddingResult]],
    k: int = 5,
) -> EvalMetrics:
    hits = 0
    reciprocal_ranks = 0.0
    total_ms = 0.0

    for target_id, query_emb in dataset:
        start = time.perf_counter()
        retrieved_ids = search_fn(store, query_emb, k)
        total_ms += (time.perf_counter() - start) * 1000

        if target_id in retrieved_ids:
            hits += 1
            rank = retrieved_ids.index(target_id) + 1
            reciprocal_ranks += 1.0 / rank

    n = len(dataset)
    return EvalMetrics(
        strategy=name,
        recall_at_k=(hits / n) * 100,
        mrr_at_k=reciprocal_ranks / n,
        avg_latency_ms=total_ms / n,
    )


def main(sample_size: int = 50, top_k: int = 5) -> None:
    store = QdrantStore()
    embedder = HybridEmbedder()

    # Scroll a pool of points and take a reproducible random sample
    points, _ = store.client.scroll(
        collection_name=store.collection_name,
        limit=300,
        with_payload=True,
        with_vectors=False,
    )
    rng = random.Random(42)
    sampled_points = rng.sample(points, k=min(sample_size, len(points)))

    logger.info(f"Building {len(sampled_points)} synthetic CV queries...")
    eval_dataset: list[tuple[str, EmbeddingResult]] = []
    for pt in sampled_points:
        query_text = build_synthetic_cv_query(pt.payload or {})
        if len(query_text.strip()) < 50:
            continue
        query_emb = embedder.embed_text(query_text)
        eval_dataset.append((str(pt.id), query_emb))

    strategies = [
        ("Dense Only (Jina V2)", search_dense_only),
        ("Sparse Only (BM25)", search_sparse_only),
        ("Hybrid (Dense + Sparse + RRF)", search_hybrid_ids),
    ]

    results = [
        evaluate_strategy(name, fn, store, eval_dataset, k=top_k)
        for name, fn in strategies
    ]

    print(f"\n=== Retrieval Benchmark (N={len(eval_dataset)}, Top-{top_k}) ===\n")
    print(f"| {'Retrieval Strategy':<31} | {'Recall@5':>8} | {'MRR@5':>7} | {'Avg Latency':>11} |")
    print(f"| :{'-'*30} | :{'-'*6}: | :{'-'*5}: | :{'-'*9}: |")
    for r in results:
        print(
            f"| {r.strategy:<31} | {r.recall_at_k:>7.1f}% | {r.mrr_at_k:>7.4f} | {r.avg_latency_ms:>8.1f} ms |"
        )


if __name__ == "__main__":
    main()

#=== Retrieval Benchmark (N=50, Top-5) ===

# | Retrieval Strategy              | Recall@5 |   MRR@5 | Avg Latency |
# | :------------------------------ | :------: | :-----: | :---------: |
# | Dense Only (Jina V2)            |    98.0% |  0.9147 |    415.4 ms |
# | Sparse Only (BM25)              |   100.0% |  1.0000 |     91.7 ms |
# | Hybrid (Dense + Sparse + RRF)   |   100.0% |  0.9900 |    500.4 ms |
