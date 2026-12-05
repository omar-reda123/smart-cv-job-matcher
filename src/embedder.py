# imports
import time
from dataclasses import dataclass
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding

from src.config import settings
from src.logger import logger


# output shape class
@dataclass(frozen=True)
class EmbeddingResult:
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


# embedder class
class HybridEmbedder:
    def __init__(
        self,
        sparse_model_name: str = settings.sparse_model,
        dense_model_name: str = settings.dense_model,
        cache_path: Path | str = settings.fastembed_cache_path,
    ) -> None:
        start = time.perf_counter()
        cache_dir = str(cache_path)
        self.dense_model = TextEmbedding(
            model_name=dense_model_name, cache_dir=cache_dir
        )
        self.sparse_model = SparseTextEmbedding(
            model_name=sparse_model_name, cache_dir=cache_dir
        )
        end = time.perf_counter()

        logger.info(
            "Loaded embedding models (%s, %s) in %.2f ms",
            dense_model_name,
            sparse_model_name,
            (end - start) * 1000,
        )

    def embed_batch(self, texts: list[str],batch_size: int = 8) -> list[EmbeddingResult]:
        # validation
        if not texts or any(not t.strip() for t in texts):
            raise ValueError("Text list is empty or contains empty elements!")
        # embedding
        start_dense = time.perf_counter()
        dense_vecs = list(self.dense_model.embed(texts,batch_size=batch_size))
        end_dense = time.perf_counter()

        start_sparse = time.perf_counter()
        sparse_vecs = list(self.sparse_model.embed(texts,batch_size=batch_size))
        end_sparse = time.perf_counter()

        logger.info(
            "Embedded %d text(s) | Dense: %.2f ms | Sparse: %.2f ms",
            len(texts),
            (end_dense - start_dense) * 1000,
            (end_sparse - start_sparse) * 1000,
        )

        # output
        return [
            EmbeddingResult(
                dense=d.tolist(),
                sparse_indices=s.indices.tolist(),
                sparse_values=s.values.tolist(),
            )
            for d, s in zip(dense_vecs, sparse_vecs, strict=True)
        ]

    def embed_text(self, text: str) -> EmbeddingResult:
        return self.embed_batch([text])[0]
