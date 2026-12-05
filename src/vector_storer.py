# imports
from qdrant_client import QdrantClient, models


from src.config import settings
from src.logger import logger
from src.schemas import JobDocument
from src.embedder import EmbeddingResult


class QdrantStore:
    def __init__(self):
        self.client = QdrantClient(
            api_key=settings.qdrant_api_key.get_secret_value(), url=settings.qdrant_url,timeout=60
        )
        self.collection_name = settings.qdrant_collection_name
        self.dense_model_dim = settings.dense_model_dim

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(collection_name=self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.dense_model_dim, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            logger.info(f"created collection{self.collection_name}")

    def upsert_jobs(
        self,
        jobs: list[JobDocument],
        embeddings: list[EmbeddingResult],
        batch_size: int = 8,
    ) -> None:
        # collection ensuring
        self.ensure_collection()
        # length matching
        if len(jobs) != len(embeddings):
            raise ValueError("len of jobs not equal len of embeddings!")
        # points
        points = [
            models.PointStruct(
                id=job.point_id,
                vector={
                    "dense": emb.dense,
                    "sparse": models.SparseVector(
                        indices=emb.sparse_indices, values=emb.sparse_values
                    ),
                },
                payload=job.to_payload(),
            )
            for job, emb in zip(jobs, embeddings)
        ]

        # upsert on batches
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )
        logger.info(f"Upserted {len(points)} jobs into '{self.collection_name}'")

    def search_hybrid(
        self,
        query_emb: EmbeddingResult,
        limit: int = 5,
    ) -> list[models.ScoredPoint]:
        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=query_emb.dense,
                    using="dense",
                    limit=max(limit * 2, 20),
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=query_emb.sparse_indices,
                        values=query_emb.sparse_values,
                    ),
                    using="sparse",
                    limit=max(limit * 2, 20),
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return results.points
