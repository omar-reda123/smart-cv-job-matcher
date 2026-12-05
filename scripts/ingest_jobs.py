import json

from src.config import BASE_DIR
from src.embedder import HybridEmbedder
from src.logger import logger
from src.schemas import JobDocument
from src.vector_storer import QdrantStore

DATA_PATH = BASE_DIR / "data" / "jobs.json"
CHUNK_SIZE = 32


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Jobs file not found at {DATA_PATH}. Run fetch_hf_jobs.py first."
        )

    raw_jobs: list[dict] = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    jobs = [JobDocument(**item) for item in raw_jobs]
    logger.info(f"Loaded {len(jobs)} job documents from {DATA_PATH}")

    embedder = HybridEmbedder()
    store = QdrantStore()
    store.ensure_collection()

    total = len(jobs)
    for start in range(0, total, CHUNK_SIZE):
        batch_jobs = jobs[start : start + CHUNK_SIZE]
        texts = [job.to_embedding_text() for job in batch_jobs]

        embeddings = embedder.embed_batch(texts, batch_size=4)
        store.upsert_jobs(jobs=batch_jobs, embeddings=embeddings, batch_size=8)

        logger.info(f"Progress: {min(start + CHUNK_SIZE, total)}/{total} jobs uploaded.")


if __name__ == "__main__":
    main()