# imports
from dataclasses import dataclass
from pathlib import Path

from src.embedder import HybridEmbedder
from src.logger import logger
from src.parser import PDFParser
from src.vector_storer import QdrantStore


# dataclass to structure the ouput of Qdrant Hybrid search before LLM.
@dataclass(frozen=True)
class JobMatch:
    rank: int
    score: float
    title: str
    company: str
    skills: str
    experience: str
    description: str
    url: str


class JobMatcher:
    def __init__(self) -> None:
        self.parser = PDFParser()
        self.embedder = HybridEmbedder()
        self.store = QdrantStore()

    def match_text(self, cv_text: str, limit: int = 5) -> list[JobMatch]:
        clean_cv = cv_text.strip()
        clean_cv = clean_cv[:2500]  # not to be too long for embedding,search in qdrant.

        query_emb = self.embedder.embed_text(text=clean_cv)

        points = self.store.search_hybrid(query_emb=query_emb, limit=limit)

        matches: list[JobMatch] = []

        for idx, point in enumerate(points, start=1):
            payload = point.payload or {}
            matches.append(
                JobMatch(
                    rank=idx,
                    score=round(float(point.score), 4),
                    title=payload.get("title", "Unknown Title"),
                    company=payload.get("company", "Unknown Company"),
                    skills=payload.get("skills", ""),
                    experience=payload.get("experience", ""),
                    description=payload.get("description", ""),
                    url=payload.get("url", ""),
                )
            )

        logger.info(f"Matched {len(matches)} jobs")
        return matches

    def match_cv_bytes(
        self, file_bytes: bytes, filename: str, limit: int = 5
    ) -> list[JobMatch]:
        cv_text = self.parser.parse(file_bytes=file_bytes, filename=filename)
        return self.match_text(cv_text=cv_text, limit=limit)

    def match_cv(self, pdf_path: str | Path, limit: int = 5) -> list[JobMatch]:
        path = Path(pdf_path)
        return self.match_cv_bytes(
            file_bytes=path.read_bytes(), filename=path.name, limit=limit
        )
