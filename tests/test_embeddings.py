from dataclasses import FrozenInstanceError, dataclass
from unittest.mock import patch

import numpy as np
import pytest

from src.embedder import EmbeddingResult, HybridEmbedder


@dataclass
class DummySparseEmbedding:
    indices: np.ndarray
    values: np.ndarray


class DummyDenseModel:
    def embed(self, texts: list[str]):
        for i, _ in enumerate(texts):
            yield np.array([float(i + 1), 0.5, 0.25], dtype=np.float32)


class DummySparseModel:
    def embed(self, texts: list[str]):
        for i, _ in enumerate(texts):
            yield DummySparseEmbedding(
                indices=np.array([10 + i, 20 + i], dtype=np.int64),
                values=np.array([0.75 + i, 1.25], dtype=np.float32),
            )


@pytest.fixture
def embedder() -> HybridEmbedder:
    with (
        patch("src.embedder.TextEmbedding", return_value=DummyDenseModel()),
        patch("src.embedder.SparseTextEmbedding", return_value=DummySparseModel()),
    ):
        return HybridEmbedder()


def test_embed_batch_returns_native_python_lists_in_order(
    embedder: HybridEmbedder,
) -> None:
    # Arrange
    texts = ["Python NLP Engineer", "Embedded C Firmware Developer"]

    # Act
    results = embedder.embed_batch(texts)

    # Assert
    assert len(results) == 2
    assert all(isinstance(res, EmbeddingResult) for res in results)
    assert results[0].dense != results[1].dense

    first = results[0]
    assert isinstance(first.dense, list)
    assert all(isinstance(x, float) for x in first.dense)
    assert isinstance(first.sparse_indices, list)
    assert all(isinstance(idx, int) for idx in first.sparse_indices)
    assert isinstance(first.sparse_values, list)
    assert all(isinstance(val, float) for val in first.sparse_values)
    assert len(first.sparse_indices) == len(first.sparse_values)


def test_embed_text_matches_single_item_batch(embedder: HybridEmbedder) -> None:
    # Arrange
    text = "Backend engineer with FastAPI and Qdrant experience"

    # Act
    single_result = embedder.embed_text(text)
    batch_result = embedder.embed_batch([text])[0]

    # Assert
    assert single_result == batch_result


def test_embedding_result_is_immutable(embedder: HybridEmbedder) -> None:
    # Arrange
    result = embedder.embed_text("Sample CV content")

    # Act & Assert
    with pytest.raises(FrozenInstanceError):
        result.dense = [0.0, 0.0, 0.0]  # type: ignore[misc]


def test_embed_batch_empty_list_raises_value_error(embedder: HybridEmbedder) -> None:
    # Arrange
    empty_texts: list[str] = []

    # Act & Assert
    with pytest.raises(ValueError, match="empty"):
        embedder.embed_batch(empty_texts)


def test_embed_batch_whitespace_element_raises_value_error(
    embedder: HybridEmbedder,
) -> None:
    # Arrange
    texts = ["Valid CV summary", "   \n\t  "]

    # Act & Assert
    with pytest.raises(ValueError, match="empty"):
        embedder.embed_batch(texts)


def test_embed_text_blank_string_raises_value_error(embedder: HybridEmbedder) -> None:
    # Arrange
    blank_text = "   "

    # Act & Assert
    with pytest.raises(ValueError, match="empty"):
        embedder.embed_text(blank_text)
