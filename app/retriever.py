"""In-memory vector search over the document chunks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunking import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class Retriever:
    """Cosine-similarity search.

    All chunk vectors are L2-normalised once, so a dot product is the cosine
    similarity. With twelve small documents an in-memory numpy index is faster
    and simpler than any external vector database.
    """

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != vectors.shape[0]:
            raise ValueError("Number of chunks and vectors does not match")
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query))
        if norm:
            query = query / norm
        scores = self.vectors @ query
        order = np.argsort(-scores)[:top_k]
        return [
            SearchResult(chunk=self.chunks[int(i)], score=float(scores[int(i)]))
            for i in order
        ]
