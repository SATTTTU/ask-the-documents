"""The retrieval-augmented generation pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path

import numpy as np

from .chunking import load_chunks
from .config import Settings
from .gemini import GeminiClient, GeminiError
from .language import is_hebrew, not_found_message
from .prompts import SYSTEM_INSTRUCTION, build_user_prompt
from .retriever import Retriever, SearchResult
from .schemas import AskResponse, Source

logger = logging.getLogger(__name__)


def _index_key(settings: Settings, texts: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(settings.embedding_model.encode())
    digest.update(str(settings.embedding_dim).encode())
    for text in texts:
        digest.update(b"\x00")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()[:16]


class RagService:
    def __init__(self, settings: Settings, gemini: GeminiClient):
        self.settings = settings
        self.gemini = gemini
        self.chunks = []
        self.retriever: Retriever | None = None
        self._lock = asyncio.Lock()
        self._index_error: str | None = None

    @property
    def index_ready(self) -> bool:
        return self.retriever is not None

    async def ensure_index(self) -> Retriever:
        if self.retriever is not None:
            return self.retriever
        async with self._lock:
            if self.retriever is not None:
                return self.retriever
            try:
                chunks = load_chunks(Path(self.settings.documents_dir))
                texts = [chunk.embed_text for chunk in chunks]
                vectors = self._load_cached(texts)
                if vectors is None:
                    logger.info("Embedding %d chunks with %s", len(texts),
                                self.settings.embedding_model)
                    vectors = await self.gemini.embed(texts, "RETRIEVAL_DOCUMENT")
                    self._save_cached(texts, vectors)
                self.chunks = chunks
                self.retriever = Retriever(chunks, vectors)
                self._index_error = None
                logger.info("Index ready with %d chunks", len(chunks))
                return self.retriever
            except Exception as exc:  # keep the service alive; /health explains it
                self._index_error = str(exc)
                logger.exception("Could not build the document index")
                raise

    def _cache_path(self, texts: list[str]) -> Path:
        key = _index_key(self.settings, texts)
        return Path(self.settings.cache_dir) / f"embeddings-{key}.npy"

    def _load_cached(self, texts: list[str]) -> np.ndarray | None:
        path = self._cache_path(texts)
        if not path.exists():
            return None
        try:
            vectors = np.load(path)
            if vectors.shape != (len(texts), self.settings.embedding_dim):
                logger.warning("Ignoring cache with unexpected shape %s", vectors.shape)
                return None
            logger.info("Loaded embeddings from %s", path)
            return vectors.astype(np.float32)
        except (OSError, ValueError) as exc:
            logger.warning("Could not read embedding cache: %s", exc)
            return None

    def _save_cached(self, texts: list[str], vectors: np.ndarray) -> None:
        path = self._cache_path(texts)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vectors)
        except OSError as exc:
            logger.warning("Could not write embedding cache: %s", exc)

    async def ask(self, question: str) -> AskResponse:
        retriever = await self.ensure_index()
        query_vector = (
            await self.gemini.embed([question], "RETRIEVAL_QUERY")
        )[0]
        results = retriever.search(query_vector, self.settings.top_k)
        qualified = [
            result
            for result in results
            if result.score >= self.settings.min_similarity
        ]
        if not qualified:
            logger.info("No passage above threshold (best %.3f)",
                        results[0].score if results else 0.0)
            return AskResponse(
                answer=not_found_message(question),
                answerable=False,
                sources=[],
            )

        passages = [
            (result.chunk.document, result.chunk.heading, result.chunk.text)
            for result in qualified
        ]
        payload = await self.gemini.generate_json(
            SYSTEM_INSTRUCTION, build_user_prompt(question, passages)
        )

        answer = str(payload.get("answer", "")).strip()
        answerable = bool(payload.get("answerable")) and bool(qualified)
        if not answerable:
            return AskResponse(
                answer=answer or not_found_message(question),
                answerable=False,
                sources=[],
            )
        if not answer:
            raise GeminiError("The model marked the answer as answerable but empty")

        sources = self._select_sources(payload.get("used_sources"), qualified)
        return AskResponse(answer=answer, answerable=True, sources=sources)

    @staticmethod
    def _select_sources(
        used_sources: object, qualified: list[SearchResult]
    ) -> list[Source]:
        indices: list[int] = []
        if isinstance(used_sources, list):
            for item in used_sources:
                try:
                    index = int(item)
                except (TypeError, ValueError):
                    continue
                if 1 <= index <= len(qualified) and index not in indices:
                    indices.append(index)
        if not indices:
            indices = [1]

        # Keep only the passages the model used, ordered best retrieval score
        # first, and never more than five.
        chosen = sorted(
            (qualified[index - 1] for index in indices),
            key=lambda result: result.score,
            reverse=True,
        )[:5]
        return [
            Source(document=result.chunk.document, passage=result.chunk.text)
            for result in chosen
        ]
