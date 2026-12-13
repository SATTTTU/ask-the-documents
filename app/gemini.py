"""Thin async client for the two Gemini REST endpoints we need.

Using plain HTTP keeps the dependency list small and makes every request visible
in the code, which is useful for an interview project.  Only the free Gemini API
is used: ``embedContent``/``batchEmbedContents`` and ``generateContent``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx
import numpy as np

from .config import Settings

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "answer": {"type": "STRING"},
        "answerable": {"type": "BOOLEAN"},
        "used_sources": {"type": "ARRAY", "items": {"type": "INTEGER"}},
    },
    "required": ["answer", "answerable", "used_sources"],
}


class GeminiError(RuntimeError):
    """Raised when the Gemini API cannot be used."""


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse JSON from a model response, tolerating markdown code fences."""
    cleaned = _JSON_FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model did not return a JSON object: {text[:200]!r}")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Model returned JSON that is not an object")
    return parsed


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class GeminiClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = client or httpx.AsyncClient(
            timeout=settings.request_timeout
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        if not self.settings.gemini_api_key:
            raise GeminiError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add a key."
            )
        return {
            "x-goog-api-key": self.settings.gemini_api_key,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _retry_delay(response: httpx.Response) -> float | None:
        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError):
            payload = {}
        for detail in (payload.get("error") or {}).get("details", []):
            if str(detail.get("@type", "")).endswith("RetryInfo"):
                raw = str(detail.get("retryDelay", ""))
                if raw.endswith("s"):
                    try:
                        return float(raw[:-1])
                    except ValueError:
                        pass
        header = response.headers.get("retry-after")
        if header:
            try:
                return float(header)
            except ValueError:
                pass
        return None

    async def _post(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        attempts = 5
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = await self._client.post(
                    url, headers=self._headers(), json=body
                )
                if response.status_code in _RETRYABLE_STATUS:
                    raise httpx.HTTPStatusError(
                        f"Gemini returned {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                last_error = exc
                status = exc.response.status_code
                if status not in _RETRYABLE_STATUS or attempt == attempts - 1:
                    detail = exc.response.text[:500]
                    raise GeminiError(
                        f"Gemini request failed with HTTP {status}: {detail}"
                    ) from exc
                if status == 429:
                    # The free tier reports a per-minute quota. Wait for the
                    # server's suggested delay, or 15s + backoff if absent.
                    delay = self._retry_delay(exc.response) or (15 + 10 * attempt)
                else:
                    delay = 2**attempt
                logger.warning("Gemini %s, retrying in %ss", status, delay)
                await asyncio.sleep(delay)
            except httpx.RequestError as exc:
                last_error = exc
                if attempt == attempts - 1:
                    raise GeminiError(f"Could not reach Gemini: {exc}") from exc
                await asyncio.sleep(2**attempt)
        raise GeminiError(f"Gemini request failed: {last_error}")

    async def embed(self, texts: list[str], task_type: str) -> np.ndarray:
        """Embed texts with the configured embedding model.

        ``task_type`` is either ``RETRIEVAL_DOCUMENT`` or ``RETRIEVAL_QUERY``;
        Gemini optimises the vectors differently for each side of a search.
        """
        if not texts:
            return np.empty((0, self.settings.embedding_dim), dtype=np.float32)

        model = self.settings.embedding_model
        url = f"{self.settings.api_base}/models/{model}:batchEmbedContents"
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 100):
            batch = texts[start : start + 100]
            body = {
                "requests": [
                    {
                        "model": f"models/{model}",
                        "content": {"parts": [{"text": text}]},
                        "taskType": task_type,
                        "outputDimensionality": self.settings.embedding_dim,
                    }
                    for text in batch
                ]
            }
            payload = await self._post(url, body)
            embeddings = payload.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise GeminiError("Gemini returned an unexpected embedding response")
            vectors.extend(item["values"] for item in embeddings)

        matrix = np.asarray(vectors, dtype=np.float32)
        # gemini-embedding-001 must be normalised manually when the output
        # dimensionality is not the default 3072.
        return _normalise(matrix)

    async def generate_json(
        self, system_instruction: str, user_prompt: str
    ) -> dict[str, Any]:
        model = self.settings.llm_model
        url = f"{self.settings.api_base}/models/{model}:generateContent"
        base_body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 1024,
            },
        }

        # Prefer strict JSON output. Some model versions reject responseSchema,
        # so retry once without it and parse the text ourselves.
        body = {
            **base_body,
            "generationConfig": {
                **base_body["generationConfig"],
                "responseMimeType": "application/json",
                "responseSchema": _ANSWER_SCHEMA,
            },
        }
        try:
            payload = await self._post(url, body)
        except GeminiError:
            body["generationConfig"] = {
                **base_body["generationConfig"],
                "responseMimeType": "application/json",
            }
            payload = await self._post(url, body)

        text = self._extract_text(payload)
        try:
            return parse_json_object(text)
        except (ValueError, json.JSONDecodeError) as exc:
            raise GeminiError(f"Could not parse the model's answer: {exc}") from exc

    @staticmethod
    def _extract_text(payload: dict[str, Any]) -> str:
        feedback = payload.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            raise GeminiError(
                f"Gemini blocked the prompt: {feedback['blockReason']}"
            )
        candidates = payload.get("candidates") or []
        if not candidates:
            raise GeminiError("Gemini returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            finish = candidates[0].get("finishReason", "unknown")
            raise GeminiError(f"Gemini returned an empty answer (finish: {finish})")
        return text
