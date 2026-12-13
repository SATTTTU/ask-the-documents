import asyncio
import json

import httpx
import numpy as np

from app.config import Settings
from app.gemini import GeminiClient


def _settings() -> Settings:
    return Settings(
        gemini_api_key="test-key",
        llm_model="test-llm",
        embedding_model="test-embedding",
        embedding_dim=4,
        min_similarity=0.5,
        top_k=5,
        documents_dir="documents",
        cache_dir=".cache",
        api_base="https://example.test/v1beta",
        request_timeout=5.0,
    )


def test_embed_calls_batch_endpoint_and_normalises_vectors():
    captured = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content)
        count = len(captured["body"]["requests"])
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    {"values": [3.0, 0.0, 0.0, 4.0]} for _ in range(count)
                ]
            },
        )

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            client = GeminiClient(_settings(), client=http)
            return await client.embed(["hello", "world"], "RETRIEVAL_DOCUMENT")

    matrix = asyncio.run(run())
    assert captured["url"].endswith("test-embedding:batchEmbedContents")
    assert captured["key"] == "test-key"
    assert captured["body"]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert captured["body"]["requests"][0]["outputDimensionality"] == 4
    assert matrix.shape == (2, 4)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)
    assert np.allclose(matrix[0], [0.6, 0.0, 0.0, 0.8])


def test_generate_parses_json_answer():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["systemInstruction"]["parts"][0]["text"]
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"answer": "25 NIS", '
                                    '"answerable": true, "used_sources": [1]}'
                                }
                            ]
                        }
                    }
                ]
            },
        )

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            client = GeminiClient(_settings(), client=http)
            return await client.generate_json("system", "question")

    parsed = asyncio.run(run())
    assert parsed == {"answer": "25 NIS", "answerable": True, "used_sources": [1]}
