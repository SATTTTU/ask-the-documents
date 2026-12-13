import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.main import app

DIM = 768


class FakeGemini:
    """Keyword embeddings + canned generation, so tests never touch the network."""

    GROUPS = [
        ["delivery", "shipping", "משלוח"],
        ["return", "refund", "החזר"],
        ["zipper", "רוכסן"],
        ["rental", "tent", "אוהל", "השכר"],
        ["standard delivery"],
    ]

    async def embed(self, texts, task_type):
        vectors = []
        for text in texts:
            vector = np.zeros(DIM, dtype=np.float32)
            lowered = text.lower()
            matched = False
            for index, words in enumerate(self.GROUPS):
                if any(word in lowered for word in words):
                    vector[index] = 1.0
                    matched = True
            if not matched:
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                vector[700 + int(digest, 16) % 60] = 1.0
            vectors.append(vector / np.linalg.norm(vector))
        return np.asarray(vectors, dtype=np.float32)

    async def generate_json(self, system_instruction, user_prompt):
        if "purchase price" in user_prompt.lower():
            return {
                "answer": "Sorry, the documents do not contain that information.",
                "answerable": False,
                "used_sources": [],
            }
        return {
            "answer": "Standard delivery costs 25 NIS. It is free for orders above 349 NIS.",
            "answerable": True,
            "used_sources": [1],
        }


def _client_with_fake_model(cache_dir: Path) -> TestClient:
    client = TestClient(app)
    client.__enter__()
    service = app.state.service
    service.gemini = FakeGemini()
    service.retriever = None
    # Never let fake vectors end up in the real embedding cache.
    service.settings = replace(service.settings, cache_dir=cache_dir)
    return client


def test_ask_returns_answer_and_source(tmp_path):
    client = _client_with_fake_model(tmp_path)
    try:
        response = client.post(
            "/ask",
            json={"question": "How much does standard delivery cost?"},
        )
    finally:
        client.__exit__(None, None, None)

    assert response.status_code == 200
    body = response.json()
    assert body["answerable"] is True
    assert "25 NIS" in body["answer"]
    assert body["sources"][0]["document"] == "en_02_shipping_policy.md"
    assert "25 NIS" in body["sources"][0]["passage"]


def test_ask_says_not_answerable_without_sources(tmp_path):
    client = _client_with_fake_model(tmp_path)
    try:
        response = client.post(
            "/ask",
            json={"question": "What is the purchase price of the Ridgeline Aravah 2 tent?"},
        )
    finally:
        client.__exit__(None, None, None)

    assert response.status_code == 200
    body = response.json()
    assert body["answerable"] is False
    assert body["sources"] == []


def test_blank_question_is_rejected(tmp_path):
    client = _client_with_fake_model(tmp_path)
    try:
        response = client.post("/ask", json={"question": "   "})
    finally:
        client.__exit__(None, None, None)
    assert response.status_code == 422


def test_health_reports_index(tmp_path):
    client = _client_with_fake_model(tmp_path)
    try:
        client.post("/ask", json={"question": "How much does standard delivery cost?"})
        response = client.get("/health")
    finally:
        client.__exit__(None, None, None)
    assert response.status_code == 200
    body = response.json()
    assert body["chunks"] > 0
    assert body["documents"] == 12


