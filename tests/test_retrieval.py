import numpy as np

from app.chunking import Chunk
from app.retriever import Retriever, SearchResult
from app.pipeline import RagService, is_hebrew, not_found_message
from app.gemini import parse_json_object


def _chunk(name: str, heading: str) -> Chunk:
    return Chunk(document=name, title="Title", heading=heading, text=f"{heading} body")


def test_retriever_orders_by_cosine_similarity():
    chunks = [_chunk("a.md", "A"), _chunk("b.md", "B"), _chunk("c.md", "C")]
    vectors = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.7071, 0.7071]], dtype=np.float32
    )
    retriever = Retriever(chunks, vectors)
    results = retriever.search(np.array([1.0, 0.0], dtype=np.float32), top_k=3)
    assert [result.chunk.document for result in results] == ["a.md", "c.md", "b.md"]
    assert results[0].score > 0.99


def test_select_sources_deduplicates_and_orders_by_score():
    qualified = [
        SearchResult(chunk=_chunk("a.md", "A"), score=0.9),
        SearchResult(chunk=_chunk("b.md", "B"), score=0.8),
        SearchResult(chunk=_chunk("c.md", "C"), score=0.7),
    ]
    sources = RagService._select_sources([2, 1, 2, 99, "x"], qualified)
    assert [source.document for source in sources] == ["a.md", "b.md"]


def test_select_sources_falls_back_to_best_result():
    qualified = [SearchResult(chunk=_chunk("a.md", "A"), score=0.9)]
    sources = RagService._select_sources([], qualified)
    assert [source.document for source in sources] == ["a.md"]


def test_not_found_messages_follow_question_language():
    hebrew_question = "מה מספר הטלפון?"
    assert is_hebrew(hebrew_question)
    assert "מצטערים" in not_found_message(hebrew_question)
    assert not_found_message("What is the phone number?").startswith("Sorry")


def test_parse_json_object_handles_code_fences():
    text = '```json\n{"answer": "hi", "answerable": true, "used_sources": [1]}\n```'
    parsed = parse_json_object(text)
    assert parsed["answer"] == "hi"
    assert parsed["used_sources"] == [1]
