from pathlib import Path

from app.chunking import MAX_CHUNK_CHARS, load_chunks

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = ROOT / "documents"


def test_all_twelve_documents_are_chunked():
    chunks = load_chunks(DOCUMENTS)
    documents = {chunk.document for chunk in chunks}
    assert len(documents) == 12
    assert "en_02_shipping_policy.md" in documents
    assert "he_04_gear_rental.md" in documents


def test_chunks_are_non_empty_and_bounded():
    chunks = load_chunks(DOCUMENTS)
    assert chunks
    for chunk in chunks:
        assert chunk.text.strip()
        assert chunk.heading
        # Allow some room for the heading that is prepended to the passage.
        assert len(chunk.text) <= MAX_CHUNK_CHARS + 120


def test_hebrew_document_keeps_hebrew_text():
    chunks = load_chunks(DOCUMENTS)
    hebrew_chunks = [c for c in chunks if c.document == "he_01_branches_and_pickup.md"]
    assert hebrew_chunks
    joined = " ".join(chunk.text for chunk in hebrew_chunks)
    assert "באר שבע" in joined
    assert "9:30" in joined


def test_shipping_section_is_a_single_chunk():
    chunks = load_chunks(DOCUMENTS)
    shipping = [
        chunk
        for chunk in chunks
        if chunk.document == "en_02_shipping_policy.md"
        and chunk.heading == "Delivery inside Israel"
    ]
    assert len(shipping) == 1
    assert "25 NIS" in shipping[0].text
    assert "349 NIS" in shipping[0].text
    assert "### Standard delivery" in shipping[0].text


def test_chunk_count_stays_under_free_tier_budget():
    chunks = load_chunks(DOCUMENTS)
    # Gemini's free embedding tier allows 100 requests per minute. Keeping the
    # index well below that leaves room for query embeddings.
    assert len(chunks) < 90
