# Ask the Documents

A small RAG service for **Tavor Trail Gear**. It answers shopper questions in
English or Hebrew using only the twelve help-centre documents in `documents/`,
and returns the passages it used.

## How it works

```
question → Gemini query embedding → cosine search (44 chunks)
         → top 5 + threshold → Gemini Flash (JSON, passages only)
         → { answer, answerable, sources[] }
```

Each chunk carries its document and heading. Two guards prevent guessing: the
model sets `answerable: false` when a fact is absent, and the service skips the
model when even the best chunk is below `MIN_SIMILARITY`.

## Setup and run

Five commands from a fresh clone to a first answer:

```bash
git clone https://github.com/SATTTTU/ask-the-documents.git && cd ask-the-documents
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                            # then paste your GEMINI_API_KEY
uvicorn app.main:app --reload
```

Then:

```bash
curl -s http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How much does standard delivery cost?"}'
```

Docs: `http://127.0.0.1:8000/docs`; `/health` shows indexed documents/chunks.
Free key: <https://aistudio.google.com/apikey>.

## API

`POST /ask` with `{"question": "..."}` returns:

```json
{
  "answer": "60 ₪ ליום. תקופת ההשכרה המינימלית היא 2 ימים.",
  "answerable": true,
  "sources": [
    { "document": "he_04_gear_rental.md", "passage": "מחירון ..." }
  ]
}
```

`answer` matches the question's language; `sources` is best-first, max five. If
absent, `answerable` is `false` and `sources` is empty.

## Design

**Embeddings: Gemini `gemini-embedding-001`, 768 dimensions.** Hebrew and
English share one vector space, so an English question can retrieve a Hebrew
passage (q5) without translation; an English-only model such as
`all-MiniLM-L6-v2` cannot. It also avoids heavy Torch/ONNX installs. Chunks use
`RETRIEVAL_DOCUMENT`, questions `RETRIEVAL_QUERY`; vectors are L2-normalised and
stored at 768 dimensions.

**Vector store: in-memory NumPy.** There are 44 chunks; a database adds a
service without improving retrieval at this size. Vectors are cached to
`.cache/embeddings-<hash>.npy`, keyed by model, dimension and chunk text, so
restarts are instant and edits invalidate the cache. Dot product of normalised
vectors = cosine similarity.

**Chunking: headings first, then sub-sections.** Split on `##`, keep each `###`
sub-section atomic (a heading stays with its bullets/table), merge blocks up to
~1,200 characters, and merge tiny neighbours up to ~650 to keep embedding
requests low. A complete policy stays together: the `Delivery inside Israel`
chunk holds the price, free-shipping threshold and delivery time. Each chunk
embeds as `title + heading + text`, so a numbers-only passage still carries its
topic.

**Generation: Gemini `gemini-3.5-flash-lite`, JSON mode.** The prompt contains
the top five passages and requires `{answer, answerable, used_sources}`. Rules:
use only the passages; answer in the question's language; copy numbers/units
exactly; set `answerable: false` if absent; cite only used passages.
`used_sources` drives `sources`; if none, the best retrieved chunk is cited.

**Not guessing: two guards.** (1) If the best cosine similarity is below
`MIN_SIMILARITY` (0.55), return "not in the documents" without calling the LLM.
(2) Otherwise the model must decide whether the passages contain the answer,
catching topically similar but factually absent questions (e.g. a product price
when the documents only describe the product).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Free Gemini API key (required) |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Answer-generation model |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `EMBEDDING_DIM` | `768` | Output vector size |
| `MIN_SIMILARITY` | `0.55` | Below this, answer "not found" |
| `TOP_K` | `5` | Passages retrieved per question |
| `DOCUMENTS_DIR` | `documents` | Where the markdown lives |

## Results

`python scripts/evaluate.py` (stretch item **a**) runs all six sample questions
against a live server. `Correct` means the answerable flag matched, the expected
document was cited, and the expected key facts were present. **Score: 6/6.**

| ID | Lang | Question (short) | System answer | Correct |
|---|---|---|---|---|
| q1 | en | Standard delivery cost / free threshold | Standard delivery costs 25 NIS and is free for orders above 349 NIS. | yes |
| q2 | en | Summit Club return window | Members of the Summit Club have a 30-day window to return an item. | yes |
| q3 | he | Be'er Sheva Tuesday opening hours | שעות הפתיחה של סניף באר שבע ביום שלישי הן 9:30 עד 19:00. | yes |
| q4 | he | Two-person tent rental price / minimum | השכרת אוהל זוגי עולה 60 ₪ ליום, ותקופת ההשכרה המינימלית היא 2 ימים. | yes |
| q5 | en | Zipper replacement price (Hebrew doc only) | Replacing a zipper at the repair lab costs 90 NIS. | yes |
| q6 | en | Ridgeline Aravah 2 purchase price (absent) | The provided documents do not contain information about the purchase price of the Ridgeline Aravah 2 tent. | yes |

One live run; wording can vary slightly between runs. q2 cites
`en_03_returns_and_refunds.md` first and `en_05_summit_club.md` second; q6
returns `answerable: false` with no sources.

## Decision log

**Other choices.** Gemini gives multilingual Hebrew retrieval without a GPU,
translation step or heavy dependencies; the trade-off is network access and
free-tier quota. Heading-aware chunks keep a complete policy together, capped at
~1,200 characters because long chunks dilute the embedding. In-memory NumPy
beats a vector database at 44 chunks: less overhead, and easy to inspect.

**Something that did not work.** My first chunker split every `##` section into
700-character paragraph groups. One chunk ended with the heading
`### Oversized items` while the text landed in the next chunk; I rewrote it to
keep `###` blocks atomic. A second version made every `###` its own chunk,
producing 100 chunks and hitting Gemini's free limit of 100 embedding
requests/minute (HTTP 429). The final merge pass gives 44 chunks, leaving quota
headroom. An English question also once came back in Hebrew; an explicit
answer-language directive fixed it.

## Stretch items

- **(a) Evaluation script** — `scripts/evaluate.py`, used for the table above.
- **(c) Docker** — `docker build -t ask-the-documents .` then
  `docker run --rm -p 8000:8000 --env-file .env ask-the-documents`.

## Limitations

- `MIN_SIMILARITY` (0.55) was calibrated on this corpus; answerable questions
  scored 0.66–0.77. A real catalogue needs a labelled set and per-language
  tuning.
- One question per request; no conversation memory or follow-ups.
- The free tier can rate-limit (429/5xx retries exist); production would add a
  queue and metrics.
- The index is built at startup; large corpora need a background job and a real
  vector store. No auth, UI or redacted logging was added.

## Time spent

About 8 hours: ~1 reading the brief and documents, ~3 on retrieval/chunking,
~2 on the API and prompts, ~2 on tests, evaluation and this README.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The 16 tests do not call the network; they cover chunk boundaries, Hebrew text
preservation, cosine ordering, source de-duplication and JSON parsing.
