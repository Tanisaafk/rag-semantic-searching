# Tanisa Semantic Search

An offline-first toolkit for indexing documents, finding relevant passages,
and building retrieval-augmented question answering workflows. The project is
maintained by **Tanisa Naskar** ([Tanisaafk](https://github.com/Tanisaafk)) and
is intended to be easy to run locally, inspect, and extend.

The default setup uses local TF-IDF embeddings, a NumPy cosine-similarity index,
and extractive answers. It needs no API key and downloads no model weights.
Optional neural embeddings, FAISS, and hosted language-model adapters are
available when a use case calls for them.

## What it does

- Splits source documents into overlapping, word-aware passages.
- Builds embeddings and ranks passages by cosine similarity.
- Can return one best passage per source document to make results more diverse.
- Returns source IDs and similarity scores so applications can show citations.
- Includes an HTTP API, Docker setup, and an offline retrieval evaluation.

## Install

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e .
```

For development tools:

```bash
pip install -e ".[dev]"
```

## Use as a library

```python
from ragkit import Document, RAGPipeline

search = RAGPipeline()
search.ingest([
    Document("espresso", "Espresso uses a fine grind and hot water under pressure."),
    Document("cold-brew", "Cold brew steeps coarse grounds in cold water overnight."),
    Document("pour-over", "Pour-over coffee is brewed by slowly pouring hot water."),
])

result = search.query(
    "How do I make cold brew?",
    top_k=3,
    unique_documents=True,
)
print(result.answer)
for passage in result.passages:
    print(passage.doc_id, round(passage.score, 3), passage.text)
```

`unique_documents=True` scans the ranked chunks and keeps the highest-ranked
passage from each source. This is useful when one long document produces many
similar chunks. Leave it disabled when you want the strongest matching passages
regardless of source.

## HTTP API

Start the service locally:

```bash
uvicorn ragkit.api:app --reload
```

The API is documented at `http://localhost:8000/docs`.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How long does cold brew steep?","top_k":4,"unique_documents":true}'
```

Endpoints:

| Route | Purpose |
| --- | --- |
| `GET /health` | Check service status and indexed chunk count. |
| `POST /ingest` | Replace the in-memory collection with submitted documents. |
| `POST /query` | Retrieve passages and return an answer with source metadata. |

The service starts with a small coffee-brewing demonstration corpus. Ingesting
documents replaces that in-memory corpus; restarting the process restores the
demo data.

## Configuration and optional backends

`Settings` controls chunking, result count, embedding and index backends, and
answer generation:

```python
from ragkit import RAGPipeline, Settings

search = RAGPipeline(Settings(chunk_size=500, chunk_overlap=100, top_k=6))
```

The default `tfidf` embedder and `numpy` index work offline. Install the optional
neural dependencies for sentence-transformer embeddings or FAISS:

```bash
pip install -e ".[neural]"
```

Then select them with `Settings(embedding_backend="neural",
index_backend="faiss")`. The default extractive answerer returns the best
retrieved passage. OpenAI and Anthropic adapters can be selected with
`generation_backend="openai"` or `generation_backend="anthropic"`; provide the
corresponding API key through the environment.

## Evaluate and run

The bundled labeled corpus can be used to measure retrieval quality:

```bash
python -m ragkit.eval
```

Run the service in Docker:

```bash
docker compose up --build
```

## Project layout

```text
src/ragkit/       Retrieval, chunking, embeddings, API, and answer generation
tests/            Unit and API tests
.github/          Continuous integration workflow
Dockerfile        Container image definition
docker-compose.yml Local service configuration
```

## Project notes

This repository is an adaptation and extension of an existing MIT-licensed
codebase. Its license and required copyright notice are retained in
[LICENSE](LICENSE). Project maintenance and the additions in this repository
are by Tanisa Naskar.

## License

MIT. See [LICENSE](LICENSE) for the license text and required notices.
