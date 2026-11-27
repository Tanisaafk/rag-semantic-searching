"""Tests for the FastAPI app via the Starlette TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from ragkit.api import create_app


def _client() -> TestClient:
    return TestClient(create_app())


def test_health_ok():
    with _client() as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["ingested"] is True
        assert body["num_chunks"] > 0


def test_query_returns_answer_and_passages():
    with _client() as client:
        resp = client.post("/query", json={"question": "How do I froth milk?", "top_k": 3})
        assert resp.status_code == 200
        body = resp.json()
        assert body["question"] == "How do I froth milk?"
        assert body["answer"]
        assert len(body["passages"]) == 3
        assert body["passages"][0]["doc_id"] == "milk-frothing"
        # Scores should be sorted descending.
        scores = [p["score"] for p in body["passages"]]
        assert scores == sorted(scores, reverse=True)


def test_ingest_replaces_corpus():
    with _client() as client:
        resp = client.post(
            "/ingest",
            json={
                "documents": [
                    {"doc_id": "d1", "text": "Rust is a systems programming language."},
                    {"doc_id": "d2", "text": "Bananas are a good source of potassium."},
                ]
            },
        )
        assert resp.status_code == 200
        assert resp.json()["num_documents"] == 2
        assert resp.json()["num_chunks"] >= 2

        query = client.post("/query", json={"question": "which fruit has potassium", "top_k": 1})
        assert query.status_code == 200
        assert query.json()["passages"][0]["doc_id"] == "d2"


def test_ingest_validation_rejects_empty_documents():
    with _client() as client:
        resp = client.post("/ingest", json={"documents": []})
        assert resp.status_code == 422  # pydantic min_length


def test_query_validation_rejects_empty_question():
    with _client() as client:
        resp = client.post("/query", json={"question": ""})
        assert resp.status_code == 422
