from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_reports_indexed_sample_corpus():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents_indexed"] >= 5
    assert body["chunks_indexed"] > body["documents_indexed"]


def test_query_returns_grounded_cited_answer():
    response = client.post(
        "/query",
        json={"question": "What happens to net interest income if rates rise 100 basis points?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is False
    assert "meridian-bancorp-treasury-irr" in body["citations"]
    assert body["groundedness"] == 1.0
    assert body["passages"]


def test_ingest_replaces_index_and_redacts():
    payload = {
        "documents": [
            {
                "title": "Internal Memo",
                "text": (
                    "The liquidity buffer target is 15 percent of deposits. "
                    "Contact treasury@example.com or account number 12345-678901 "
                    "for the underlying schedule."
                ),
            }
        ]
    }
    response = client.post("/ingest", json=payload)
    assert response.status_code == 200
    assert response.json()["documents"] == 1
    assert response.json()["redactions"]

    answer = client.post(
        "/query", json={"question": "What is the liquidity buffer target?"}
    ).json()
    assert "15 percent" in answer["answer"]
    assert "treasury@example.com" not in answer["answer"]
    assert "12345-678901" not in answer["answer"]
