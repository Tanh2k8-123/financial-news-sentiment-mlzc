"""Automated FastAPI endpoint tests using httpx/TestClient."""

from fastapi.testclient import TestClient

from predict import app


def test_health_and_root():
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "endpoints" in root_resp.json()

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        body = health_resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True


def test_predict_positive_and_negative():
    with TestClient(app) as client:
        pos_resp = client.post(
            "/predict",
            json={
                "text": "Operating profit jumped 45% to EUR 24.5 million, surpassing market expectations."
            },
        )
        assert pos_resp.status_code == 200
        pos_data = pos_resp.json()
        assert pos_data["sentiment"] in {"negative", "neutral", "positive"}
        assert abs(sum(pos_data["probabilities"].values()) - 1.0) < 0.02

        neg_resp = client.post(
            "/predict",
            json={
                "text": "Net loss widened sharply as revenue fell 32% due to factory closures and weak demand."
            },
        )
        assert neg_resp.status_code == 200
        neg_data = neg_resp.json()
        assert neg_data["sentiment"] == "negative"
        assert neg_data["risk_alert"] is True


def test_predict_batch_and_validation():
    with TestClient(app) as client:
        batch_resp = client.post(
            "/predict/batch",
            json={
                "texts": [
                    "Sales grew 12% in Q3.",
                    "The company warned of severe margin contraction and layoffs.",
                ]
            },
        )
        assert batch_resp.status_code == 200
        data = batch_resp.json()
        assert data["count"] == 2
        assert len(data["predictions"]) == 2

        invalid_resp = client.post("/predict", json={"text": "   "})
        assert invalid_resp.status_code == 422

