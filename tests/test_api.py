"""Integration tests for the FastAPI service."""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_root_endpoint():
    r = client.get("/")

    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health_endpoint():
    r = client.get("/health")

    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_predict_valid_input():
    payload = {
        "MedInc": 5.0,
        "HouseAge": 20,
        "AveRooms": 6.0,
        "AveBedrms": 1.0,
        "Population": 1200,
        "AveOccup": 3.0,
        "Latitude": 34.05,
        "Longitude": -118.24,
    }

    r = client.post("/predict", json=payload)

    assert r.status_code == 200

    body = r.json()

    assert body["predicted_price_usd"] > 0
    assert body["predicted_price_100k"] > 0


def test_predict_invalid_input():
    payload = {
        "MedInc": -1  # Violates ge=0 and misses required fields
    }

    r = client.post("/predict", json=payload)

    assert r.status_code == 422