import pytest
from fastapi.testclient import TestClient

from serving.app import app


@pytest.mark.parametrize("path", ["/health"])
def test_health_endpoint(path):
    client = TestClient(app)
    r = client.get(path)
    assert r.status_code == 200
    data = r.json()
    assert "ok" in data


def test_predict_returns_503_when_model_missing(monkeypatch):
    monkeypatch.setenv("MODEL_DIR", "artifacts/does_not_exist")
    client = TestClient(app)
    r = client.post("/predict", json={"text": "hello"})
    assert r.status_code == 503
