"""API tests. Need fastapi and httpx installed (see requirements.txt)."""

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

PAYLOAD = {
    "id": "abc",
    "title": "Deliver SSO integration",
    "description": "Customer expects SAML SSO for all enterprise users with Okta.",
    "customer": "Test Corporation",
    "category": "integration",
    "owner": "Test User",
    "dueDate": "2026-12-12",
    "status": "pending",
    "createdAt": "2026-12-09T08:00:00.000Z",
    "asOf": "2026-12-10",
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_assess_returns_an_explained_score():
    response = client.post("/assess", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["level"] == "high"
    assert body["factors"]
    assert all(f["explanation"] for f in body["factors"])


def test_assess_ignores_extra_forge_fields():
    response = client.post("/assess", json={**PAYLOAD, "riskLevel": "unassessed", "updatedAt": "2026-12-09"})
    assert response.status_code == 200


def test_assess_rejects_bad_as_of_date():
    response = client.post("/assess", json={**PAYLOAD, "asOf": "10-12-2026"})
    assert response.status_code == 422


def test_assess_requires_a_title():
    payload = {k: v for k, v in PAYLOAD.items() if k != "title"}
    assert client.post("/assess", json=payload).status_code == 422
