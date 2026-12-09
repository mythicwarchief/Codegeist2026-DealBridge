
"""API tests for DealBridge Intelligence Service."""

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

# Test-only key. Never use a production API key in tests.
API_KEY = "test-dealbridge-api-key"

HEADERS = {
    "X-API-Key": API_KEY
}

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


@pytest.fixture(autouse=True)
def configure_test_api_key(monkeypatch):
    """Configure a test API key for each test."""
    monkeypatch.setenv("DEALBRIDGE_API_KEY", API_KEY)


def test_health():
    """Health endpoint must work without authentication."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_assess_returns_an_explained_score():
    response = client.post(
        "/assess",
        json=PAYLOAD,
        headers=HEADERS
    )

    assert response.status_code == 200

    body = response.json()

    assert body["level"] == "high"
    assert body["factors"]
    assert all(f["explanation"] for f in body["factors"])


def test_assess_ignores_extra_forge_fields():
    response = client.post(
        "/assess",
        json={
            **PAYLOAD,
            "riskLevel": "unassessed",
            "updatedAt": "2026-12-09"
        },
        headers=HEADERS
    )

    assert response.status_code == 200


def test_assess_rejects_bad_as_of_date():
    response = client.post(
        "/assess",
        json={**PAYLOAD, "asOf": "10-12-2026"},
        headers=HEADERS
    )

    assert response.status_code == 422


def test_assess_requires_a_title():
    payload = {k: v for k, v in PAYLOAD.items() if k != "title"}

    response = client.post(
        "/assess",
        json=payload,
        headers=HEADERS
    )

    assert response.status_code == 422


def test_assess_rejects_missing_api_key():
    response = client.post(
        "/assess",
        json=PAYLOAD
    )

    assert response.status_code == 401


def test_assess_rejects_invalid_api_key():
    response = client.post(
        "/assess",
        json=PAYLOAD,
        headers={"X-API-Key": "incorrect-test-key"}
    )

    assert response.status_code == 401


def test_assess_fails_if_server_api_key_is_not_configured(monkeypatch):
    monkeypatch.delenv("DEALBRIDGE_API_KEY")

    response = client.post(
        "/assess",
        json=PAYLOAD,
        headers=HEADERS
    )

    assert response.status_code == 503
