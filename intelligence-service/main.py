"""
DealBridge Intelligence Service: the HTTP layer.

All risk logic lives in risk_engine.py. This file only describes the request
and response shapes and exposes them over HTTP with FastAPI.

Run from the intelligence-service folder:
    uvicorn main:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

from datetime import date
from typing import List, Optional
import os
import secrets

from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, ConfigDict

from risk_engine import ENGINE_VERSION, assess


class JiraSignals(BaseModel):
    """Optional delivery data. Filled in once the Jira integration exists."""
    issueKey: Optional[str] = None
    status: Optional[str] = None
    blocked: Optional[bool] = None
    dueDate: Optional[str] = None  # YYYY-MM-DD


class CommitmentIn(BaseModel):
    """A commitment as stored by the Forge app, plus optional extras.

    Unknown fields (for example riskLevel, updatedAt) are ignored, so the Forge
    app can send the stored record unchanged.
    """
    model_config = ConfigDict(extra="ignore")

    id: Optional[str] = None
    title: str
    description: Optional[str] = ""
    customer: Optional[str] = ""
    dealName: Optional[str] = ""
    category: Optional[str] = "other"
    owner: Optional[str] = ""
    dueDate: Optional[str] = ""          # YYYY-MM-DD or empty
    status: str = "pending"
    createdAt: Optional[str] = None      # ISO timestamp

    # Optional extras
    acceptanceCriteria: Optional[str] = None
    jira: Optional[JiraSignals] = None
    evidenceLastChecked: Optional[str] = None  # YYYY-MM-DD
    asOf: Optional[str] = None                 # YYYY-MM-DD, for tests and demos


class Factor(BaseModel):
    id: str
    title: str
    points: int
    basis: str
    evidence: str
    explanation: str


class Assessment(BaseModel):
    engineVersion: str
    assessedOn: str
    score: int
    level: str
    summary: str
    factors: List[Factor]
    missingData: List[str]
    assumptions: List[str]


app = FastAPI(title="DealBridge Intelligence Service", version=ENGINE_VERSION)


@app.get("/health")
def health():
    """Used to check the service is up."""
    return {"status": "ok", "engineVersion": ENGINE_VERSION}


@app.post("/assess", response_model=Assessment)
def assess_commitment(
    commitment: CommitmentIn,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """Return an explained risk assessment for one commitment."""

    expected_api_key = os.getenv("DEALBRIDGE_API_KEY")

    # Fail closed if the API key hasn't been configured.
    if not expected_api_key:
        raise HTTPException(
            status_code=503,
            detail="Intelligence service authentication is not configured."
        )

    # Reject missing or incorrect API keys.
    if (
        not x_api_key
        or not secrets.compare_digest(x_api_key, expected_api_key)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key."
        )

    data = commitment.model_dump()

    as_of = None
    if data.get("asOf"):
        try:
            as_of = date.fromisoformat(data["asOf"])
        except ValueError:
            raise HTTPException(
                status_code=422,
                detail="asOf must use the YYYY-MM-DD format."
            )

    return assess(data, today=as_of)
