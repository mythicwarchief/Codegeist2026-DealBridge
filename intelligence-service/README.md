# DealBridge Intelligence Service

Python service that scores how risky a customer commitment is and explains why.
This is Phase 1 (rule-based, explainable). It is separate from the Forge app.

## Setup (Linux / macOS)

```bash
cd intelligence-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs and try `POST /assess`.

Or from a second terminal:

```bash
curl -s -X POST http://127.0.0.1:8000/assess \
  -H "Content-Type: application/json" \
  -d '{"title":"Deliver SSO integration","description":"Do SSO","category":"integration","dueDate":"2026-12-12","status":"pending","createdAt":"2026-12-01T10:00:00Z","asOf":"2026-12-10"}'
```

## Test

```bash
pytest
```

## Files

| File | Purpose |
|---|---|
| `risk_engine.py` | All the rules. No dependencies. Start reading here. |
| `main.py` | FastAPI wrapper: request/response shapes and the two endpoints |
| `tests/` | Rule tests (`test_risk_engine.py`) and API tests (`test_api.py`) |

## Rules (points are in `POINTS` at the top of `risk_engine.py`)

| Rule | Points | Basis |
|---|---|---|
| Deadline passed | 40 | fact |
| Due within 7 / 14 days | 15 / 8 | fact |
| Unapproved and due within 14 days | 20 | fact |
| Pending / under review | 15 / 8 | fact |
| Pending longer than 7 days | 10 | fact |
| Rejected internally | 35 | fact |
| No / vague acceptance criteria | 20 / 10 | fact / heuristic |
| Integration, migration or customisation category | 8 | assumption |
| Jira issue blocked | 30 | fact |
| Jira target later than promised date | 25 | fact |
| Evidence older than 14 days | 10 | fact |

Score = sum of points, capped at 100. Levels: 0-24 low, 25-49 medium, 50-74 high, 75+ critical.
Missing data (for example no Jira link) is listed in `missingData` and is never scored.

## Next steps

1. Agree the request/response shape with the Forge side (it is the contract in `main.py`).
2. Host the service and call it from a Forge resolver.
3. Show `factors`, `missingData` and `assumptions` in the Risk Monitor.
