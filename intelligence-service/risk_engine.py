"""
DealBridge risk engine (Phase 1): rule-based and explainable.

This module is plain Python with no web framework and no third-party
dependencies, so it is easy to read, test and later reuse (for example from a
Rovo agent action or a batch job).

How it works
------------
1. `assess(commitment)` receives one commitment as a dict. The field names
   match what the Forge resolvers store (title, description, dueDate, status,
   createdAt, category, ...), plus a few OPTIONAL extras that arrive later
   (acceptanceCriteria, jira, evidenceLastChecked).
2. Each rule inspects the data and, if it finds a risk signal, adds a
   "factor" with points, the evidence it saw, and a plain-language explanation.
3. The score is the sum of the points, capped at 100, and the level is derived
   from the score.
4. Anything the engine could not check because data was missing goes into
   `missingData`. Absent data is NEVER treated as proof of safety or of risk.
5. Anything the engine assumed goes into `assumptions`.

The result is advisory. A human approver always makes the final decision.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

ENGINE_VERSION = "0.1.0"

# --- Status groups (values match VALID_STATUSES in src/index.js) -------------

# Finished: nothing left to assess.
CLOSED_STATUSES = {"fulfilled", "cancelled"}

# Statuses where delivery-oriented rules (dates, criteria, Jira) do not apply.
# A rejected promise is not being delivered, so deadlines are irrelevant.
NO_DELIVERY_RULE_STATUSES = CLOSED_STATUSES | {"rejected"}

# Statuses where nobody has approved the promise yet.
UNAPPROVED_STATUSES = {"pending", "under_review"}

# --- Tunable settings. Change a number here and the tests show the effect. ---

POINTS = {
    "overdue": 40,
    "due_within_7_days": 15,
    "due_within_14_days": 8,
    "unapproved_near_due": 20,
    "approval_pending": 15,
    "approval_under_review": 8,
    "stale_pending": 10,
    "rejected": 35,
    "no_acceptance_criteria": 20,
    "vague_acceptance_criteria": 10,
    "category_prior": 8,
    "jira_blocked": 30,
    "jira_date_conflict": 25,
    "stale_evidence": 10,
}

STALE_PENDING_DAYS = 7      # pending longer than this counts as "stuck"
STALE_EVIDENCE_DAYS = 14    # Jira/Confluence evidence older than this is stale
MIN_CRITERIA_LENGTH = 40    # shorter text is treated as too vague to verify

# Categories that usually need technical discovery before a date is safe.
# This is a fixed prior chosen by the team, NOT learned from data.
RISKY_CATEGORIES = {"integration", "migration", "customization"}

ADVISORY_NOTE = (
    "Scores are rule-based and advisory. A human approver decides; "
    "the engine never approves or rejects a commitment."
)


# --- Small helpers ------------------------------------------------------------

def level_for_score(score: int) -> str:
    """Map a 0-100 score to the risk levels the Forge app already uses."""
    if score >= 75:
        return "critical"
    if score >= 50:
        return "high"
    if score >= 25:
        return "medium"
    return "low"


def _parse_date(value: Any) -> Optional[date]:
    """Return a date from 'YYYY-MM-DD' or an ISO datetime string, else None."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def _days(count: int) -> str:
    return f"{count} day" if abs(count) == 1 else f"{count} days"


def _factor(factor_id: str, title: str, points: int, basis: str,
            evidence: str, explanation: str) -> Dict[str, Any]:
    """Build one explained risk factor.

    basis is one of:
      "fact"       - read directly from the data
      "heuristic"  - a rule of thumb applied to the data
      "assumption" - a baseline the team chose, not derived from this record
    """
    return {
        "id": factor_id,
        "title": title,
        "points": points,
        "basis": basis,
        "evidence": evidence,
        "explanation": explanation,
    }


def _build_result(today: date, factors: List[Dict[str, Any]],
                  missing: List[str], assumptions: List[str]) -> Dict[str, Any]:
    factors = sorted(factors, key=lambda f: (-f["points"], f["id"]))
    score = min(100, sum(f["points"] for f in factors))
    level = level_for_score(score)

    if factors:
        summary = (
            f"{level.capitalize()} risk (score {score}) from "
            f"{len(factors)} signal(s); largest: {factors[0]['title'].lower()}."
        )
    else:
        summary = (
            f"{level.capitalize()} risk (score {score}): "
            "no risk signals found in the data provided."
        )

    return {
        "engineVersion": ENGINE_VERSION,
        "assessedOn": today.isoformat(),
        "score": score,
        "level": level,
        "summary": summary,
        "factors": factors,
        "missingData": missing,
        "assumptions": assumptions,
    }


# --- The engine ----------------------------------------------------------------

def assess(commitment: Dict[str, Any], today: Optional[date] = None) -> Dict[str, Any]:
    """Assess one commitment and return a score with explained factors.

    `today` exists so tests (and demos) can fix the date.
    """
    today = today or date.today()
    status = str(commitment.get("status") or "pending").strip().lower()

    factors: List[Dict[str, Any]] = []
    missing: List[str] = []
    assumptions: List[str] = [ADVISORY_NOTE]

    # Closed commitments need no assessment.
    if status in CLOSED_STATUSES:
        assumptions.append(f"Commitment is closed (status '{status}'), so no risk rules were applied.")
        return _build_result(today, factors, missing, assumptions)

    # ---- Governance rules (apply to every open status) ------------------------

    if status == "rejected":
        factors.append(_factor(
            "rejected", "Commitment was rejected internally", POINTS["rejected"], "fact",
            "Status is 'rejected'.",
            "A reviewer rejected this promise. If the customer still expects it, "
            "the expectation needs to be reset.",
        ))

    if status == "pending":
        factors.append(_factor(
            "approval_pending", "No approval decision yet", POINTS["approval_pending"], "fact",
            "Status is 'pending': no reviewer has made a decision.",
            "A customer-facing promise without approval may not be deliverable.",
        ))
        created = _parse_date(commitment.get("createdAt"))
        if created is not None and (today - created).days > STALE_PENDING_DAYS:
            factors.append(_factor(
                "stale_pending", "Waiting for review too long", POINTS["stale_pending"], "fact",
                f"Created {created.isoformat()}, still pending after {_days((today - created).days)}.",
                f"Commitments pending for more than {STALE_PENDING_DAYS} days are likely stuck "
                "in the approval step.",
            ))
    elif status == "under_review":
        factors.append(_factor(
            "approval_under_review", "Approval still in progress", POINTS["approval_under_review"], "fact",
            "Status is 'under_review': a decision has not been recorded yet.",
            "The promise is not approved until a reviewer records a decision.",
        ))

    # ---- Delivery rules (skipped for rejected and closed) ----------------------

    if status not in NO_DELIVERY_RULE_STATUSES:
        due = _parse_date(commitment.get("dueDate"))

        # Deadline rules
        if due is None:
            missing.append(
                "dueDate is missing or not a valid YYYY-MM-DD date, "
                "so deadline risk could not be assessed."
            )
        else:
            days_left = (due - today).days
            if days_left < 0:
                factors.append(_factor(
                    "overdue", "Deadline has passed", POINTS["overdue"], "fact",
                    f"Due {due.isoformat()}, {_days(-days_left)} overdue; status is '{status}'.",
                    "The promised date has passed and the commitment is not closed.",
                ))
            elif days_left <= 7:
                factors.append(_factor(
                    "due_soon", "Deadline within 7 days", POINTS["due_within_7_days"], "fact",
                    f"Due {due.isoformat()}, {_days(days_left)} from today.",
                    "Very little time remains to resolve problems.",
                ))
            elif days_left <= 14:
                factors.append(_factor(
                    "due_soon", "Deadline within 14 days", POINTS["due_within_14_days"], "fact",
                    f"Due {due.isoformat()}, {_days(days_left)} from today.",
                    "The deadline is close; check progress now.",
                ))

            if status in UNAPPROVED_STATUSES and days_left <= 14:
                factors.append(_factor(
                    "unapproved_near_due", "Approaching deadline without approval",
                    POINTS["unapproved_near_due"], "fact",
                    f"Status is '{status}' and the due date is {due.isoformat()}.",
                    "The customer expects delivery soon but internal approval is not complete.",
                ))

        # Acceptance criteria: use the real field if supplied, otherwise
        # fall back to the description as a stand-in.
        criteria = commitment.get("acceptanceCriteria")
        if criteria is None:
            text = commitment.get("description") or ""
            assumptions.append(
                "No acceptanceCriteria field was supplied; the description is used as a stand-in."
            )
        else:
            text = criteria
        text = str(text).strip()
        if not text:
            factors.append(_factor(
                "no_acceptance_criteria", "No way to verify completion",
                POINTS["no_acceptance_criteria"], "fact",
                "The description / acceptance criteria are empty.",
                "Without a clear definition of done, nobody can confirm the promise was kept.",
            ))
        elif len(text) < MIN_CRITERIA_LENGTH:
            factors.append(_factor(
                "vague_acceptance_criteria", "Description too vague to verify",
                POINTS["vague_acceptance_criteria"], "heuristic",
                f"Only {len(text)} characters; the minimum for a clear promise is {MIN_CRITERIA_LENGTH}.",
                "Short descriptions rarely state scope and success conditions.",
            ))

        # Category prior
        category = str(commitment.get("category") or "").strip().lower()
        if category in RISKY_CATEGORIES:
            factors.append(_factor(
                "category_prior", f"'{category}' work usually needs discovery",
                POINTS["category_prior"], "assumption",
                f"Category is '{category}'.",
                "Integrations, migrations and customisations often hide dependencies.",
            ))
            assumptions.append(
                "The category factor is a fixed baseline chosen by the team, not learned from data."
            )

        # ---- Jira signals (all optional until the Jira integration exists) -----
        jira = commitment.get("jira")
        if not isinstance(jira, dict):
            jira = {}
        issue_key = jira.get("issueKey")

        if issue_key:
            if jira.get("blocked") is True:
                factors.append(_factor(
                    "jira_blocked", "Linked Jira work is blocked", POINTS["jira_blocked"], "fact",
                    f"Jira issue {issue_key} is flagged as blocked.",
                    "The delivery work cannot progress until the blocker is cleared.",
                ))

            jira_due = _parse_date(jira.get("dueDate"))
            if jira_due is not None and due is not None and jira_due > due:
                factors.append(_factor(
                    "jira_date_conflict", "Delivery target is later than the promise",
                    POINTS["jira_date_conflict"], "fact",
                    f"Promised {due.isoformat()}, but Jira issue {issue_key} is due {jira_due.isoformat()}.",
                    "The team plans to finish after the date the customer was given.",
                ))

            checked = _parse_date(commitment.get("evidenceLastChecked"))
            if checked is None:
                missing.append(
                    "evidenceLastChecked was not supplied, so evidence freshness could not be assessed."
                )
            elif (today - checked).days > STALE_EVIDENCE_DAYS:
                factors.append(_factor(
                    "stale_evidence", "Delivery evidence may be out of date",
                    POINTS["stale_evidence"], "fact",
                    f"Evidence last checked {checked.isoformat()} ({_days((today - checked).days)} ago).",
                    f"Evidence older than {STALE_EVIDENCE_DAYS} days should be re-checked.",
                ))
        elif status in {"approved", "in_progress"}:
            # Missing data is reported, not scored: we do not know the link is absent
            # in Jira, only that it was not supplied to the engine.
            missing.append(
                "No Jira issue link was supplied, so delivery progress could not be assessed."
            )

    return _build_result(today, factors, missing, assumptions)
