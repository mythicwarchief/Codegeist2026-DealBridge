"""Tests for the rule engine. Each test fixes 'today' so results never drift."""

from datetime import date

from risk_engine import assess, level_for_score

TODAY = date(2026, 12, 10)


def make(**overrides):
    """A healthy, approved commitment. Override fields to create a problem."""
    base = {
        "id": "abc",
        "title": "Deliver SSO integration",
        "description": "Customer expects SAML SSO for all enterprise users with Okta, tested in staging.",
        "customer": "Test Corporation",
        "category": "feature",
        "owner": "Test User",
        "dueDate": "2027-03-01",
        "status": "approved",
        "createdAt": "2026-12-01T10:00:00.000Z",
    }
    base.update(overrides)
    return base


def ids(result):
    return {f["id"] for f in result["factors"]}


def points(result, factor_id):
    return next(f["points"] for f in result["factors"] if f["id"] == factor_id)


# --- Baseline -----------------------------------------------------------------

def test_healthy_commitment_has_no_factors():
    result = assess(make(), TODAY)
    assert result["score"] == 0
    assert result["level"] == "low"
    assert result["factors"] == []


def test_missing_jira_link_is_reported_not_scored():
    result = assess(make(), TODAY)
    assert result["score"] == 0
    assert any("Jira" in item for item in result["missingData"])


def test_closed_commitments_are_not_assessed():
    result = assess(make(status="fulfilled", dueDate="2026-01-01"), TODAY)
    assert result["score"] == 0
    assert result["factors"] == []


# --- Deadlines ----------------------------------------------------------------

def test_overdue_open_commitment():
    result = assess(make(status="in_progress", dueDate="2026-12-01"), TODAY)
    assert ids(result) == {"overdue"}
    assert result["score"] == 40
    assert result["level"] == "medium"
    assert "9 days overdue" in result["factors"][0]["evidence"]


def test_due_within_7_days():
    result = assess(make(dueDate="2026-12-15"), TODAY)
    assert ids(result) == {"due_soon"}
    assert points(result, "due_soon") == 15


def test_due_within_14_days():
    result = assess(make(dueDate="2026-12-22"), TODAY)
    assert ids(result) == {"due_soon"}
    assert points(result, "due_soon") == 8


def test_missing_due_date_is_reported():
    result = assess(make(dueDate=""), TODAY)
    assert "overdue" not in ids(result)
    assert any("dueDate" in item for item in result["missingData"])


def test_invalid_due_date_is_reported():
    result = assess(make(dueDate="31/12/2026"), TODAY)
    assert any("dueDate" in item for item in result["missingData"])


# --- Approvals ----------------------------------------------------------------

def test_pending_close_to_deadline_is_high():
    result = assess(make(status="pending", dueDate="2026-12-12",
                         createdAt="2026-12-09T08:00:00.000Z"), TODAY)
    assert ids(result) == {"due_soon", "unapproved_near_due", "approval_pending"}
    assert result["score"] == 50
    assert result["level"] == "high"


def test_overdue_and_unapproved_is_critical():
    result = assess(make(status="pending", dueDate="2026-12-01",
                         createdAt="2026-12-01T10:00:00.000Z"), TODAY)
    assert result["score"] == 85
    assert result["level"] == "critical"


def test_pending_for_over_a_week_is_stale():
    result = assess(make(status="pending", createdAt="2026-12-01T10:00:00.000Z"), TODAY)
    assert ids(result) == {"approval_pending", "stale_pending"}
    assert result["level"] == "medium"


def test_under_review_is_a_small_signal():
    result = assess(make(status="under_review"), TODAY)
    assert ids(result) == {"approval_under_review"}
    assert result["score"] == 8


def test_rejected_commitment_skips_delivery_rules():
    result = assess(make(status="rejected", dueDate="2026-12-01", description=""), TODAY)
    assert ids(result) == {"rejected"}
    assert result["score"] == 35


# --- Acceptance criteria ------------------------------------------------------

def test_empty_description_means_no_acceptance_criteria():
    result = assess(make(description=""), TODAY)
    assert ids(result) == {"no_acceptance_criteria"}
    assert points(result, "no_acceptance_criteria") == 20
    assert any("stand-in" in item for item in result["assumptions"])


def test_short_description_is_vague():
    result = assess(make(description="Do SSO"), TODAY)
    assert ids(result) == {"vague_acceptance_criteria"}
    assert points(result, "vague_acceptance_criteria") == 10


def test_explicit_acceptance_criteria_replaces_description():
    criteria = "SSO works for 100 test users in staging and the security team has signed off."
    result = assess(make(description="", acceptanceCriteria=criteria), TODAY)
    assert result["factors"] == []
    assert not any("stand-in" in item for item in result["assumptions"])


# --- Category prior -----------------------------------------------------------

def test_category_prior_is_labelled_as_an_assumption():
    result = assess(make(category="integration"), TODAY)
    factor = result["factors"][0]
    assert factor["id"] == "category_prior"
    assert factor["basis"] == "assumption"
    assert factor["points"] == 8
    assert any("baseline" in item for item in result["assumptions"])


# --- Jira signals -------------------------------------------------------------

def test_blocked_jira_issue():
    result = assess(make(jira={"issueKey": "DB-12", "blocked": True}), TODAY)
    assert "jira_blocked" in ids(result)
    assert points(result, "jira_blocked") == 30
    blocked = next(f for f in result["factors"] if f["id"] == "jira_blocked")
    assert "DB-12" in blocked["evidence"]
    assert any("evidenceLastChecked" in item for item in result["missingData"])


def test_jira_target_later_than_promise():
    result = assess(make(dueDate="2026-12-30",
                         jira={"issueKey": "DB-7", "dueDate": "2027-01-15"},
                         evidenceLastChecked="2026-12-09"), TODAY)
    assert ids(result) == {"jira_date_conflict"}
    assert points(result, "jira_date_conflict") == 25


def test_stale_evidence():
    result = assess(make(jira={"issueKey": "DB-7"}, evidenceLastChecked="2026-11-01"), TODAY)
    assert ids(result) == {"stale_evidence"}


def test_fresh_evidence_is_not_flagged():
    result = assess(make(jira={"issueKey": "DB-7"}, evidenceLastChecked="2026-12-08"), TODAY)
    assert result["factors"] == []
    assert result["missingData"] == []


# --- Scoring behaviour --------------------------------------------------------

def test_score_is_capped_at_100():
    result = assess(make(status="pending", dueDate="2026-12-01", description="",
                         category="integration", createdAt="2026-12-01T10:00:00.000Z",
                         jira={"issueKey": "DB-1", "blocked": True, "dueDate": "2027-01-15"}), TODAY)
    assert sum(f["points"] for f in result["factors"]) > 100
    assert result["score"] == 100
    assert result["level"] == "critical"


def test_level_boundaries():
    assert level_for_score(0) == "low"
    assert level_for_score(24) == "low"
    assert level_for_score(25) == "medium"
    assert level_for_score(49) == "medium"
    assert level_for_score(50) == "high"
    assert level_for_score(74) == "high"
    assert level_for_score(75) == "critical"
    assert level_for_score(100) == "critical"


def test_factors_are_sorted_largest_first():
    result = assess(make(status="pending", dueDate="2026-12-01"), TODAY)
    pts = [f["points"] for f in result["factors"]]
    assert pts == sorted(pts, reverse=True)


def test_every_factor_is_explained():
    result = assess(make(status="pending", dueDate="2026-12-01", description="",
                         category="migration"), TODAY)
    assert result["factors"]
    for factor in result["factors"]:
        assert factor["evidence"].strip()
        assert factor["explanation"].strip()
        assert factor["basis"] in {"fact", "heuristic", "assumption"}


def test_advisory_note_is_always_present():
    assert any("advisory" in item for item in assess(make(), TODAY)["assumptions"])
