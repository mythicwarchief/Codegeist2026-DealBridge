
export const ENGINE_VERSION = '0.1.0';

const CLOSED_STATUSES = new Set([
  'fulfilled',
  'delayed',
  'partially_fulfilled',
  'cancelled',
]);
const NO_DELIVERY_RULE_STATUSES = new Set([
  'fulfilled', 'delayed', 'partially_fulfilled', 'cancelled', 'rejected',
]);
const UNAPPROVED_STATUSES = new Set(['pending', 'under_review']);

const POINTS = {
  overdue: 40,
  due_within_7_days: 15,
  due_within_14_days: 8,
  unapproved_near_due: 20,
  approval_pending: 15,
  approval_under_review: 8,
  stale_pending: 10,
  rejected: 35,
  no_acceptance_criteria: 20,
  vague_acceptance_criteria: 10,
  category_prior: 8,
  jira_blocked: 30,
  jira_date_conflict: 25,
  stale_evidence: 10,
};

const STALE_PENDING_DAYS = 7;
const STALE_EVIDENCE_DAYS = 14;
const MIN_CRITERIA_LENGTH = 40;

const RISKY_CATEGORIES = new Set([
  'integration',
  'migration',
  'customization',
]);

const ADVISORY_NOTE =
  'Scores are rule-based and advisory. A human approver decides; ' +
  'the engine never approves or rejects a commitment.';

function parseDate(value) {
  if (typeof value !== 'string' || !value.trim()) return null;

  const datePart = value.trim().slice(0, 10);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(datePart)) return null;

  const timestamp = Date.parse(`${datePart}T00:00:00Z`);
  if (Number.isNaN(timestamp)) return null;

  const parsed = new Date(timestamp);
  if (parsed.toISOString().slice(0, 10) !== datePart) return null;

  return datePart;
}

function daysBetween(from, to) {
  const fromTime = Date.parse(`${from}T00:00:00Z`);
  const toTime = Date.parse(`${to}T00:00:00Z`);
  return Math.round((toTime - fromTime) / 86400000);
}

function formatDays(count) {
  return `${count} day${Math.abs(count) === 1 ? '' : 's'}`;
}

export function levelForScore(score) {
  if (score >= 75) return 'critical';
  if (score >= 50) return 'high';
  if (score >= 25) return 'medium';
  return 'low';
}

function addFactor(factors, id, title, points, basis, evidence, explanation) {
  factors.push({ id, title, points, basis, evidence, explanation });
}

function buildResult(today, factors, missingData, assumptions) {
  factors.sort((a, b) => {
    if (b.points !== a.points) return b.points - a.points;
        return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
    });

  const score = Math.min(
    100,
    factors.reduce((total, factor) => total + factor.points, 0)
  );

  const level = levelForScore(score);

  const summary = factors.length
    ? `${level[0].toUpperCase()}${level.slice(1)} risk (score ${score}) from ${factors.length} signal(s); largest: ${factors[0].title.toLowerCase()}.`
    : `${level[0].toUpperCase()}${level.slice(1)} risk (score ${score}): no risk signals found in the data provided.`;

  return {
    engineVersion: ENGINE_VERSION,
    assessedOn: today,
    score,
    level,
    summary,
    factors,
    missingData,
    assumptions,
  };
}

export function assess(commitment, today = new Date().toISOString().slice(0, 10)) {
  const status = String(commitment.status || 'pending').trim().toLowerCase();

  const factors = [];
  const missingData = [];
  const assumptions = [ADVISORY_NOTE];

  if (CLOSED_STATUSES.has(status)) {
    assumptions.push(
      `Commitment is closed (status '${status}'), so no risk rules were applied.`
    );
    return buildResult(today, factors, missingData, assumptions);
  }

  // Governance rules
  if (status === 'rejected') {
    addFactor(
      factors,
      'rejected',
      'Commitment was rejected internally',
      POINTS.rejected,
      'fact',
      "Status is 'rejected'.",
      'A reviewer rejected this promise. If the customer still expects it, the expectation needs to be reset.'
    );
  }

  if (status === 'pending') {
    addFactor(
      factors,
      'approval_pending',
      'No approval decision yet',
      POINTS.approval_pending,
      'fact',
      "Status is 'pending': no reviewer has made a decision.",
      'A customer-facing promise without approval may not be deliverable.'
    );

    const created = parseDate(commitment.createdAt);
    if (created !== null) {
      const age = daysBetween(created, today);
      if (age > STALE_PENDING_DAYS) {
        addFactor(
          factors,
          'stale_pending',
          'Waiting for review too long',
          POINTS.stale_pending,
          'fact',
          `Created ${created}, still pending after ${formatDays(age)}.`,
          `Commitments pending for more than ${STALE_PENDING_DAYS} days are likely stuck in the approval step.`
        );
      }
    }
  } else if (status === 'under_review') {
    addFactor(
      factors,
      'approval_under_review',
      'Approval still in progress',
      POINTS.approval_under_review,
      'fact',
      "Status is 'under_review': a decision has not been recorded yet.",
      'The promise is not approved until a reviewer records a decision.'
    );
  }

  // Delivery rules
  if (!NO_DELIVERY_RULE_STATUSES.has(status)) {
    const due = parseDate(commitment.dueDate);
    let daysLeft = null;

    if (due === null) {
      missingData.push(
        'dueDate is missing or not a valid YYYY-MM-DD date, so deadline risk could not be assessed.'
      );
    } else {
      daysLeft = daysBetween(today, due);

      if (daysLeft < 0) {
        addFactor(
          factors,
          'overdue',
          'Deadline has passed',
          POINTS.overdue,
          'fact',
          `Due ${due}, ${formatDays(-daysLeft)} overdue; status is '${status}'.`,
          'The promised date has passed and the commitment is not closed.'
        );
      } else if (daysLeft <= 7) {
        addFactor(
          factors,
          'due_soon',
          'Deadline within 7 days',
          POINTS.due_within_7_days,
          'fact',
          `Due ${due}, ${formatDays(daysLeft)} from today.`,
          'Very little time remains to resolve problems.'
        );
      } else if (daysLeft <= 14) {
        addFactor(
          factors,
          'due_soon',
          'Deadline within 14 days',
          POINTS.due_within_14_days,
          'fact',
          `Due ${due}, ${formatDays(daysLeft)} from today.`,
          'The deadline is close; check progress now.'
        );
      }

      if (
        UNAPPROVED_STATUSES.has(status) &&
        daysLeft <= 14
      ) {
        addFactor(
          factors,
          'unapproved_near_due',
          'Approaching deadline without approval',
          POINTS.unapproved_near_due,
          'fact',
          `Status is '${status}' and the due date is ${due}.`,
          'The customer expects delivery soon but internal approval is not complete.'
        );
      }
    }

    // Acceptance criteria
    let criteria = commitment.acceptanceCriteria;
    if (criteria === undefined || criteria === null) {
      criteria = commitment.description || '';
      assumptions.push(
        'No acceptanceCriteria field was supplied; the description is used as a stand-in.'
      );
    }

    const criteriaText = String(criteria).trim();

    if (!criteriaText) {
      addFactor(
        factors,
        'no_acceptance_criteria',
        'No way to verify completion',
        POINTS.no_acceptance_criteria,
        'fact',
        'The description / acceptance criteria are empty.',
        'Without a clear definition of done, nobody can confirm the promise was kept.'
      );
    } else if (criteriaText.length < MIN_CRITERIA_LENGTH) {
      addFactor(
        factors,
        'vague_acceptance_criteria',
        'Description too vague to verify',
        POINTS.vague_acceptance_criteria,
        'heuristic',
        `Only ${criteriaText.length} characters; the minimum for a clear promise is ${MIN_CRITERIA_LENGTH}.`,
        'Short descriptions rarely state scope and success conditions.'
      );
    }

    // Category baseline
    const category = String(commitment.category || '').trim().toLowerCase();

    if (RISKY_CATEGORIES.has(category)) {
      addFactor(
        factors,
        'category_prior',
        `'${category}' work usually needs discovery`,
        POINTS.category_prior,
        'assumption',
        `Category is '${category}'.`,
        'Integrations, migrations and customisations often hide dependencies.'
      );

      assumptions.push(
        'The category factor is a fixed baseline chosen by the team, not learned from data.'
      );
    }

    // Jira signals
    const jira =
      commitment.jira && typeof commitment.jira === 'object'
        ? commitment.jira
        : {};

    const issueKey = jira.issueKey;

    if (issueKey) {
      if (jira.blocked === true) {
        addFactor(
          factors,
          'jira_blocked',
          'Linked Jira work is blocked',
          POINTS.jira_blocked,
          'fact',
          `Jira issue ${issueKey} is flagged as blocked.`,
          'The delivery work cannot progress until the blocker is cleared.'
        );
      }

      const jiraDue = parseDate(jira.dueDate);
      if (jiraDue !== null && due !== null && jiraDue > due) {
        addFactor(
          factors,
          'jira_date_conflict',
          'Delivery target is later than the promise',
          POINTS.jira_date_conflict,
          'fact',
          `Promised ${due}, but Jira issue ${issueKey} is due ${jiraDue}.`,
          'The team plans to finish after the date the customer was given.'
        );
      }

      const checked = parseDate(commitment.evidenceLastChecked);

      if (checked === null) {
        missingData.push(
          'evidenceLastChecked was not supplied, so evidence freshness could not be assessed.'
        );
      } else {
        const age = daysBetween(checked, today);
        if (age > STALE_EVIDENCE_DAYS) {
          addFactor(
            factors,
            'stale_evidence',
            'Delivery evidence may be out of date',
            POINTS.stale_evidence,
            'fact',
            `Evidence last checked ${checked} (${formatDays(age)} ago).`,
            `Evidence older than ${STALE_EVIDENCE_DAYS} days should be re-checked.`
          );
        }
      }
    } else if (status === 'approved' || status === 'in_progress') {
      missingData.push(
        'No Jira issue link was supplied, so delivery progress could not be assessed.'
      );
    }
  }

  return buildResult(today, factors, missingData, assumptions);
}
