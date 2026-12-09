export const FINAL_OUTCOMES = Object.freeze([
  'fulfilled',
  'delayed',
  'partially_fulfilled',
  'cancelled',
]);

export function parseStrictDate(value, fieldName) {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    throw new Error(`${fieldName} must use the YYYY-MM-DD format.`);
  }

  const [year, month, day] = value.split('-').map(Number);
  const parsed = new Date(Date.UTC(year, month - 1, day));
  if (
    parsed.getUTCFullYear() !== year ||
    parsed.getUTCMonth() !== month - 1 ||
    parsed.getUTCDate() !== day
  ) {
    throw new Error(`${fieldName} must be a real calendar date.`);
  }

  return value;
}

export function daysBetween(startDate, endDate) {
  const start = parseStrictDate(startDate, 'Promised due date');
  const end = parseStrictDate(endDate, 'Actual completion date');
  return Math.round((Date.parse(`${end}T00:00:00Z`) - Date.parse(`${start}T00:00:00Z`)) / 86400000);
}

function optionalText(value, field, maxLength = 2000) {
  if (value === undefined || value === null || value === '') return '';
  if (typeof value !== 'string' || value.length > maxLength) {
    throw new Error(`${field} must be a string of ${maxLength} characters or fewer.`);
  }
  return value.trim();
}

/** Validate and normalize the immutable outcome facts submitted at closure. */
export function validateClosure(commitment, payload, closedAt = new Date().toISOString()) {
  const outcome = payload?.outcome;
  if (!FINAL_OUTCOMES.includes(outcome)) {
    throw new Error('Choose a valid final outcome.');
  }

  const actualCompletionDate = payload.actualCompletionDate
    ? parseStrictDate(payload.actualCompletionDate, 'Actual completion date')
    : '';
  const delayReason = optionalText(payload.delayReason, 'Delay reason');
  const incompleteWorkExplanation = optionalText(
    payload.incompleteWorkExplanation,
    'Incomplete work explanation'
  );
  const cancellationReason = optionalText(payload.cancellationReason, 'Cancellation reason');
  const lessonsLearned = optionalText(payload.lessonsLearned, 'Lessons learned');
  const closureNotes = optionalText(payload.closureNotes, 'Closure notes');

  if (['fulfilled', 'delayed'].includes(outcome) && !actualCompletionDate) {
    throw new Error('An actual completion date is required for this outcome.');
  }
  if (outcome === 'delayed' && !delayReason) {
    throw new Error('A delay reason is required for a delayed outcome.');
  }
  if (outcome === 'partially_fulfilled' && !incompleteWorkExplanation) {
    throw new Error('Explain what work remains incomplete.');
  }
  if (outcome === 'cancelled' && !cancellationReason) {
    throw new Error('A cancellation reason is required.');
  }

  if (outcome === 'cancelled' && actualCompletionDate) {
    throw new Error('A cancelled commitment cannot have an actual completion date.');
  }
  if (outcome !== 'delayed' && delayReason) {
    throw new Error('A delay reason can only be recorded for a delayed outcome.');
  }
  if (outcome !== 'partially_fulfilled' && incompleteWorkExplanation) {
    throw new Error('An incomplete work explanation only applies to a partially fulfilled outcome.');
  }
  if (outcome !== 'cancelled' && cancellationReason) {
    throw new Error('A cancellation reason only applies to a cancelled outcome.');
  }

  let delayDurationDays = null;
  if (actualCompletionDate && commitment.dueDate) {
    delayDurationDays = Math.max(0, daysBetween(commitment.dueDate, actualCompletionDate));
  } else if (outcome === 'delayed') {
    throw new Error('A promised due date is required to record a delayed outcome.');
  }
  if (outcome === 'delayed' && delayDurationDays === 0) {
    throw new Error('A delayed outcome requires an actual completion date after the promised due date.');
  }

  return {
    outcome,
    actualCompletionDate: actualCompletionDate || null,
    delayDurationDays,
    delayReason: delayReason || null,
    incompleteWorkExplanation: incompleteWorkExplanation || null,
    cancellationReason: cancellationReason || null,
    lessonsLearned: lessonsLearned || null,
    closureNotes: closureNotes || null,
    originalPromisedDueDate: commitment.dueDate || null,
    riskLevelAtClosure: commitment.riskLevel || null,
    riskAssessmentAtClosure: commitment.riskAssessment || null,
    riskAssessmentHistoryAtClosure: Array.isArray(commitment.riskAssessmentHistory)
      ? commitment.riskAssessmentHistory.slice(-20)
      : [],
    closedAt,
  };
}

export function closureEventKey(commitmentId) {
  return `closure:${commitmentId}`;
}

/**
 * Record one immutable closure event and then update the commitment summary.
 * The deterministic event key enforces at-most-once closure. If the summary
 * write failed after the event was saved, a retry repairs the summary from the
 * already saved event without creating a second event.
 */
export async function closeCommitment({ commitmentStore, auditEventStore, id, payload, closedAt = new Date().toISOString() }) {
  const existing = await commitmentStore.get(id);
  if (!existing) throw new Error('Commitment not found.');

  const key = closureEventKey(id);
  const priorEvent = await auditEventStore.get(key);
  if (existing.data.closure) {
    throw new Error('This commitment already has a final outcome and cannot be closed again.');
  }

  let closure;
  if (priorEvent?.data?.closure) {
    // Recover only the exact closure already recorded in the audit entity.
    closure = priorEvent.data.closure;
  } else {
    closure = validateClosure(existing.data, payload, closedAt);
    if (
      existing.data.status === 'cancelled' && closure.outcome !== 'cancelled'
    ) {
      throw new Error('A cancelled commitment must retain its cancelled final outcome.');
    }
    if (
      ['fulfilled', 'delayed', 'partially_fulfilled'].includes(existing.data.status) &&
      !['fulfilled', 'delayed', 'partially_fulfilled'].includes(closure.outcome)
    ) {
      throw new Error('A completed commitment cannot be recorded as cancelled.');
    }
    const event = {
      id: key,
      type: 'commitment_closed',
      commitmentId: id,
      createdAt: closedAt,
      closure,
    };
    await auditEventStore.set(
      key,
      { data: event, commitmentId: id, createdAt: closedAt },
      { keyPolicy: 'FAIL_IF_EXISTS' }
    );
  }

  const record = {
    ...existing.data,
    status: closure.outcome,
    closure,
    updatedAt: closure.closedAt,
  };
  await commitmentStore.set(
    id,
    { data: record, createdAt: existing.createdAt, updatedAt: record.updatedAt },
    { keyPolicy: 'OVERRIDE' }
  );
  return record;
}

export function isClosedOutcome(outcome) {
  return FINAL_OUTCOMES.includes(outcome);
}

export function isCompleteClosure(closure) {
  if (!isClosedOutcome(closure?.outcome)) return false;
  try {
    if (['fulfilled', 'delayed'].includes(closure.outcome)) {
      parseStrictDate(closure.actualCompletionDate, 'Actual completion date');
    }
    if (closure.outcome === 'delayed') {
      if (!closure.delayReason || closure.delayDurationDays <= 0) return false;
      parseStrictDate(closure.originalPromisedDueDate, 'Promised due date');
      if (daysBetween(closure.originalPromisedDueDate, closure.actualCompletionDate) !== closure.delayDurationDays) return false;
    }
    if (closure.outcome === 'partially_fulfilled' && !closure.incompleteWorkExplanation) return false;
    if (closure.outcome === 'cancelled' && !closure.cancellationReason) return false;
    return true;
  } catch {
    return false;
  }
}
