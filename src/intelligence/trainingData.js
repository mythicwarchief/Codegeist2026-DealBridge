import { createHash } from 'crypto';
import { assess } from '../riskEngine.js';
import {
  FINAL_OUTCOMES,
  closureEventKey,
  daysBetween,
  isCompleteClosure,
  parseStrictDate,
} from './history.js';

/*
 * PHASE 4 / P4.0: READ-ONLY TRAINING DATA EXTRACTION
 *
 * This module turns stored commitments plus their immutable closure audit
 * events into a versioned, anonymised training dataset. It is deliberately
 * pure and dependency-injected so it can be tested without Forge storage:
 * callers pass `commitmentStore` / `auditEventStore` implementations.
 *
 * Hard rules enforced here (approved P4.0 decisions):
 *   1. Target is binary late delivery: isLate = closure.delayDurationDays > 0.
 *   2. Only `fulfilled` and `delayed` outcomes enter the binary population.
 *      A fulfilled commitment that finished after its promised date is POSITIVE.
 *   3. `partially_fulfilled` and `cancelled` are excluded (they have no
 *      comparable delay duration: `delayDurationDays` is null for both).
 *   4. Features may only use information that existed when the commitment was
 *      created. Closure data, the post-closure `status`, `updatedAt` and the
 *      stored rule-engine snapshots recorded after the due date are never
 *      features. `buildFeatures` reads an explicit allow-list of fields.
 *   5. Customer, owner and deal names and the raw title/description text are
 *      never exported. Only derived, non-identifying numeric/categorical
 *      features are kept, and the anonymised record id is a salted hash.
 *   6. Semantic embeddings are never exported.
 *   7. Nothing is ever written to storage. The only store operations used are
 *      `query(...).getMany()` and `get(key)`.
 */

// Bump this whenever the exported JSONL shape or feature semantics change.
export const DATASET_SCHEMA_VERSION = 'dealbridge-training-dataset-v1';

// Export paging limits. Small bounded pages keep each resolver invocation
// within Forge's time and memory limits.
export const DEFAULT_EXPORT_PAGE_SIZE = 50;
export const MAX_EXPORT_PAGE_SIZE = 100;
export const DEFAULT_MAX_PAGES_PER_CALL = 5;
export const MAX_PAGES_PER_CALL = 10;
const MAX_CURSOR_LENGTH = 5000;

// Fixed salt so the same commitment receives the same training identifier in
// every export. This is pseudonymisation, not encryption: the salt lives in
// source code, so a training row must never be treated as irreversible by a
// person who also holds the app code and the raw store.
const ANONYMIZATION_SALT = 'dealbridge-phase4-training-export-v1';

// Only these outcomes carry a comparable delay duration.
const BINARY_OUTCOMES = Object.freeze(['fulfilled', 'delayed']);

// Mirrors the validator in src/index.js. Unknown categories collapse to
// 'other' so a bad legacy value cannot create a new feature column later.
const VALID_CATEGORIES = Object.freeze([
  'feature',
  'integration',
  'customization',
  'delivery',
  'migration',
  'support',
  'training',
  'other',
]);

// Advisory thresholds taken from the approved Phase 4 audit. They are NOT an
// automatic decision: the readiness report states whether they are met and the
// product owner decides whether to proceed to training.
export const ADVISORY_MIN_LABELLED_ROWS = 200;
export const ADVISORY_MIN_POSITIVES = 50;

/** Reasons a commitment is excluded from (or included in) the binary set. */
export const EXCLUSION_REASONS = Object.freeze({
  NOT_CLOSED: 'not_closed',
  FINAL_STATUS_WITHOUT_AUDIT_EVENT: 'final_status_without_audit_event',
  INCOMPLETE_CLOSURE: 'incomplete_closure',
  CANCELLED: 'cancelled',
  PARTIALLY_FULFILLED: 'partially_fulfilled',
  NON_BINARY_OUTCOME: 'non_binary_outcome',
  MISSING_PROMISED_DUE_DATE: 'missing_or_invalid_promised_due_date',
  MISSING_ACTUAL_COMPLETION_DATE: 'missing_or_invalid_actual_completion_date',
  MISSING_CREATION_DATE: 'missing_or_invalid_creation_date',
  INCONSISTENT_DELAY: 'inconsistent_delay_duration',
  MISSING_RECORD_ID: 'missing_record_id',
});

/**
 * Empty counter object. Every readiness number is derived from these.
 * Reconciliation invariants (asserted by tests):
 *   totalCommitmentsScanned = totalClosedCommitments + finalStatusWithoutAuditEvent
 *                             + unclosedRecordsScanned + invalidRecordsSkipped
 *   totalClosedCommitments  = eligibleForBinaryClassification + cancelledExcluded
 *                             + partiallyFulfilledExcluded + otherOutcomesExcluded
 *                             + excludedIncompleteOrInvalid
 *   eligibleForBinaryClassification = labelledLate + labelledOnTime
 *
 * `excludedIncompleteOrInvalid` covers only closed records (with an audit
 * event) whose closure payload cannot yield a binary label. Records whose
 * `status` is final but which have no audit event are counted separately in
 * `finalStatusWithoutAuditEvent`.
 */
export function createEmptyCounters() {
  return {
    totalCommitmentsScanned: 0,
    totalClosedCommitments: 0,
    completeClosures: 0,
    eligibleForBinaryClassification: 0,
    labelledLate: 0,
    labelledOnTime: 0,
    cancelledExcluded: 0,
    partiallyFulfilledExcluded: 0,
    excludedIncompleteOrInvalid: 0,
    missingPromisedDueDate: 0,
    invalidOrMissingActualCompletionDate: 0,
    inconsistentDelayDuration: 0,
    missingCreationDate: 0,
    otherOutcomesExcluded: 0,
    finalStatusWithoutAuditEvent: 0,
    unclosedRecordsScanned: 0,
    invalidRecordsSkipped: 0,
  };
}

/**
 * Sum two counter snapshots. The browser aggregates one snapshot per page, so
 * no resolver invocation ever has to hold more than one page's records.
 */
export function addCounters(left, right) {
  const result = createEmptyCounters();
  for (const key of Object.keys(result)) {
    result[key] = (left?.[key] || 0) + (right?.[key] || 0);
  }
  return result;
}

/** Late-delivery prevalence over the eligible binary population. */
export function lateDeliveryPrevalence(counters) {
  const eligible = counters?.eligibleForBinaryClassification || 0;
  if (!eligible) return null;
  return (counters.labelledLate || 0) / eligible;
}

/**
 * Stable, non-reversible-in-practice record identifier. The raw commitment
 * UUID never leaves the resolver. Only the hash prefix is exported.
 */
export function anonymizeRecordId(id) {
  return createHash('sha256')
    .update(`${ANONYMIZATION_SALT}:${String(id)}`, 'utf8')
    .digest('hex')
    .slice(0, 16);
}

function isStrictDate(value) {
  try {
    parseStrictDate(value, 'date');
    return true;
  } catch {
    return false;
  }
}

/** Normalise an ISO timestamp to its UTC date portion, or null when invalid. */
function toDateOnly(value) {
  if (typeof value !== 'string') return null;
  const datePart = value.slice(0, 10);
  return isStrictDate(datePart) ? datePart : null;
}

function isFinalStatus(status) {
  return FINAL_OUTCOMES.includes(status);
}

/**
 * Decide what a stored commitment is, using the audit entity as the
 * authoritative source of closure facts. The commitment record's own
 * `closure` copy and its `status` field are never trusted for the label.
 */
export function evaluateCommitmentForTraining({ record, closureEvent }) {
  if (!record || typeof record !== 'object' || typeof record.id !== 'string' || !record.id.trim()) {
    return { closed: false, eligible: false, reason: EXCLUSION_REASONS.MISSING_RECORD_ID, label: null };
  }

  const closure = closureEvent?.data?.closure;
  const statusSaysClosed = isFinalStatus(record.status);

  // A record is only "closed" if the immutable audit event exists. A stale
  // final `status` with no audit event is legacy data we cannot label safely,
  // so it is reported separately and never enters the training population.
  if (!closure) {
    return {
      closed: false,
      eligible: false,
      reason: statusSaysClosed
        ? EXCLUSION_REASONS.FINAL_STATUS_WITHOUT_AUDIT_EVENT
        : EXCLUSION_REASONS.NOT_CLOSED,
      label: null,
    };
  }

  const outcome = typeof closure.outcome === 'string' ? closure.outcome : null;

  const base = {
    closed: true,
    completeClosure: false,
    outcome,
    eligible: false,
    reason: null,
    label: null,
    promisedDueDate: null,
    actualCompletionDate: null,
    delayDurationDays: null,
    createdAtDate: null,
  };

  const complete = isCompleteClosure(closure);
  const withComplete = { ...base, completeClosure: complete };

  // Excluded outcome populations are classified by outcome first so the
  // readiness report counts every cancelled / partially fulfilled closure,
  // whether or not its closure payload is otherwise complete.
  if (outcome === 'cancelled') return { ...withComplete, reason: EXCLUSION_REASONS.CANCELLED };
  if (outcome === 'partially_fulfilled') {
    // Partial work has no comparable delay duration; `delayDurationDays` is
    // not defined for this outcome, so it never joins the binary label.
    return { ...withComplete, reason: EXCLUSION_REASONS.PARTIALLY_FULFILLED };
  }

  if (!BINARY_OUTCOMES.includes(outcome)) {
    return {
      ...withComplete,
      reason: complete ? EXCLUSION_REASONS.NON_BINARY_OUTCOME : EXCLUSION_REASONS.INCOMPLETE_CLOSURE,
    };
  }

  // The promise that the delay is measured against. `isCompleteClosure` only
  // checks this date for `delayed`, so it is validated here for `fulfilled`.
  const promisedDueDate = closure.originalPromisedDueDate;
  if (!isStrictDate(promisedDueDate)) {
    return { ...withComplete, reason: EXCLUSION_REASONS.MISSING_PROMISED_DUE_DATE };
  }

  const actualCompletionDate = closure.actualCompletionDate;
  if (!isStrictDate(actualCompletionDate)) {
    return {
      ...withComplete,
      promisedDueDate,
      reason: EXCLUSION_REASONS.MISSING_ACTUAL_COMPLETION_DATE,
    };
  }

  // Reuse the Phase 3 completeness contract before looking at label fields.
  if (!complete) {
    return {
      ...withComplete,
      promisedDueDate,
      actualCompletionDate,
      reason: EXCLUSION_REASONS.INCOMPLETE_CLOSURE,
    };
  }

  // Lead time needs a real creation date; without it the row cannot be modelled.
  const createdAtDate = toDateOnly(record.createdAt);
  if (!createdAtDate) {
    return {
      ...withComplete,
      promisedDueDate,
      actualCompletionDate,
      reason: EXCLUSION_REASONS.MISSING_CREATION_DATE,
    };
  }

  // `delayDurationDays` is derived on write. Recompute it and reject any row
  // whose stored value disagrees, so a tampered or legacy record cannot
  // silently become a mislabelled training example.
  const expectedDelay = Math.max(0, daysBetween(promisedDueDate, actualCompletionDate));
  const storedDelay = closure.delayDurationDays;
  const delayIsUsable =
    typeof storedDelay === 'number' &&
    Number.isFinite(storedDelay) &&
    storedDelay >= 0 &&
    storedDelay === expectedDelay;

  if (!delayIsUsable) {
    return {
      ...withComplete,
      promisedDueDate,
      actualCompletionDate,
      createdAtDate,
      reason: EXCLUSION_REASONS.INCONSISTENT_DELAY,
    };
  }

  // Approved label: a commitment finished after its promise is late, whatever
  // the recorded outcome word is. A `fulfilled` outcome can still be late.
  return {
    ...withComplete,
    eligible: true,
    reason: null,
    label: storedDelay > 0,
    promisedDueDate,
    actualCompletionDate,
    delayDurationDays: storedDelay,
    createdAtDate,
  };
}

function wordCount(text) {
  const matches = String(text || '').trim().match(/[^\s]+/g);
  return matches ? matches.length : 0;
}

/**
 * Build the prediction-time feature vector.
 *
 * Only fields that existed when the commitment was created are read. The
 * phase-1 score is recomputed from an explicit creation-time snapshot with
 * `today = createdAtDate`, which reproduces exactly the score stored when the
 * commitment was created (the engine's only time input is the "today" date).
 * Stored `riskAssessment` / `riskAssessmentHistory` snapshots are never read:
 * they may include assessments taken after the due date and would leak.
 */
export function buildFeatures({ record, promisedDueDate, createdAtDate }) {
  const description = typeof record.description === 'string' ? record.description : '';
  const criteria = typeof record.acceptanceCriteria === 'string' ? record.acceptanceCriteria : '';
  const obligations = Array.isArray(record.additionalObligations)
    ? record.additionalObligations.filter((item) => typeof item === 'string')
    : [];
  const title = typeof record.title === 'string' ? record.title : '';

  const dueDate = new Date(`${promisedDueDate}T00:00:00Z`);
  const nextDay = new Date(dueDate.getTime() + 86400000);
  const leadTimeDays = daysBetween(createdAtDate, promisedDueDate);

  // Explicit allow-list snapshot: this is exactly the shape `createCommitment`
  // would have passed to the rule engine at creation time. Customer, owner and
  // deal names are omitted (the engine never reads them, and no identifier may
  // reach a model artifact). Jira signals and `evidenceLastChecked` are also
  // deliberately omitted because the app never persists them, and including
  // them could leak post-closure evidence.
  const creationSnapshot = {
    title,
    description,
    acceptanceCriteria: criteria,
    additionalObligations: obligations,
    category: VALID_CATEGORIES.includes(record.category) ? record.category : 'other',
    dueDate: promisedDueDate,
    status: 'pending',
    createdAt: createdAtDate,
  };
  const phase1 = assess(creationSnapshot, createdAtDate);

  return {
    leadTimeDays,
    dueWeekday: dueDate.getUTCDay(),
    dueDayOfMonth: dueDate.getUTCDate(),
    dueIsMonthEnd: nextDay.getUTCMonth() !== dueDate.getUTCMonth(),
    category: VALID_CATEGORIES.includes(record.category) ? record.category : 'other',
    titleLength: title.length,
    descriptionLength: description.length,
    descriptionWordCount: wordCount(description),
    hasAcceptanceCriteria: criteria.trim().length > 0,
    acceptanceCriteriaLength: criteria.trim().length,
    obligationCount: obligations.length,
    obligationTotalLength: obligations.reduce((total, item) => total + item.trim().length, 0),
    phase1ScoreAtCreation: phase1.score,
    phase1LevelAtCreation: phase1.level,
    phase1FactorCountAtCreation: phase1.factors.length,
  };
}

/**
 * One versioned JSONL row.
 *
 * Label-side facts live under `validation` and `label`; the model must only
 * ever read `features`. `actualCompletionDate` exists purely so the dataset
 * consumer can re-derive and re-check the label.
 */
export function buildExportRecord({ record, evaluation }) {
  return {
    schemaVersion: DATASET_SCHEMA_VERSION,
    recordId: anonymizeRecordId(record.id),
    createdAtDate: evaluation.createdAtDate,
    promisedDueDate: evaluation.promisedDueDate,
    validation: {
      actualCompletionDate: evaluation.actualCompletionDate,
      delayDurationDays: evaluation.delayDurationDays,
      outcome: evaluation.outcome,
    },
    features: buildFeatures({
      record,
      promisedDueDate: evaluation.promisedDueDate,
      createdAtDate: evaluation.createdAtDate,
    }),
    label: {
      isLate: evaluation.label,
    },
  };
}

/** Update counters for exactly one evaluated record. */
export function applyEvaluationToCounters(counters, evaluation) {
  counters.totalCommitmentsScanned += 1;

  if (evaluation.reason === EXCLUSION_REASONS.MISSING_RECORD_ID) {
    counters.invalidRecordsSkipped += 1;
    return;
  }

  if (!evaluation.closed) {
    if (evaluation.reason === EXCLUSION_REASONS.FINAL_STATUS_WITHOUT_AUDIT_EVENT) {
      // Reported separately: there is no authoritative closure, so this record
      // is not part of the closed population at all.
      counters.finalStatusWithoutAuditEvent += 1;
    } else {
      counters.unclosedRecordsScanned += 1;
    }
    return;
  }

  counters.totalClosedCommitments += 1;

  if (evaluation.completeClosure) counters.completeClosures += 1;

  switch (evaluation.reason) {
    case EXCLUSION_REASONS.CANCELLED:
      counters.cancelledExcluded += 1;
      return;
    case EXCLUSION_REASONS.PARTIALLY_FULFILLED:
      counters.partiallyFulfilledExcluded += 1;
      return;
    case EXCLUSION_REASONS.NON_BINARY_OUTCOME:
      counters.otherOutcomesExcluded += 1;
      return;
    case EXCLUSION_REASONS.INCOMPLETE_CLOSURE:
      counters.excludedIncompleteOrInvalid += 1;
      return;
    case EXCLUSION_REASONS.MISSING_PROMISED_DUE_DATE:
      counters.missingPromisedDueDate += 1;
      counters.excludedIncompleteOrInvalid += 1;
      return;
    case EXCLUSION_REASONS.MISSING_ACTUAL_COMPLETION_DATE:
      counters.invalidOrMissingActualCompletionDate += 1;
      counters.excludedIncompleteOrInvalid += 1;
      return;
    case EXCLUSION_REASONS.MISSING_CREATION_DATE:
      counters.missingCreationDate += 1;
      counters.excludedIncompleteOrInvalid += 1;
      return;
    case EXCLUSION_REASONS.INCONSISTENT_DELAY:
      counters.inconsistentDelayDuration += 1;
      counters.excludedIncompleteOrInvalid += 1;
      return;
    default:
      break;
  }

  if (evaluation.eligible) {
    counters.eligibleForBinaryClassification += 1;
    if (evaluation.label === true) counters.labelledLate += 1;
    else counters.labelledOnTime += 1;
  }
}

/**
 * Read exactly one bounded page of commitments, resolve the authoritative
 * closure event for each closed-looking record, and return counters plus the
 * JSONL-ready rows for that page.
 *
 * Nothing here writes. The only store calls are `query(...).getMany()` and
 * `get(key)`. Any write-shaped property on the passed stores is never touched.
 */
export async function collectTrainingPage({
  commitmentStore,
  auditEventStore,
  cursor = null,
  pageSize = DEFAULT_EXPORT_PAGE_SIZE,
  sortDirection,
  includeRecords = true,
}) {
  if (!Number.isInteger(pageSize) || pageSize < 1 || pageSize > MAX_EXPORT_PAGE_SIZE) {
    throw new Error(`Training export page size must be between 1 and ${MAX_EXPORT_PAGE_SIZE}.`);
  }
  if (cursor !== null && cursor !== undefined) {
    if (typeof cursor !== 'string' || !cursor || cursor.length > MAX_CURSOR_LENGTH) {
      throw new Error('Invalid training export cursor.');
    }
  }

  let query = commitmentStore
    .query()
    .index('by-created-at')
    .sort(sortDirection)
    .limit(pageSize);
  if (cursor) query = query.cursor(cursor);

  const page = await query.getMany();
  const counters = createEmptyCounters();
  const records = [];

  for (const item of page.results || []) {
    const record = item?.value?.data;

    // Only closed-looking rows need an audit lookup. This keeps the number of
    // KVS reads proportional to the closed population, not the whole store.
    let closureEvent = null;
    if (record?.id && (record.closure || isFinalStatus(record.status))) {
      closureEvent = await auditEventStore.get(closureEventKey(record.id));
    }

    const evaluation = evaluateCommitmentForTraining({ record, closureEvent });
    applyEvaluationToCounters(counters, evaluation);

    if (includeRecords && evaluation.eligible) {
      records.push(buildExportRecord({ record, evaluation }));
    }
  }

  return {
    counters,
    records,
    nextCursor: page.nextCursor ?? null,
  };
}

/**
 * Normalise a caller-supplied generation timestamp so every page of one export
 * shares a single value. Falls back to "now" when absent or malformed.
 */
export function normalizeGeneratedAt(value, now = () => new Date().toISOString()) {
  if (typeof value === 'string' && value.length <= 40 && !Number.isNaN(Date.parse(value))) {
    return value;
  }
  return now();
}

/**
 * Build the readiness report returned to the manager. Pure function over the
 * accumulated counters so the same report shape is produced by the resolver
 * and by unit tests.
 */
export function buildReadinessReport({
  counters,
  generatedAt,
  pagesScanned = 0,
  complete = false,
  recordCount = 0,
}) {
  const prevalence = lateDeliveryPrevalence(counters);
  return {
    datasetVersion: DATASET_SCHEMA_VERSION,
    generatedAt,
    complete,
    pagesScanned,
    exportedRecordCount: recordCount,
    totalCommitmentsScanned: counters.totalCommitmentsScanned,
    totalClosedCommitments: counters.totalClosedCommitments,
    completeClosures: counters.completeClosures,
    eligibleForBinaryClassification: counters.eligibleForBinaryClassification,
    labelledLate: counters.labelledLate,
    labelledOnTime: counters.labelledOnTime,
    lateDeliveryPrevalence: prevalence,
    cancelledExcluded: counters.cancelledExcluded,
    partiallyFulfilledExcluded: counters.partiallyFulfilledExcluded,
    excludedIncompleteOrInvalid: counters.excludedIncompleteOrInvalid,
    missingPromisedDueDate: counters.missingPromisedDueDate,
    invalidOrMissingActualCompletionDate: counters.invalidOrMissingActualCompletionDate,
    inconsistentDelayDuration: counters.inconsistentDelayDuration,
    missingCreationDate: counters.missingCreationDate,
    otherOutcomesExcluded: counters.otherOutcomesExcluded,
    finalStatusWithoutAuditEvent: counters.finalStatusWithoutAuditEvent,
    unclosedRecordsScanned: counters.unclosedRecordsScanned,
    invalidRecordsSkipped: counters.invalidRecordsSkipped,
    advisory: {
      minimumLabelledRows: ADVISORY_MIN_LABELLED_ROWS,
      minimumPositives: ADVISORY_MIN_POSITIVES,
      labelledRowsSufficient:
        counters.eligibleForBinaryClassification >= ADVISORY_MIN_LABELLED_ROWS,
      positivesSufficient: counters.labelledLate >= ADVISORY_MIN_POSITIVES,
      note:
        'Advisory thresholds only. No model has been trained and no metric is implied. The product owner decides whether to proceed to P4.1.',
    },
    limitations: [
      'Customer, owner, deal names and raw text are never exported.',
      'Features reflect the stored record; edits made after creation are not versioned in the store.',
      'Promised due date is the closure-time original promised due date.',
      'Deletion is permanent in the app, so closed-then-deleted commitments are absent.',
    ],
  };
}

/**
 * Server-side authorization gate. Throws unless the invoking user is a Jira
 * administrator. The UI button visibility is purely cosmetic; this check is
 * the access control and FAILS CLOSED on any ambiguity or lookup error.
 *
 * `checkGlobalAdmin` is injected so tests can exercise allow, deny and
 * error paths without a Forge runtime.
 */
export async function authorizeTrainingExport({ context, checkGlobalAdmin }) {
  const accountId = context?.accountId;
  if (typeof accountId !== 'string' || !accountId.trim()) {
    throw new Error('Training data export requires an authenticated user invocation.');
  }
  if (typeof checkGlobalAdmin !== 'function') {
    throw new Error('Training data export authorization is not configured.');
  }

  let allowed;
  try {
    allowed = await checkGlobalAdmin();
  } catch (error) {
    throw new Error(
      `Could not verify Jira administrator permission, so the export was refused: ${error?.message || 'unknown error'}`
    );
  }

  if (allowed !== true) {
    throw new Error('Only Jira administrators may export training data.');
  }

  return { accountId };
}
