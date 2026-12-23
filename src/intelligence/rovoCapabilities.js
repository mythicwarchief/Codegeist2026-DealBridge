import { assess } from '../riskEngine.js';
import {
  EMBEDDING_DIMENSION,
  EMBEDDING_VERSION,
  MODEL_ID,
  MODEL_REVISION,
  fingerprintText,
  isCompatibleEmbedding,
  prepareCommitmentText,
} from './embeddings.js';
import { FINAL_OUTCOMES, isCompleteClosure } from './history.js';
import { linkedIssueKey } from './jira.js';
import { rankHistoricalCommitments } from './similarity.js';

/*
 * STAGE 3: READ-ONLY ROVO CAPABILITIES
 *
 * This module exposes DealBridge commitment intelligence as five read-only
 * capabilities that Forge action modules can call. It is deliberately
 * dependency-injected: callers pass a commitment store, an admin-permission
 * checker and (optionally) a clock. That keeps the module testable without a
 * live Forge runtime and makes the read-only boundary explicit.
 *
 * Hard rules enforced in this file:
 *   1. Every capability authenticates the invoking user from
 *      `context.principal.accountId` and verifies Jira ADMINISTER permission
 *      server-side before touching storage. Payload identity fields are ignored.
 *   2. Nothing is ever written, deleted, refreshed, embedded or backfilled.
 *      The only store calls used are entity-index queries and keyed reads.
 *   3. Investigation and risk explanations use only stored evidence. They never
 *      call Jira to refresh an issue. Missing or stale evidence is reported
 *      separately from actual risk factors.
 *   4. Similarity reuses the existing historical similarity implementation and
 *      its model-version/fingerprint filters. Embedding vectors never leave the
 *      backend and a missing query embedding is reported, never repaired.
 *   5. Responses are projected, text-bounded and checked against a conservative
 *      256 KB JSON budget (the platform limit is 1 MB). Truncation is explicit
 *      through `truncated` / `truncatedFields`; if a response still exceeds the
 *      budget the capability fails with an explicit error instead of silently
 *      returning incomplete data.
 */

export const ROVO_ACTION_KEYS = Object.freeze({
  listCommitments: 'dealbridge-list-commitments',
  investigateCommitment: 'dealbridge-investigate-commitment',
  explainRisk: 'dealbridge-explain-risk',
  findSimilarCommitments: 'dealbridge-find-similar-commitments',
  summarizePortfolioRisk: 'dealbridge-summarize-portfolio-risk',
});

export const ROVO_RESPONSE_BUDGET_BYTES = 256 * 1024;
export const LIST_DEFAULT_PAGE_SIZE = 20;
export const LIST_MAX_PAGE_SIZE = 25;
export const SIMILAR_DEFAULT_LIMIT = 5;
export const SIMILAR_MAX_LIMIT = 5;
export const EVIDENCE_STALE_AFTER_DAYS = 14;
export const PORTFOLIO_DEFAULT_PAGE_SIZE = 100;
export const PORTFOLIO_MAX_PAGE_SIZE = 100;
export const PORTFOLIO_DEFAULT_MAX_PAGES = 5;
export const PORTFOLIO_MAX_MAX_PAGES = 10;

const MAX_CURSOR_LENGTH = 5000;
const MAX_COMMITMENT_ID_LENGTH = 500;
const MAX_APPROVAL_HISTORY_ITEMS = 50;
const MAX_RISK_FACTORS = 30;
const MAX_PAGE_TEXT_LENGTH = 500;

const VALID_STATUSES = Object.freeze([
  'pending',
  'under_review',
  'approved',
  'rejected',
  'in_progress',
  'fulfilled',
  'delayed',
  'partially_fulfilled',
  'renegotiated',
  'cancelled',
]);
const VALID_STATUS_SET = new Set(VALID_STATUSES);

const VALID_RISK_LEVELS = Object.freeze([
  'unassessed',
  'low',
  'medium',
  'high',
  'critical',
]);
const VALID_RISK_LEVEL_SET = new Set(VALID_RISK_LEVELS);

// These statuses are still "live" delivery promises. Closed outcomes and
// rejected commitments are deliberately not counted as overdue or due soon.
// This mirrors the production risk engine's delivery-rule boundary: rejected
// and final outcomes do not receive delivery deadline rules.
const ACTIVE_DELIVERY_STATUSES = new Set([
  'pending',
  'under_review',
  'approved',
  'in_progress',
  'renegotiated',
]);

/**
 * Structured error returned by Rovo capabilities. The stable `code` lets a
 * calling agent or UI distinguish authorization, validation, storage and size
 * failures without parsing an error message.
 */
export class RovoCapabilityError extends Error {
  constructor(code, message, details = {}) {
    super(message);
    this.name = 'RovoCapabilityError';
    this.code = code;
    this.details = details && typeof details === 'object' ? details : {};
  }

  toJSON() {
    return {
      name: this.name,
      code: this.code,
      message: this.message,
      details: this.details,
    };
  }
}

function fail(code, message, details) {
  throw new RovoCapabilityError(code, message, details);
}

function safeErrorMessage(error) {
  const message = error && typeof error.message === 'string' ? error.message : '';
  return message.trim().slice(0, MAX_PAGE_TEXT_LENGTH) || 'unknown error';
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function requirePayloadObject(payload) {
  if (payload === undefined || payload === null) return {};
  if (!isPlainObject(payload)) {
    fail('invalid_input', 'The Rovo action payload must be an object.');
  }
  return payload;
}

function validateCommitmentId(value) {
  if (typeof value !== 'string' || !value.trim()) {
    fail(
      'invalid_input',
      'commitmentId is required and must be a non-empty string.'
    );
  }

  const id = value.trim();
  if (id.length > MAX_COMMITMENT_ID_LENGTH) {
    fail(
      'invalid_input',
      `commitmentId must be ${MAX_COMMITMENT_ID_LENGTH} characters or fewer.`
    );
  }
  return id;
}

function readCommitmentId(payload) {
  return validateCommitmentId(payload.commitmentId ?? payload.id);
}

function readOptionalString(value, fieldName) {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'string') {
    fail('invalid_input', `${fieldName} must be a string.`);
  }
  const trimmed = value.trim();
  return trimmed || null;
}

function readOptionalStatus(value) {
  const raw = readOptionalString(value, 'status');
  if (!raw) return null;
  const normalized = raw.toLowerCase();
  if (!VALID_STATUS_SET.has(normalized)) {
    fail('invalid_input', `status must be one of: ${VALID_STATUSES.join(', ')}.`);
  }
  return normalized;
}

function readOptionalRiskLevel(value) {
  const raw = readOptionalString(value, 'riskLevel');
  if (!raw) return null;
  const normalized = raw.toLowerCase();
  if (!VALID_RISK_LEVEL_SET.has(normalized)) {
    fail(
      'invalid_input',
      `riskLevel must be one of: ${VALID_RISK_LEVELS.join(', ')}.`
    );
  }
  return normalized;
}

function readOptionalBoolean(value, fieldName) {
  if (value === undefined || value === null || value === '') return null;
  if (typeof value !== 'boolean') {
    fail('invalid_input', `${fieldName} must be a boolean.`);
  }
  return value;
}

function readOptionalDate(value, fieldName) {
  if (value === undefined || value === null || value === '') return null;
  if (typeof value !== 'string') {
    fail('invalid_input', `${fieldName} must use the YYYY-MM-DD format.`);
  }
  const trimmed = value.trim();
  const parsed = strictDate(trimmed);
  if (!parsed) {
    fail('invalid_input', `${fieldName} must be a real date in YYYY-MM-DD format.`);
  }
  return parsed;
}

function readBoundedInteger(value, { fieldName, fallback, min, max }) {
  if (value === undefined || value === null || value === '') return fallback;

  let parsed;
  if (typeof value === 'number') {
    parsed = value;
  } else if (typeof value === 'string' && /^-?\d+$/.test(value.trim())) {
    parsed = Number(value.trim());
  } else {
    parsed = NaN;
  }

  if (!Number.isFinite(parsed) || !Number.isInteger(parsed)) {
    fail('invalid_input', `${fieldName} must be an integer.`);
  }

  return Math.min(Math.max(parsed, min), max);
}

function readCursor(value) {
  if (value === undefined || value === null || value === '') return null;
  if (typeof value !== 'string' || value.length > MAX_CURSOR_LENGTH) {
    fail(
      'invalid_input',
      `cursor must be a string of ${MAX_CURSOR_LENGTH} characters or fewer.`
    );
  }
  return value;
}

function strictDate(value) {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    return null;
  }
  const timestamp = Date.parse(`${value}T00:00:00Z`);
  if (Number.isNaN(timestamp)) return null;
  return new Date(timestamp).toISOString().slice(0, 10) === value ? value : null;
}

/**
 * Parse either a YYYY-MM-DD date or the date prefix of an ISO timestamp. This
 * matches the production risk engine's date handling and keeps legacy stored
 * timestamp values readable.
 */
function parseDateLike(value) {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  if (!trimmed) return null;
  return strictDate(trimmed.slice(0, 10));
}

function daysBetween(fromDate, toDate) {
  return Math.round(
    (Date.parse(`${toDate}T00:00:00Z`) - Date.parse(`${fromDate}T00:00:00Z`)) /
      86400000
  );
}

function sanitizeTimestamp(value) {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  if (!trimmed || trimmed.length > 80) return null;
  const timestamp = Date.parse(trimmed);
  if (Number.isNaN(timestamp)) return null;
  return new Date(timestamp).toISOString();
}

function readClock(now) {
  let value;
  try {
    value = now();
  } catch (error) {
    fail(
      'clock_error',
      `Could not determine the current time for this read-only capability: ${safeErrorMessage(error)}`
    );
  }

  const date = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(date.getTime())) {
    fail('clock_error', 'The clock returned an invalid timestamp.');
  }

  const generatedAt = date.toISOString();
  return { generatedAt, today: generatedAt.slice(0, 10) };
}

/**
 * Server-side authorization gate for every Rovo capability.
 *
 * The invoking identity MUST come from native function context at
 * `context.principal.accountId`. We intentionally do not fall back to
 * `context.accountId`, payload fields or any actorAccountId supplied by an
 * agent or client. Any missing identity, exception or value other than the
 * literal boolean `true` denies the request (fail closed).
 */
export async function authorizeRovoCapability({ context, checkGlobalAdmin }) {
  const accountId = context?.principal?.accountId;
  if (typeof accountId !== 'string' || !accountId.trim()) {
    fail(
      'authentication_required',
      'Rovo capabilities require an authenticated user invocation with context.principal.accountId.'
    );
  }

  if (typeof checkGlobalAdmin !== 'function') {
    fail(
      'authorization_not_configured',
      'Rovo capability authorization is not configured.'
    );
  }

  const normalizedAccountId = accountId.trim();
  let allowed;
  try {
    // Pass the verified native-context account ID to the permission checker
    // for diagnostics and future account-scoped checks. The production checker
    // uses the Forge user client, which is already bound to this invocation's
    // verified identity.
    allowed = await checkGlobalAdmin(normalizedAccountId);
  } catch (error) {
    fail(
      'authorization_check_failed',
      `Could not verify Jira administrator permission, so the Rovo request was refused: ${safeErrorMessage(error)}`
    );
  }

  if (allowed !== true) {
    fail(
      'jira_admin_required',
      'Only Jira administrators may use DealBridge Rovo capabilities.'
    );
  }

  return { accountId: normalizedAccountId };
}

function requireDependencies(dependencies) {
  if (!isPlainObject(dependencies)) {
    fail('configuration_error', 'Rovo capability dependencies are not configured.');
  }

  const { commitmentStore, now = () => new Date() } = dependencies;
  if (
    !commitmentStore ||
    typeof commitmentStore.query !== 'function' ||
    typeof commitmentStore.get !== 'function'
  ) {
    fail(
      'configuration_error',
      'Commitment storage is not configured for Rovo capabilities.'
    );
  }
  if (typeof now !== 'function') {
    fail('configuration_error', 'The Rovo capability clock must be a function.');
  }

  return { commitmentStore, now };
}

function createProjectionContext() {
  const truncated = [];
  const seen = new Set();

  function mark(path) {
    const key = path || 'response';
    if (!seen.has(key)) {
      seen.add(key);
      truncated.push(key);
    }
  }

  return {
    mark,
    text(value, maxLength, path) {
      let raw = '';
      if (typeof value === 'string') raw = value;
      else if (typeof value === 'number' || typeof value === 'boolean') {
        raw = String(value);
      }
      const trimmed = raw.trim();
      if (!trimmed) return '';
      if (trimmed.length > maxLength) {
        mark(path);
        return trimmed.slice(0, maxLength);
      }
      return trimmed;
    },
    nullableText(value, maxLength, path) {
      const result = this.text(value, maxLength, path);
      return result || null;
    },
    stringArray(value, maxItems, maxLength, path) {
      if (!Array.isArray(value)) return [];
      const scanLimit = Math.min(value.length, maxItems * 5 + 20);
      const result = [];
      let wasTruncated = value.length > scanLimit;

      for (let index = 0; index < scanLimit && result.length < maxItems; index += 1) {
        const item = value[index];
        if (typeof item !== 'string') {
          wasTruncated = true;
          continue;
        }
        const trimmed = item.trim();
        if (!trimmed) continue;
        if (trimmed.length > maxLength) {
          mark(path);
          result.push(trimmed.slice(0, maxLength));
          wasTruncated = true;
        } else {
          result.push(trimmed);
        }
      }

      if (result.length < value.length && !wasTruncated) wasTruncated = true;
      if (wasTruncated) mark(path);
      return result;
    },
    fields() {
      return [...truncated];
    },
  };
}

function finalizeProjection(result, context) {
  const fields = context.fields();
  return fields.length
    ? { ...result, truncated: true, truncatedFields: fields }
    : { ...result, truncated: false };
}

function readPage(commitmentStore, { pageSize, cursor, sort }) {
  const query = commitmentStore
    .query()
    .index('by-created-at')
    .sort(sort)
    .limit(pageSize);
  if (cursor) query.cursor(cursor);
  return query.getMany();
}

async function getIndexPage(commitmentStore, options) {
  let page;
  try {
    page = await readPage(commitmentStore, options);
  } catch (error) {
    if (error instanceof RovoCapabilityError) throw error;
    fail(
      'storage_error',
      `Could not read commitments from storage: ${safeErrorMessage(error)}`
    );
  }

  if (!isPlainObject(page) || !Array.isArray(page.results)) {
    fail(
      'invalid_storage_response',
      'Commitment storage returned an invalid page response.'
    );
  }

  const rawNextCursor = page.nextCursor;
  if (
    rawNextCursor !== undefined &&
    rawNextCursor !== null &&
    (typeof rawNextCursor !== 'string' ||
      !rawNextCursor.trim() ||
      rawNextCursor.length > MAX_CURSOR_LENGTH)
  ) {
    fail(
      'invalid_storage_response',
      'Commitment storage returned an invalid pagination cursor.'
    );
  }

  return {
    results: page.results,
    nextCursor:
      typeof rawNextCursor === 'string' && rawNextCursor ? rawNextCursor : null,
  };
}

async function getStoredCommitment(commitmentStore, rawId) {
  const id = validateCommitmentId(rawId);

  let existing;
  try {
    existing = await commitmentStore.get(id);
  } catch (error) {
    if (error instanceof RovoCapabilityError) throw error;
    fail(
      'storage_error',
      `Could not read the commitment from storage: ${safeErrorMessage(error)}`
    );
  }

  if (!existing) {
    fail('commitment_not_found', 'Commitment not found.', { commitmentId: id });
  }

  const record = existing?.data;
  if (!isPlainObject(record)) {
    fail(
      'invalid_stored_record',
      'The stored commitment record is invalid and cannot be projected safely.',
      { commitmentId: id }
    );
  }

  // The storage key is authoritative for identity. If a malformed legacy record
  // lacks a matching id, use an in-memory copy with the requested id (never a
  // storage write) so similarity exclusion and output identifiers are correct.
  const normalizedRecord =
    typeof record.id === 'string' && record.id.trim() === id
      ? record
      : { ...record, id };

  return { id, record: normalizedRecord };
}

function knownStatus(record) {
  const raw =
    typeof record?.status === 'string' ? record.status.trim().toLowerCase() : '';
  return VALID_STATUS_SET.has(raw) ? raw : null;
}

function displayStatus(record, context, path = 'commitment.status') {
  return knownStatus(record) || context.text(record?.status, 50, path) || 'unknown';
}

function knownRiskLevel(value) {
  const raw = typeof value === 'string' ? value.trim().toLowerCase() : '';
  return VALID_RISK_LEVEL_SET.has(raw) ? raw : null;
}

function riskLevelOf(record) {
  return (
    knownRiskLevel(record?.riskLevel) ||
    knownRiskLevel(record?.riskAssessment?.level) ||
    'unassessed'
  );
}

function isActiveDelivery(record) {
  return ACTIVE_DELIVERY_STATUSES.has(knownStatus(record));
}

function isOverdueRecord(record, today) {
  if (!isActiveDelivery(record)) return false;
  const dueDate = parseDateLike(record?.dueDate);
  if (!dueDate) return false;
  return daysBetween(today, dueDate) < 0;
}

function isDueWithinDays(record, today, days) {
  if (!isActiveDelivery(record)) return false;
  const dueDate = parseDateLike(record?.dueDate);
  if (!dueDate) return false;
  const daysLeft = daysBetween(today, dueDate);
  return daysLeft >= 0 && daysLeft <= days;
}

function projectEvidenceFreshness(record, today) {
  const linked = Boolean(linkedIssueKey(record));
  const rawChecked = record?.evidenceLastChecked;
  const checkedDate = parseDateLike(rawChecked);

  if (!linked) {
    return {
      linked: false,
      status: 'no_jira_link',
      lastChecked: null,
      ageDays: null,
      stale: null,
      missing: true,
      staleAfterDays: EVIDENCE_STALE_AFTER_DAYS,
      note: 'No Jira issue is linked, so delivery-progress evidence is missing.',
    };
  }

  if (!checkedDate) {
    return {
      linked: true,
      status: 'missing',
      lastChecked: null,
      ageDays: null,
      stale: null,
      missing: true,
      staleAfterDays: EVIDENCE_STALE_AFTER_DAYS,
      note: 'A Jira issue is linked but evidenceLastChecked is missing or invalid.',
    };
  }

  const ageDays = daysBetween(checkedDate, today);
  const stale = ageDays > EVIDENCE_STALE_AFTER_DAYS;

  return {
    linked: true,
    status: stale ? 'stale' : 'fresh',
    lastChecked: checkedDate,
    ageDays,
    stale,
    missing: false,
    staleAfterDays: EVIDENCE_STALE_AFTER_DAYS,
    note: stale
      ? `Stored Jira evidence is ${ageDays} days old (threshold ${EVIDENCE_STALE_AFTER_DAYS} days); it has not been refreshed by this read-only capability.`
      : 'Stored Jira evidence is within the freshness threshold; it has not been refreshed by this read-only capability.',
  };
}

function projectJiraEvidence(record, context) {
  const rawJira = record?.jira;
  const jira = isPlainObject(rawJira) ? rawJira : null;
  const issueKeyRaw = linkedIssueKey(record);
  const issueKey = issueKeyRaw
    ? context.text(issueKeyRaw, 64, 'jira.issueKey')
    : null;

  if (!issueKey) {
    return {
      linked: false,
      detailsAvailable: false,
      unlinkedJiraObjectPresent: Boolean(jira),
      issueKey: null,
      source: null,
      summary: null,
      status: null,
      statusCategory: null,
      dueDate: null,
      priority: null,
      resolution: null,
      labels: [],
      blocked: null,
      blockedSignals: [],
      retrievedAt: null,
      missingFields: [],
    };
  }

  if (!jira) {
    return {
      linked: true,
      detailsAvailable: false,
      unlinkedJiraObjectPresent: false,
      issueKey,
      source: null,
      summary: null,
      status: null,
      statusCategory: null,
      dueDate: null,
      priority: null,
      resolution: null,
      labels: [],
      // null distinguishes "no stored Jira detail" from a confirmed false.
      blocked: null,
      blockedSignals: [],
      retrievedAt: null,
      missingFields: [],
    };
  }

  return {
    linked: true,
    detailsAvailable: true,
    unlinkedJiraObjectPresent: false,
    issueKey,
    source: context.nullableText(jira.source, 80, 'jira.source'),
    summary: context.nullableText(jira.summary, 300, 'jira.summary'),
    status: context.nullableText(jira.status, 100, 'jira.status'),
    statusCategory: context.nullableText(
      jira.statusCategory,
      100,
      'jira.statusCategory'
    ),
    dueDate: parseDateLike(jira.dueDate),
    priority: context.nullableText(jira.priority, 100, 'jira.priority'),
    resolution: context.nullableText(jira.resolution, 100, 'jira.resolution'),
    labels: context.stringArray(jira.labels, 20, 100, 'jira.labels'),
    // Preserve the distinction between an explicit boolean from the stored
    // Jira snapshot and a malformed or absent blocked field.
    blocked: typeof jira.blocked === 'boolean' ? jira.blocked : null,
    blockedSignals: context.stringArray(
      jira.blockedSignals,
      20,
      200,
      'jira.blockedSignals'
    ),
    retrievedAt: sanitizeTimestamp(jira.retrievedAt),
    missingFields: context.stringArray(
      jira.missingFields,
      20,
      50,
      'jira.missingFields'
    ),
  };
}

function projectStoredRiskSnapshot(record, context) {
  const stored = record?.riskAssessment;
  if (!isPlainObject(stored)) return null;

  return {
    engineVersion: context.nullableText(
      stored.engineVersion,
      50,
      'storedRiskAssessment.engineVersion'
    ),
    assessedOn: parseDateLike(stored.assessedOn),
    score: Number.isFinite(stored.score)
      ? Math.max(0, Math.min(100, stored.score))
      : null,
    level:
      knownRiskLevel(stored.level) ||
      context.nullableText(stored.level, 30, 'storedRiskAssessment.level'),
    summary: context.nullableText(
      stored.summary,
      MAX_PAGE_TEXT_LENGTH,
      'storedRiskAssessment.summary'
    ),
    // A count is a single bounded number, so report the real array length
    // instead of silently capping it like the detailed factor projection does.
    factorCount: Array.isArray(stored.factors) ? stored.factors.length : 0,
  };
}

function projectRiskAssessment(record, today, context) {
  let raw;
  try {
    // The existing production risk engine remains the single scoring
    // authority. It evaluates stored fields only; no Jira read occurs here.
    raw = assess(record, today);
  } catch (error) {
    fail(
      'risk_assessment_failed',
      `The production risk engine could not evaluate the stored commitment: ${safeErrorMessage(error)}`
    );
  }

  const rawFactors = Array.isArray(raw?.factors) ? raw.factors : [];
  if (rawFactors.length > MAX_RISK_FACTORS) context.mark('risk.factors');

  const factors = rawFactors
    .slice(0, MAX_RISK_FACTORS)
    .filter(isPlainObject)
    .map((factor, index) => ({
      id: context.text(factor.id, 100, `risk.factors[${index}].id`),
      title: context.text(factor.title, 250, `risk.factors[${index}].title`),
      points: Number.isFinite(factor.points) ? factor.points : 0,
      basis: context.text(factor.basis, 50, `risk.factors[${index}].basis`),
      evidence: context.text(
        factor.evidence,
        MAX_PAGE_TEXT_LENGTH,
        `risk.factors[${index}].evidence`
      ),
      explanation: context.text(
        factor.explanation,
        700,
        `risk.factors[${index}].explanation`
      ),
    }));

  return {
    engineVersion: context.text(raw?.engineVersion, 50, 'risk.engineVersion'),
    assessedOn: parseDateLike(raw?.assessedOn) || today,
    score: Number.isFinite(raw?.score)
      ? Math.max(0, Math.min(100, raw.score))
      : 0,
    level: knownRiskLevel(raw?.level) || 'low',
    summary: context.text(raw?.summary, MAX_PAGE_TEXT_LENGTH, 'risk.summary'),
    factors,
    missingData: context.stringArray(
      raw?.missingData,
      20,
      MAX_PAGE_TEXT_LENGTH,
      'risk.missingData'
    ),
    assumptions: context.stringArray(
      raw?.assumptions,
      20,
      MAX_PAGE_TEXT_LENGTH,
      'risk.assumptions'
    ),
  };
}

function projectClosure(record, context) {
  const closure = record?.closure;
  if (!isPlainObject(closure)) return null;

  const outcome =
    FINAL_OUTCOMES.includes(closure.outcome)
      ? closure.outcome
      : context.text(closure.outcome, 50, 'closure.outcome') || null;

  return {
    outcome,
    complete: isCompleteClosure(closure),
    actualCompletionDate: parseDateLike(closure.actualCompletionDate),
    originalPromisedDueDate: parseDateLike(closure.originalPromisedDueDate),
    delayDurationDays:
      Number.isFinite(closure.delayDurationDays) && closure.delayDurationDays >= 0
        ? closure.delayDurationDays
        : null,
    closedAt: sanitizeTimestamp(closure.closedAt),
    riskLevelAtClosure:
      knownRiskLevel(closure.riskLevelAtClosure) || null,
    hasDelayReason:
      typeof closure.delayReason === 'string' && Boolean(closure.delayReason.trim()),
    hasIncompleteWorkExplanation:
      typeof closure.incompleteWorkExplanation === 'string' &&
      Boolean(closure.incompleteWorkExplanation.trim()),
    hasCancellationReason:
      typeof closure.cancellationReason === 'string' &&
      Boolean(closure.cancellationReason.trim()),
    hasLessonsLearned:
      typeof closure.lessonsLearned === 'string' &&
      Boolean(closure.lessonsLearned.trim()),
    hasClosureNotes:
      typeof closure.closureNotes === 'string' &&
      Boolean(closure.closureNotes.trim()),
  };
}

function projectApprovalHistory(record, context) {
  const raw = Array.isArray(record?.approvalHistory)
    ? record.approvalHistory
    : [];
  const truncated = raw.length > MAX_APPROVAL_HISTORY_ITEMS;
  const slice = truncated
    ? raw.slice(raw.length - MAX_APPROVAL_HISTORY_ITEMS)
    : raw;
  const history = [];

  for (let index = 0; index < slice.length; index += 1) {
    const entry = slice[index];
    if (!isPlainObject(entry)) {
      context.mark('approvalHistory');
      continue;
    }
    history.push({
      decision: context.text(
        entry.decision,
        50,
        `approvalHistory[${index}].decision`
      ),
      fromStatus: context.text(
        entry.fromStatus,
        50,
        `approvalHistory[${index}].fromStatus`
      ),
      toStatus: context.text(
        entry.toStatus,
        50,
        `approvalHistory[${index}].toStatus`
      ),
      decidedAt: sanitizeTimestamp(entry.decidedAt),
      hasReason:
        typeof entry.reason === 'string' && Boolean(entry.reason.trim()),
      // actorAccountId and free-form reason text are intentionally omitted.
    });
  }

  if (truncated) context.mark('approvalHistory');
  return {
    history,
    totalEvents: raw.length,
    truncated,
  };
}

function projectCommitmentContext(record, today, context) {
  const base = {
    id: context.text(record.id, 200, 'commitment.id'),
    title: context.text(record.title, 150, 'commitment.title'),
    customer: context.text(record.customer, 150, 'commitment.customer'),
    dealName: context.text(record.dealName, 150, 'commitment.dealName'),
    category: context.text(record.category, 50, 'commitment.category'),
    dueDate: parseDateLike(record.dueDate) || '',
    status: displayStatus(record, context),
    riskLevel: riskLevelOf(record),
    createdAt: sanitizeTimestamp(record.createdAt),
    updatedAt: sanitizeTimestamp(record.updatedAt),
    overdue: isOverdueRecord(record, today),
    jiraLinked: Boolean(linkedIssueKey(record)),
  };

  return base;
}

function projectCommitmentForInvestigation(record, today, context) {
  return {
    ...projectCommitmentContext(record, today, context),
    description: context.text(
      record.description,
      2000,
      'commitment.description'
    ),
    acceptanceCriteria: context.text(
      record.acceptanceCriteria,
      2000,
      'commitment.acceptanceCriteria'
    ),
    additionalObligations: context.stringArray(
      record.additionalObligations,
      20,
      500,
      'commitment.additionalObligations'
    ),
    evidenceLastChecked: sanitizeTimestamp(record.evidenceLastChecked),
  };
}

function projectCommitmentSummary(record, today, context, prefix) {
  return {
    ...projectCommitmentContext(record, today, context),
    evidenceLastChecked: sanitizeTimestamp(record.evidenceLastChecked),
    jiraIssueKey: context.nullableText(
      linkedIssueKey(record),
      64,
      `${prefix}.jira.issueKey`
    ),
  };
}

function projectListItem(record, today) {
  const context = createProjectionContext();
  const riskAssessment = isPlainObject(record.riskAssessment)
    ? record.riskAssessment
    : null;
  const freshness = projectEvidenceFreshness(record, today);
  const jira = isPlainObject(record.jira) ? record.jira : null;
  const jiraLinked = Boolean(linkedIssueKey(record));

  const item = {
    ...projectCommitmentSummary(record, today, context, 'commitment'),
    riskScore: Number.isFinite(riskAssessment?.score)
      ? Math.max(0, Math.min(100, riskAssessment.score))
      : null,
    riskSummary: context.nullableText(
      riskAssessment?.summary,
      300,
      'commitment.riskSummary'
    ),
    dueInDays: parseDateLike(record.dueDate)
      ? daysBetween(today, parseDateLike(record.dueDate))
      : null,
    evidenceLastChecked: sanitizeTimestamp(record.evidenceLastChecked),
    evidenceFreshness: freshness,
    // Preserve null for an unlinked or missing stored Jira blocked field so a
    // missing snapshot is never mistaken for confirmed "not blocked".
    jiraBlocked:
      jiraLinked && jira
        ? typeof jira.blocked === 'boolean'
          ? jira.blocked
          : null
        : null,
  };

  return finalizeProjection(item, context);
}

function listMatchesFilters(record, filters, today) {
  if (filters.status && knownStatus(record) !== filters.status) return false;
  if (filters.riskLevel && riskLevelOf(record) !== filters.riskLevel) return false;

  if (
    filters.hasJiraLink !== null &&
    Boolean(linkedIssueKey(record)) !== filters.hasJiraLink
  ) {
    return false;
  }

  if (
    filters.overdue !== null &&
    isOverdueRecord(record, today) !== filters.overdue
  ) {
    return false;
  }

  if (filters.dueFrom || filters.dueTo) {
    const dueDate = parseDateLike(record.dueDate);
    if (!dueDate) return false;
    if (filters.dueFrom && dueDate < filters.dueFrom) return false;
    if (filters.dueTo && dueDate > filters.dueTo) return false;
  }

  return true;
}

async function runListCommitments(payload, dependencies) {
  const { commitmentStore, now } = dependencies;
  const clock = readClock(now);
  const data = requirePayloadObject(payload);

  const pageSize = readBoundedInteger(payloadPageSize(data), {
    fieldName: 'pageSize',
    fallback: LIST_DEFAULT_PAGE_SIZE,
    min: 1,
    max: LIST_MAX_PAGE_SIZE,
  });
  const cursor = readCursor(data.cursor);

  const filters = {
    status: readOptionalStatus(data.status),
    riskLevel: readOptionalRiskLevel(data.riskLevel),
    hasJiraLink: readOptionalBoolean(data.hasJiraLink, 'hasJiraLink'),
    overdue: readOptionalBoolean(data.overdue, 'overdue'),
    dueFrom: readOptionalDate(
      data.dueFrom ?? data.dueDateFrom ?? data.dueAfter,
      'dueFrom'
    ),
    dueTo: readOptionalDate(
      data.dueTo ?? data.dueDateTo ?? data.dueBefore,
      'dueTo'
    ),
  };

  if (filters.dueFrom && filters.dueTo && filters.dueFrom > filters.dueTo) {
    fail(
      'invalid_input',
      'dueFrom must be earlier than or equal to dueTo.'
    );
  }

  // Read exactly one bounded storage page per invocation. Even when filters
  // reject every record on the page, this capability never scans the whole
  // database in one response; the caller continues with nextCursor instead.
  const page = await getIndexPage(commitmentStore, {
    pageSize,
    cursor,
    sort: 'DESC',
  });
  const scannedCount = page.results.length;
  let malformedRecordCount = 0;
  const commitments = [];

  for (const item of page.results) {
    const record = item?.value?.data;
    if (
      !isPlainObject(record) ||
      typeof record.id !== 'string' ||
      !record.id.trim()
    ) {
      malformedRecordCount += 1;
      continue;
    }

    if (listMatchesFilters(record, filters, clock.today)) {
      commitments.push(projectListItem(record, clock.today));
    }
  }

  const nextCursor = page.nextCursor;

  return {
    actionKey: ROVO_ACTION_KEYS.listCommitments,
    capability: 'list_commitments',
    generatedAt: clock.generatedAt,
    readOnly: true,
    jiraRefreshed: false,
    filters: {
      status: filters.status,
      riskLevel: filters.riskLevel,
      hasJiraLink: filters.hasJiraLink,
      overdue: filters.overdue,
      dueFrom: filters.dueFrom,
      dueTo: filters.dueTo,
    },
    pageSize,
    count: commitments.length,
    commitments,
    scannedCount,
    pagesScanned: 1,
    malformedRecordCount,
    truncatedItemCount: commitments.filter((item) => item.truncated).length,
    hasMore: Boolean(nextCursor),
    nextCursor,
    limitations: [
      `Inspects one storage page of up to ${pageSize} records per call; continue with nextCursor when hasMore is true.`,
      'Embedding vectors and internal assessment history are not returned.',
      'Jira evidence is the stored snapshot and is not refreshed by this capability.',
    ],
  };
}

function payloadPageSize(payload) {
  return payload.pageSize ?? payload.limit;
}

function projectMatchExplanation(explanation, context) {
  const raw = isPlainObject(explanation) ? explanation : {};
  const comparableParts = Array.isArray(raw.comparableParts)
    ? raw.comparableParts
        .slice(0, 12)
        .filter(isPlainObject)
        .map((part, index) => ({
          queryField: context.text(
            part.queryField,
            100,
            `matches.explanation.comparableParts[${index}].queryField`
          ),
          historicalField: context.text(
            part.historicalField,
            100,
            `matches.explanation.comparableParts[${index}].historicalField`
          ),
          sharedTerms: context.stringArray(
            part.sharedTerms,
            8,
            100,
            `matches.explanation.comparableParts[${index}].sharedTerms`
          ),
        }))
    : [];

  if (Array.isArray(raw.comparableParts) && raw.comparableParts.length > 12) {
    context.mark('matches.explanation.comparableParts');
  }

  return {
    reasons: context.stringArray(
      raw.reasons,
      10,
      MAX_PAGE_TEXT_LENGTH,
      'matches.explanation.reasons'
    ),
    comparableParts,
    sharedTerms: context.stringArray(
      raw.sharedTerms,
      12,
      100,
      'matches.explanation.sharedTerms'
    ),
    categoryOverlap: raw.categoryOverlap === true,
  };
}

function projectSimilarCommitment(record, today, context) {
  const item = {
    ...projectCommitmentSummary(record, today, context, 'matches.commitment'),
    closure: projectClosure(record, context),
  };

  return item;
}

function evaluateQueryEmbedding(record) {
  const embedding = record.semanticEmbedding;
  if (!isPlainObject(embedding)) {
    return {
      usable: false,
      reasonCode: 'missing_embedding',
      reason:
        'No stored semantic embedding is available for this commitment. It has not been generated or backfilled by this read-only action.',
    };
  }

  if (!isCompatibleEmbedding(embedding)) {
    return {
      usable: false,
      reasonCode: 'incompatible_embedding',
      reason:
        'The stored semantic embedding is missing, malformed or incompatible with the current model contract. No backfill was attempted.',
    };
  }

  if (embedding.commitmentId !== record.id) {
    return {
      usable: false,
      reasonCode: 'embedding_identity_mismatch',
      reason:
        'The stored semantic embedding does not belong to this commitment. No write or backfill was attempted.',
    };
  }

  let preparedText;
  try {
    preparedText = prepareCommitmentText(record);
  } catch (error) {
    return {
      usable: false,
      reasonCode: 'semantic_text_unavailable',
      reason: `The commitment text cannot be prepared for similarity, and no embedding was generated or backfilled: ${safeErrorMessage(error)}`,
    };
  }

  const expectedFingerprint = fingerprintText(preparedText);
  if (embedding.sourceTextFingerprint !== expectedFingerprint) {
    return {
      usable: false,
      reasonCode: 'stale_embedding',
      reason:
        'The stored semantic embedding fingerprint does not match the current commitment text. It was not regenerated by this read-only action.',
    };
  }

  return { usable: true, embedding };
}

async function runFindSimilarCommitments(payload, dependencies) {
  const { commitmentStore, now } = dependencies;
  const clock = readClock(now);
  const data = requirePayloadObject(payload);
  const id = readCommitmentId(data);
  const limit = readBoundedInteger(data.limit, {
    fieldName: 'limit',
    fallback: SIMILAR_DEFAULT_LIMIT,
    min: 1,
    max: SIMILAR_MAX_LIMIT,
  });

  const { record } = await getStoredCommitment(commitmentStore, id);

  const context = createProjectionContext();
  const querySummary = {
    id: context.text(record.id, 200, 'commitment.id'),
    title: context.text(record.title, 150, 'commitment.title'),
  };
  const model = {
    modelIdentifier: MODEL_ID,
    modelRevision: MODEL_REVISION,
    embeddingVersion: EMBEDDING_VERSION,
    dimension: EMBEDDING_DIMENSION,
  };

  const embeddingState = evaluateQueryEmbedding(record);
  if (!embeddingState.usable) {
    const result = finalizeProjection(
      {
        actionKey: ROVO_ACTION_KEYS.findSimilarCommitments,
        capability: 'find_similar_commitments',
        generatedAt: clock.generatedAt,
        readOnly: true,
        jiraRefreshed: false,
        commitment: querySummary,
        limit,
        available: false,
        reasonCode: embeddingState.reasonCode,
        reason: embeddingState.reason,
        matches: [],
        matchCount: 0,
        scannedPages: 0,
        eligibleHistoryCount: 0,
        missingEmbeddingCount: null,
        model,
        limitations: [
          'Historical similarity reuses the existing model and embedding contract.',
          'No embedding was generated, modified or backfilled.',
        ],
      },
      context
    );
    return result;
  }

  let ranked;
  try {
    ranked = await rankHistoricalCommitments({
      commitmentStore,
      queryCommitment: record,
      queryEmbedding: embeddingState.embedding,
      maxResults: limit,
    });
  } catch (error) {
    fail(
      'similarity_failed',
      `Could not compute historical similarity from stored records: ${safeErrorMessage(error)}`
    );
  }

  if (!isPlainObject(ranked) || !Array.isArray(ranked.matches)) {
    fail(
      'invalid_similarity_response',
      'The historical similarity service returned an invalid response.'
    );
  }

  const matchContext = createProjectionContext();
  const matches = ranked.matches.slice(0, limit).map((match) => {
    const historical = match?.commitment;
    if (!isPlainObject(historical)) {
      fail(
        'invalid_similarity_response',
        'The historical similarity service returned an invalid match.'
      );
    }

    return {
      similarity:
        typeof match.similarity === 'number' && Number.isFinite(match.similarity)
          ? Math.round(match.similarity * 1e6) / 1e6
          : null,
      explanation: projectMatchExplanation(match.explanation, matchContext),
      commitment: projectSimilarCommitment(historical, clock.today, matchContext),
    };
  });

  const result = finalizeProjection(
    {
      actionKey: ROVO_ACTION_KEYS.findSimilarCommitments,
      capability: 'find_similar_commitments',
      generatedAt: clock.generatedAt,
      readOnly: true,
      jiraRefreshed: false,
      commitment: querySummary,
      limit,
      available: true,
      reasonCode: null,
      reason: null,
      matches,
      matchCount: matches.length,
      scannedPages: Number.isFinite(ranked.scannedPages)
        ? ranked.scannedPages
        : 0,
      eligibleHistoryCount: Number.isFinite(ranked.eligibleHistoryCount)
        ? ranked.eligibleHistoryCount
        : 0,
      missingEmbeddingCount: Number.isFinite(ranked.missingEmbeddingCount)
        ? ranked.missingEmbeddingCount
        : 0,
      model,
      limitations: [
        'Only completed historical commitments with a compatible stored embedding are ranked.',
        'Embedding vectors are never returned and no embedding is generated or backfilled.',
        'Jira evidence is not refreshed.',
      ],
    },
    matchContext
  );

  // Include any truncation recorded while projecting the query summary too.
  const combinedFields = [...new Set([...context.fields(), ...matchContext.fields()])];
  if (combinedFields.length) {
    result.truncated = true;
    result.truncatedFields = combinedFields;
  }
  return result;
}

function buildInvestigationPayload(record, dependencies, capabilityKey, capabilityName, includeFullContext) {
  const clock = readClock(dependencies.now);
  const context = createProjectionContext();
  const riskAssessment = projectRiskAssessment(record, clock.today, context);
  const storedRiskSnapshot = projectStoredRiskSnapshot(record, context);
  const evidenceFreshness = projectEvidenceFreshness(record, clock.today);
  const jira = projectJiraEvidence(record, context);
  const closure = projectClosure(record, context);
  const approval = projectApprovalHistory(record, context);

  const commitment = includeFullContext
    ? projectCommitmentForInvestigation(record, clock.today, context)
    : projectCommitmentSummary(record, clock.today, context, 'commitment');

  const result = finalizeProjection(
    {
      actionKey: capabilityKey,
      capability: capabilityName,
      generatedAt: clock.generatedAt,
      readOnly: true,
      jiraRefreshed: false,
      commitment,
      riskAssessment,
      factors: riskAssessment.factors,
      missingInformation: riskAssessment.missingData,
      assumptions: riskAssessment.assumptions,
      storedRiskSnapshot,
      evidenceFreshness,
      jira,
      closure,
      approvalHistory: approval.history,
      approvalHistoryMeta: {
        totalEvents: approval.totalEvents,
        truncated: approval.truncated,
        omittedFields: ['actorAccountId', 'reason'],
      },
      limitations: [
        'Uses only stored commitment fields and stored Jira evidence; Jira is not queried or refreshed.',
        'Missing or stale evidence is reported separately from actual risk factors.',
        'Free-form approval reasons, closure notes and actor account IDs are omitted from this projection.',
      ],
    },
    context
  );

  return result;
}

async function runInvestigateCommitment(payload, dependencies) {
  const data = requirePayloadObject(payload);
  const id = readCommitmentId(data);
  const { record } = await getStoredCommitment(
    dependencies.commitmentStore,
    id
  );
  return buildInvestigationPayload(
    record,
    dependencies,
    ROVO_ACTION_KEYS.investigateCommitment,
    'investigate_commitment',
    true
  );
}

async function runExplainRisk(payload, dependencies) {
  const data = requirePayloadObject(payload);
  const id = readCommitmentId(data);
  const { record } = await getStoredCommitment(
    dependencies.commitmentStore,
    id
  );
  return buildInvestigationPayload(
    record,
    dependencies,
    ROVO_ACTION_KEYS.explainRisk,
    'explain_risk',
    false
  );
}

function createEmptyPortfolioCounts() {
  const status = { unknown: 0 };
  for (const value of VALID_STATUSES) status[value] = 0;
  const risk = {};
  for (const value of VALID_RISK_LEVELS) risk[value] = 0;
  return {
    status,
    risk,
    overdue: 0,
    dueWithin7Days: 0,
    jiraLinked: 0,
    jiraUnlinked: 0,
    blockedJira: 0,
    staleEvidence: 0,
    missingEvidence: 0,
    missingCriticalInfo: 0,
    missingCriticalInfoBreakdown: {
      missingDueDate: 0,
      missingAcceptanceCriteria: 0,
      missingJiraLink: 0,
      missingEvidenceLastChecked: 0,
    },
  };
}

function applyPortfolioRecord(counts, record, today) {
  const status = knownStatus(record);
  if (status) {
    counts.status[status] += 1;
  } else {
    counts.status.unknown = (counts.status.unknown || 0) + 1;
  }

  const riskLevel = riskLevelOf(record);
  counts.risk[riskLevel] += 1;

  const issueKey = linkedIssueKey(record);
  const linked = Boolean(issueKey);
  if (linked) counts.jiraLinked += 1;
  else counts.jiraUnlinked += 1;

  if (linked && isPlainObject(record.jira) && record.jira.blocked === true) {
    counts.blockedJira += 1;
  }

  const freshness = projectEvidenceFreshness(record, today);
  if (freshness.status === 'stale') counts.staleEvidence += 1;
  if (freshness.status === 'missing') counts.missingEvidence += 1;

  if (isOverdueRecord(record, today)) counts.overdue += 1;
  if (isDueWithinDays(record, today, 7)) counts.dueWithin7Days += 1;

  // Missing critical information follows the production risk engine's inputs.
  // It is only counted for live delivery commitments, so a properly completed
  // historical record is not reported as missing risk data.
  if (isActiveDelivery(record)) {
    const missing = [];
    if (!parseDateLike(record.dueDate)) missing.push('missingDueDate');

    const criteriaSource =
      record.acceptanceCriteria === undefined ||
      record.acceptanceCriteria === null
        ? record.description
        : record.acceptanceCriteria;
    if (!String(criteriaSource ?? '').trim()) {
      missing.push('missingAcceptanceCriteria');
    }

    if (
      (status === 'approved' || status === 'in_progress') &&
      !linked
    ) {
      missing.push('missingJiraLink');
    }

    if (linked && freshness.status === 'missing') {
      missing.push('missingEvidenceLastChecked');
    }

    if (missing.length) {
      counts.missingCriticalInfo += 1;
      for (const reason of missing) {
        counts.missingCriticalInfoBreakdown[reason] += 1;
      }
    }
  }
}

async function runSummarizePortfolioRisk(payload, dependencies) {
  const { commitmentStore, now } = dependencies;
  const clock = readClock(now);
  const data = requirePayloadObject(payload);

  const pageSize = readBoundedInteger(data.pageSize, {
    fieldName: 'pageSize',
    fallback: PORTFOLIO_DEFAULT_PAGE_SIZE,
    min: 1,
    max: PORTFOLIO_MAX_PAGE_SIZE,
  });
  const maxPages = readBoundedInteger(data.maxPages, {
    fieldName: 'maxPages',
    fallback: PORTFOLIO_DEFAULT_MAX_PAGES,
    min: 1,
    max: PORTFOLIO_MAX_MAX_PAGES,
  });

  const counts = createEmptyPortfolioCounts();
  let scanCursor = null;
  let pagesScanned = 0;
  let scannedCount = 0;
  let validRecordCount = 0;
  let malformedRecordCount = 0;
  let complete = false;

  while (pagesScanned < maxPages) {
    const page = await getIndexPage(commitmentStore, {
      pageSize,
      cursor: scanCursor,
      sort: 'DESC',
    });
    pagesScanned += 1;
    scannedCount += page.results.length;

    for (const item of page.results) {
      const record = item?.value?.data;
      if (
        !isPlainObject(record) ||
        typeof record.id !== 'string' ||
        !record.id.trim()
      ) {
        malformedRecordCount += 1;
        continue;
      }
      validRecordCount += 1;
      applyPortfolioRecord(counts, record, clock.today);
    }

    scanCursor = page.nextCursor;
    if (!scanCursor) {
      complete = true;
      break;
    }
  }

  const scanStatus = complete ? 'complete' : 'partial';
  const maxRecordsPerScan = pageSize * maxPages;

  return {
    actionKey: ROVO_ACTION_KEYS.summarizePortfolioRisk,
    capability: 'summarize_portfolio_risk',
    generatedAt: clock.generatedAt,
    readOnly: true,
    jiraRefreshed: false,
    complete,
    scanStatus,
    partial: !complete,
    scannedCount,
    totalExamined: scannedCount,
    validRecordCount,
    malformedRecordCount,
    pagesScanned,
    scanLimits: {
      pageSize,
      maxPages,
      maxRecordsPerScan,
    },
    statusCounts: counts.status,
    riskCounts: counts.risk,
    overdueCount: counts.overdue,
    dueWithin7DaysCount: counts.dueWithin7Days,
    jiraLinkedCount: counts.jiraLinked,
    jiraUnlinkedCount: counts.jiraUnlinked,
    blockedJiraCount: counts.blockedJira,
    staleEvidenceCount: counts.staleEvidence,
    missingEvidenceCount: counts.missingEvidence,
    missingCriticalInfoCount: counts.missingCriticalInfo,
    missingCriticalInfoBreakdown: counts.missingCriticalInfoBreakdown,
    counts: {
      totalExamined: scannedCount,
      status: counts.status,
      risk: counts.risk,
      overdue: counts.overdue,
      dueWithin7Days: counts.dueWithin7Days,
      jiraLinked: counts.jiraLinked,
      jiraUnlinked: counts.jiraUnlinked,
      blockedJira: counts.blockedJira,
      staleEvidence: counts.staleEvidence,
      missingEvidence: counts.missingEvidence,
      missingCriticalInfo: counts.missingCriticalInfo,
    },
    limitations: [
      complete
        ? `Complete scan: examined all ${scannedCount} stored record(s) across ${pagesScanned} page(s).`
        : `Partial scan: examined ${scannedCount} stored record(s) across ${pagesScanned} page(s), but more records exist. Do not treat these counts as the complete portfolio.`,
      'Counts are based on stored records and do not refresh Jira evidence.',
      'Malformed records were skipped and counted separately in malformedRecordCount.',
      'Overdue, due-within-7-days and missing-critical-information counts apply only to active delivery commitments; blocked-Jira and stale-evidence counts reflect all linked stored records.',
    ],
  };
}

/**
 * Enforce the conservative response-size budget before returning to Forge.
 * The platform action limit is 1 MB; keeping responses well below that leaves
 * headroom for Forge's wrapper and avoids an opaque platform failure.
 */
export function measureSerializedBytes(value) {
  let json;
  try {
    json = JSON.stringify(value);
  } catch (error) {
    fail(
      'serialization_error',
      `The capability response could not be serialized as JSON: ${safeErrorMessage(error)}`
    );
  }
  if (typeof json !== 'string') {
    fail('serialization_error', 'The capability response could not be serialized as JSON.');
  }
  return new TextEncoder().encode(json).length;
}

export function assertResponseBudget(result, actionKey = 'rovo-action') {
  const bytes = measureSerializedBytes(result);
  if (bytes > ROVO_RESPONSE_BUDGET_BYTES) {
    fail(
      'response_too_large',
      `The ${actionKey} response (${bytes} bytes) exceeds the ${ROVO_RESPONSE_BUDGET_BYTES}-byte safety budget. Narrow the request or page through results.`,
      {
        actionKey,
        budgetBytes: ROVO_RESPONSE_BUDGET_BYTES,
        actualBytes: bytes,
      }
    );
  }
  return result;
}

/**
 * Wrap one capability with authorization, dependency validation and response
 * budget enforcement. Authorization always runs before payload validation or
 * any storage read so unauthorized callers cannot probe stored data.
 */
async function executeCapability({
  payload,
  context,
  dependencies,
  actionKey,
  runner,
}) {
  await authorizeRovoCapability({
    context,
    checkGlobalAdmin: dependencies?.checkGlobalAdmin,
  });
  const resolvedDependencies = requireDependencies(dependencies);
  const result = await runner(payload, resolvedDependencies);
  return assertResponseBudget(result, actionKey);
}

export async function listCommitments(payload, context, dependencies = {}) {
  return executeCapability({
    payload,
    context,
    dependencies,
    actionKey: ROVO_ACTION_KEYS.listCommitments,
    runner: runListCommitments,
  });
}

export async function investigateCommitment(payload, context, dependencies = {}) {
  return executeCapability({
    payload,
    context,
    dependencies,
    actionKey: ROVO_ACTION_KEYS.investigateCommitment,
    runner: runInvestigateCommitment,
  });
}

export async function explainRisk(payload, context, dependencies = {}) {
  return executeCapability({
    payload,
    context,
    dependencies,
    actionKey: ROVO_ACTION_KEYS.explainRisk,
    runner: runExplainRisk,
  });
}

export async function findSimilarCommitments(payload, context, dependencies = {}) {
  return executeCapability({
    payload,
    context,
    dependencies,
    actionKey: ROVO_ACTION_KEYS.findSimilarCommitments,
    runner: runFindSimilarCommitments,
  });
}

export async function summarizePortfolioRisk(
  payload,
  context,
  dependencies = {}
) {
  return executeCapability({
    payload,
    context,
    dependencies,
    actionKey: ROVO_ACTION_KEYS.summarizePortfolioRisk,
    runner: runSummarizePortfolioRisk,
  });
}

/**
 * Bind the injected dependencies once for the Forge entrypoint. The returned
 * functions have the exact `(payload, context)` signature Forge action
 * functions receive, and each still performs its own authorization check.
 */
export function createRovoCapabilityHandlers(dependencies) {
  const bound = { ...dependencies };
  return {
    listCommitments: (payload, context) =>
      listCommitments(payload, context, bound),
    investigateCommitment: (payload, context) =>
      investigateCommitment(payload, context, bound),
    explainRisk: (payload, context) =>
      explainRisk(payload, context, bound),
    findSimilarCommitments: (payload, context) =>
      findSimilarCommitments(payload, context, bound),
    summarizePortfolioRisk: (payload, context) =>
      summarizePortfolioRisk(payload, context, bound),
  };
}
