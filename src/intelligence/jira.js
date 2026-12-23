/*
 * STAGE 2: AUTHORITATIVE JIRA EVIDENCE
 *
 * This module owns everything related to reading a Jira issue and turning it
 * into the normalized evidence shape that the existing risk engine consumes:
 *
 *   commitment.jira.issueKey
 *   commitment.jira.dueDate
 *   commitment.jira.blocked
 *   commitment.evidenceLastChecked
 *
 * It deliberately does NOT import @forge/api. The resolver in src/index.js
 * supplies an authenticated `requestJira(issueKey)` function that calls
 * asUser().requestJira(...). Keeping the Forge dependency at the resolver
 * boundary means this module can be tested with ordinary mocked HTTP responses
 * and no live Jira workspace.
 *
 * Security rules enforced here:
 *   1. Issue keys are validated before any request is attempted.
 *   2. Jira data is only ever read from Jira's response. A client-supplied
 *      snapshot is rejected, never persisted.
 *   3. Optional fields that Jira did not return are stored as null (or an empty
 *      labels array when Jira explicitly returned no labels). They are never
 *      replaced with invented defaults.
 *   4. A blocked signal is only raised from evidence Jira actually returned:
 *      a status named "Blocked", the exact "blocked" label, or an inward
 *      "is blocked by" issue link. No custom fields are guessed.
 *   5. Risk is recalculated through the resolver's existing saveAssessment path
 *      before storage is written. This module never implements its own scoring.
 */

export const JIRA_EVIDENCE_SOURCE = 'jira-rest-api-v3';

// Error codes make the failure reason explicit to the resolver and the UI.
// The human-readable message is still safe to display to the user.
export const JIRA_ERROR_CODES = Object.freeze({
  INVALID_ISSUE_KEY: 'invalid_issue_key',
  COMMITMENT_NOT_FOUND: 'commitment_not_found',
  NO_LINKED_ISSUE: 'no_linked_issue',
  ISSUE_NOT_FOUND: 'jira_issue_not_found',
  ACCESS_DENIED: 'jira_access_denied',
  AUTHENTICATION_FAILED: 'jira_authentication_failed',
  API_ERROR: 'jira_api_error',
  NETWORK_ERROR: 'jira_network_error',
  INVALID_RESPONSE: 'jira_invalid_response',
  CLIENT_SNAPSHOT_REJECTED: 'client_jira_snapshot_rejected',
  SYNC_CONFLICT: 'jira_sync_conflict',
});

/**
 * Structured error used for every Jira failure. `code` is stable for tests and
 * callers; `details` carries non-sensitive context such as the HTTP status.
 */
export class JiraIntegrationError extends Error {
  constructor(code, message, details = {}) {
    super(message);
    this.name = 'JiraIntegrationError';
    this.code = code;
    this.details = details;
  }
}

// Jira project keys begin with an uppercase letter and contain uppercase
// letters, digits or underscores, followed by a hyphen and an issue number.
// Accepting lowercase input is friendly, but the stored key is canonicalized.
const ISSUE_KEY_PATTERN = /^[A-Z][A-Z0-9_]+-\d+$/;
const MAX_ISSUE_KEY_LENGTH = 64;

// These payload keys would represent a client-supplied Jira snapshot. The
// resolver rejects them outright rather than silently ignoring them, so a
// caller cannot believe their fabricated evidence was used.
const CLIENT_SNAPSHOT_KEYS = Object.freeze([
  'jira',
  'jiraIssue',
  'jiraSnapshot',
  'jiraEvidence',
  'jiraFields',
  'issue',
  'issueData',
  'fields',
  'snapshot',
  'evidence',
]);

const OPTIONAL_FIELD_NAMES = Object.freeze([
  'summary',
  'status',
  'statusCategory',
  'assignee',
  'dueDate',
  'priority',
  'resolution',
  'labels',
]);

function readNonEmptyString(value) {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function normalizeTimestamp(value) {
  if (typeof value === 'string' && !Number.isNaN(Date.parse(value))) {
    return new Date(value).toISOString();
  }
  return new Date().toISOString();
}

function isStrictDate(value) {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    return false;
  }

  const timestamp = Date.parse(`${value}T00:00:00Z`);
  if (Number.isNaN(timestamp)) return false;

  return new Date(timestamp).toISOString().slice(0, 10) === value;
}

/**
 * Validate and canonicalize a Jira issue key. Throws a structured error for
 * empty, malformed, path-like or overly long values before any Jira request.
 */
export function validateIssueKey(value) {
  if (typeof value !== 'string') {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.INVALID_ISSUE_KEY,
      'Enter a valid Jira issue key such as DB-123.'
    );
  }

  const key = value.trim().toUpperCase();

  if (
    !key ||
    key.length > MAX_ISSUE_KEY_LENGTH ||
    !ISSUE_KEY_PATTERN.test(key)
  ) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.INVALID_ISSUE_KEY,
      'Enter a valid Jira issue key such as DB-123.'
    );
  }

  return key;
}

/**
 * Reject request payloads that try to supply Jira evidence from the browser.
 * Only `id` and the issue key selector belong in these resolver payloads.
 */
export function assertNoClientJiraSnapshot(payload) {
  if (!payload || typeof payload !== 'object') return;

  for (const key of CLIENT_SNAPSHOT_KEYS) {
    if (Object.prototype.hasOwnProperty.call(payload, key)) {
      throw new JiraIntegrationError(
        JIRA_ERROR_CODES.CLIENT_SNAPSHOT_REJECTED,
        'Jira evidence is read from Jira on the server and cannot be supplied by the client.'
      );
    }
  }
}

/**
 * Return true when Jira's own authoritative fields say the issue is complete.
 * Status category `done` is Jira's canonical completion marker; a non-null
 * resolution is also factual evidence that the issue was resolved. Missing
 * nested fields return false, so an unknown blocker remains conservatively
 * flagged rather than being silently ignored.
 */
function isResolvedIssueFields(fields) {
  const categoryKey = readNonEmptyString(fields?.status?.statusCategory?.key);
  if (categoryKey && categoryKey.toLowerCase() === 'done') return true;

  return Boolean(readNonEmptyString(fields?.resolution?.name));
}

/**
 * Detect defensible blocked signals from the fields Jira actually returned.
 * The result is an array of human-readable reasons so the UI can explain why
 * an issue is considered blocked.
 *
 * A completed issue is not blocked: lingering "blocked" labels or issue links
 * are historic and must not create a current blocked-risk signal.
 */
export function detectBlockedSignals(fields) {
  if (isResolvedIssueFields(fields)) return [];

  const signals = [];

  const statusName = readNonEmptyString(fields?.status?.name);
  // Match statuses such as "Blocked" or "Blocked - waiting on vendor", but not
  // negated or historical names such as "Not blocked" or "Previously blocked".
  if (statusName && /^blocked\b/i.test(statusName)) {
    signals.push(`Jira status is "${statusName}"`);
  }

  const labels = Array.isArray(fields?.labels) ? fields.labels : [];
  for (const label of labels) {
    const text = readNonEmptyString(label);
    if (text && text.toLowerCase() === 'blocked') {
      signals.push(`Jira label "${text}" is applied`);
    }
  }

  // Jira's default "Blocks" link type has an inward description of
  // "is blocked by". An inward issue therefore means this issue is blocked by
  // the linked issue. Unrelated link types such as "relates to" are ignored.
  // Links where this issue only has an outwardIssue mean this issue blocks
  // another issue, not that this issue is blocked.
  const issueLinks = Array.isArray(fields?.issuelinks) ? fields.issuelinks : [];
  for (const link of issueLinks) {
    const type = link?.type || {};
    const inwardDescription = readNonEmptyString(type.inward);
    const typeName = readNonEmptyString(type.name);
    const indicatesBlocked =
      (inwardDescription && inwardDescription.toLowerCase().includes('blocked by')) ||
      (typeName && typeName.toLowerCase().includes('blocked by'));
    const inwardIssue = link?.inwardIssue;
    const blockingIssueKey = readNonEmptyString(inwardIssue?.key);

    // If Jira says the blocking issue itself is done or resolved, it no
    // longer blocks this issue. Unknown nested fields stay flagged.
    if (
      indicatesBlocked &&
      blockingIssueKey &&
      !isResolvedIssueFields(inwardIssue?.fields)
    ) {
      signals.push(
        `Jira issue ${blockingIssueKey} ${inwardDescription || 'blocks this issue'}`
      );
    }
  }

  // A label could be duplicated by Jira or repeated by a caller. Keep the
  // explanation stable and avoid duplicate reasons in the UI.
  return [...new Set(signals)];
}

/**
 * Convert an authoritative Jira issue response into DealBridge's normalized
 * evidence object. Missing optional fields become null and are listed in
 * `missingFields` so the UI can be honest about what Jira did not provide.
 */
export function normalizeJiraIssue({
  issue,
  requestedIssueKey,
  retrievedAt = new Date().toISOString(),
}) {
  if (!issue || typeof issue !== 'object' || Array.isArray(issue)) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.INVALID_RESPONSE,
      'Jira returned an invalid issue response.'
    );
  }

  const fields = issue.fields;
  if (!fields || typeof fields !== 'object' || Array.isArray(fields)) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.INVALID_RESPONSE,
      'Jira returned an issue without its fields.'
    );
  }

  const responseKey = readNonEmptyString(issue.key);
  const normalizedRequestedKey = requestedIssueKey
    ? validateIssueKey(requestedIssueKey)
    : null;

  // The response key is authoritative. If Jira echoes a different key than the
  // one requested, refuse the response instead of linking the wrong issue.
  if (
    responseKey &&
    normalizedRequestedKey &&
    responseKey.toUpperCase() !== normalizedRequestedKey
  ) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.INVALID_RESPONSE,
      `Jira returned issue ${responseKey} while ${normalizedRequestedKey} was requested.`
    );
  }

  const issueKey = responseKey
    ? responseKey.toUpperCase()
    : normalizedRequestedKey;

  if (!issueKey) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.INVALID_RESPONSE,
      'Jira returned an issue without a usable key.'
    );
  }

  const statusName = readNonEmptyString(fields.status?.name);
  const statusCategory = readNonEmptyString(fields.status?.statusCategory?.name);
  const statusCategoryKey = readNonEmptyString(fields.status?.statusCategory?.key);

  const labels = Array.isArray(fields.labels)
    ? fields.labels
        .map((label) => readNonEmptyString(label))
        .filter((label) => label !== null)
    : null;

  const rawDueDate = readNonEmptyString(fields.duedate);
  const dueDate = rawDueDate && isStrictDate(rawDueDate) ? rawDueDate : null;

  const blockedSignals = detectBlockedSignals(fields);
  const normalized = {
    source: JIRA_EVIDENCE_SOURCE,
    issueKey,
    issueId: readNonEmptyString(issue.id),
    summary: readNonEmptyString(fields.summary),
    status: statusName,
    statusCategory,
    statusCategoryKey,
    assignee: readNonEmptyString(fields.assignee?.displayName),
    assigneeAccountId: readNonEmptyString(fields.assignee?.accountId),
    dueDate,
    priority: readNonEmptyString(fields.priority?.name),
    resolution: readNonEmptyString(fields.resolution?.name),
    labels,
    blocked: blockedSignals.length > 0,
    blockedSignals,
    retrievedAt: normalizeTimestamp(retrievedAt),
  };

  // `missingFields` distinguishes "Jira returned null" from an empty label
  // list. An empty array means Jira explicitly returned no labels; null means
  // the labels field was not available at all.
  normalized.missingFields = OPTIONAL_FIELD_NAMES.filter((field) => {
    const value = normalized[field];
    return value === null || value === undefined;
  });

  return normalized;
}

function extractJiraErrorMessage(body) {
  const messages = [];

  if (Array.isArray(body?.errorMessages)) {
    for (const message of body.errorMessages) {
      const text = readNonEmptyString(message);
      if (text) messages.push(text);
    }
  }

  if (body?.errors && typeof body.errors === 'object' && !Array.isArray(body.errors)) {
    for (const value of Object.values(body.errors)) {
      const text = readNonEmptyString(value);
      if (text) messages.push(text);
    }
  }

  return messages.join(' ');
}

async function readJiraErrorBody(response) {
  if (!response || typeof response.json !== 'function') return '';
  try {
    return extractJiraErrorMessage(await response.json());
  } catch {
    return '';
  }
}

/**
 * Fetch one issue using the authenticated request function supplied by the
 * resolver. The request function receives only a validated issue key; it is
 * responsible for building the safe Forge route and calling
 * asUser().requestJira.
 */
export async function fetchJiraIssue({
  issueKey,
  requestJira,
  retrievedAt = new Date().toISOString(),
}) {
  const key = validateIssueKey(issueKey);

  if (typeof requestJira !== 'function') {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.API_ERROR,
      'Jira access is not configured for this app.'
    );
  }

  let response;
  try {
    response = await requestJira(key);
  } catch (error) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.NETWORK_ERROR,
      `Could not reach Jira to read issue ${key}: ${error?.message || 'unknown network error'}`,
      { issueKey: key }
    );
  }

  if (!response || typeof response !== 'object') {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.INVALID_RESPONSE,
      'Jira returned an invalid response.'
    );
  }

  const status = typeof response.status === 'number' ? response.status : null;

  if (status === 404) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.ISSUE_NOT_FOUND,
      `Jira issue ${key} was not found.`,
      { issueKey: key, status }
    );
  }

  if (status === 401) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.AUTHENTICATION_FAILED,
      `Jira authentication failed while reading issue ${key}. Sign in to Jira and try again.`,
      { issueKey: key, status }
    );
  }

  if (status === 403) {
    const detail = await readJiraErrorBody(response);
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.ACCESS_DENIED,
      `You do not have permission to view Jira issue ${key}.${detail ? ` Jira said: ${detail}` : ''}`,
      { issueKey: key, status }
    );
  }

  if (response.ok === false || (status !== null && status >= 400)) {
    const detail = await readJiraErrorBody(response);
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.API_ERROR,
      `Jira returned HTTP ${status ?? 'unknown'} while reading issue ${key}.${detail ? ` ${detail}` : ''}`,
      { issueKey: key, status }
    );
  }

  let body;
  try {
    body = await response.json();
  } catch {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.INVALID_RESPONSE,
      `Jira returned an unreadable response for issue ${key}.`,
      { issueKey: key, status }
    );
  }

  return normalizeJiraIssue({
    issue: body,
    requestedIssueKey: key,
    retrievedAt,
  });
}

function requireCommitmentStore(commitmentStore) {
  if (
    !commitmentStore ||
    typeof commitmentStore.get !== 'function' ||
    typeof commitmentStore.set !== 'function'
  ) {
    throw new Error('Commitment storage is not configured.');
  }
}

function requireRiskRecalculation(recalculateRisk) {
  if (typeof recalculateRisk !== 'function') {
    throw new Error('Jira evidence risk recalculation is not configured.');
  }
}

function requireCommitmentId(id) {
  if (typeof id !== 'string' || !id.trim()) {
    throw new Error('A valid commitment ID is required.');
  }
  return id.trim();
}

async function getExistingCommitment(commitmentStore, commitmentId) {
  const existing = await commitmentStore.get(commitmentId);

  if (!existing) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.COMMITMENT_NOT_FOUND,
      'Commitment not found.'
    );
  }

  if (!existing.data || typeof existing.data !== 'object') {
    throw new Error('The stored commitment is invalid.');
  }

  return existing;
}

/**
 * Return the currently linked issue key from the canonical `jira.issueKey`
 * location, with a read-only fallback for older records that only contain the
 * legacy `jiraIssueKey` string. New writes always remove the legacy field.
 */
export function linkedIssueKey(commitment) {
  const canonical = readNonEmptyString(commitment?.jira?.issueKey);
  if (canonical) return canonical;

  return readNonEmptyString(commitment?.jiraIssueKey);
}

function sameIssueKey(first, second) {
  if (typeof first !== 'string' || typeof second !== 'string') return false;
  return first.trim().toUpperCase() === second.trim().toUpperCase();
}

function latestTimestamp(first, second) {
  const firstTime = Date.parse(first);
  const secondTime = Date.parse(second);

  if (Number.isNaN(firstTime)) return normalizeTimestamp(second);
  if (Number.isNaN(secondTime)) return new Date(firstTime).toISOString();
  return new Date(Math.max(firstTime, secondTime)).toISOString();
}

async function recalculateAndPersist({
  commitmentStore,
  commitmentId,
  existing,
  updated,
  recalculateRisk,
}) {
  // The production risk engine is the only scoring authority. Recalculate
  // before writing so a scoring failure cannot leave half-updated evidence.
  const assessed = await recalculateRisk(updated, existing);
  if (!assessed || typeof assessed !== 'object') {
    throw new Error('Jira evidence risk recalculation returned no record.');
  }

  await commitmentStore.set(
    commitmentId,
    {
      data: assessed,
      createdAt: existing.createdAt,
      updatedAt: assessed.updatedAt || updated.updatedAt,
    },
    { keyPolicy: 'OVERRIDE' }
  );

  return assessed;
}

/**
 * Link an issue to a commitment and store only normalized, server-read Jira
 * evidence. Linking is allowed to replace an existing link; the caller does
 * not need to unlink first.
 */
export async function linkJiraIssue({
  commitmentStore,
  id,
  issueKey,
  requestJira,
  recalculateRisk,
  clientPayload = null,
  retrievedAt = new Date().toISOString(),
}) {
  if (clientPayload !== null && clientPayload !== undefined) {
    assertNoClientJiraSnapshot(clientPayload);
  }

  requireCommitmentStore(commitmentStore);
  requireRiskRecalculation(recalculateRisk);

  const commitmentId = requireCommitmentId(id);
  await getExistingCommitment(commitmentStore, commitmentId);

  // Fetch first, then write. If Jira rejects the request or the user cannot
  // read the issue, the commitment keeps its previous evidence untouched.
  const evidence = await fetchJiraIssue({
    issueKey,
    requestJira,
    retrievedAt,
  });

  // The Jira request can take seconds. Re-read after it completes so an
  // approval decision, closure or ordinary edit made during the request is not
  // overwritten by the pre-fetch snapshot. If the commitment was deleted while
  // Jira was being read, do not recreate it.
  const existing = await getExistingCommitment(commitmentStore, commitmentId);

  const updated = {
    ...existing.data,
    jira: evidence,
    evidenceLastChecked: evidence.retrievedAt,
    updatedAt: latestTimestamp(evidence.retrievedAt, existing.data.updatedAt),
  };

  // Remove the old duplicate representation if it existed on a legacy record.
  delete updated.jiraIssueKey;

  return recalculateAndPersist({
    commitmentStore,
    commitmentId,
    existing,
    updated,
    recalculateRisk,
  });
}

/**
 * Refresh evidence for the issue already linked to the commitment. The stored
 * issue key is authoritative; any issue key supplied in the request is ignored.
 */
export async function syncJiraIssue({
  commitmentStore,
  id,
  requestJira,
  recalculateRisk,
  clientPayload = null,
  retrievedAt = new Date().toISOString(),
}) {
  if (clientPayload !== null && clientPayload !== undefined) {
    assertNoClientJiraSnapshot(clientPayload);
  }

  requireCommitmentStore(commitmentStore);
  requireRiskRecalculation(recalculateRisk);

  const commitmentId = requireCommitmentId(id);
  const initial = await getExistingCommitment(commitmentStore, commitmentId);
  const storedIssueKey = linkedIssueKey(initial.data);

  if (!storedIssueKey) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.NO_LINKED_ISSUE,
      'This commitment has no linked Jira issue to synchronize.'
    );
  }

  const evidence = await fetchJiraIssue({
    issueKey: storedIssueKey,
    requestJira,
    retrievedAt,
  });

  // Re-read after the Jira request so concurrent edits or approval decisions
  // survive. If the link was removed or replaced while Jira was being read,
  // refuse to write this now-stale issue's evidence.
  const existing = await getExistingCommitment(commitmentStore, commitmentId);
  const currentIssueKey = linkedIssueKey(existing.data);

  if (!currentIssueKey) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.NO_LINKED_ISSUE,
      'This commitment no longer has a linked Jira issue to synchronize.'
    );
  }

  if (!sameIssueKey(currentIssueKey, storedIssueKey)) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.SYNC_CONFLICT,
      'The linked Jira issue changed while synchronization was in progress. Refresh and try again.'
    );
  }

  const updated = {
    ...existing.data,
    jira: evidence,
    evidenceLastChecked: evidence.retrievedAt,
    updatedAt: latestTimestamp(evidence.retrievedAt, existing.data.updatedAt),
  };

  delete updated.jiraIssueKey;

  return recalculateAndPersist({
    commitmentStore,
    commitmentId,
    existing,
    updated,
    recalculateRisk,
  });
}

/**
 * Deterministic key for one unlink of one specific link state. Retrying a
 * failed unlink after the audit event was written maps to the same key so the
 * retry repairs the commitment without creating a second audit event. A later
 * link/sync produces a new evidence timestamp and therefore a new key, so
 * separate unlink cycles still get separate audit events.
 */
export function jiraUnlinkEventKey(
  commitmentId,
  issueKey = 'legacy',
  evidenceTimestamp = 'none'
) {
  const normalizedIssue = String(issueKey ?? 'legacy').trim().toUpperCase();
  const normalizedEvidence = String(evidenceTimestamp ?? 'none').trim() || 'none';
  return `jira-unlink:${commitmentId}:${encodeURIComponent(normalizedIssue)}:${encodeURIComponent(normalizedEvidence)}`;
}

/**
 * Remove the Jira association and current evidence while preserving every
 * unrelated commitment field. The risk engine is recalculated so Jira-specific
 * factors stop firing. Approval and closure state are never changed here.
 *
 * If an audit store is supplied, one immutable `jira_unlinked` event records
 * which issue was removed and who performed the action.
 */
export async function unlinkJiraIssue({
  commitmentStore,
  auditEventStore = null,
  id,
  recalculateRisk,
  actorAccountId = null,
  clientPayload = null,
  unlinkedAt = new Date().toISOString(),
}) {
  if (clientPayload !== null && clientPayload !== undefined) {
    assertNoClientJiraSnapshot(clientPayload);
  }

  requireCommitmentStore(commitmentStore);
  requireRiskRecalculation(recalculateRisk);

  const commitmentId = requireCommitmentId(id);
  const existing = await getExistingCommitment(commitmentStore, commitmentId);
  const removedIssueKey = linkedIssueKey(existing.data);

  if (!removedIssueKey) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.NO_LINKED_ISSUE,
      'This commitment has no linked Jira issue to unlink.'
    );
  }

  const removedEvidenceLastChecked = readNonEmptyString(
    existing.data.evidenceLastChecked
  );
  const operationTimestamp = normalizeTimestamp(unlinkedAt);

  if (auditEventStore && typeof auditEventStore.set === 'function') {
    const evidenceTimestamp =
      readNonEmptyString(existing.data.jira?.retrievedAt) ||
      removedEvidenceLastChecked ||
      'none';
    const eventKey = jiraUnlinkEventKey(
      commitmentId,
      removedIssueKey,
      evidenceTimestamp
    );

    // If a previous attempt wrote this exact audit event and then failed to
    // save the commitment, reuse that event and finish the commitment write.
    // This keeps retries at-most-once for the audit trail.
    const priorEvent =
      typeof auditEventStore.get === 'function'
        ? await auditEventStore.get(eventKey)
        : undefined;

    if (priorEvent) {
      if (
        priorEvent.data?.type !== 'jira_unlinked' ||
        priorEvent.data?.commitmentId !== commitmentId ||
        priorEvent.data?.issueKey !== removedIssueKey
      ) {
        throw new Error(
          'Existing Jira unlink audit event does not match this operation.'
        );
      }
    } else {
      const event = {
        id: eventKey,
        type: 'jira_unlinked',
        commitmentId,
        createdAt: operationTimestamp,
        unlinkedAt: operationTimestamp,
        issueKey: removedIssueKey,
        evidenceLastChecked: removedEvidenceLastChecked || null,
        actorAccountId: readNonEmptyString(actorAccountId),
      };

      await auditEventStore.set(
        eventKey,
        { data: event, commitmentId, createdAt: operationTimestamp },
        { keyPolicy: 'FAIL_IF_EXISTS' }
      );
    }
  }

  // The audit write can yield to other requests. Re-read before saving so an
  // approval decision or ordinary edit made during that wait is preserved.
  const fresh = await getExistingCommitment(commitmentStore, commitmentId);
  const freshIssueKey = linkedIssueKey(fresh.data);

  if (!freshIssueKey) {
    // Another request already removed the link while this one was auditing.
    return fresh.data;
  }

  if (!sameIssueKey(freshIssueKey, removedIssueKey)) {
    throw new JiraIntegrationError(
      JIRA_ERROR_CODES.SYNC_CONFLICT,
      'The linked Jira issue changed while unlinking. Refresh and try again.'
    );
  }

  // Build the remaining record explicitly so only Jira-owned fields are
  // removed. Status, approval history, closure, embeddings and all ordinary
  // commitment fields from the latest record survive untouched.
  const {
    jira: _removedJira,
    jiraIssueKey: _removedLegacyKey,
    evidenceLastChecked: _removedEvidence,
    ...remaining
  } = fresh.data;

  const updated = {
    ...remaining,
    updatedAt: operationTimestamp,
  };

  const assessed = await recalculateRisk(updated, fresh);
  if (!assessed || typeof assessed !== 'object') {
    throw new Error('Jira unlink risk recalculation returned no record.');
  }

  await commitmentStore.set(
    commitmentId,
    {
      data: assessed,
      createdAt: fresh.createdAt,
      updatedAt: assessed.updatedAt || updated.updatedAt,
    },
    { keyPolicy: 'OVERRIDE' }
  );

  return assessed;
}
