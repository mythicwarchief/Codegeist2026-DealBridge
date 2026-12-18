import { randomUUID } from 'crypto';

/*
 * Human-only approval decisions.
 *
 * Approval changes are intentionally separated from generic commitment edits.
 * The resolver that calls this module verifies the caller's Jira administrator
 * permission on the server and passes the Forge context account ID as the
 * actor. This module never reads an actor ID from request payload data.
 */

export const APPROVAL_DECISIONS = Object.freeze({
  APPROVE: 'approve',
  REJECT: 'reject',
  RETURN_TO_REVIEW: 'return_to_review',
});

export const APPROVAL_STATUSES = Object.freeze([
  'pending',
  'under_review',
  'approved',
  'rejected',
]);

const APPROVAL_STATUS_SET = new Set(APPROVAL_STATUSES);
const CLOSED_STATUSES = new Set([
  'fulfilled',
  'delayed',
  'partially_fulfilled',
  'cancelled',
]);

const DECISION_TARGET_STATUS = Object.freeze({
  [APPROVAL_DECISIONS.APPROVE]: 'approved',
  [APPROVAL_DECISIONS.REJECT]: 'rejected',
  [APPROVAL_DECISIONS.RETURN_TO_REVIEW]: 'under_review',
});

// Each decision is only legal from the statuses listed here. In particular:
// - approve/reject require an undecided commitment (pending or under_review)
// - return_to_review can move a pending item into review, or reopen a decided
//   commitment (approved/rejected) so a human can review it again
const ALLOWED_SOURCE_STATUSES = Object.freeze({
  [APPROVAL_DECISIONS.APPROVE]: new Set(['pending', 'under_review']),
  [APPROVAL_DECISIONS.REJECT]: new Set(['pending', 'under_review']),
  [APPROVAL_DECISIONS.RETURN_TO_REVIEW]: new Set([
    'pending',
    'approved',
    'rejected',
  ]),
});

// Operational status changes that remain possible through updateCommitment.
// Approval-controlled transitions must always go through the dedicated
// approval decision path so they receive authorization and an audit event.
const GENERIC_UPDATE_ALLOWED_TRANSITIONS = new Set([
  'approved->in_progress',
  'approved->renegotiated',
  'in_progress->renegotiated',
  'renegotiated->in_progress',
]);

const MAX_REASON_LENGTH = 2000;
const MAX_STORED_HISTORY = 100;

function normalizeReason(reason) {
  if (reason === undefined || reason === null) return '';
  if (typeof reason !== 'string') {
    throw new Error('Decision reason must be text.');
  }

  const trimmed = reason.trim();
  if (trimmed.length > MAX_REASON_LENGTH) {
    throw new Error(
      `Decision reason must be ${MAX_REASON_LENGTH} characters or fewer.`
    );
  }

  return trimmed;
}

/**
 * Validate a requested approval decision against the commitment's current
 * status. Returns the normalized decision, next status and stored reason.
 */
export function validateApprovalDecision({
  decision,
  currentStatus,
  reason,
}) {
  if (!Object.prototype.hasOwnProperty.call(DECISION_TARGET_STATUS, decision)) {
    throw new Error(
      'Choose a valid approval decision: approve, reject or return_to_review.'
    );
  }

  const normalizedReason = normalizeReason(reason);

  if (!ALLOWED_SOURCE_STATUSES[decision].has(currentStatus)) {
    throw new Error(
      `Cannot record '${decision}' when the commitment status is '${currentStatus}'.`
    );
  }

  if (decision === APPROVAL_DECISIONS.REJECT && !normalizedReason) {
    throw new Error('A rejection reason is required.');
  }

  return {
    decision,
    fromStatus: currentStatus,
    toStatus: DECISION_TARGET_STATUS[decision],
    reason: normalizedReason || null,
  };
}

/**
 * Return the requested status when a generic field edit may change it, or
 * throw when the caller is attempting to bypass the approval workflow.
 */
export function assertGenericStatusUpdateAllowed(currentStatus, requestedStatus) {
  // Editing fields on a record normally re-submits its current status. That is
  // not a status transition and must keep working for every lifecycle state.
  if (requestedStatus === currentStatus) return requestedStatus;

  if (CLOSED_STATUSES.has(currentStatus) || CLOSED_STATUSES.has(requestedStatus)) {
    throw new Error(
      'Closed outcomes must be recorded with the closeCommitment action and cannot be changed here.'
    );
  }

  const transition = `${currentStatus}->${requestedStatus}`;
  if (!GENERIC_UPDATE_ALLOWED_TRANSITIONS.has(transition)) {
    const approvalControlled =
      APPROVAL_STATUS_SET.has(currentStatus) ||
      APPROVAL_STATUS_SET.has(requestedStatus);

    throw new Error(
      approvalControlled
        ? 'Approval status changes must be recorded with the recordApprovalDecision action, not updateCommitment.'
        : `Changing status from '${currentStatus}' to '${requestedStatus}' is not allowed through updateCommitment.`
    );
  }

  return requestedStatus;
}

/**
 * Server-side authorization gate for approval decisions.
 *
 * The UI hides controls as a convenience, but this server check is the access
 * control. We reuse the app's existing manager/operator authorization model:
 * the invoking user must hold Jira's global ADMINISTER permission, checked
 * through asUser().requestJira via the injected checkGlobalAdmin callback.
 * The check fails closed on any error or any value other than boolean true.
 *
 * `context` must be the Forge resolver context. Request payload values are
 * never accepted as actor identity.
 */
export async function authorizeApprovalDecision({
  context,
  checkGlobalAdmin,
}) {
  const accountId = context?.accountId;
  if (typeof accountId !== 'string' || !accountId.trim()) {
    throw new Error(
      'Approval decisions require an authenticated user invocation.'
    );
  }

  if (typeof checkGlobalAdmin !== 'function') {
    throw new Error('Approval decision authorization is not configured.');
  }

  let allowed;
  try {
    allowed = await checkGlobalAdmin();
  } catch (error) {
    throw new Error(
      `Could not verify Jira administrator permission, so the approval decision was refused: ${error?.message || 'unknown error'}`
    );
  }

  if (allowed !== true) {
    throw new Error('Only Jira site administrators may record approval decisions.');
  }

  return { accountId: accountId.trim() };
}

/**
 * Collision-safe audit key for one approval decision. UUIDs make repeated
 * decisions on the same commitment safe even when they share a timestamp.
 */
export function approvalEventKey(commitmentId, eventId = randomUUID()) {
  return `approval:${commitmentId}:${eventId}`;
}

/**
 * Validate and persist a human approval decision.
 *
 * The risk assessment is recomputed first through the supplied callback (the
 * resolver's existing risk-assessment path). Once that succeeds, storage writes
 * happen in this order:
 * 1. append one immutable audit-event record using FAIL_IF_EXISTS
 * 2. save the commitment with its updated status and embedded decision history
 *
 * The audit event is the immutable record; approvalHistory mirrors it on the
 * commitment so the UI can render history without another query.
 */
export async function recordApprovalDecision({
  commitmentStore,
  auditEventStore,
  id,
  decision,
  reason,
  actorAccountId,
  decidedAt = new Date().toISOString(),
  recalculateRisk,
}) {
  if (!commitmentStore || typeof commitmentStore.get !== 'function') {
    throw new Error('Commitment storage is not configured.');
  }
  if (!auditEventStore || typeof auditEventStore.set !== 'function') {
    throw new Error('Audit event storage is not configured.');
  }
  if (typeof id !== 'string' || !id.trim()) {
    throw new Error('A valid commitment ID is required.');
  }
  if (typeof actorAccountId !== 'string' || !actorAccountId.trim()) {
    throw new Error('Approval decisions require an authenticated actor account ID.');
  }
  if (typeof decidedAt !== 'string' || Number.isNaN(Date.parse(decidedAt))) {
    throw new Error('Approval decision timestamp must be a valid date.');
  }
  if (typeof recalculateRisk !== 'function') {
    throw new Error('Approval decision risk recalculation is not configured.');
  }

  const commitmentId = id.trim();
  const existing = await commitmentStore.get(commitmentId);
  if (!existing) throw new Error('Commitment not found.');

  const current = existing.data;
  const validated = validateApprovalDecision({
    decision,
    currentStatus: current.status,
    reason,
  });

  const actor = actorAccountId.trim();
  const eventKey = approvalEventKey(commitmentId);
  const historyEntry = {
    id: eventKey,
    decision: validated.decision,
    fromStatus: validated.fromStatus,
    toStatus: validated.toStatus,
    actorAccountId: actor,
    reason: validated.reason,
    decidedAt,
  };

  const priorHistory = Array.isArray(current.approvalHistory)
    ? current.approvalHistory
    : [];

  const withDecision = {
    ...current,
    status: validated.toStatus,
    approvalHistory: [...priorHistory, historyEntry].slice(-MAX_STORED_HISTORY),
    updatedAt: decidedAt,
  };

  // Recalculate risk before persisting anything so a risk-engine failure
  // cannot leave an audit event for a decision that was never applied.
  const assessed = await recalculateRisk(withDecision, existing);
  if (!assessed || typeof assessed !== 'object') {
    throw new Error('Approval decision risk recalculation returned no record.');
  }

  const event = {
    id: eventKey,
    type: 'approval_decision',
    commitmentId,
    createdAt: decidedAt,
    decidedAt,
    decision: validated.decision,
    fromStatus: validated.fromStatus,
    toStatus: validated.toStatus,
    actorAccountId: actor,
    reason: validated.reason,
  };

  await auditEventStore.set(
    eventKey,
    { data: event, commitmentId, createdAt: decidedAt },
    { keyPolicy: 'FAIL_IF_EXISTS' }
  );

  await commitmentStore.set(
    commitmentId,
    {
      data: assessed,
      createdAt: existing.createdAt,
      updatedAt: assessed.updatedAt || decidedAt,
    },
    { keyPolicy: 'OVERRIDE' }
  );

  return assessed;
}
