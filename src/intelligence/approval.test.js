import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assess } from '../riskEngine.js';
import {
  APPROVAL_DECISIONS,
  approvalEventKey,
  assertGenericStatusUpdateAllowed,
  authorizeApprovalDecision,
  recordApprovalDecision,
  validateApprovalDecision,
} from './approval.js';

function commitment(overrides = {}) {
  return {
    id: 'commitment-1',
    title: 'Deliver SSO integration',
    description: 'Connect the customer identity provider to the product tenant.',
    acceptanceCriteria:
      'All pilot users can sign in through their identity provider before the deadline.',
    customer: 'Acme Corporation',
    dealName: 'Acme expansion',
    category: 'integration',
    owner: 'Jane Doe',
    dueDate: '2026-12-20',
    status: 'pending',
    riskLevel: 'unassessed',
    riskAssessmentHistory: [],
    createdAt: '2026-12-01T00:00:00.000Z',
    updatedAt: '2026-12-01T00:00:00.000Z',
    ...overrides,
  };
}

function stores(initial) {
  const commitmentRecords = new Map([
    [
      'commitment-1',
      {
        data: initial,
        createdAt: '2026-12-01T00:00:00.000Z',
        updatedAt: '2026-12-01T00:00:00.000Z',
      },
    ],
  ]);
  const auditRecords = new Map();

  return {
    commitmentRecords,
    auditRecords,
    commitmentStore: {
      get: async (key) => commitmentRecords.get(key),
      set: async (key, value) => {
        commitmentRecords.set(key, value);
      },
    },
    auditEventStore: {
      get: async (key) => auditRecords.get(key),
      set: async (key, value, options) => {
        if (options?.keyPolicy === 'FAIL_IF_EXISTS' && auditRecords.has(key)) {
          throw new Error('Key already exists.');
        }
        auditRecords.set(key, value);
      },
    },
  };
}

function recalculateRisk(record, existing) {
  const assessment = assess(record, '2026-12-17');
  const priorHistory = Array.isArray(existing?.data?.riskAssessmentHistory)
    ? existing.data.riskAssessmentHistory
    : [];
  return {
    ...record,
    riskLevel: assessment.level,
    riskAssessment: assessment,
    riskAssessmentHistory: [...priorHistory, assessment].slice(-20),
  };
}

function decisionInput(mock, overrides = {}) {
  return {
    ...mock,
    id: 'commitment-1',
    decision: APPROVAL_DECISIONS.APPROVE,
    reason: '',
    actorAccountId: 'account-operator-1',
    decidedAt: '2026-12-17T10:00:00.000Z',
    recalculateRisk,
    ...overrides,
  };
}

test('approval decisions map legal source statuses to their target statuses', () => {
  assert.deepEqual(
    validateApprovalDecision({
      decision: 'approve',
      currentStatus: 'pending',
      reason: undefined,
    }),
    {
      decision: 'approve',
      fromStatus: 'pending',
      toStatus: 'approved',
      reason: null,
    }
  );

  assert.deepEqual(
    validateApprovalDecision({
      decision: 'approve',
      currentStatus: 'under_review',
      reason: '  Delivery plan reviewed.  ',
    }),
    {
      decision: 'approve',
      fromStatus: 'under_review',
      toStatus: 'approved',
      reason: 'Delivery plan reviewed.',
    }
  );

  assert.equal(
    validateApprovalDecision({
      decision: 'reject',
      currentStatus: 'pending',
      reason: 'Capacity is not available.',
    }).toStatus,
    'rejected'
  );

  for (const currentStatus of ['pending', 'approved', 'rejected']) {
    assert.equal(
      validateApprovalDecision({
        decision: 'return_to_review',
        currentStatus,
      }).toStatus,
      'under_review'
    );
  }
});

test('approval decisions reject illegal transitions and missing rejection reasons', () => {
  const illegalCases = [
    ['approve', 'approved'],
    ['approve', 'rejected'],
    ['approve', 'in_progress'],
    ['approve', 'fulfilled'],
    ['reject', 'approved'],
    ['reject', 'rejected'],
    ['reject', 'renegotiated'],
    ['reject', 'cancelled'],
    ['return_to_review', 'under_review'],
    ['return_to_review', 'in_progress'],
    ['return_to_review', 'delayed'],
  ];

  for (const [decision, currentStatus] of illegalCases) {
    assert.throws(
      () =>
        validateApprovalDecision({
          decision,
          currentStatus,
          reason: 'A reason is supplied.',
        }),
      /Cannot record/
    );
  }

  assert.throws(
    () =>
      validateApprovalDecision({
        decision: 'override',
        currentStatus: 'pending',
      }),
    /valid approval decision/i
  );

  for (const reason of [undefined, null, '', '   ']) {
    assert.throws(
      () =>
        validateApprovalDecision({
          decision: 'reject',
          currentStatus: 'pending',
          reason,
        }),
      /rejection reason is required/i
    );
  }

  assert.throws(
    () =>
      validateApprovalDecision({
        decision: 'reject',
        currentStatus: 'pending',
        reason: 42,
      }),
    /must be text/i
  );

  assert.throws(
    () =>
      validateApprovalDecision({
        decision: 'reject',
        currentStatus: 'pending',
        reason: 'x'.repeat(2001),
      }),
    /2000 characters or fewer/i
  );
});

test('updateCommitment cannot bypass approval-controlled transitions', () => {
  // Ordinary field edits re-submit the current status and must keep working.
  for (const status of [
    'pending',
    'under_review',
    'approved',
    'rejected',
    'in_progress',
    'renegotiated',
  ]) {
    assert.equal(assertGenericStatusUpdateAllowed(status, status), status);
  }

  const bypassAttempts = [
    ['pending', 'approved'],
    ['pending', 'rejected'],
    ['pending', 'under_review'],
    ['under_review', 'approved'],
    ['under_review', 'rejected'],
    ['approved', 'pending'],
    ['approved', 'under_review'],
    ['approved', 'rejected'],
    ['rejected', 'approved'],
    ['rejected', 'under_review'],
    ['rejected', 'pending'],
    ['in_progress', 'approved'],
    ['renegotiated', 'approved'],
  ];

  for (const [currentStatus, requestedStatus] of bypassAttempts) {
    assert.throws(
      () => assertGenericStatusUpdateAllowed(currentStatus, requestedStatus),
      /recordApprovalDecision/
    );
  }

  for (const [currentStatus, requestedStatus] of [
    ['fulfilled', 'approved'],
    ['approved', 'cancelled'],
    ['delayed', 'in_progress'],
  ]) {
    assert.throws(
      () => assertGenericStatusUpdateAllowed(currentStatus, requestedStatus),
      /closeCommitment/
    );
  }

  // Operational transitions after approval remain available to field edits.
  assert.equal(
    assertGenericStatusUpdateAllowed('approved', 'in_progress'),
    'in_progress'
  );
  assert.equal(
    assertGenericStatusUpdateAllowed('in_progress', 'renegotiated'),
    'renegotiated'
  );
  assert.equal(
    assertGenericStatusUpdateAllowed('renegotiated', 'in_progress'),
    'in_progress'
  );
});

test('approval authorization uses the Forge context account and fails closed', async () => {
  let calls = 0;
  const authorized = await authorizeApprovalDecision({
    context: {
      accountId: 'account-context-actor',
      actorAccountId: 'payload-spoof',
    },
    checkGlobalAdmin: async () => {
      calls += 1;
      return true;
    },
  });

  assert.equal(calls, 1);
  assert.equal(authorized.accountId, 'account-context-actor');

  for (const value of [false, 'true', 1, undefined, null, {}]) {
    await assert.rejects(
      authorizeApprovalDecision({
        context: { accountId: 'account-2' },
        checkGlobalAdmin: async () => value,
      }),
      /only jira site administrators/i
    );
  }

  await assert.rejects(
    authorizeApprovalDecision({
      context: {},
      checkGlobalAdmin: async () => true,
    }),
    /authenticated user/i
  );

  await assert.rejects(
    authorizeApprovalDecision({
      context: null,
      checkGlobalAdmin: async () => true,
    }),
    /authenticated user/i
  );

  await assert.rejects(
    authorizeApprovalDecision({
      context: { accountId: 'account-3' },
    }),
    /not configured/i
  );

  await assert.rejects(
    authorizeApprovalDecision({
      context: { accountId: 'account-4' },
      checkGlobalAdmin: async () => {
        throw new Error('Jira permission check returned HTTP 403.');
      },
    }),
    /could not verify jira administrator permission/i
  );
});

test('approve records an audit event, actor, timestamp, history and recalculated risk', async () => {
  const mock = stores(commitment());
  let recalculatedWith = null;

  const updated = await recordApprovalDecision(
    decisionInput(mock, {
      recalculateRisk: async (record, existing) => {
        recalculatedWith = record;
        return recalculateRisk(record, existing);
      },
    })
  );

  assert.equal(recalculatedWith.status, 'approved');
  assert.equal(updated.status, 'approved');
  assert.equal(updated.updatedAt, '2026-12-17T10:00:00.000Z');
  assert.notEqual(updated.riskLevel, 'unassessed');
  assert.equal(updated.riskAssessmentHistory.length, 1);
  assert.equal(updated.riskAssessmentHistory[0].assessedOn, '2026-12-17');
  assert.equal(updated.approvalHistory.length, 1);

  assert.equal(mock.auditRecords.size, 1);
  const [eventKey, stored] = [...mock.auditRecords.entries()][0];
  assert.match(eventKey, /^approval:commitment-1:/);
  assert.equal(stored.commitmentId, 'commitment-1');
  assert.equal(stored.createdAt, '2026-12-17T10:00:00.000Z');
  assert.equal(stored.data.id, eventKey);
  assert.equal(stored.data.type, 'approval_decision');
  assert.equal(stored.data.commitmentId, 'commitment-1');
  assert.equal(stored.data.decision, 'approve');
  assert.equal(stored.data.fromStatus, 'pending');
  assert.equal(stored.data.toStatus, 'approved');
  assert.equal(stored.data.actorAccountId, 'account-operator-1');
  assert.equal(stored.data.decidedAt, '2026-12-17T10:00:00.000Z');
  assert.equal(stored.data.reason, null);
  assert.equal(updated.approvalHistory[0].id, eventKey);
  assert.equal(updated.approvalHistory[0].actorAccountId, 'account-operator-1');
});

test('reject requires a reason and stores the rejection reason in audit and history', async () => {
  const mock = stores(commitment());
  const base = decisionInput(mock, {
    decision: APPROVAL_DECISIONS.REJECT,
    reason: '   ',
  });

  await assert.rejects(recordApprovalDecision(base), /rejection reason is required/i);
  assert.equal(mock.auditRecords.size, 0);
  assert.equal(mock.commitmentRecords.get('commitment-1').data.status, 'pending');

  const updated = await recordApprovalDecision(
    decisionInput(mock, {
      decision: APPROVAL_DECISIONS.REJECT,
      reason: '  Delivery capacity is not available for this date.  ',
    })
  );

  assert.equal(updated.status, 'rejected');
  assert.equal(
    updated.approvalHistory[0].reason,
    'Delivery capacity is not available for this date.'
  );
  assert.equal(
    mock.auditRecords.get(updated.approvalHistory[0].id).data.reason,
    'Delivery capacity is not available for this date.'
  );
});

test('every decision gets a collision-safe audit key even at the same timestamp', async () => {
  const mock = stores(commitment());
  const decidedAt = '2026-12-17T10:00:00.000Z';

  await recordApprovalDecision(
    decisionInput(mock, { decision: 'approve', decidedAt })
  );
  await recordApprovalDecision(
    decisionInput(mock, { decision: 'return_to_review', decidedAt })
  );
  const updated = await recordApprovalDecision(
    decisionInput(mock, {
      decision: 'reject',
      reason: 'Reopened review found missing security approval.',
      decidedAt,
    })
  );

  assert.equal(mock.auditRecords.size, 3);
  const keys = [...mock.auditRecords.keys()];
  assert.equal(new Set(keys).size, 3);
  for (const key of keys) {
    assert.match(key, /^approval:commitment-1:/);
  }

  assert.equal(updated.status, 'rejected');
  assert.equal(updated.approvalHistory.length, 3);
  assert.deepEqual(
    updated.approvalHistory.map((entry) => entry.decision),
    ['approve', 'return_to_review', 'reject']
  );
  assert.deepEqual(
    updated.approvalHistory.map((entry) => entry.toStatus),
    ['approved', 'under_review', 'rejected']
  );
  assert.notEqual(
    approvalEventKey('commitment-1'),
    approvalEventKey('commitment-1')
  );
});

test('illegal transitions do not write an audit event or change the commitment', async () => {
  const mock = stores(commitment({ status: 'approved' }));

  await assert.rejects(
    recordApprovalDecision(
      decisionInput(mock, {
        decision: 'reject',
        reason: 'Late rejection attempt.',
      })
    ),
    /Cannot record 'reject'/
  );

  assert.equal(mock.auditRecords.size, 0);
  assert.equal(mock.commitmentRecords.get('commitment-1').data.status, 'approved');
  assert.equal(
    mock.commitmentRecords.get('commitment-1').data.approvalHistory,
    undefined
  );
});

test('approval decisions reject missing actor context or missing commitments', async () => {
  const mock = stores(commitment());

  await assert.rejects(
    recordApprovalDecision(
      decisionInput(mock, {
        actorAccountId: '   ',
      })
    ),
    /authenticated actor account ID/i
  );
  assert.equal(mock.auditRecords.size, 0);

  await assert.rejects(
    recordApprovalDecision(
      decisionInput(mock, {
        id: 'missing-commitment',
      })
    ),
    /Commitment not found/
  );
});
