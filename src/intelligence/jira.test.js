import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assess } from '../riskEngine.js';
import {
  JIRA_ERROR_CODES,
  assertNoClientJiraSnapshot,
  detectBlockedSignals,
  fetchJiraIssue,
  jiraUnlinkEventKey,
  linkJiraIssue,
  linkedIssueKey,
  normalizeJiraIssue,
  syncJiraIssue,
  unlinkJiraIssue,
  validateIssueKey,
} from './jira.js';

const TODAY = '2026-12-10';
const RETRIEVED_AT = '2026-12-10T09:30:00.000Z';

function commitment(overrides = {}) {
  return {
    id: 'commitment-1',
    title: 'Deliver SSO integration',
    description:
      'Connect the customer identity provider to the product tenant and prove it in staging.',
    acceptanceCriteria:
      'All pilot users can sign in through their identity provider before the deadline.',
    customer: 'Acme Corporation',
    dealName: 'Acme expansion',
    category: 'integration',
    owner: 'Jane Doe',
    dueDate: '2026-12-30',
    status: 'in_progress',
    riskLevel: 'unassessed',
    riskAssessmentHistory: [],
    approvalHistory: [],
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
  const assessment = assess(record, TODAY);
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

function jiraResponse(body, { ok = true, status = 200 } = {}) {
  return {
    ok,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  };
}

function issuePayload({ key = 'DB-12', id = '10001', fields = {} } = {}) {
  return {
    id,
    key,
    self: `https://example.atlassian.net/rest/api/3/issue/${id}`,
    fields: {
      summary: 'Deliver SSO integration',
      status: {
        name: 'In Progress',
        statusCategory: { key: 'indeterminate', name: 'In Progress' },
      },
      assignee: { displayName: 'Jane Doe', accountId: 'account-jane' },
      duedate: '2027-01-15',
      priority: { name: 'High' },
      resolution: null,
      labels: ['sso', 'customer'],
      issuelinks: [],
      ...fields,
    },
  };
}

function jiraClient(payload, responseOptions = {}) {
  const calls = [];
  return {
    calls,
    requestJira: async (issueKey) => {
      calls.push(issueKey);
      if (typeof payload === 'function') return payload(issueKey);
      return jiraResponse(payload, responseOptions);
    },
  };
}

function factorIds(assessment) {
  return (assessment?.factors || []).map((factor) => factor.id);
}

test('issue keys are validated and canonicalized before any request', () => {
  assert.equal(validateIssueKey(' db-12 '), 'DB-12');
  assert.equal(validateIssueKey('ABC_2-42'), 'ABC_2-42');

  const invalidKeys = [
    undefined,
    null,
    42,
    '',
    '   ',
    'DB',
    'DB-',
    '123-1',
    'DB-1/2',
    'DB-1?x',
    '../DB-1',
    'DB-1#x',
    'DB-1\\x',
    'A-1',
    'DB-12 extra',
  ];

  for (const invalid of invalidKeys) {
    assert.throws(
      () => validateIssueKey(invalid),
      (error) => error.code === JIRA_ERROR_CODES.INVALID_ISSUE_KEY
    );
  }
});

test('Jira responses normalize every supported field without storing raw data', () => {
  const evidence = normalizeJiraIssue({
    issue: issuePayload(),
    requestedIssueKey: 'db-12',
    retrievedAt: RETRIEVED_AT,
  });

  assert.equal(evidence.source, 'jira-rest-api-v3');
  assert.equal(evidence.issueKey, 'DB-12');
  assert.equal(evidence.issueId, '10001');
  assert.equal(evidence.summary, 'Deliver SSO integration');
  assert.equal(evidence.status, 'In Progress');
  assert.equal(evidence.statusCategory, 'In Progress');
  assert.equal(evidence.statusCategoryKey, 'indeterminate');
  assert.equal(evidence.assignee, 'Jane Doe');
  assert.equal(evidence.assigneeAccountId, 'account-jane');
  assert.equal(evidence.dueDate, '2027-01-15');
  assert.equal(evidence.priority, 'High');
  assert.equal(evidence.resolution, null);
  assert.deepEqual(evidence.labels, ['sso', 'customer']);
  assert.equal(evidence.blocked, false);
  assert.deepEqual(evidence.blockedSignals, []);
  assert.equal(evidence.retrievedAt, RETRIEVED_AT);
  assert.deepEqual(evidence.missingFields, ['resolution']);

  // Only normalized evidence is persisted. The raw Jira fields object must not
  // leak into storage or the UI.
  assert.equal(Object.prototype.hasOwnProperty.call(evidence, 'fields'), false);
  assert.equal(Object.prototype.hasOwnProperty.call(evidence, 'self'), false);
});

test('missing optional Jira fields stay null and are reported honestly', () => {
  const evidence = normalizeJiraIssue({
    issue: issuePayload({
      fields: {
        summary: undefined,
        status: null,
        assignee: null,
        duedate: null,
        priority: null,
        resolution: null,
        labels: undefined,
        issuelinks: undefined,
      },
    }),
    requestedIssueKey: 'DB-12',
    retrievedAt: RETRIEVED_AT,
  });

  assert.equal(evidence.summary, null);
  assert.equal(evidence.status, null);
  assert.equal(evidence.statusCategory, null);
  assert.equal(evidence.assignee, null);
  assert.equal(evidence.dueDate, null);
  assert.equal(evidence.priority, null);
  assert.equal(evidence.resolution, null);
  assert.equal(evidence.labels, null);
  assert.equal(evidence.blocked, false);
  assert.deepEqual(evidence.missingFields, [
    'summary',
    'status',
    'statusCategory',
    'assignee',
    'dueDate',
    'priority',
    'resolution',
    'labels',
  ]);

  const noLabels = normalizeJiraIssue({
    issue: issuePayload({ fields: { labels: [] } }),
    requestedIssueKey: 'DB-12',
    retrievedAt: RETRIEVED_AT,
  });

  // An empty labels array means Jira explicitly returned no labels. That is
  // different from the labels field being unavailable.
  assert.deepEqual(noLabels.labels, []);
  assert.equal(noLabels.missingFields.includes('labels'), false);
});

test('blocked detection uses only defensible Jira signals', () => {
  assert.deepEqual(
    detectBlockedSignals({ status: { name: 'Blocked' } }),
    ['Jira status is "Blocked"']
  );
  assert.deepEqual(
    detectBlockedSignals({ status: { name: 'Blocked - waiting on vendor' } }),
    ['Jira status is "Blocked - waiting on vendor"']
  );
  assert.deepEqual(
    detectBlockedSignals({ status: { name: 'Not blocked' } }),
    []
  );
  assert.deepEqual(
    detectBlockedSignals({ status: { name: 'Previously blocked' } }),
    []
  );
  assert.deepEqual(
    detectBlockedSignals({ labels: ['sso', 'Blocked'] }),
    ['Jira label "Blocked" is applied']
  );
  assert.deepEqual(
    detectBlockedSignals({
      issuelinks: [
        {
          type: { name: 'Blocks', inward: 'is blocked by' },
          inwardIssue: { key: 'DB-1' },
        },
      ],
    }),
    ['Jira issue DB-1 is blocked by']
  );

  // Unrelated links are not blocking evidence.
  assert.deepEqual(
    detectBlockedSignals({
      status: { name: 'In Progress' },
      labels: ['sso'],
      issuelinks: [
        {
          type: { name: 'Relates', inward: 'relates to' },
          inwardIssue: { key: 'DB-2' },
        },
      ],
    }),
    []
  );
});

test('completed issues and resolved blockers do not create false blocked risks', () => {
  // A completed linked issue may still carry a historic label or link. Neither
  // is a current blocker once Jira marks the issue done/resolved.
  assert.deepEqual(
    detectBlockedSignals({
      status: { name: 'Done', statusCategory: { key: 'done', name: 'Done' } },
      labels: ['blocked'],
      issuelinks: [
        {
          type: { name: 'Blocks', inward: 'is blocked by' },
          inwardIssue: { key: 'DB-1' },
        },
      ],
    }),
    []
  );

  assert.deepEqual(
    detectBlockedSignals({
      status: { name: 'Resolved' },
      resolution: { name: 'Fixed' },
      labels: ['Blocked'],
    }),
    []
  );

  // A blocker that Jira reports as done or resolved no longer blocks this
  // issue, whether resolved through status category or resolution.
  assert.deepEqual(
    detectBlockedSignals({
      status: { name: 'In Progress', statusCategory: { key: 'indeterminate' } },
      issuelinks: [
        {
          type: { name: 'Blocks', inward: 'is blocked by' },
          inwardIssue: {
            key: 'DB-1',
            fields: { status: { statusCategory: { key: 'done' } } },
          },
        },
      ],
    }),
    []
  );

  assert.deepEqual(
    detectBlockedSignals({
      status: { name: 'In Progress', statusCategory: { key: 'indeterminate' } },
      issuelinks: [
        {
          type: { name: 'Blocks', inward: 'is blocked by' },
          inwardIssue: { key: 'DB-1', fields: { resolution: { name: 'Done' } } },
        },
      ],
    }),
    []
  );

  // An unresolved blocker still produces a signal.
  assert.deepEqual(
    detectBlockedSignals({
      status: { name: 'In Progress', statusCategory: { key: 'indeterminate' } },
      issuelinks: [
        {
          type: { name: 'Blocks', inward: 'is blocked by' },
          inwardIssue: {
            key: 'DB-1',
            fields: { status: { statusCategory: { key: 'indeterminate' } } },
          },
        },
      ],
    }),
    ['Jira issue DB-1 is blocked by']
  );

  // An outward link means this issue blocks another issue, not that this issue
  // is blocked.
  assert.deepEqual(
    detectBlockedSignals({
      status: { name: 'In Progress', statusCategory: { key: 'indeterminate' } },
      issuelinks: [
        {
          type: { name: 'Blocks', inward: 'is blocked by', outward: 'blocks' },
          outwardIssue: { key: 'DB-2' },
        },
      ],
    }),
    []
  );
});

test('Jira HTTP failures produce structured, user-safe errors', async () => {
  const cases = [
    [404, JIRA_ERROR_CODES.ISSUE_NOT_FOUND, /not found/i],
    [401, JIRA_ERROR_CODES.AUTHENTICATION_FAILED, /authentication failed/i],
    [403, JIRA_ERROR_CODES.ACCESS_DENIED, /permission/i],
    [500, JIRA_ERROR_CODES.API_ERROR, /HTTP 500/i],
  ];

  for (const [status, code, message] of cases) {
    await assert.rejects(
      fetchJiraIssue({
        issueKey: 'DB-12',
        requestJira: async () =>
          jiraResponse({ errorMessages: ['Jira detail'] }, { ok: false, status }),
      }),
      (error) => error.code === code && message.test(error.message)
    );
  }

  await assert.rejects(
    fetchJiraIssue({
      issueKey: 'DB-12',
      requestJira: async () => {
        throw new Error('socket hang up');
      },
    }),
    (error) =>
      error.code === JIRA_ERROR_CODES.NETWORK_ERROR &&
      /socket hang up/i.test(error.message)
  );

  await assert.rejects(
    fetchJiraIssue({
      issueKey: 'DB-12',
      requestJira: async () => jiraResponse({ id: '1' }),
    }),
    (error) => error.code === JIRA_ERROR_CODES.INVALID_RESPONSE
  );

  await assert.rejects(
    fetchJiraIssue({
      issueKey: 'DB-12',
      requestJira: async () => jiraResponse(issuePayload({ key: 'OTHER-1' })),
    }),
    (error) =>
      error.code === JIRA_ERROR_CODES.INVALID_RESPONSE &&
      /OTHER-1/.test(error.message)
  );
});

test('client-supplied Jira snapshots are rejected, never trusted', async () => {
  for (const key of [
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
  ]) {
    assert.throws(
      () => assertNoClientJiraSnapshot({ id: 'commitment-1', [key]: {} }),
      (error) => error.code === JIRA_ERROR_CODES.CLIENT_SNAPSHOT_REJECTED
    );
  }

  const mock = stores(commitment());
  const client = jiraClient(issuePayload());

  await assert.rejects(
    linkJiraIssue({
      commitmentStore: mock.commitmentStore,
      id: 'commitment-1',
      issueKey: 'DB-12',
      requestJira: client.requestJira,
      recalculateRisk,
      clientPayload: {
        id: 'commitment-1',
        issueKey: 'DB-12',
        jira: { issueKey: 'DB-12', blocked: true },
      },
    }),
    (error) => error.code === JIRA_ERROR_CODES.CLIENT_SNAPSHOT_REJECTED
  );

  assert.equal(client.calls.length, 0);
  assert.equal(mock.commitmentRecords.get('commitment-1').data.jira, undefined);
});

test('linking stores authoritative evidence and recalculates risk', async () => {
  const initial = commitment({
    jiraIssueKey: 'LEGACY-1',
    approvalHistory: [
      {
        id: 'approval:commitment-1:1',
        decision: 'approve',
        fromStatus: 'pending',
        toStatus: 'approved',
        actorAccountId: 'account-operator',
        decidedAt: '2026-12-02T10:00:00.000Z',
      },
    ],
    semanticEmbedding: [0.1, 0.2, 0.3],
  });
  const mock = stores(initial);
  const client = jiraClient(issuePayload());

  const updated = await linkJiraIssue({
    commitmentStore: mock.commitmentStore,
    id: 'commitment-1',
    issueKey: 'db-12',
    requestJira: client.requestJira,
    recalculateRisk,
    retrievedAt: RETRIEVED_AT,
  });

  assert.deepEqual(client.calls, ['DB-12']);
  assert.equal(updated.jira.issueKey, 'DB-12');
  assert.equal(updated.jira.summary, 'Deliver SSO integration');
  assert.equal(updated.jira.status, 'In Progress');
  assert.equal(updated.jira.statusCategory, 'In Progress');
  assert.equal(updated.jira.assignee, 'Jane Doe');
  assert.equal(updated.jira.priority, 'High');
  assert.equal(updated.jira.dueDate, '2027-01-15');
  assert.equal(updated.jira.blocked, false);
  assert.equal(updated.evidenceLastChecked, RETRIEVED_AT);
  assert.equal(updated.jiraIssueKey, undefined);

  // The existing engine sees the promised date and the later Jira date.
  assert.ok(factorIds(updated.riskAssessment).includes('jira_date_conflict'));
  assert.equal(updated.riskAssessment.assessedOn, TODAY);
  assert.equal(updated.riskAssessmentHistory.length, 1);

  // Unrelated data, including approval history and the private embedding, is
  // preserved by the link operation.
  assert.equal(updated.status, 'in_progress');
  assert.deepEqual(updated.approvalHistory, initial.approvalHistory);
  assert.deepEqual(updated.semanticEmbedding, [0.1, 0.2, 0.3]);

  const stored = mock.commitmentRecords.get('commitment-1').data;
  assert.deepEqual(stored, updated);
});

test('a blocked issue produces jira_blocked and unlink removes only Jira factors', async () => {
  const mock = stores(commitment({ dueDate: '2026-12-20' }));
  const client = jiraClient(
    issuePayload({
      fields: {
        status: { name: 'Blocked', statusCategory: { key: 'indeterminate', name: 'In Progress' } },
        duedate: '2027-01-15',
      },
    })
  );

  const linked = await linkJiraIssue({
    commitmentStore: mock.commitmentStore,
    id: 'commitment-1',
    issueKey: 'DB-12',
    requestJira: client.requestJira,
    recalculateRisk,
    retrievedAt: RETRIEVED_AT,
  });

  assert.equal(linked.jira.blocked, true);
  assert.deepEqual(linked.jira.blockedSignals, ['Jira status is "Blocked"']);
  assert.ok(factorIds(linked.riskAssessment).includes('jira_blocked'));
  assert.ok(factorIds(linked.riskAssessment).includes('jira_date_conflict'));
  assert.ok(factorIds(linked.riskAssessment).includes('category_prior'));

  const unlinked = await unlinkJiraIssue({
    commitmentStore: mock.commitmentStore,
    auditEventStore: mock.auditEventStore,
    id: 'commitment-1',
    recalculateRisk,
    actorAccountId: 'account-operator',
    unlinkedAt: '2026-12-11T08:00:00.000Z',
  });

  assert.equal(unlinked.jira, undefined);
  assert.equal(unlinked.jiraIssueKey, undefined);
  assert.equal(unlinked.evidenceLastChecked, undefined);
  assert.equal(unlinked.status, 'in_progress');
  assert.equal(unlinked.title, 'Deliver SSO integration');
  assert.equal(unlinked.customer, 'Acme Corporation');

  const after = factorIds(unlinked.riskAssessment);
  assert.equal(after.includes('jira_blocked'), false);
  assert.equal(after.includes('jira_date_conflict'), false);
  assert.equal(after.includes('stale_evidence'), false);

  // Non-Jira factors are unaffected by removing the Jira link.
  assert.ok(after.includes('category_prior'));
  assert.ok(after.includes('due_soon'));

  assert.equal(mock.auditRecords.size, 1);
  const [eventKey, storedEvent] = [...mock.auditRecords.entries()][0];
  assert.match(eventKey, /^jira-unlink:commitment-1:/);
  assert.equal(storedEvent.commitmentId, 'commitment-1');
  assert.equal(storedEvent.data.type, 'jira_unlinked');
  assert.equal(storedEvent.data.issueKey, 'DB-12');
  assert.equal(storedEvent.data.actorAccountId, 'account-operator');
  assert.equal(storedEvent.data.unlinkedAt, '2026-12-11T08:00:00.000Z');
});

test('old evidence triggers stale_evidence and synchronization clears it', async () => {
  const oldLink = {
    source: 'jira-rest-api-v3',
    issueKey: 'DB-12',
    summary: 'Old summary',
    status: 'In Progress',
    statusCategory: 'In Progress',
    statusCategoryKey: 'indeterminate',
    assignee: 'Jane Doe',
    assigneeAccountId: 'account-jane',
    dueDate: '2026-12-20',
    priority: 'High',
    resolution: null,
    labels: [],
    blocked: false,
    blockedSignals: [],
    missingFields: ['resolution'],
    retrievedAt: '2026-11-01T09:00:00.000Z',
  };
  const mock = stores(
    commitment({
      jira: oldLink,
      evidenceLastChecked: oldLink.retrievedAt,
    })
  );
  const client = jiraClient(
    issuePayload({
      fields: {
        summary: 'Fresh summary',
        status: { name: 'Done', statusCategory: { key: 'done', name: 'Done' } },
        resolution: { name: 'Done' },
        labels: [],
      },
    })
  );

  const updated = await syncJiraIssue({
    commitmentStore: mock.commitmentStore,
    id: 'commitment-1',
    requestJira: client.requestJira,
    recalculateRisk,
    retrievedAt: '2026-12-08T09:00:00.000Z',
  });

  assert.deepEqual(client.calls, ['DB-12']);
  assert.equal(updated.jira.summary, 'Fresh summary');
  assert.equal(updated.jira.status, 'Done');
  assert.equal(updated.jira.statusCategory, 'Done');
  assert.equal(updated.evidenceLastChecked, '2026-12-08T09:00:00.000Z');
  assert.equal(factorIds(updated.riskAssessment).includes('stale_evidence'), false);

  // A stale link would have produced the existing stale-evidence rule.
  const staleAssessment = assess(
    {
      ...commitment(),
      jira: oldLink,
      evidenceLastChecked: oldLink.retrievedAt,
    },
    TODAY
  );
  assert.ok(factorIds(staleAssessment).includes('stale_evidence'));
});

test('synchronization requires an existing link and ignores client issue keys', async () => {
  const unlinkedMock = stores(commitment());
  const unlinkedClient = jiraClient(issuePayload());

  await assert.rejects(
    syncJiraIssue({
      commitmentStore: unlinkedMock.commitmentStore,
      id: 'commitment-1',
      requestJira: unlinkedClient.requestJira,
      recalculateRisk,
      clientPayload: { id: 'commitment-1', issueKey: 'OTHER-1' },
    }),
    (error) => error.code === JIRA_ERROR_CODES.NO_LINKED_ISSUE
  );
  assert.equal(unlinkedClient.calls.length, 0);

  const linkedMock = stores(
    commitment({
      jira: { issueKey: 'DB-12' },
      evidenceLastChecked: '2026-12-01T09:00:00.000Z',
    })
  );
  const linkedClient = jiraClient(issuePayload());

  const updated = await syncJiraIssue({
    commitmentStore: linkedMock.commitmentStore,
    id: 'commitment-1',
    requestJira: linkedClient.requestJira,
    recalculateRisk,
    clientPayload: { id: 'commitment-1', issueKey: 'OTHER-1' },
    retrievedAt: RETRIEVED_AT,
  });

  // The stored key is authoritative; a request cannot retarget the link.
  assert.deepEqual(linkedClient.calls, ['DB-12']);
  assert.equal(updated.jira.issueKey, 'DB-12');
});

test('linking, syncing and unlinking preserve approval and closure state', async () => {
  const closure = {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-12-15',
    originalPromisedDueDate: '2026-12-30',
    closedAt: '2026-12-15T12:00:00.000Z',
  };
  const initial = commitment({
    status: 'fulfilled',
    closure,
    approvalHistory: [
      {
        id: 'approval:commitment-1:1',
        decision: 'approve',
        fromStatus: 'pending',
        toStatus: 'approved',
        actorAccountId: 'account-operator',
        decidedAt: '2026-12-02T10:00:00.000Z',
      },
    ],
  });
  const mock = stores(initial);
  const client = jiraClient(issuePayload());

  const linked = await linkJiraIssue({
    commitmentStore: mock.commitmentStore,
    id: 'commitment-1',
    issueKey: 'DB-12',
    requestJira: client.requestJira,
    recalculateRisk,
    retrievedAt: RETRIEVED_AT,
  });

  assert.equal(linked.status, 'fulfilled');
  assert.deepEqual(linked.closure, closure);
  assert.deepEqual(linked.approvalHistory, initial.approvalHistory);

  // The risk engine does not score closed outcomes, so no Jira risk factors
  // appear even though the evidence is linked.
  assert.deepEqual(linked.riskAssessment.factors, []);

  const unlinked = await unlinkJiraIssue({
    commitmentStore: mock.commitmentStore,
    auditEventStore: mock.auditEventStore,
    id: 'commitment-1',
    recalculateRisk,
    actorAccountId: 'account-operator',
    unlinkedAt: '2026-12-16T08:00:00.000Z',
  });

  assert.equal(unlinked.status, 'fulfilled');
  assert.deepEqual(unlinked.closure, closure);
  assert.deepEqual(unlinked.approvalHistory, initial.approvalHistory);
  assert.equal(unlinked.jira, undefined);
});

test('missing commitments and missing links fail without writing evidence', async () => {
  const mock = stores(commitment());
  const client = jiraClient(issuePayload());

  await assert.rejects(
    linkJiraIssue({
      commitmentStore: mock.commitmentStore,
      id: 'missing-commitment',
      issueKey: 'DB-12',
      requestJira: client.requestJira,
      recalculateRisk,
    }),
    (error) => error.code === JIRA_ERROR_CODES.COMMITMENT_NOT_FOUND
  );
  assert.equal(client.calls.length, 0);

  await assert.rejects(
    unlinkJiraIssue({
      commitmentStore: mock.commitmentStore,
      auditEventStore: mock.auditEventStore,
      id: 'commitment-1',
      recalculateRisk,
    }),
    (error) => error.code === JIRA_ERROR_CODES.NO_LINKED_ISSUE
  );
  assert.equal(mock.auditRecords.size, 0);
  assert.equal(mock.commitmentRecords.get('commitment-1').data.jira, undefined);

  await assert.rejects(
    unlinkJiraIssue({
      commitmentStore: mock.commitmentStore,
      auditEventStore: mock.auditEventStore,
      id: 'missing-commitment',
      recalculateRisk,
    }),
    (error) => error.code === JIRA_ERROR_CODES.COMMITMENT_NOT_FOUND
  );
});

test('linking and syncing preserve concurrent commitment edits made during Jira reads', async () => {
  const approvedDuringLink = {
    status: 'approved',
    owner: 'Concurrent Owner',
    approvalHistory: [
      {
        id: 'approval:commitment-1:concurrent',
        decision: 'approve',
        fromStatus: 'pending',
        toStatus: 'approved',
        actorAccountId: 'account-operator',
        decidedAt: '2026-12-10T09:30:05.000Z',
      },
    ],
    updatedAt: '2026-12-10T09:30:05.000Z',
  };

  const linkMock = stores(commitment({ status: 'pending' }));
  const linkClient = jiraClient(() => {
    const current = linkMock.commitmentRecords.get('commitment-1');
    linkMock.commitmentRecords.set('commitment-1', {
      ...current,
      data: { ...current.data, ...approvedDuringLink },
      updatedAt: approvedDuringLink.updatedAt,
    });
    return jiraResponse(issuePayload());
  });

  const linked = await linkJiraIssue({
    commitmentStore: linkMock.commitmentStore,
    id: 'commitment-1',
    issueKey: 'DB-12',
    requestJira: linkClient.requestJira,
    recalculateRisk,
    retrievedAt: RETRIEVED_AT,
  });

  assert.equal(linked.status, 'approved');
  assert.equal(linked.owner, 'Concurrent Owner');
  assert.deepEqual(linked.approvalHistory, approvedDuringLink.approvalHistory);
  assert.equal(linked.jira.issueKey, 'DB-12');
  assert.equal(linked.updatedAt, approvedDuringLink.updatedAt);
  assert.equal(factorIds(linked.riskAssessment).includes('approval_pending'), false);

  const updatedDuringSync = {
    status: 'approved',
    owner: 'Sync Concurrent Owner',
    approvalHistory: approvedDuringLink.approvalHistory,
    updatedAt: '2026-12-10T09:30:05.000Z',
  };
  const syncMock = stores(
    commitment({
      jira: {
        source: 'jira-rest-api-v3',
        issueKey: 'DB-12',
        retrievedAt: '2026-11-01T09:00:00.000Z',
      },
      evidenceLastChecked: '2026-11-01T09:00:00.000Z',
      updatedAt: '2026-12-01T00:00:00.000Z',
    })
  );
  const syncClient = jiraClient(() => {
    const current = syncMock.commitmentRecords.get('commitment-1');
    syncMock.commitmentRecords.set('commitment-1', {
      ...current,
      data: { ...current.data, ...updatedDuringSync },
      updatedAt: updatedDuringSync.updatedAt,
    });
    return jiraResponse(issuePayload({ fields: { summary: 'Fresh summary' } }));
  });

  const synced = await syncJiraIssue({
    commitmentStore: syncMock.commitmentStore,
    id: 'commitment-1',
    requestJira: syncClient.requestJira,
    recalculateRisk,
    retrievedAt: RETRIEVED_AT,
  });

  assert.equal(synced.status, 'approved');
  assert.equal(synced.owner, 'Sync Concurrent Owner');
  assert.deepEqual(synced.approvalHistory, approvedDuringLink.approvalHistory);
  assert.equal(synced.jira.summary, 'Fresh summary');
  assert.equal(synced.updatedAt, updatedDuringSync.updatedAt);
});

test('sync refuses to write stale evidence when the link changes or is removed mid-request', async () => {
  const replacedMock = stores(
    commitment({
      jira: {
        source: 'jira-rest-api-v3',
        issueKey: 'DB-12',
        summary: 'Old issue',
        retrievedAt: '2026-11-01T09:00:00.000Z',
      },
      evidenceLastChecked: '2026-11-01T09:00:00.000Z',
    })
  );
  const replacedClient = jiraClient(() => {
    const current = replacedMock.commitmentRecords.get('commitment-1');
    replacedMock.commitmentRecords.set('commitment-1', {
      ...current,
      data: {
        ...current.data,
        jira: {
          source: 'jira-rest-api-v3',
          issueKey: 'DB-99',
          summary: 'Newer linked issue',
          retrievedAt: '2026-12-10T09:31:00.000Z',
        },
        evidenceLastChecked: '2026-12-10T09:31:00.000Z',
      },
    });
    return jiraResponse(issuePayload({ fields: { summary: 'Stale DB-12 evidence' } }));
  });

  await assert.rejects(
    syncJiraIssue({
      commitmentStore: replacedMock.commitmentStore,
      id: 'commitment-1',
      requestJira: replacedClient.requestJira,
      recalculateRisk,
      retrievedAt: RETRIEVED_AT,
    }),
    (error) => error.code === JIRA_ERROR_CODES.SYNC_CONFLICT
  );

  const afterReplace = replacedMock.commitmentRecords.get('commitment-1').data;
  assert.equal(afterReplace.jira.issueKey, 'DB-99');
  assert.equal(afterReplace.jira.summary, 'Newer linked issue');

  const removedMock = stores(
    commitment({
      jira: {
        source: 'jira-rest-api-v3',
        issueKey: 'DB-12',
        retrievedAt: '2026-11-01T09:00:00.000Z',
      },
      evidenceLastChecked: '2026-11-01T09:00:00.000Z',
    })
  );
  const removedClient = jiraClient(() => {
    const current = removedMock.commitmentRecords.get('commitment-1');
    const { jira: _jira, evidenceLastChecked: _checked, ...rest } = current.data;
    removedMock.commitmentRecords.set('commitment-1', {
      ...current,
      data: rest,
    });
    return jiraResponse(issuePayload());
  });

  await assert.rejects(
    syncJiraIssue({
      commitmentStore: removedMock.commitmentStore,
      id: 'commitment-1',
      requestJira: removedClient.requestJira,
      recalculateRisk,
      retrievedAt: RETRIEVED_AT,
    }),
    (error) => error.code === JIRA_ERROR_CODES.NO_LINKED_ISSUE
  );

  const afterRemove = removedMock.commitmentRecords.get('commitment-1').data;
  assert.equal(afterRemove.jira, undefined);
  assert.equal(afterRemove.evidenceLastChecked, undefined);
});

test('unlink retries reuse the saved audit event after a commitment write failure', async () => {
  const linkedEvidence = {
    source: 'jira-rest-api-v3',
    issueKey: 'DB-12',
    summary: 'Blocked issue',
    status: 'Blocked',
    statusCategory: 'In Progress',
    statusCategoryKey: 'indeterminate',
    assignee: null,
    assigneeAccountId: null,
    dueDate: null,
    priority: null,
    resolution: null,
    labels: [],
    blocked: true,
    blockedSignals: ['Jira status is "Blocked"'],
    missingFields: ['assignee', 'dueDate', 'priority', 'resolution'],
    retrievedAt: RETRIEVED_AT,
  };
  const mock = stores(
    commitment({
      jira: linkedEvidence,
      evidenceLastChecked: linkedEvidence.retrievedAt,
    })
  );
  const originalSet = mock.commitmentStore.set;
  let failOnce = true;
  mock.commitmentStore.set = async (key, value, options) => {
    if (failOnce) {
      failOnce = false;
      throw new Error('Simulated storage failure');
    }
    return originalSet(key, value, options);
  };

  const baseParams = {
    commitmentStore: mock.commitmentStore,
    auditEventStore: mock.auditEventStore,
    id: 'commitment-1',
    recalculateRisk,
    actorAccountId: 'account-operator',
  };

  await assert.rejects(
    unlinkJiraIssue({
      ...baseParams,
      unlinkedAt: '2026-12-11T08:00:00.000Z',
    }),
    /Simulated storage failure/
  );

  assert.equal(mock.auditRecords.size, 1);
  assert.equal(
    mock.commitmentRecords.get('commitment-1').data.jira.issueKey,
    'DB-12'
  );

  const unlinked = await unlinkJiraIssue({
    ...baseParams,
    unlinkedAt: '2026-12-11T08:05:00.000Z',
  });

  assert.equal(mock.auditRecords.size, 1);
  assert.equal(unlinked.jira, undefined);
  assert.equal(unlinked.evidenceLastChecked, undefined);
  assert.equal(unlinked.updatedAt, '2026-12-11T08:05:00.000Z');
  assert.equal(factorIds(unlinked.riskAssessment).includes('jira_blocked'), false);
  assert.ok(factorIds(unlinked.riskAssessment).includes('category_prior'));
});

test('unlink preserves an approval decision recorded while the audit event is written', async () => {
  const initial = commitment({
    status: 'pending',
    jira: {
      source: 'jira-rest-api-v3',
      issueKey: 'DB-12',
      summary: 'Blocked issue',
      status: 'Blocked',
      statusCategory: 'In Progress',
      statusCategoryKey: 'indeterminate',
      assignee: null,
      assigneeAccountId: null,
      dueDate: null,
      priority: null,
      resolution: null,
      labels: [],
      blocked: true,
      blockedSignals: ['Jira status is "Blocked"'],
      missingFields: ['assignee', 'dueDate', 'priority', 'resolution'],
      retrievedAt: RETRIEVED_AT,
    },
    evidenceLastChecked: RETRIEVED_AT,
  });
  const mock = stores(initial);
  const concurrentApproval = {
    status: 'approved',
    owner: 'Approval Owner',
    approvalHistory: [
      {
        id: 'approval:commitment-1:concurrent',
        decision: 'approve',
        fromStatus: 'pending',
        toStatus: 'approved',
        actorAccountId: 'account-operator',
        decidedAt: '2026-12-11T08:00:01.000Z',
      },
    ],
    updatedAt: '2026-12-11T08:00:01.000Z',
  };
  const originalAuditSet = mock.auditEventStore.set;
  mock.auditEventStore.set = async (key, value, options) => {
    const current = mock.commitmentRecords.get('commitment-1');
    mock.commitmentRecords.set('commitment-1', {
      ...current,
      data: { ...current.data, ...concurrentApproval },
      updatedAt: concurrentApproval.updatedAt,
    });
    return originalAuditSet(key, value, options);
  };

  const unlinked = await unlinkJiraIssue({
    commitmentStore: mock.commitmentStore,
    auditEventStore: mock.auditEventStore,
    id: 'commitment-1',
    recalculateRisk,
    actorAccountId: 'account-operator',
    unlinkedAt: '2026-12-11T08:00:02.000Z',
  });

  assert.equal(unlinked.jira, undefined);
  assert.equal(unlinked.evidenceLastChecked, undefined);
  assert.equal(unlinked.status, 'approved');
  assert.equal(unlinked.owner, 'Approval Owner');
  assert.deepEqual(unlinked.approvalHistory, concurrentApproval.approvalHistory);
  assert.equal(factorIds(unlinked.riskAssessment).includes('jira_blocked'), false);
  assert.equal(factorIds(unlinked.riskAssessment).includes('approval_pending'), false);
});

test('legacy jiraIssueKey records can be synchronized and are normalized on write', async () => {
  const mock = stores(commitment({ jiraIssueKey: 'DB-12' }));
  const client = jiraClient(issuePayload());

  assert.equal(linkedIssueKey(mock.commitmentRecords.get('commitment-1').data), 'DB-12');

  const updated = await syncJiraIssue({
    commitmentStore: mock.commitmentStore,
    id: 'commitment-1',
    requestJira: client.requestJira,
    recalculateRisk,
    retrievedAt: RETRIEVED_AT,
  });

  assert.equal(updated.jira.issueKey, 'DB-12');
  assert.equal(updated.jiraIssueKey, undefined);
  assert.equal(updated.evidenceLastChecked, RETRIEVED_AT);
});

test('Jira unlink event keys are retry-stable and distinct across link cycles', () => {
  const first = jiraUnlinkEventKey('commitment-1', 'DB-12', RETRIEVED_AT);
  assert.equal(
    first,
    jiraUnlinkEventKey('commitment-1', 'db-12', RETRIEVED_AT)
  );
  assert.notEqual(
    first,
    jiraUnlinkEventKey('commitment-1', 'DB-12', '2026-12-11T09:30:00.000Z')
  );
  assert.notEqual(
    first,
    jiraUnlinkEventKey('commitment-1', 'DB-13', RETRIEVED_AT)
  );
});
