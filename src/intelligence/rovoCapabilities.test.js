import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { assess } from '../riskEngine.js';
import {
  EMBEDDING_DIMENSION,
  EMBEDDING_VERSION,
  MODEL_ID,
  MODEL_REVISION,
  fingerprintText,
  prepareCommitmentText,
} from './embeddings.js';
import {
  LIST_DEFAULT_PAGE_SIZE,
  LIST_MAX_PAGE_SIZE,
  ROVO_ACTION_KEYS,
  ROVO_RESPONSE_BUDGET_BYTES,
  RovoCapabilityError,
  SIMILAR_MAX_LIMIT,
  assertResponseBudget,
  authorizeRovoCapability,
  createRovoCapabilityHandlers,
  explainRisk,
  findSimilarCommitments,
  investigateCommitment,
  listCommitments,
  measureSerializedBytes,
  summarizePortfolioRisk,
} from './rovoCapabilities.js';

/*
 * STAGE 3 tests: read-only Rovo capabilities.
 *
 * Every fake store in this file exposes only `query()` and `get()`. Its
 * `set()` and `delete()` methods increment counters and throw, so any accidental
 * write or delete fails the test immediately instead of silently succeeding.
 * Jira is never mocked as a callable dependency because these capabilities must
 * not refresh Jira; `jiraRefreshed` is always asserted to be false.
 */

const NOW = new Date('2026-06-15T12:00:00.000Z');
const TODAY = '2026-06-15';
const ADMIN_CONTEXT = Object.freeze({
  principal: Object.freeze({ accountId: 'admin-account-1' }),
});

function adminDependencies(store, overrides = {}) {
  return {
    commitmentStore: store,
    checkGlobalAdmin: async () => true,
    now: () => new Date(NOW),
    ...overrides,
  };
}

function getStore(storeHandle) {
  return storeHandle.store;
}

/**
 * Paged fake of the Forge custom-entity API. It records every query/read and
 * throws on any write or delete attempt. `getOverride` lets a test exercise a
 * malformed stored record without adding write methods to the fake.
 */
function createStore(entries = [], { getOverride } = {}) {
  let queryCalls = 0;
  let getCalls = 0;
  let setCalls = 0;
  let deleteCalls = 0;
  const requests = [];
  const byId = new Map();

  for (const entry of entries) {
    if (entry && typeof entry === 'object' && typeof entry.id === 'string') {
      if (!byId.has(entry.id)) byId.set(entry.id, entry);
    }
  }

  const target = {
    query() {
      queryCalls += 1;
      const request = {
        index: null,
        sort: null,
        limit: null,
        cursor: null,
        returned: null,
      };
      requests.push(request);
      let offset = 0;

      const query = {
        index(name) {
          request.index = name;
          return query;
        },
        sort(direction) {
          request.sort = direction;
          return query;
        },
        limit(size) {
          if (!Number.isInteger(size) || size < 1 || size > 100) {
            throw new Error(`Test store received an invalid limit: ${size}`);
          }
          request.limit = size;
          return query;
        },
        cursor(value) {
          if (value !== null && value !== undefined) {
            const parsed = Number(value);
            if (
              !Number.isInteger(parsed) ||
              parsed < 0 ||
              String(parsed) !== String(value)
            ) {
              throw new Error(`Test store received an invalid cursor: ${value}`);
            }
            offset = parsed;
            request.cursor = value;
          }
          return query;
        },
        async getMany() {
          const size = request.limit ?? 20;
          const slice = entries.slice(offset, offset + size);
          const next = offset + slice.length;
          request.returned = slice.length;
          return {
            results: slice.map((data) => ({ value: { data } })),
            nextCursor: next < entries.length ? String(next) : null,
          };
        },
      };

      return query;
    },
    async get(id) {
      getCalls += 1;
      if (getOverride) return getOverride(id);
      return byId.has(id) ? { data: byId.get(id) } : null;
    },
    async set() {
      setCalls += 1;
      throw new Error('Stage 3 Rovo capabilities must never call set().');
    },
    async delete() {
      deleteCalls += 1;
      throw new Error('Stage 3 Rovo capabilities must never call delete().');
    },
  };

  const accessedProperties = new Set();
  const store = new Proxy(target, {
    get(object, property, receiver) {
      if (typeof property === 'string') {
        accessedProperties.add(property);
        if (
          property !== 'then' &&
          property !== 'constructor' &&
          !(property in object)
        ) {
          throw new Error(
            `Unexpected commitment store property access: ${property}`
          );
        }
      }
      return Reflect.get(object, property, receiver);
    },
  });

  return {
    store,
    stats: {
      get queryCalls() {
        return queryCalls;
      },
      get getCalls() {
        return getCalls;
      },
      get setCalls() {
        return setCalls;
      },
      get deleteCalls() {
        return deleteCalls;
      },
      requests,
      accessedProperties,
    },
  };
}

function unitVector(index = 0) {
  const vector = Array(EMBEDDING_DIMENSION).fill(0);
  vector[index] = 1;
  return vector;
}

function baseRecord(id, overrides = {}) {
  return {
    id,
    title: `Deliver integration ${id}`,
    description:
      'Connect the customer warehouse system to the ERP platform and document the rollout.',
    acceptanceCriteria:
      'Pilot users can complete the order sync and the operations runbook is approved.',
    additionalObligations: ['Provide an operations runbook'],
    customer: 'Acme Corporation',
    dealName: 'Acme expansion',
    category: 'integration',
    owner: 'Secret Owner Name',
    dueDate: '2026-06-20',
    status: 'pending',
    riskLevel: 'medium',
    riskAssessment: {
      engineVersion: '0.1.0',
      assessedOn: '2026-06-01',
      score: 30,
      level: 'medium',
      summary: 'Stored advisory assessment summary.',
      factors: [{ id: 'stored-factor', title: 'Stored factor', points: 30 }],
      missingData: [],
      assumptions: [],
    },
    riskAssessmentHistory: [
      {
        secret: 'risk-history-secret',
      },
    ],
    jira: null,
    approvalHistory: [],
    closure: null,
    createdAt: '2026-05-01T09:00:00.000Z',
    updatedAt: '2026-06-01T09:00:00.000Z',
    semanticEmbedding: null,
    ...overrides,
  };
}

function withEmbedding(record, vector = unitVector(0), embeddingOverrides = {}) {
  const forText = { ...record };
  delete forText.semanticEmbedding;
  const sourceTextFingerprint = fingerprintText(prepareCommitmentText(forText));

  return {
    ...record,
    semanticEmbedding: {
      commitmentId: record.id,
      vector,
      dimension: EMBEDDING_DIMENSION,
      modelIdentifier: MODEL_ID,
      modelRevision: MODEL_REVISION,
      embeddingVersion: EMBEDDING_VERSION,
      sourceTextFingerprint,
      generatedAt: '2026-05-02T09:00:00.000Z',
      ...embeddingOverrides,
    },
  };
}

function completeClosure(overrides = {}) {
  return {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-05-20',
    delayDurationDays: 5,
    delayReason: null,
    incompleteWorkExplanation: null,
    cancellationReason: null,
    lessonsLearned: 'Secret closure lesson text.',
    closureNotes: 'Secret closure notes text.',
    originalPromisedDueDate: '2026-05-15',
    riskLevelAtClosure: 'medium',
    computedAtClosure: 'secret-closure-detail',
    closedAt: '2026-05-20T10:00:00.000Z',
    ...overrides,
  };
}

function historyMatchRecord(id, vector, overrides = {}) {
  const { semanticEmbedding: embeddingOverrides, ...recordOverrides } = overrides;
  const record = baseRecord(id, {
    status: 'fulfilled',
    dueDate: '2026-05-15',
    riskLevel: 'high',
    closure: completeClosure(),
    ...recordOverrides,
  });
  return withEmbedding(record, vector, embeddingOverrides || {});
}

async function expectRovoError(promise, expectedCode) {
  await assert.rejects(promise, (error) => {
    assert.ok(
      error instanceof RovoCapabilityError,
      `Expected RovoCapabilityError, received ${error?.name}`
    );
    assert.equal(error.code, expectedCode);
    return true;
  });
}

const CAPABILITIES = Object.freeze([
  {
    name: 'listCommitments',
    payload: {},
    invoke: (payload, context, dependencies) =>
      listCommitments(payload, context, dependencies),
  },
  {
    name: 'investigateCommitment',
    payload: { commitmentId: 'commitment-1' },
    invoke: (payload, context, dependencies) =>
      investigateCommitment(payload, context, dependencies),
  },
  {
    name: 'explainRisk',
    payload: { commitmentId: 'commitment-1' },
    invoke: (payload, context, dependencies) =>
      explainRisk(payload, context, dependencies),
  },
  {
    name: 'findSimilarCommitments',
    payload: { commitmentId: 'commitment-1' },
    invoke: (payload, context, dependencies) =>
      findSimilarCommitments(payload, context, dependencies),
  },
  {
    name: 'summarizePortfolioRisk',
    payload: {},
    invoke: (payload, context, dependencies) =>
      summarizePortfolioRisk(payload, context, dependencies),
  },
]);

test('action keys are the five exact read-only capability identifiers', () => {
  assert.deepEqual(ROVO_ACTION_KEYS, {
    listCommitments: 'dealbridge-list-commitments',
    investigateCommitment: 'dealbridge-investigate-commitment',
    explainRisk: 'dealbridge-explain-risk',
    findSimilarCommitments: 'dealbridge-find-similar-commitments',
    summarizePortfolioRisk: 'dealbridge-summarize-portfolio-risk',
  });
  assert.equal(LIST_DEFAULT_PAGE_SIZE, 20);
  assert.equal(LIST_MAX_PAGE_SIZE, 25);
  assert.equal(SIMILAR_MAX_LIMIT, 5);
});

test('all capabilities fail closed without context.principal.accountId', async () => {
  for (const capability of CAPABILITIES) {
    let adminChecks = 0;
    const store = createStore([baseRecord('commitment-1')]);
    const dependencies = adminDependencies(store.store, {
      checkGlobalAdmin: async () => {
        adminChecks += 1;
        return true;
      },
    });

    for (const context of [
      undefined,
      null,
      {},
      { accountId: 'legacy-context-account' },
      { actorAccountId: 'impersonating-admin-account' },
      {
        accountId: 'legacy-context-account',
        actorAccountId: 'impersonating-admin-account',
      },
      { principal: {} },
      { principal: { accountId: '   ' } },
      { principal: { accountId: 123 } },
    ]) {
      await expectRovoError(
        capability.invoke(capability.payload, context, dependencies),
        'authentication_required'
      );
    }

    assert.equal(adminChecks, 0, `${capability.name} must check identity first`);
    assert.equal(store.stats.queryCalls, 0);
    assert.equal(store.stats.getCalls, 0);
    assert.equal(store.stats.setCalls, 0);
    assert.equal(store.stats.deleteCalls, 0);
  }
});

test('authorization only accepts a verified Jira administrator and never trusts payload identity', async () => {
  const store = createStore([baseRecord('commitment-1')]);
  const payload = {
    commitmentId: 'commitment-1',
    accountId: 'admin-spoof',
    actorAccountId: 'admin-spoof',
    principal: { accountId: 'admin-spoof' },
    context: {
      cloudId: 'spoofed-cloud-id',
      accountId: 'admin-spoof',
      principal: { accountId: 'admin-spoof' },
    },
    isAdmin: true,
  };

  for (const value of [false, 'true', 1, null, undefined, {}, []]) {
    await expectRovoError(
      listCommitments(
        payload,
        ADMIN_CONTEXT,
        adminDependencies(store.store, {
          checkGlobalAdmin: async () => value,
        })
      ),
      'jira_admin_required'
    );
  }

  await expectRovoError(
    listCommitments(
      payload,
      ADMIN_CONTEXT,
      adminDependencies(store.store, {
        checkGlobalAdmin: async () => {
          throw new Error('Jira permission check returned HTTP 503.');
        },
      })
    ),
    'authorization_check_failed'
  );

  await expectRovoError(
    listCommitments(payload, ADMIN_CONTEXT, {
      commitmentStore: store.store,
      now: () => new Date(NOW),
    }),
    'authorization_not_configured'
  );

  await expectRovoError(
    listCommitments(
      payload,
      {},
      adminDependencies(store.store, {
        checkGlobalAdmin: async () => true,
      })
    ),
    'authentication_required'
  );

  assert.equal(store.stats.queryCalls, 0);
  assert.equal(store.stats.getCalls, 0);
  assert.equal(store.stats.setCalls, 0);
  assert.equal(store.stats.deleteCalls, 0);

  let verifiedAccountId = null;
  const actor = await authorizeRovoCapability({
    // This mirrors the documented native Forge function Context shape
    // (installContext, principal, and optional actorAccountId). Only
    // principal.accountId is the invoking user's identity.
    context: {
      installContext: 'ari:cloud:ecosystem::installation/example',
      principal: { accountId: '  verified-admin  ' },
      actorAccountId: 'impersonating-admin-account',
    },
    checkGlobalAdmin: async (accountId) => {
      verifiedAccountId = accountId;
      return true;
    },
  });
  assert.deepEqual(actor, { accountId: 'verified-admin' });
  assert.equal(verifiedAccountId, 'verified-admin');
  assert.notEqual(verifiedAccountId, 'impersonating-admin-account');
});

test('list commitments defaults to 20 records, caps page size at 25 and paginates with stable cursors', async () => {
  const records = Array.from({ length: 45 }, (_, index) =>
    baseRecord(`commitment-${index}`)
  );
  const handle = createStore(records);
  const dependencies = adminDependencies(handle.store);

  const first = await listCommitments({}, ADMIN_CONTEXT, dependencies);
  assert.equal(first.actionKey, ROVO_ACTION_KEYS.listCommitments);
  assert.equal(first.capability, 'list_commitments');
  assert.equal(first.generatedAt, NOW.toISOString());
  assert.equal(first.readOnly, true);
  assert.equal(first.jiraRefreshed, false);
  assert.equal(first.pageSize, 20);
  assert.equal(first.count, 20);
  assert.equal(first.scannedCount, 20);
  assert.equal(first.pagesScanned, 1);
  assert.equal(first.hasMore, true);
  assert.equal(first.nextCursor, '20');
  assert.equal(handle.stats.requests[0].index, 'by-created-at');
  assert.equal(handle.stats.requests[0].sort, 'DESC');
  assert.equal(handle.stats.requests[0].limit, 20);

  const second = await listCommitments(
    { cursor: first.nextCursor },
    ADMIN_CONTEXT,
    dependencies
  );
  assert.equal(second.count, 20);
  assert.equal(second.nextCursor, '40');
  assert.equal(second.hasMore, true);

  const third = await listCommitments(
    { cursor: second.nextCursor },
    ADMIN_CONTEXT,
    dependencies
  );
  assert.equal(third.count, 5);
  assert.equal(third.hasMore, false);
  assert.equal(third.nextCursor, null);

  const ids = [...first.commitments, ...second.commitments, ...third.commitments].map(
    (item) => item.id
  );
  assert.equal(new Set(ids).size, 45, 'pagination must not repeat a record');

  const capped = await listCommitments(
    { pageSize: 100 },
    ADMIN_CONTEXT,
    dependencies
  );
  assert.equal(capped.pageSize, 25);
  assert.equal(capped.count, 25);
  assert.equal(handle.stats.requests.at(-1).limit, 25);
  assert.equal(handle.stats.setCalls, 0);
  assert.equal(handle.stats.deleteCalls, 0);
});

test('list commitments applies all supported filters and validates filter input', async () => {
  const records = [
    baseRecord('pending-low-overdue', {
      status: 'pending',
      riskLevel: 'low',
      dueDate: '2026-06-10',
    }),
    baseRecord('approved-high-linked', {
      status: 'approved',
      riskLevel: 'high',
      dueDate: '2026-06-20',
      jira: { issueKey: 'DB-1', blocked: false },
    }),
    baseRecord('fulfilled-critical-linked', {
      status: 'fulfilled',
      riskLevel: 'critical',
      dueDate: '2026-06-01',
      jira: { issueKey: 'DB-2', blocked: false },
    }),
    baseRecord('in-progress-medium-unlinked', {
      status: 'in_progress',
      riskLevel: 'medium',
      dueDate: '2026-06-25',
    }),
    baseRecord('rejected-unassessed-legacy-linked', {
      status: 'rejected',
      riskLevel: 'unassessed',
      dueDate: '2026-06-01',
      jira: null,
      jiraIssueKey: 'DB-3',
    }),
    baseRecord('pending-high-no-date', {
      status: 'pending',
      riskLevel: 'high',
      dueDate: '',
      jira: { issueKey: 'DB-4', blocked: false },
    }),
  ];
  const handle = createStore(records);
  const dependencies = adminDependencies(handle.store);

  async function idsFor(payload) {
    const result = await listCommitments(payload, ADMIN_CONTEXT, dependencies);
    return result.commitments.map((item) => item.id).sort();
  }

  assert.deepEqual(await idsFor({ status: 'approved' }), [
    'approved-high-linked',
  ]);
  assert.deepEqual(await idsFor({ riskLevel: 'high' }), [
    'approved-high-linked',
    'pending-high-no-date',
  ]);
  assert.deepEqual(await idsFor({ hasJiraLink: true }), [
    'approved-high-linked',
    'fulfilled-critical-linked',
    'pending-high-no-date',
    'rejected-unassessed-legacy-linked',
  ]);
  assert.deepEqual(await idsFor({ hasJiraLink: false }), [
    'in-progress-medium-unlinked',
    'pending-low-overdue',
  ]);
  assert.deepEqual(await idsFor({ overdue: true }), ['pending-low-overdue']);
  assert.deepEqual(await idsFor({ overdue: false }), [
    'approved-high-linked',
    'fulfilled-critical-linked',
    'in-progress-medium-unlinked',
    'pending-high-no-date',
    'rejected-unassessed-legacy-linked',
  ]);
  assert.deepEqual(
    await idsFor({ dueFrom: '2026-06-15', dueTo: '2026-06-25' }),
    ['approved-high-linked', 'in-progress-medium-unlinked']
  );

  await expectRovoError(
    listCommitments({ status: 'not-a-status' }, ADMIN_CONTEXT, dependencies),
    'invalid_input'
  );
  await expectRovoError(
    listCommitments({ riskLevel: 'extreme' }, ADMIN_CONTEXT, dependencies),
    'invalid_input'
  );
  await expectRovoError(
    listCommitments({ hasJiraLink: 'yes' }, ADMIN_CONTEXT, dependencies),
    'invalid_input'
  );
  await expectRovoError(
    listCommitments({ dueFrom: '2026-02-30' }, ADMIN_CONTEXT, dependencies),
    'invalid_input'
  );
  await expectRovoError(
    listCommitments(
      { dueFrom: '2026-06-20', dueTo: '2026-06-10' },
      ADMIN_CONTEXT,
      dependencies
    ),
    'invalid_input'
  );
  assert.equal(handle.stats.setCalls, 0);
  assert.equal(handle.stats.deleteCalls, 0);
});

test('list commitments reads only one bounded storage page per call even when filters skip records', async () => {
  const records = Array.from({ length: 15 }, (_, index) =>
    baseRecord(`record-${index}`, { status: 'pending' })
  );
  records[2] = baseRecord('record-2', { status: 'approved' });

  const handle = createStore(records);
  const dependencies = adminDependencies(handle.store);

  const first = await listCommitments(
    { status: 'approved', pageSize: 1 },
    ADMIN_CONTEXT,
    dependencies
  );
  assert.equal(first.commitments.length, 0);
  assert.equal(first.pagesScanned, 1);
  assert.equal(first.scannedCount, 1);
  assert.equal(first.hasMore, true);
  assert.equal(first.nextCursor, '1');

  const second = await listCommitments(
    { status: 'approved', pageSize: 1, cursor: first.nextCursor },
    ADMIN_CONTEXT,
    dependencies
  );
  assert.equal(second.commitments.length, 0);
  assert.equal(second.pagesScanned, 1);
  assert.equal(second.scannedCount, 1);
  assert.equal(second.nextCursor, '2');

  const third = await listCommitments(
    { status: 'approved', pageSize: 1, cursor: second.nextCursor },
    ADMIN_CONTEXT,
    dependencies
  );
  assert.equal(third.commitments.length, 1);
  assert.equal(third.commitments[0].id, 'record-2');
  assert.equal(third.pagesScanned, 1);
  assert.equal(third.scannedCount, 1);
  assert.equal(third.nextCursor, '3');
  assert.equal(handle.stats.requests.length, 3);
});

test('list commitments preserves missing Jira blocked state as null instead of false', async () => {
  const handle = createStore([
    baseRecord('blocked-missing', { jira: { issueKey: 'DB-1' } }),
    baseRecord('blocked-false', {
      jira: { issueKey: 'DB-2', blocked: false },
    }),
    baseRecord('blocked-true', {
      jira: { issueKey: 'DB-3', blocked: true },
    }),
    baseRecord('unlinked', { jira: null }),
  ]);
  const result = await listCommitments(
    {},
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );
  const blockedById = Object.fromEntries(
    result.commitments.map((item) => [item.id, item.jiraBlocked])
  );
  assert.deepEqual(blockedById, {
    'blocked-missing': null,
    'blocked-false': false,
    'blocked-true': true,
    unlinked: null,
  });
});

test('list commitments skips malformed records safely and reports their count', async () => {
  const handle = createStore([
    null,
    baseRecord('valid-1'),
    { title: 'missing id' },
    { id: '   ', title: 'blank id' },
  ]);
  const result = await listCommitments(
    { pageSize: 10 },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );
  assert.equal(result.count, 1);
  assert.equal(result.commitments[0].id, 'valid-1');
  assert.equal(result.scannedCount, 4);
  assert.equal(result.malformedRecordCount, 3);
  assert.equal(result.nextCursor, null);
});

test('list commitments omits embeddings, internal history and unnecessary PII, and marks truncated text', async () => {
  const record = baseRecord('sensitive-list-item', {
    title: `START ${'T'.repeat(400)}`,
    semanticEmbedding: {
      vector: [0.123456789],
      secret: 'embedding-secret-marker',
    },
    riskAssessment: {
      score: 88,
      summary: `SUMMARY ${'S'.repeat(500)}`,
      factors: [{ secret: 'stored-factor-secret' }],
    },
    approvalHistory: [
      {
        decision: 'approved',
        reason: 'approval-reason-secret-marker',
        actorAccountId: 'approval-actor-secret-marker',
      },
    ],
  });
  const handle = createStore([record]);
  const result = await listCommitments(
    {},
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );
  const item = result.commitments[0];
  const serialized = JSON.stringify(result);

  assert.equal(item.truncated, true);
  assert.ok(item.truncatedFields.includes('commitment.title'));
  assert.ok(item.title.length <= 150);
  assert.ok(item.riskSummary.length <= 300);
  assert.equal(result.truncatedItemCount, 1);
  for (const forbidden of [
    'semanticEmbedding',
    'embedding-secret-marker',
    'risk-history-secret',
    'stored-factor-secret',
    'approval-reason-secret-marker',
    'approval-actor-secret-marker',
    'Secret Owner Name',
  ]) {
    assert.equal(
      serialized.includes(forbidden),
      false,
      `list response must not contain ${forbidden}`
    );
  }
  assert.ok(measureSerializedBytes(result) < ROVO_RESPONSE_BUDGET_BYTES);
});

test('list responses stay under the conservative serialized response budget even with large records', async () => {
  const huge = 'X'.repeat(20000);
  const records = Array.from({ length: 25 }, (_, index) =>
    baseRecord(`large-${index}`, {
      title: huge,
      customer: huge,
      dealName: huge,
      description: huge,
      acceptanceCriteria: huge,
      additionalObligations: Array.from({ length: 50 }, () => huge),
      riskAssessment: {
        score: 99,
        summary: huge,
        factors: Array.from({ length: 100 }, () => ({
          id: huge,
          title: huge,
          evidence: huge,
          explanation: huge,
        })),
      },
    })
  );
  const handle = createStore(records);
  const result = await listCommitments(
    { pageSize: 25 },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );
  const bytes = measureSerializedBytes(result);
  assert.ok(
    bytes < ROVO_RESPONSE_BUDGET_BYTES,
    `list response was ${bytes} bytes`
  );
  assert.equal(result.commitments.length, 25);
  assert.equal(result.truncatedItemCount, 25);
});

test('response budget helpers enforce the 256 KB limit with an explicit error', () => {
  const small = { ok: true };
  assert.equal(assertResponseBudget(small), small);
  assert.equal(measureSerializedBytes(small), Buffer.byteLength(JSON.stringify(small)));

  const oversized = { value: 'Z'.repeat(ROVO_RESPONSE_BUDGET_BYTES) };
  assert.throws(
    () => assertResponseBudget(oversized, 'dealbridge-list-commitments'),
    (error) => {
      assert.ok(error instanceof RovoCapabilityError);
      assert.equal(error.code, 'response_too_large');
      assert.equal(error.details.actionKey, 'dealbridge-list-commitments');
      assert.equal(error.details.budgetBytes, ROVO_RESPONSE_BUDGET_BYTES);
      assert.ok(error.details.actualBytes > ROVO_RESPONSE_BUDGET_BYTES);
      return true;
    }
  );

  const circular = {};
  circular.self = circular;
  assert.throws(
    () => assertResponseBudget(circular),
    (error) => {
      assert.ok(error instanceof RovoCapabilityError);
      assert.equal(error.code, 'serialization_error');
      return true;
    }
  );
});

test('investigation returns grounded stored risk, evidence freshness, Jira snapshot and safe history', async () => {
  const record = baseRecord('investigate-1', {
    status: 'approved',
    riskLevel: 'high',
    dueDate: '2026-06-10',
    description: 'Customer integration description for investigation.',
    acceptanceCriteria: '',
    additionalObligations: ['Provide training'],
    createdAt: '2026-05-01T09:00:00.000Z',
    evidenceLastChecked: '2026-05-20T10:00:00.000Z',
    jira: {
      issueKey: 'DB-10',
      summary: 'Customer ERP integration',
      status: 'Blocked',
      statusCategory: 'In Progress',
      dueDate: '2026-06-30',
      priority: 'High',
      resolution: null,
      labels: ['blocked', 'customer'],
      blocked: true,
      blockedSignals: ['Jira status is "Blocked"'],
      retrievedAt: '2026-05-20T10:00:00.000Z',
      missingFields: ['resolution'],
      assignee: 'Secret Assignee Name',
      assigneeAccountId: 'jira-assignee-secret-marker',
      issueId: 'internal-jira-issue-id',
    },
    approvalHistory: [
      {
        decision: 'approved',
        fromStatus: 'pending',
        toStatus: 'approved',
        decidedAt: '2026-05-03T09:00:00.000Z',
        actorAccountId: 'approval-actor-secret-marker',
        reason: 'approval-reason-secret-marker',
      },
    ],
    closure: completeClosure(),
    semanticEmbedding: {
      vector: [0.5],
      secret: 'embedding-secret-marker',
    },
  });
  const handle = createStore([record]);
  const result = await investigateCommitment(
    { commitmentId: 'investigate-1' },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );
  const expectedRisk = assess(record, TODAY);
  const serialized = JSON.stringify(result);

  assert.equal(result.actionKey, ROVO_ACTION_KEYS.investigateCommitment);
  assert.equal(result.capability, 'investigate_commitment');
  assert.equal(result.readOnly, true);
  assert.equal(result.jiraRefreshed, false);
  assert.equal(result.generatedAt, NOW.toISOString());
  assert.equal(result.commitment.id, 'investigate-1');
  assert.equal(
    result.commitment.description,
    'Customer integration description for investigation.'
  );
  assert.deepEqual(result.commitment.additionalObligations, ['Provide training']);

  assert.equal(result.riskAssessment.score, expectedRisk.score);
  assert.equal(result.riskAssessment.level, expectedRisk.level);
  assert.equal(result.riskAssessment.assessedOn, TODAY);
  assert.deepEqual(result.factors, result.riskAssessment.factors);
  assert.deepEqual(result.missingInformation, expectedRisk.missingData);
  assert.deepEqual(result.assumptions, expectedRisk.assumptions);
  const factorIds = result.factors.map((factor) => factor.id);
  assert.ok(factorIds.includes('overdue'));
  assert.ok(factorIds.includes('jira_blocked'));
  assert.ok(factorIds.includes('stale_evidence'));
  assert.ok(factorIds.includes('no_acceptance_criteria'));
  for (const factor of result.factors) {
    assert.equal(typeof factor.title, 'string');
    assert.equal(typeof factor.evidence, 'string');
    assert.equal(typeof factor.explanation, 'string');
  }

  assert.equal(result.evidenceFreshness.linked, true);
  assert.equal(result.evidenceFreshness.status, 'stale');
  assert.equal(result.evidenceFreshness.lastChecked, '2026-05-20');
  assert.equal(result.evidenceFreshness.ageDays, 26);
  assert.equal(result.evidenceFreshness.stale, true);
  assert.equal(result.evidenceFreshness.missing, false);
  assert.match(result.evidenceFreshness.note, /has not been refreshed/i);

  assert.equal(result.jira.linked, true);
  assert.equal(result.jira.detailsAvailable, true);
  assert.equal(result.jira.issueKey, 'DB-10');
  assert.equal(result.jira.summary, 'Customer ERP integration');
  assert.equal(result.jira.blocked, true);
  assert.deepEqual(result.jira.blockedSignals, ['Jira status is "Blocked"']);
  assert.deepEqual(result.jira.missingFields, ['resolution']);
  assert.equal(result.jira.blockedSignals.length, 1);
  assert.equal(Object.hasOwn(result.jira, 'assignee'), false);
  assert.equal(Object.hasOwn(result.jira, 'assigneeAccountId'), false);
  assert.equal(Object.hasOwn(result.jira, 'issueId'), false);

  assert.equal(result.closure.outcome, 'fulfilled');
  assert.equal(result.closure.complete, true);
  assert.equal(result.closure.hasLessonsLearned, true);
  assert.equal(result.closure.hasClosureNotes, true);
  assert.equal(Object.hasOwn(result.closure, 'lessonsLearned'), false);
  assert.equal(Object.hasOwn(result.closure, 'closureNotes'), false);

  assert.equal(result.approvalHistory.length, 1);
  assert.equal(result.approvalHistory[0].decision, 'approved');
  assert.equal(result.approvalHistory[0].hasReason, true);
  assert.equal(Object.hasOwn(result.approvalHistory[0], 'reason'), false);
  assert.equal(Object.hasOwn(result.approvalHistory[0], 'actorAccountId'), false);
  assert.equal(result.approvalHistoryMeta.totalEvents, 1);
  assert.deepEqual(result.approvalHistoryMeta.omittedFields, [
    'actorAccountId',
    'reason',
  ]);
  assert.equal(result.storedRiskSnapshot.summary, 'Stored advisory assessment summary.');

  for (const forbidden of [
    'semanticEmbedding',
    'embedding-secret-marker',
    'risk-history-secret',
    'Secret Owner Name',
    'Secret Assignee Name',
    'jira-assignee-secret-marker',
    'internal-jira-issue-id',
    'approval-actor-secret-marker',
    'approval-reason-secret-marker',
    'Secret closure lesson text.',
    'Secret closure notes text.',
    'secret-closure-detail',
  ]) {
    assert.equal(
      serialized.includes(forbidden),
      false,
      `investigation must not expose ${forbidden}`
    );
  }
  assert.equal(handle.stats.getCalls, 1);
  assert.equal(handle.stats.setCalls, 0);
  assert.equal(handle.stats.deleteCalls, 0);
  assert.ok(measureSerializedBytes(result) < ROVO_RESPONSE_BUDGET_BYTES);
});

test('explain risk returns the same production risk authority without full commitment context', async () => {
  const record = baseRecord('explain-1', {
    status: 'approved',
    dueDate: '2026-06-20',
    jira: {
      issueKey: 'DB-20',
      blocked: false,
      blockedSignals: [],
      retrievedAt: '2026-06-10T09:00:00.000Z',
    },
    evidenceLastChecked: '2026-06-10T09:00:00.000Z',
    description: 'Sensitive full description that explain-risk does not need.',
  });
  const handle = createStore([record]);
  const result = await explainRisk(
    { commitmentId: 'explain-1' },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );

  assert.equal(result.actionKey, ROVO_ACTION_KEYS.explainRisk);
  assert.equal(result.capability, 'explain_risk');
  assert.equal(result.readOnly, true);
  assert.equal(result.jiraRefreshed, false);
  assert.equal(result.riskAssessment.score, assess(record, TODAY).score);
  assert.deepEqual(result.factors, result.riskAssessment.factors);
  assert.equal(
    Object.hasOwn(result.commitment, 'description'),
    false,
    'explain-risk should use the bounded summary projection'
  );
  assert.equal(result.evidenceFreshness.status, 'fresh');
  assert.equal(result.evidenceFreshness.ageDays, 5);
  assert.equal(handle.stats.setCalls, 0);
  assert.equal(handle.stats.deleteCalls, 0);
});

test('missing evidence is reported separately from actual risk factors', async () => {
  const missingLink = baseRecord('missing-link', {
    status: 'approved',
    dueDate: '2026-06-20',
    riskLevel: 'unassessed',
    riskAssessment: null,
    jira: null,
    evidenceLastChecked: null,
  });
  const missingCheck = baseRecord('missing-check', {
    status: 'in_progress',
    dueDate: '2026-06-20',
    riskLevel: 'unassessed',
    riskAssessment: null,
    jira: {
      issueKey: 'DB-30',
      blocked: false,
      blockedSignals: [],
      retrievedAt: null,
    },
    evidenceLastChecked: null,
  });
  const handle = createStore([missingLink, missingCheck]);
  const dependencies = adminDependencies(handle.store);

  const noLink = await explainRisk(
    { commitmentId: 'missing-link' },
    ADMIN_CONTEXT,
    dependencies
  );
  assert.equal(noLink.evidenceFreshness.status, 'no_jira_link');
  assert.equal(noLink.evidenceFreshness.missing, true);
  assert.equal(noLink.jira.linked, false);
  assert.ok(
    noLink.missingInformation.some((message) => /No Jira issue link/i.test(message))
  );
  const noLinkFactorIds = noLink.factors.map((factor) => factor.id);
  assert.equal(noLinkFactorIds.includes('jira_blocked'), false);
  assert.equal(noLinkFactorIds.includes('stale_evidence'), false);

  const noChecked = await explainRisk(
    { commitmentId: 'missing-check' },
    ADMIN_CONTEXT,
    dependencies
  );
  assert.equal(noChecked.evidenceFreshness.status, 'missing');
  assert.equal(noChecked.evidenceFreshness.missing, true);
  assert.equal(noChecked.evidenceFreshness.stale, null);
  assert.ok(
    noChecked.missingInformation.some((message) =>
      /evidenceLastChecked was not supplied/i.test(message)
    )
  );
  const noCheckedFactorIds = noChecked.factors.map((factor) => factor.id);
  assert.equal(noCheckedFactorIds.includes('stale_evidence'), false);
});

test('investigation bounds large text and history safely and fails explicitly for malformed records', async () => {
  const huge = 'H'.repeat(10000);
  const approvalHistory = Array.from({ length: 80 }, (_, index) => ({
    decision: `decision-${index}`,
    fromStatus: 'pending',
    toStatus: 'approved',
    decidedAt: '2026-05-03T09:00:00.000Z',
    actorAccountId: `SECRET_ACTOR_${index}_${huge}`,
    reason: `SECRET_REASON_${index}_${huge}`,
  }));
  const record = baseRecord('large-investigation', {
    description: huge,
    acceptanceCriteria: huge,
    additionalObligations: Array.from({ length: 40 }, () => huge),
    approvalHistory,
    closure: completeClosure({
      lessonsLearned: huge,
      closureNotes: huge,
    }),
    jira: {
      issueKey: 'DB-40',
      summary: huge,
      status: huge,
      statusCategory: huge,
      priority: huge,
      resolution: huge,
      labels: Array.from({ length: 100 }, () => huge),
      blocked: true,
      blockedSignals: Array.from({ length: 80 }, () => huge),
      retrievedAt: '2026-06-10T09:00:00.000Z',
      missingFields: Array.from({ length: 80 }, () => huge),
    },
    evidenceLastChecked: '2026-06-10T09:00:00.000Z',
    riskAssessment: {
      engineVersion: huge,
      assessedOn: '2026-06-01',
      score: 500,
      level: huge,
      summary: huge,
      factors: Array.from({ length: 1000 }, () => ({ id: huge })),
    },
  });
  const handle = createStore([record]);
  const result = await investigateCommitment(
    { commitmentId: 'large-investigation' },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );
  const serialized = JSON.stringify(result);

  assert.equal(result.commitment.description.length, 2000);
  assert.equal(result.commitment.acceptanceCriteria.length, 2000);
  assert.equal(result.commitment.additionalObligations.length, 20);
  assert.ok(
    result.commitment.additionalObligations.every((item) => item.length <= 500)
  );
  assert.equal(result.approvalHistory.length, 50);
  assert.equal(result.approvalHistoryMeta.totalEvents, 80);
  assert.equal(result.approvalHistoryMeta.truncated, true);
  assert.equal(result.jira.summary.length, 300);
  assert.equal(result.jira.labels.length, 20);
  assert.equal(result.jira.blockedSignals.length, 20);
  assert.ok(result.jira.blockedSignals.every((item) => item.length <= 200));
  assert.equal(result.truncated, true);
  assert.ok(result.truncatedFields.length > 0);
  assert.equal(serialized.includes('SECRET_ACTOR_'), false);
  assert.equal(serialized.includes('SECRET_REASON_'), false);
  assert.ok(measureSerializedBytes(result) < ROVO_RESPONSE_BUDGET_BYTES);

  await expectRovoError(
    investigateCommitment(
      { commitmentId: 'large-investigation' },
      ADMIN_CONTEXT,
      adminDependencies(
        createStore([], { getOverride: async () => ({ data: 'not-an-object' }) })
          .store
      )
    ),
    'invalid_stored_record'
  );

  await expectRovoError(
    investigateCommitment(
      { commitmentId: 'absent' },
      ADMIN_CONTEXT,
      adminDependencies(handle.store)
    ),
    'commitment_not_found'
  );

  await expectRovoError(
    explainRisk({}, ADMIN_CONTEXT, adminDependencies(handle.store)),
    'invalid_input'
  );
});

test('find similar commitments reuses stored embeddings and the existing ranking contract', async () => {
  const query = withEmbedding(
    baseRecord('query-1', {
      status: 'in_progress',
      closure: null,
      dueDate: '2026-07-01',
    }),
    unitVector(0)
  );
  const best = historyMatchRecord('best-match', unitVector(0));
  const second = historyMatchRecord('second-match', unitVector(1), {
    title: 'Different migration scope',
    description: 'Migrate a separate billing platform with unrelated tasks.',
    category: 'migration',
    acceptanceCriteria: 'Billing invoices are migrated and reconciled.',
    additionalObligations: [],
  });
  const oldModel = historyMatchRecord('old-model', unitVector(0), {
    semanticEmbedding: {
      modelRevision: 'old-revision',
    },
  });
  const noEmbedding = baseRecord('no-embedding', {
    status: 'fulfilled',
    closure: completeClosure(),
    semanticEmbedding: null,
  });
  const incompleteClosure = historyMatchRecord('incomplete-closure', unitVector(0), {
    closure: { outcome: 'fulfilled' },
  });

  const handle = createStore([
    query,
    best,
    best,
    second,
    oldModel,
    noEmbedding,
    incompleteClosure,
  ]);
  const result = await findSimilarCommitments(
    { commitmentId: 'query-1', limit: 500 },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );
  const serialized = JSON.stringify(result);

  assert.equal(result.actionKey, ROVO_ACTION_KEYS.findSimilarCommitments);
  assert.equal(result.capability, 'find_similar_commitments');
  assert.equal(result.readOnly, true);
  assert.equal(result.jiraRefreshed, false);
  assert.equal(result.available, true);
  assert.equal(result.limit, 5);
  assert.equal(result.matchCount, 2);
  assert.deepEqual(
    result.matches.map((match) => match.commitment.id),
    ['best-match', 'second-match']
  );
  assert.equal(result.matches[0].similarity, 1);
  assert.equal(result.matches[0].explanation.categoryOverlap, true);
  assert.ok(result.matches[0].explanation.reasons.length > 0);
  assert.equal(result.eligibleHistoryCount, 2);
  assert.equal(result.missingEmbeddingCount, 2);
  assert.equal(result.scannedPages, 1);
  assert.equal(result.model.modelIdentifier, MODEL_ID);
  assert.equal(result.model.modelRevision, MODEL_REVISION);
  assert.equal(result.model.embeddingVersion, EMBEDDING_VERSION);
  assert.equal(result.model.dimension, EMBEDDING_DIMENSION);

  assert.equal(
    result.matches.some((match) => match.commitment.id === 'query-1'),
    false,
    'the current commitment must be excluded from matches'
  );
  assert.equal(result.matches[0].commitment.closure.outcome, 'fulfilled');
  assert.equal(
    Object.hasOwn(result.matches[0].commitment, 'description'),
    false
  );
  for (const forbidden of [
    'semanticEmbedding',
    'sourceTextFingerprint',
    '"vector":',
    '"values":',
    'Secret closure lesson text.',
    'Secret Owner Name',
    'risk-history-secret',
  ]) {
    assert.equal(
      serialized.includes(forbidden),
      false,
      `similarity response must not expose ${forbidden}`
    );
  }
  assert.equal(handle.stats.getCalls, 1);
  assert.equal(handle.stats.queryCalls, 1);
  assert.equal(handle.stats.setCalls, 0);
  assert.equal(handle.stats.deleteCalls, 0);
  assert.ok(measureSerializedBytes(result) < ROVO_RESPONSE_BUDGET_BYTES);
});

test('find similar commitments reports a missing or unusable query embedding without backfilling', async () => {
  const missing = baseRecord('missing-query-embedding', {
    status: 'in_progress',
    semanticEmbedding: null,
  });
  const compatible = withEmbedding(
    baseRecord('stale-query-embedding', {
      status: 'in_progress',
    }),
    unitVector(0)
  );
  const stale = {
    ...compatible,
    title: 'Title changed after the embedding was generated',
  };
  const incompatible = withEmbedding(
    baseRecord('incompatible-query-embedding', {
      status: 'in_progress',
    }),
    unitVector(0),
    { modelRevision: 'different-revision' }
  );
  const mismatched = withEmbedding(
    baseRecord('mismatched-query-embedding', {
      status: 'in_progress',
    }),
    unitVector(0),
    { commitmentId: 'another-commitment' }
  );
  const emptyText = baseRecord('empty-text-embedding', {
    title: '',
    description: '',
    acceptanceCriteria: '',
    additionalObligations: [],
    category: '',
    status: 'in_progress',
    semanticEmbedding: {
      commitmentId: 'empty-text-embedding',
      vector: unitVector(0),
      dimension: EMBEDDING_DIMENSION,
      modelIdentifier: MODEL_ID,
      modelRevision: MODEL_REVISION,
      embeddingVersion: EMBEDDING_VERSION,
      sourceTextFingerprint: 'irrelevant',
    },
  });

  const cases = [
    [missing, 'missing_embedding'],
    [stale, 'stale_embedding'],
    [incompatible, 'incompatible_embedding'],
    [mismatched, 'embedding_identity_mismatch'],
    [emptyText, 'semantic_text_unavailable'],
  ];

  for (const [record, expectedReason] of cases) {
    const before = JSON.stringify(record);
    const handle = createStore([record]);
    const result = await findSimilarCommitments(
      { commitmentId: record.id },
      ADMIN_CONTEXT,
      adminDependencies(handle.store)
    );

    assert.equal(result.available, false);
    assert.equal(result.reasonCode, expectedReason);
    assert.equal(result.matchCount, 0);
    assert.deepEqual(result.matches, []);
    assert.equal(result.readOnly, true);
    assert.equal(result.jiraRefreshed, false);
    assert.match(
      result.reason,
      /not been generated|not regenerated|No backfill|No embedding|was attempted/i
    );
    assert.equal(handle.stats.getCalls, 1);
    assert.equal(
      handle.stats.queryCalls,
      0,
      'invalid query embeddings must not scan historical records'
    );
    assert.equal(handle.stats.setCalls, 0);
    assert.equal(handle.stats.deleteCalls, 0);
    assert.equal(
      JSON.stringify(record),
      before,
      'the stored record must not be mutated in memory either'
    );
  }
});

test('find similar commitments returns at most five matches and handles minimal stored records', async () => {
  const query = withEmbedding(
    baseRecord('limit-query', { status: 'in_progress', closure: null }),
    unitVector(0)
  );
  const history = Array.from({ length: 8 }, (_, index) =>
    historyMatchRecord(`history-${index}`, unitVector(0), {
      title: `Integration ${index}`,
    })
  );
  const handle = createStore([query, ...history]);
  const result = await findSimilarCommitments(
    { commitmentId: 'limit-query', limit: 999 },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );
  assert.equal(result.limit, SIMILAR_MAX_LIMIT);
  assert.equal(result.matchCount, 5);
  assert.equal(result.matches.length, 5);
  assert.ok(result.eligibleHistoryCount >= 8);
});

test('portfolio summary reports complete counts across all stored records', async () => {
  const records = [
    baseRecord('p-overdue', {
      status: 'pending',
      riskLevel: 'high',
      dueDate: '2026-06-10',
    }),
    baseRecord('p-linked-stale', {
      status: 'approved',
      riskLevel: 'medium',
      dueDate: '2026-06-18',
      description: '',
      acceptanceCriteria: '',
      jira: {
        issueKey: 'DB-1',
        blocked: true,
        blockedSignals: ['Jira status is "Blocked"'],
      },
      evidenceLastChecked: '2026-05-31T09:00:00.000Z',
    }),
    baseRecord('p-linked-fresh', {
      status: 'in_progress',
      riskLevel: 'low',
      dueDate: '2026-06-20',
      jira: { issueKey: 'DB-2', blocked: false },
      evidenceLastChecked: '2026-06-05T09:00:00.000Z',
    }),
    baseRecord('p-closed', {
      status: 'fulfilled',
      riskLevel: 'critical',
      dueDate: '2026-06-01',
      jira: { issueKey: 'DB-3', blocked: true },
      evidenceLastChecked: '2026-06-10T09:00:00.000Z',
      closure: completeClosure(),
    }),
    baseRecord('p-rejected', {
      status: 'rejected',
      riskLevel: 'unassessed',
      dueDate: '2026-06-01',
    }),
    baseRecord('p-no-date', {
      status: 'approved',
      riskLevel: 'high',
      dueDate: '',
      description: '',
      acceptanceCriteria: '',
      jira: null,
      evidenceLastChecked: null,
    }),
    baseRecord('p-linked-missing-evidence', {
      status: 'pending',
      riskLevel: 'medium',
      dueDate: '2026-07-01',
      jira: { issueKey: 'DB-4', blocked: false },
      evidenceLastChecked: null,
    }),
    baseRecord('p-unknown', {
      status: 'mystery_status',
      riskLevel: 'not-a-level',
      riskAssessment: null,
      dueDate: 'not-a-date',
      jira: null,
    }),
    { title: 'malformed record without id' },
  ];
  const handle = createStore(records);
  const result = await summarizePortfolioRisk(
    { pageSize: 5, maxPages: 10 },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );

  assert.equal(result.actionKey, ROVO_ACTION_KEYS.summarizePortfolioRisk);
  assert.equal(result.capability, 'summarize_portfolio_risk');
  assert.equal(result.generatedAt, NOW.toISOString());
  assert.equal(result.readOnly, true);
  assert.equal(result.jiraRefreshed, false);
  assert.equal(result.complete, true);
  assert.equal(result.partial, false);
  assert.equal(result.scanStatus, 'complete');
  assert.equal(result.scannedCount, 9);
  assert.equal(result.totalExamined, 9);
  assert.equal(result.validRecordCount, 8);
  assert.equal(result.malformedRecordCount, 1);
  assert.equal(result.pagesScanned, 2);
  assert.equal(result.scanLimits.maxRecordsPerScan, 50);

  assert.equal(result.statusCounts.pending, 2);
  assert.equal(result.statusCounts.approved, 2);
  assert.equal(result.statusCounts.in_progress, 1);
  assert.equal(result.statusCounts.fulfilled, 1);
  assert.equal(result.statusCounts.rejected, 1);
  assert.equal(result.statusCounts.unknown, 1);
  assert.equal(result.statusCounts.delayed, 0);
  assert.equal(result.statusCounts.cancelled, 0);

  assert.equal(result.riskCounts.high, 2);
  assert.equal(result.riskCounts.medium, 2);
  assert.equal(result.riskCounts.low, 1);
  assert.equal(result.riskCounts.critical, 1);
  assert.equal(result.riskCounts.unassessed, 2);

  assert.equal(result.overdueCount, 1);
  assert.equal(result.dueWithin7DaysCount, 2);
  assert.equal(result.jiraLinkedCount, 4);
  assert.equal(result.jiraUnlinkedCount, 4);
  assert.equal(result.blockedJiraCount, 2);
  assert.equal(result.staleEvidenceCount, 1);
  assert.equal(result.missingEvidenceCount, 1);
  assert.equal(result.missingCriticalInfoCount, 3);
  assert.deepEqual(result.missingCriticalInfoBreakdown, {
    missingDueDate: 1,
    missingAcceptanceCriteria: 2,
    missingJiraLink: 1,
    missingEvidenceLastChecked: 1,
  });

  assert.equal(result.counts.totalExamined, 9);
  assert.deepEqual(result.counts.status, result.statusCounts);
  assert.deepEqual(result.counts.risk, result.riskCounts);
  assert.equal(result.counts.jiraLinked, 4);
  assert.equal(result.counts.blockedJira, 2);
  assert.match(result.limitations[0], /Complete scan/i);
  assert.equal(handle.stats.setCalls, 0);
  assert.equal(handle.stats.deleteCalls, 0);
  assert.ok(measureSerializedBytes(result) < ROVO_RESPONSE_BUDGET_BYTES);
});

test('portfolio summary explicitly reports a bounded scan as partial and never claims completeness', async () => {
  const records = Array.from({ length: 12 }, (_, index) =>
    baseRecord(`portfolio-${index}`, {
      status: index % 2 === 0 ? 'pending' : 'in_progress',
      riskLevel: index % 3 === 0 ? 'high' : 'low',
    })
  );
  const handle = createStore(records);
  const result = await summarizePortfolioRisk(
    { pageSize: 2, maxPages: 2 },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );

  assert.equal(result.complete, false);
  assert.equal(result.partial, true);
  assert.equal(result.scanStatus, 'partial');
  assert.equal(result.scannedCount, 4);
  assert.equal(result.totalExamined, 4);
  assert.equal(result.validRecordCount, 4);
  assert.equal(result.pagesScanned, 2);
  assert.equal(result.scanLimits.pageSize, 2);
  assert.equal(result.scanLimits.maxPages, 2);
  assert.equal(result.scanLimits.maxRecordsPerScan, 4);
  assert.equal(result.statusCounts.pending, 2);
  assert.equal(result.statusCounts.in_progress, 2);
  assert.equal(result.riskCounts.high, 2);
  assert.equal(result.riskCounts.low, 2);
  assert.match(result.limitations[0], /Partial scan/i);
  assert.equal(Object.hasOwn(result, 'nextCursor'), false);
  assert.equal(handle.stats.requests.length, 2);
  assert.equal(handle.stats.setCalls, 0);
  assert.equal(handle.stats.deleteCalls, 0);

  const clamped = await summarizePortfolioRisk(
    { pageSize: 500, maxPages: 500 },
    ADMIN_CONTEXT,
    adminDependencies(handle.store)
  );
  assert.equal(clamped.scanLimits.pageSize, 100);
  assert.equal(clamped.scanLimits.maxPages, 10);
  assert.equal(clamped.complete, true);
});

test('all five capabilities are strictly read-only and never call write or embedding-generation helpers', async () => {
  const query = withEmbedding(
    baseRecord('read-only-query', { status: 'in_progress' }),
    unitVector(0)
  );
  const historical = historyMatchRecord('read-only-history', unitVector(0));
  const handle = createStore([query, historical]);
  const dependencies = adminDependencies(handle.store);

  await listCommitments({}, ADMIN_CONTEXT, dependencies);
  await investigateCommitment(
    { commitmentId: 'read-only-query' },
    ADMIN_CONTEXT,
    dependencies
  );
  await explainRisk(
    { commitmentId: 'read-only-query' },
    ADMIN_CONTEXT,
    dependencies
  );
  await findSimilarCommitments(
    { commitmentId: 'read-only-query' },
    ADMIN_CONTEXT,
    dependencies
  );
  await summarizePortfolioRisk({}, ADMIN_CONTEXT, dependencies);

  assert.equal(handle.stats.setCalls, 0, 'no set() call is permitted');
  assert.equal(handle.stats.deleteCalls, 0, 'no delete() call is permitted');
  assert.equal(handle.stats.accessedProperties.has('set'), false);
  assert.equal(handle.stats.accessedProperties.has('delete'), false);
  for (const property of handle.stats.accessedProperties) {
    assert.ok(
      ['query', 'get', 'then', 'constructor'].includes(property),
      `unexpected store property accessed: ${property}`
    );
  }

  // Guard the source contract as well: these write/refresh paths must never be
  // imported or invoked by the read-only capability module.
  const source = fs.readFileSync(
    new URL('./rovoCapabilities.js', import.meta.url),
    'utf8'
  );
  for (const forbiddenCall of [
    /ensureEmbedding\s*\(/,
    /createEmbeddingRecord\s*\(/,
    /generateEmbedding\s*\(/,
    /backfillCommitmentEmbeddings\s*\(/,
    /commitmentStore\.set\s*\(/,
    /commitmentStore\.delete\s*\(/,
    /requestJira\s*\(/,
    /asUser\s*\(/,
  ]) {
    assert.equal(
      forbiddenCall.test(source),
      false,
      `rovoCapabilities.js must not contain ${forbiddenCall}`
    );
  }
});

test('invalid payload shapes and oversized input identifiers fail with explicit errors', async () => {
  const handle = createStore([baseRecord('payload-check')]);
  const dependencies = adminDependencies(handle.store);

  await expectRovoError(
    listCommitments([], ADMIN_CONTEXT, dependencies),
    'invalid_input'
  );
  await expectRovoError(
    listCommitments(
      { cursor: 'c'.repeat(5001) },
      ADMIN_CONTEXT,
      dependencies
    ),
    'invalid_input'
  );
  await expectRovoError(
    listCommitments(
      { pageSize: 1.5 },
      ADMIN_CONTEXT,
      dependencies
    ),
    'invalid_input'
  );
  await expectRovoError(
    investigateCommitment(
      { commitmentId: 'i'.repeat(501) },
      ADMIN_CONTEXT,
      dependencies
    ),
    'invalid_input'
  );
  await expectRovoError(
    findSimilarCommitments(
      { commitmentId: 'payload-check', limit: 'many' },
      ADMIN_CONTEXT,
      dependencies
    ),
    'invalid_input'
  );
  await expectRovoError(
    summarizePortfolioRisk(
      { pageSize: 'large' },
      ADMIN_CONTEXT,
      dependencies
    ),
    'invalid_input'
  );
});

test('createRovoCapabilityHandlers returns native two-argument handlers and keeps authorization fail-closed', async () => {
  const handle = createStore([baseRecord('bound-1')]);
  const handlers = createRovoCapabilityHandlers(
    adminDependencies(handle.store)
  );
  assert.deepEqual(Object.keys(handlers).sort(), [
    'explainRisk',
    'findSimilarCommitments',
    'investigateCommitment',
    'listCommitments',
    'summarizePortfolioRisk',
  ]);

  for (const [name, handler] of Object.entries(handlers)) {
    assert.equal(typeof handler, 'function', `${name} must be a function`);
    assert.equal(handler.length, 2, `${name} must accept (payload, context)`);
  }

  const listed = await handlers.listCommitments({}, ADMIN_CONTEXT);
  assert.equal(listed.count, 1);
  const investigated = await handlers.investigateCommitment(
    { commitmentId: 'bound-1' },
    ADMIN_CONTEXT
  );
  assert.equal(investigated.commitment.id, 'bound-1');
  const explained = await handlers.explainRisk(
    { commitmentId: 'bound-1' },
    ADMIN_CONTEXT
  );
  assert.equal(explained.commitment.id, 'bound-1');
  const similar = await handlers.findSimilarCommitments(
    { commitmentId: 'bound-1' },
    ADMIN_CONTEXT
  );
  assert.equal(similar.available, false);
  const summary = await handlers.summarizePortfolioRisk({}, ADMIN_CONTEXT);
  assert.equal(summary.scannedCount, 1);

  await expectRovoError(
    handlers.listCommitments({}, {}),
    'authentication_required'
  );
  assert.equal(handle.stats.setCalls, 0);
  assert.equal(handle.stats.deleteCalls, 0);
});

test('storage read failures and invalid storage responses fail explicitly without writes', async () => {
  await expectRovoError(
    listCommitments(
      {},
      ADMIN_CONTEXT,
      {
        commitmentStore: {
          query() {
            return {
              index() {
                return this;
              },
              sort() {
                return this;
              },
              limit() {
                return this;
              },
              async getMany() {
                const error = new Error('storage offline');
                error.code = 'unavailable';
                throw error;
              },
            };
          },
          async get() {
            return null;
          },
        },
        checkGlobalAdmin: async () => true,
        now: () => new Date(NOW),
      }
    ),
    'storage_error'
  );

  for (const invalidPage of [
    null,
    { results: 'not-an-array' },
    { results: [], nextCursor: 123 },
    { results: [], nextCursor: '   ' },
  ]) {
    await expectRovoError(
      listCommitments(
        {},
        ADMIN_CONTEXT,
        {
          commitmentStore: {
            query() {
              return {
                index() {
                  return this;
                },
                sort() {
                  return this;
                },
                limit() {
                  return this;
                },
                async getMany() {
                  return invalidPage;
                },
              };
            },
            async get() {
              return null;
            },
          },
          checkGlobalAdmin: async () => true,
          now: () => new Date(NOW),
        }
      ),
      'invalid_storage_response'
    );
  }

  await expectRovoError(
    investigateCommitment(
      { commitmentId: 'read-failure' },
      ADMIN_CONTEXT,
      {
        commitmentStore: {
          query() {
            return this;
          },
          async get() {
            throw new Error('storage offline');
          },
        },
        checkGlobalAdmin: async () => true,
        now: () => new Date(NOW),
      }
    ),
    'storage_error'
  );
});
