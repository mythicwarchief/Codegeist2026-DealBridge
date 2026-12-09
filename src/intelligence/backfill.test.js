import { test } from 'node:test';
import assert from 'node:assert/strict';
import { backfillCommitmentEmbeddings } from './backfill.js';
import {
  EMBEDDING_DIMENSION,
  EMBEDDING_VERSION,
  MODEL_ID,
  MODEL_REVISION,
  fingerprintText,
  prepareCommitmentText,
  ensureEmbedding,
} from './embeddings.js';

function createRecord(id, description = 'Implement ERP inventory integration') {
  return { id, title: `Commitment ${id}`, description, category: 'integration' };
}

function makeVector(record) {
  return {
    commitmentId: record.id,
    vector: [1, ...Array(EMBEDDING_DIMENSION - 1).fill(0)],
    dimension: EMBEDDING_DIMENSION,
    modelIdentifier: MODEL_ID,
    modelRevision: MODEL_REVISION,
    embeddingVersion: EMBEDDING_VERSION,
    sourceTextFingerprint: fingerprintText(prepareCommitmentText(record)),
    generatedAt: '2026-12-01T00:00:00.000Z',
  };
}

function createStore(records) {
  const values = new Map(records.map((record, index) => [record.id, {
    data: record,
    createdAt: new Date(2026, 0, index + 1).toISOString(),
    updatedAt: new Date(2026, 0, index + 1).toISOString(),
  }]));
  return {
    values,
    get: async id => values.get(id),
    set: async (id, value) => values.set(id, value),
    query() {
      const state = { offset: 0, size: 5 };
      const query = {
        index() { return query; },
        sort() { return query; },
        limit(size) { state.size = size; return query; },
        cursor(value) { state.offset = Number(value); return query; },
        async getMany() {
          const page = [...values.values()].sort((a, b) => a.createdAt.localeCompare(b.createdAt))
            .slice(state.offset, state.offset + state.size);
          const next = state.offset + page.length;
          return { results: page.map(value => ({ value })), nextCursor: next < values.size ? String(next) : null };
        },
      };
      return query;
    },
  };
}

test('valid same-text embedding is reused and source changes trigger regeneration', async () => {
  const initial = createRecord('one');
  const current = makeVector(initial);
  let calls = 0;
  const generate = async record => { calls += 1; return makeVector(record); };
  assert.equal((await ensureEmbedding({ ...initial, semanticEmbedding: current }, current, generate)).status, 'current');
  assert.equal(calls, 0);
  const changed = { ...initial, description: 'Add stock synchronization to the ERP platform.' };
  const refreshed = await ensureEmbedding({ ...changed, semanticEmbedding: current }, current, generate);
  assert.equal(refreshed.status, 'ready');
  assert.equal(calls, 1);
  assert.notEqual(refreshed.record.semanticEmbedding.sourceTextFingerprint, current.sourceTextFingerprint);
});

test('model failure leaves source data unchanged and marks the vector retryable', async () => {
  const source = createRecord('failed');
  const failure = await ensureEmbedding(source, null, async () => { throw new Error('model unavailable'); });
  assert.equal(failure.status, 'pending');
  assert.equal(failure.record.title, source.title);
  assert.equal(failure.record.semanticEmbedding, null);
  assert.match(failure.error, /model unavailable/);
});

test('backfill processes cursor pages of five and persists each generated vector', async () => {
  const store = createStore(Array.from({ length: 12 }, (_, index) => createRecord(`r-${index}`)));
  let calls = 0;
  const embed = async record => {
    calls += 1;
    return { status: 'ready', record: { ...record, semanticEmbedding: makeVector(record) } };
  };
  const first = await backfillCommitmentEmbeddings({ commitmentStore: store, ascendingSort: 'ASC', embed });
  assert.equal(first.scanned, 5);
  assert.equal(first.embedded, 5);
  assert.equal(first.nextCursor, '5');
  const second = await backfillCommitmentEmbeddings({ commitmentStore: store, cursor: first.nextCursor, ascendingSort: 'ASC', embed });
  assert.equal(second.scanned, 5);
  assert.equal(second.nextCursor, '10');
  const last = await backfillCommitmentEmbeddings({ commitmentStore: store, cursor: second.nextCursor, ascendingSort: 'ASC', embed });
  assert.equal(last.scanned, 2);
  assert.equal(last.nextCursor, null);
  assert.equal(calls, 12);
});

test('backfill skips valid vectors and supports retrying failed IDs', async () => {
  const current = createRecord('current');
  current.semanticEmbedding = makeVector(current);
  const failed = createRecord('failed');
  const store = createStore([current, failed]);
  let calls = 0;
  const embed = async record => {
    calls += 1;
    if (calls === 1) return { status: 'current', record };
    if (calls === 2) return { status: 'pending', error: 'temporary model error', record };
    return { status: 'ready', record: { ...record, semanticEmbedding: makeVector(record) } };
  };
  const first = await backfillCommitmentEmbeddings({ commitmentStore: store, ascendingSort: 'ASC', embed });
  assert.equal(first.alreadyCurrent, 1);
  assert.equal(first.failed[0].id, 'failed');
  const retry = await backfillCommitmentEmbeddings({ commitmentStore: store, retryIds: ['failed'], ascendingSort: 'ASC', embed });
  assert.equal(retry.embedded, 1);
  assert.ok(store.values.get('failed').data.semanticEmbedding);
});

test('backfill rejects oversized batches and invalid cursors', async () => {
  const store = createStore([]);
  await assert.rejects(backfillCommitmentEmbeddings({ commitmentStore: store, batchSize: 6, ascendingSort: 'ASC' }), /between one and five/i);
  await assert.rejects(backfillCommitmentEmbeddings({ commitmentStore: store, cursor: {}, ascendingSort: 'ASC' }), /invalid.*cursor/i);
});
