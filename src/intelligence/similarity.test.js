import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  EMBEDDING_DIMENSION,
  EMBEDDING_VERSION,
  MODEL_ID,
  MODEL_REVISION,
  fingerprintText,
  prepareCommitmentText,
} from './embeddings.js';
import { rankHistoricalCommitments, cosineSimilarity } from './similarity.js';

function unit(index = 0) {
  const vector = Array(EMBEDDING_DIMENSION).fill(0);
  vector[index] = 1;
  return vector;
}

function record(id, vector = unit(1), overrides = {}) {
  const base = {
    id,
    title: `ERP integration ${id}`,
    description: 'Integrate warehouse inventory with the ERP platform.',
    category: 'integration',
    status: 'fulfilled',
    dueDate: '2026-11-01',
    riskLevel: 'high',
    riskAssessment: { score: 62, level: 'high' },
    closure: {
      outcome: 'fulfilled',
      actualCompletionDate: '2026-11-10',
      originalPromisedDueDate: '2026-11-01',
      delayDurationDays: 9,
      lessonsLearned: 'Provision test access before the kickoff.',
      closedAt: '2026-11-10T12:00:00.000Z',
    },
    ...overrides,
  };
  const fingerprint = fingerprintText(prepareCommitmentText(base));
  return {
    ...base,
    semanticEmbedding: {
      commitmentId: id,
      vector,
      dimension: EMBEDDING_DIMENSION,
      modelIdentifier: MODEL_ID,
      modelRevision: MODEL_REVISION,
      embeddingVersion: EMBEDDING_VERSION,
      sourceTextFingerprint: fingerprint,
      generatedAt: '2026-11-01T00:00:00.000Z',
    },
  };
}

function pagedStore(records) {
  return {
    query() {
      const state = { offset: 0, size: 100 };
      const query = {
        index() { return query; },
        sort() { return query; },
        limit(size) { state.size = size; return query; },
        cursor(value) { state.offset = Number(value); return query; },
        async getMany() {
          const results = records.slice(state.offset, state.offset + state.size)
            .map(data => ({ value: { data } }));
          const next = state.offset + results.length;
          return { results, nextCursor: next < records.length ? String(next) : null };
        },
      };
      return query;
    },
  };
}

test('cosine similarity handles identical, orthogonal, and invalid vectors', () => {
  assert.equal(cosineSimilarity(unit(0), unit(0)), 1);
  assert.equal(cosineSimilarity(unit(0), unit(1)), 0);
  assert.throws(() => cosineSimilarity(Array(384).fill(0), unit(0)), /zero vector/i);
  assert.throws(() => cosineSimilarity([Number.NaN], [1]), /finite numbers/i);
});

test('ranking excludes the current record and returns source-grounded explanations', async () => {
  const query = record('new', unit(0), { status: 'in_progress', closure: null });
  const similar = record('old', unit(0));
  const result = await rankHistoricalCommitments({
    commitmentStore: pagedStore([query, similar]),
    queryCommitment: query,
    queryEmbedding: query.semanticEmbedding,
  });
  assert.equal(result.matches.length, 1);
  assert.equal(result.matches[0].commitment.id, 'old');
  assert.equal(result.matches[0].similarity, 1);
  assert.equal(result.matches[0].explanation.categoryOverlap, true);
  assert.ok(result.matches[0].explanation.sharedTerms.includes('inventory'));
  assert.equal(result.matches[0].commitment.closure.delayDurationDays, 9);
});

test('pagination scans beyond the first 100 and the strongest late-page match ranks first', async () => {
  const query = record('new', unit(0), { status: 'in_progress', closure: null });
  const records = Array.from({ length: 108 }, (_, index) => record(`old-${index}`, unit(1)));
  records[107] = record('last-page-best', unit(0));
  const result = await rankHistoricalCommitments({
    commitmentStore: pagedStore(records),
    queryCommitment: query,
    queryEmbedding: query.semanticEmbedding,
  });
  assert.equal(result.scannedPages, 2);
  assert.equal(result.eligibleHistoryCount, 108);
  assert.equal(result.matches[0].commitment.id, 'last-page-best');
  assert.equal(result.matches.length, 5);
});

test('duplicates, incomplete closures, and outdated model versions are filtered', async () => {
  const query = record('new', unit(0), { status: 'in_progress', closure: null });
  const invalid = record('bad-closure', unit(0), { closure: { outcome: 'fulfilled' } });
  const stale = record('old-model', unit(0));
  stale.semanticEmbedding.modelRevision = 'old-revision';
  const result = await rankHistoricalCommitments({
    commitmentStore: pagedStore([query, record('good', unit(0)), record('good', unit(0)), invalid, stale]),
    queryCommitment: query,
    queryEmbedding: query.semanticEmbedding,
  });
  assert.deepEqual(result.matches.map(match => match.commitment.id), ['good']);
  assert.equal(result.missingEmbeddingCount, 1);
});

test('empty history returns an empty ranked result', async () => {
  const query = record('new', unit(0), { status: 'in_progress', closure: null });
  const result = await rankHistoricalCommitments({
    commitmentStore: pagedStore([]),
    queryCommitment: query,
    queryEmbedding: query.semanticEmbedding,
  });
  assert.deepEqual(result.matches, []);
  assert.equal(result.scannedPages, 1);
});
