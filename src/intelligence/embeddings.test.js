import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  createEmbeddingRecord,
  EMBEDDING_DIMENSION,
  EMBEDDING_VERSION,
  fingerprintText,
  generateEmbedding,
  isCompatibleEmbedding,
  MODEL_ID,
  MODEL_REVISION,
  prepareCommitmentText,
} from './embeddings.js';
import { cosineSimilarity } from './similarity.js';

test('packaged all-MiniLM model returns deterministic normalized 384-dimensional embeddings', async () => {
  const text = 'Integrate the customer inventory platform with our ERP system within thirty days.';
  const first = await generateEmbedding(text);
  const second = await generateEmbedding(text);
  assert.equal(first.length, 384);
  assert.ok(first.every(Number.isFinite));
  assert.ok(Math.abs(Math.sqrt(first.reduce((sum, value) => sum + value * value, 0)) - 1) < 0.001);
  assert.deepEqual(first, second);
});

test('model distinguishes an analogous integration from an unrelated commitment', async () => {
  const baseline = await generateEmbedding('Connect a customer warehouse inventory platform to the enterprise ERP.');
  const analogous = await generateEmbedding('Integrate the client stock management system with its enterprise resource planning platform.');
  const unrelated = await generateEmbedding('Provide an employee wellness workshop and publish a monthly newsletter.');
  assert.ok(cosineSimilarity(baseline, analogous) > cosineSimilarity(baseline, unrelated));
});

test('prepared text includes semantic fields and excludes mutable and personal fields', () => {
  const prepared = prepareCommitmentText({
    id: 'id-1',
    title: 'Connect ERP',
    description: 'Synchronize stock levels.',
    category: 'integration',
    acceptanceCriteria: 'Stock updates are visible in the ERP.',
    additionalObligations: ['Provide an audit report.'],
    customer: 'Customer Private Name',
    owner: 'Employee Private Name',
    status: 'in_progress',
    dueDate: '2026-12-31',
    updatedAt: '2026-12-10T00:00:00.000Z',
  });
  assert.match(prepared, /Connect ERP/);
  assert.match(prepared, /audit report/);
  assert.doesNotMatch(prepared, /Customer Private Name|Employee Private Name|in_progress|2026-12-31/);
  assert.throws(() => prepareCommitmentText({ title: ' ' }), /no semantic text/i);
});

test('embedding metadata is tied to the model, revision, source fingerprint and version', async () => {
  const commitment = {
    id: 'metadata-test',
    title: 'Connect ERP inventory',
    description: 'Synchronize warehouse quantities.',
    category: 'integration',
  };
  const embedding = await createEmbeddingRecord(commitment, '2026-12-10T00:00:00.000Z');
  assert.equal(embedding.commitmentId, commitment.id);
  assert.equal(embedding.dimension, EMBEDDING_DIMENSION);
  assert.equal(embedding.modelIdentifier, MODEL_ID);
  assert.equal(embedding.modelRevision, MODEL_REVISION);
  assert.equal(embedding.embeddingVersion, EMBEDDING_VERSION);
  assert.equal(embedding.sourceTextFingerprint, fingerprintText(prepareCommitmentText(commitment)));
  assert.equal(embedding.generatedAt, '2026-12-10T00:00:00.000Z');
  assert.equal(isCompatibleEmbedding(embedding), true);
  assert.equal(isCompatibleEmbedding({ ...embedding, modelRevision: 'wrong' }), false);
  assert.equal(isCompatibleEmbedding({ ...embedding, vector: [Number.POSITIVE_INFINITY] }), false);
});
