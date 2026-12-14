import { test } from 'node:test';
import assert from 'node:assert/strict';
import { closureEventKey, validateClosure } from './history.js';
import {
  ADVISORY_MIN_POSITIVES,
  ADVISORY_MIN_LABELLED_ROWS,
  DATASET_SCHEMA_VERSION,
  EXCLUSION_REASONS,
  addCounters,
  anonymizeRecordId,
  applyEvaluationToCounters,
  authorizeTrainingExport,
  buildExportRecord,
  buildFeatures,
  buildReadinessReport,
  collectTrainingPage,
  createEmptyCounters,
  evaluateCommitmentForTraining,
  lateDeliveryPrevalence,
  normalizeGeneratedAt,
} from './trainingData.js';

/*
 * P4.0 tests: read-only training-data extraction.
 *
 * All fixtures are built with the real `validateClosure` so the closure shapes
 * exercised here are the ones the app actually stores. Nothing is persisted:
 * every fake store throws on any write method.
 */

function commitment(id, overrides = {}) {
  return {
    id,
    title: 'Deliver SSO integration',
    description: 'Connect the customer identity provider to the product tenant.',
    acceptanceCriteria: 'All pilot users can sign in through their identity provider.',
    additionalObligations: ['Provide an operations runbook'],
    customer: 'Acme Corporation',
    dealName: 'Acme expansion',
    category: 'integration',
    owner: 'Jane Doe',
    dueDate: '2026-03-01',
    status: 'pending',
    riskLevel: 'unassessed',
    riskAssessment: { score: 51, level: 'high' },
    riskAssessmentHistory: [{ score: 51, level: 'high' }],
    semanticEmbedding: {
      modelId: 'Xenova/all-MiniLM-L6-v2',
      modelRevision: 'rev',
      values: [0.1, 0.2, 0.3],
      dimension: 384,
    },
    createdAt: '2026-02-01T09:00:00.000Z',
    updatedAt: '2026-02-01T09:00:00.000Z',
    closure: null,
    ...overrides,
  };
}

/** A realistic closure produced by the production validator. */
function closureOf(record, payload, closedAt = '2026-03-06T10:00:00.000Z') {
  return validateClosure(record, payload, closedAt);
}

/** Build the audit entity value exactly as `closeCommitment` stores it. */
function closureEvent(id, closure) {
  return {
    data: {
      id: closureEventKey(id),
      type: 'commitment_closed',
      commitmentId: id,
      createdAt: closure.closedAt,
      closure,
    },
    commitmentId: id,
    createdAt: closure.closedAt,
  };
}

function readOnlyError(method) {
  return () => {
    throw new Error(`P4.0 export must not call ${method}.`);
  };
}

/** Paged fake of the Forge commitment entity query API. */
function commitmentStore(records) {
  return {
    query() {
      const state = { offset: 0, size: 20 };
      const query = {
        index() { return query; },
        sort() { return query; },
        limit(size) { state.size = size; return query; },
        cursor(value) { state.offset = Number(value); return query; },
        async getMany() {
          const results = records
            .slice(state.offset, state.offset + state.size)
            .map(data => ({ value: { data } }));
          const next = state.offset + results.length;
          return {
            results,
            nextCursor: next < records.length ? String(next) : null,
          };
        },
      };
      return query;
    },
    get() { throw new Error('P4.0 export must not read commitments by key.'); },
    set: readOnlyError('commitment set'),
    delete: readOnlyError('commitment delete'),
  };
}

/** Fake of the audit-event entity, keyed like the production closure event. */
function auditStore(entries = []) {
  const map = new Map();
  for (const [id, closure] of entries) {
    map.set(closureEventKey(id), closureEvent(id, closure));
  }
  return {
    async get(key) { return map.get(key); },
    set: readOnlyError('audit set'),
    delete: readOnlyError('audit delete'),
    query: readOnlyError('audit query'),
  };
}

function countersFor(pairs) {
  const counters = createEmptyCounters();
  for (const [record, event] of pairs) {
    applyEvaluationToCounters(
      counters,
      evaluateCommitmentForTraining({ record, closureEvent: event })
    );
  }
  return counters;
}

function assertCounterIdentities(counters) {
  assert.equal(
    counters.totalCommitmentsScanned,
    counters.totalClosedCommitments +
      counters.finalStatusWithoutAuditEvent +
      counters.unclosedRecordsScanned +
      counters.invalidRecordsSkipped,
    'every scanned record must fall into exactly one population'
  );
  assert.equal(
    counters.totalClosedCommitments,
    counters.eligibleForBinaryClassification +
      counters.cancelledExcluded +
      counters.partiallyFulfilledExcluded +
      counters.otherOutcomesExcluded +
      counters.excludedIncompleteOrInvalid,
    'every closed record must fall into exactly one closed bucket'
  );
  assert.equal(
    counters.eligibleForBinaryClassification,
    counters.labelledLate + counters.labelledOnTime,
    'every eligible record must carry exactly one label'
  );
}

test('a fulfilled commitment that finished late is labelled late', () => {
  const record = commitment('late-fulfilled', { status: 'fulfilled' });
  const closure = closureOf(record, {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-05',
  });
  assert.equal(closure.delayDurationDays, 4);

  const evaluation = evaluateCommitmentForTraining({
    record,
    closureEvent: closureEvent(record.id, closure),
  });

  assert.equal(evaluation.eligible, true);
  assert.equal(evaluation.label, true, 'fulfilled but 4 days late is a positive');
  assert.equal(evaluation.delayDurationDays, 4);
});

test('an on-time fulfilled commitment and a delayed commitment get the right labels', () => {
  const onTime = commitment('on-time', { status: 'fulfilled' });
  const onTimeClosure = closureOf(onTime, {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-01',
  });
  const onTimeEvaluation = evaluateCommitmentForTraining({
    record: onTime,
    closureEvent: closureEvent(onTime.id, onTimeClosure),
  });
  assert.equal(onTimeEvaluation.eligible, true);
  assert.equal(onTimeEvaluation.label, false);
  assert.equal(onTimeEvaluation.delayDurationDays, 0);

  const delayed = commitment('delayed', { status: 'delayed' });
  const delayedClosure = closureOf(delayed, {
    outcome: 'delayed',
    actualCompletionDate: '2026-03-10',
    delayReason: 'Awaiting customer network access.',
  });
  const delayedEvaluation = evaluateCommitmentForTraining({
    record: delayed,
    closureEvent: closureEvent(delayed.id, delayedClosure),
  });
  assert.equal(delayedEvaluation.eligible, true);
  assert.equal(delayedEvaluation.label, true);
});

test('cancelled and partially fulfilled closures are excluded from the binary population', () => {
  const cancelled = commitment('cancelled', { status: 'cancelled' });
  const cancelledClosure = closureOf(cancelled, {
    outcome: 'cancelled',
    cancellationReason: 'Customer withdrew the programme.',
  });
  const cancelledEvaluation = evaluateCommitmentForTraining({
    record: cancelled,
    closureEvent: closureEvent(cancelled.id, cancelledClosure),
  });
  assert.equal(cancelledEvaluation.eligible, false);
  assert.equal(cancelledEvaluation.reason, EXCLUSION_REASONS.CANCELLED);

  const partial = commitment('partial', { status: 'partially_fulfilled' });
  const partialClosure = closureOf(partial, {
    outcome: 'partially_fulfilled',
    actualCompletionDate: '2026-03-09',
    incompleteWorkExplanation: 'Reporting export is still outstanding.',
  });
  const partialEvaluation = evaluateCommitmentForTraining({
    record: partial,
    closureEvent: closureEvent(partial.id, partialClosure),
  });
  assert.equal(partialEvaluation.eligible, false);
  assert.equal(partialEvaluation.reason, EXCLUSION_REASONS.PARTIALLY_FULFILLED);

  const counters = countersFor([
    [cancelled, closureEvent(cancelled.id, cancelledClosure)],
    [partial, closureEvent(partial.id, partialClosure)],
  ]);
  assert.equal(counters.cancelledExcluded, 1);
  assert.equal(counters.partiallyFulfilledExcluded, 1);
  assert.equal(counters.eligibleForBinaryClassification, 0);
  assertCounterIdentities(counters);
});

test('incomplete closure payloads are excluded and counted', () => {
  const record = commitment('delayed-without-reason', { status: 'delayed' });
  // A legacy/tampered closure: delayed without the mandatory delay reason.
  const closure = {
    outcome: 'delayed',
    actualCompletionDate: '2026-03-10',
    delayDurationDays: 9,
    delayReason: null,
    originalPromisedDueDate: '2026-03-01',
    closedAt: '2026-03-10T10:00:00.000Z',
  };

  const evaluation = evaluateCommitmentForTraining({
    record,
    closureEvent: closureEvent(record.id, closure),
  });
  assert.equal(evaluation.eligible, false);
  assert.equal(evaluation.reason, EXCLUSION_REASONS.INCOMPLETE_CLOSURE);

  const counters = countersFor([[record, closureEvent(record.id, closure)]]);
  assert.equal(counters.completeClosures, 0);
  assert.equal(counters.excludedIncompleteOrInvalid, 1);
  assertCounterIdentities(counters);
});

test('missing promised due dates and missing actual completion dates are counted separately', () => {
  // A commitment closed while no due date had been recorded: validateClosure
  // stores `originalPromisedDueDate: null` and `delayDurationDays: null`.
  const noPromise = commitment('no-promise', { dueDate: '', status: 'fulfilled' });
  const noPromiseClosure = closureOf(noPromise, {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-05',
  });
  assert.equal(noPromiseClosure.originalPromisedDueDate, null);
  assert.equal(noPromiseClosure.delayDurationDays, null);

  const noPromiseEvaluation = evaluateCommitmentForTraining({
    record: noPromise,
    closureEvent: closureEvent(noPromise.id, noPromiseClosure),
  });
  assert.equal(noPromiseEvaluation.reason, EXCLUSION_REASONS.MISSING_PROMISED_DUE_DATE);

  // A malformed legacy closure with no actual completion date.
  const noActual = commitment('no-actual', { status: 'fulfilled' });
  const noActualClosure = {
    outcome: 'fulfilled',
    actualCompletionDate: null,
    delayDurationDays: null,
    originalPromisedDueDate: '2026-03-01',
    closedAt: '2026-03-06T10:00:00.000Z',
  };
  const noActualEvaluation = evaluateCommitmentForTraining({
    record: noActual,
    closureEvent: closureEvent(noActual.id, noActualClosure),
  });
  assert.equal(
    noActualEvaluation.reason,
    EXCLUSION_REASONS.MISSING_ACTUAL_COMPLETION_DATE
  );

  const counters = countersFor([
    [noPromise, closureEvent(noPromise.id, noPromiseClosure)],
    [noActual, closureEvent(noActual.id, noActualClosure)],
  ]);
  assert.equal(counters.missingPromisedDueDate, 1);
  assert.equal(counters.invalidOrMissingActualCompletionDate, 1);
  assert.equal(counters.excludedIncompleteOrInvalid, 2);
  assertCounterIdentities(counters);
});

test('a stored delay duration that disagrees with the dates is rejected, not mislabelled', () => {
  const record = commitment('tampered-delay', { status: 'fulfilled' });
  // Four days late by the dates, but the stored duration claims zero.
  const closure = {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-05',
    delayDurationDays: 0,
    originalPromisedDueDate: '2026-03-01',
    closedAt: '2026-03-05T10:00:00.000Z',
  };

  const evaluation = evaluateCommitmentForTraining({
    record,
    closureEvent: closureEvent(record.id, closure),
  });
  assert.equal(evaluation.eligible, false);
  assert.equal(evaluation.label, null);
  assert.equal(evaluation.reason, EXCLUSION_REASONS.INCONSISTENT_DELAY);

  const counters = countersFor([[record, closureEvent(record.id, closure)]]);
  assert.equal(counters.inconsistentDelayDuration, 1);
  assertCounterIdentities(counters);
});

test('records without an authoritative audit event and unclosed records are not labelled', () => {
  const legacy = commitment('legacy-final-status', { status: 'fulfilled' });
  const open = commitment('still-open', { status: 'in_progress' });

  const legacyEvaluation = evaluateCommitmentForTraining({
    record: legacy,
    closureEvent: null,
  });
  assert.equal(legacyEvaluation.closed, false);
  assert.equal(
    legacyEvaluation.reason,
    EXCLUSION_REASONS.FINAL_STATUS_WITHOUT_AUDIT_EVENT
  );

  const openEvaluation = evaluateCommitmentForTraining({
    record: open,
    closureEvent: null,
  });
  assert.equal(openEvaluation.reason, EXCLUSION_REASONS.NOT_CLOSED);

  const counters = countersFor([[legacy, null], [open, null]]);
  assert.equal(counters.finalStatusWithoutAuditEvent, 1);
  assert.equal(counters.unclosedRecordsScanned, 1);
  assert.equal(counters.totalClosedCommitments, 0);
  assertCounterIdentities(counters);
});

test('records with a missing id or a missing creation date are excluded', () => {
  const brokenId = evaluateCommitmentForTraining({ record: { id: '   ' }, closureEvent: null });
  assert.equal(brokenId.reason, EXCLUSION_REASONS.MISSING_RECORD_ID);

  const record = commitment('no-created-at', {
    status: 'fulfilled',
    createdAt: undefined,
  });
  const closure = closureOf(commitment('no-created-at'), {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-02',
  });
  const evaluation = evaluateCommitmentForTraining({
    record,
    closureEvent: closureEvent(record.id, closure),
  });
  assert.equal(evaluation.reason, EXCLUSION_REASONS.MISSING_CREATION_DATE);

  const counters = countersFor([
    [{ id: '   ' }, null],
    [record, closureEvent(record.id, closure)],
  ]);
  assert.equal(counters.invalidRecordsSkipped, 1);
  assert.equal(counters.missingCreationDate, 1);
  assertCounterIdentities(counters);
});

test('pagination returns distinct pages and the caller can accumulate a complete census', async () => {
  const records = Array.from({ length: 120 }, (_, index) =>
    commitment(`commitment-${index}`, { status: 'fulfilled' })
  );
  const events = records.map((record, index) => [
    record.id,
    closureOf(record, {
      outcome: 'fulfilled',
      actualCompletionDate: index % 2 === 0 ? '2026-03-01' : '2026-03-03',
    }),
  ]);

  const store = commitmentStore(records);
  const audit = auditStore(events);

  let cursor = null;
  let pages = 0;
  let counters = createEmptyCounters();
  const ids = [];

  while (pages < 10) {
    const page = await collectTrainingPage({
      commitmentStore: store,
      auditEventStore: audit,
      cursor,
      pageSize: 50,
      sortDirection: 'ASC',
    });
    assert.equal(page.counters.totalCommitmentsScanned, pages === 2 ? 20 : 50);

    counters = addCounters(counters, page.counters);
    for (const row of page.records) ids.push(row.recordId);

    pages += 1;
    cursor = page.nextCursor;
    if (!cursor) break;
  }

  assert.equal(pages, 3);
  assert.equal(counters.totalCommitmentsScanned, 120);
  assert.equal(counters.eligibleForBinaryClassification, 120);
  assert.equal(counters.labelledLate, 60);
  assert.equal(counters.labelledOnTime, 60);
  assert.equal(new Set(ids).size, 120, 'every record appears exactly once');
  assertCounterIdentities(counters);
});

test('pagination rejects an out-of-range page size or cursor', async () => {
  const store = commitmentStore([]);
  const audit = auditStore([]);

  await assert.rejects(
    collectTrainingPage({ commitmentStore: store, auditEventStore: audit, pageSize: 0 }),
    /page size/i
  );
  await assert.rejects(
    collectTrainingPage({ commitmentStore: store, auditEventStore: audit, pageSize: 101 }),
    /page size/i
  );
  await assert.rejects(
    collectTrainingPage({ commitmentStore: store, auditEventStore: audit, cursor: 'x'.repeat(5001) }),
    /cursor/i
  );
});

test('the export only reads: no commitment, closure or audit record is written', async () => {
  const record = commitment('read-only', { status: 'fulfilled' });
  const closure = closureOf(record, {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-04',
  });

  // Any set/delete/query on the audit store throws from the fake, and the
  // commitment store only allows query().getMany().
  const page = await collectTrainingPage({
    commitmentStore: commitmentStore([record]),
    auditEventStore: auditStore([[record.id, closure]]),
    sortDirection: 'ASC',
  });

  assert.equal(page.records.length, 1);
  assert.equal(page.counters.totalClosedCommitments, 1);
});

test('exported rows never contain customer, owner, deal names, raw text, ids or embeddings', () => {
  const record = commitment('pii-check', { status: 'fulfilled' });
  const closure = closureOf(record, {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-05',
    closureNotes: 'Internal note about Acme escalation.',
  });

  const row = buildExportRecord({
    record,
    evaluation: evaluateCommitmentForTraining({
      record,
      closureEvent: closureEvent(record.id, closure),
    }),
  });

  const serialized = JSON.stringify(row);
  for (const secret of [
    'Acme Corporation',
    'Acme expansion',
    'Jane Doe',
    'pii-check',
    'Provide an operations runbook',
    'Xenova/all-MiniLM-L6-v2',
    'Internal note about Acme escalation',
  ]) {
    assert.equal(serialized.includes(secret), false, `row must not contain "${secret}"`);
  }

  assert.equal(row.schemaVersion, DATASET_SCHEMA_VERSION);
  assert.equal(row.label.isLate, true);
  assert.equal(row.validation.actualCompletionDate, '2026-03-05');

  assert.deepEqual(Object.keys(row.features).sort(), [
    'acceptanceCriteriaLength',
    'category',
    'descriptionLength',
    'descriptionWordCount',
    'dueDayOfMonth',
    'dueIsMonthEnd',
    'dueWeekday',
    'hasAcceptanceCriteria',
    'leadTimeDays',
    'obligationCount',
    'obligationTotalLength',
    'phase1FactorCountAtCreation',
    'phase1LevelAtCreation',
    'phase1ScoreAtCreation',
    'titleLength',
  ].sort());
});

test('label-side closure fields stay out of the feature vector', () => {
  const record = commitment('leak-check', { status: 'fulfilled' });
  const closure = closureOf(record, {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-05',
    delayReason: '',
  });

  const row = buildExportRecord({
    record,
    evaluation: evaluateCommitmentForTraining({
      record,
      closureEvent: closureEvent(record.id, closure),
    }),
  });

  const featureKeys = Object.keys(row.features);
  const forbidden = [
    'status',
    'updatedAt',
    'closedAt',
    'delayDurationDays',
    'delayReason',
    'lessonsLearned',
    'closureNotes',
    'riskAssessment',
    'riskLevel',
    'riskAssessmentHistory',
    'riskLevelAtClosure',
    'riskAssessmentAtClosure',
    'semanticEmbedding',
  ];
  for (const key of forbidden) {
    assert.equal(featureKeys.includes(key), false, `${key} must not be a feature`);
  }

  const serializedFeatures = JSON.stringify(row.features);
  assert.equal(serializedFeatures.includes('2026-03-05'), false);
  assert.equal(serializedFeatures.includes('2026-03-01'), false);
});

test('features only use creation-time information, never post-closure snapshots', () => {
  const base = commitment('snapshot-base', {
    status: 'pending',
    riskAssessment: { score: 15, level: 'low' },
    riskAssessmentHistory: [{ score: 15, level: 'low' }],
    semanticEmbedding: { modelId: 'a', modelRevision: 'b', values: [1], dimension: 384 },
    updatedAt: '2026-02-01T09:00:00.000Z',
    closure: null,
    dueDate: '2026-03-01',
  });

  const noisy = {
    ...base,
    status: 'delayed',
    riskLevel: 'critical',
    riskAssessment: { score: 100, level: 'critical' },
    riskAssessmentHistory: [{ score: 100, level: 'critical' }],
    semanticEmbedding: { modelId: 'x', modelRevision: 'y', values: [9, 9], dimension: 384 },
    updatedAt: '2026-04-01T09:00:00.000Z',
    dueDate: '2026-04-15',
    closure: { outcome: 'delayed', delayDurationDays: 30 },
  };

  const promisedDueDate = '2026-03-01';
  const createdAtDate = '2026-02-01';
  const cleanFeatures = buildFeatures({ record: base, promisedDueDate, createdAtDate });
  const noisyFeatures = buildFeatures({ record: noisy, promisedDueDate, createdAtDate });

  assert.deepEqual(noisyFeatures, cleanFeatures);
  assert.equal(cleanFeatures.leadTimeDays, 28);
  assert.ok(cleanFeatures.phase1ScoreAtCreation > 0);
});

test('the anonymised record identifier is stable, collision-free and not the raw id', () => {
  const id = '2f1c9e9a-0000-4000-8000-000000000000';
  const anonymised = anonymizeRecordId(id);

  assert.match(anonymised, /^[0-9a-f]{16}$/);
  assert.equal(anonymised, anonymizeRecordId(id));
  assert.notEqual(anonymised, anonymizeRecordId(`${id}x`));
  assert.equal(anonymised.includes(id), false);
});

test('the readiness report states counts, prevalence and explicit advisory limits', () => {
  const late = commitment('late', { status: 'fulfilled' });
  const lateClosure = closureOf(late, {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-04',
  });
  const onTime = commitment('on-time', { status: 'fulfilled' });
  const onTimeClosure = closureOf(onTime, {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-03-01',
  });
  const cancelled = commitment('cancelled', { status: 'cancelled' });
  const cancelledClosure = closureOf(cancelled, {
    outcome: 'cancelled',
    cancellationReason: 'Customer withdrew.',
  });
  const open = commitment('open', { status: 'in_progress' });

  const counters = countersFor([
    [late, closureEvent(late.id, lateClosure)],
    [onTime, closureEvent(onTime.id, onTimeClosure)],
    [cancelled, closureEvent(cancelled.id, cancelledClosure)],
    [open, null],
  ]);
  assertCounterIdentities(counters);

  const generatedAt = '2026-12-14T12:00:00.000Z';
  const report = buildReadinessReport({
    counters,
    generatedAt,
    pagesScanned: 1,
    complete: true,
    recordCount: 2,
  });

  assert.equal(report.datasetVersion, DATASET_SCHEMA_VERSION);
  assert.equal(report.generatedAt, generatedAt);
  assert.equal(report.totalCommitmentsScanned, 4);
  assert.equal(report.totalClosedCommitments, 3);
  assert.equal(report.eligibleForBinaryClassification, 2);
  assert.equal(report.labelledLate, 1);
  assert.equal(report.labelledOnTime, 1);
  assert.equal(report.lateDeliveryPrevalence, 0.5);
  assert.equal(report.cancelledExcluded, 1);
  assert.equal(report.unclosedRecordsScanned, 1);
  assert.equal(report.exportedRecordCount, 2);
  assert.equal(report.complete, true);
  assert.equal(report.advisory.minimumLabelledRows, ADVISORY_MIN_LABELLED_ROWS);
  assert.equal(report.advisory.minimumPositives, ADVISORY_MIN_POSITIVES);
  assert.equal(report.advisory.labelledRowsSufficient, false);
  assert.equal(report.advisory.positivesSufficient, false);
  assert.ok(Array.isArray(report.limitations) && report.limitations.length > 0);
});

test('prevalence is null when there is no eligible record', () => {
  const counters = createEmptyCounters();
  assert.equal(lateDeliveryPrevalence(counters), null);
  assert.equal(buildReadinessReport({ counters, generatedAt: 'x' }).lateDeliveryPrevalence, null);
});

test('a shared generation timestamp is reused across pages and defaults to now', () => {
  const shared = '2026-12-14T10:00:00.000Z';
  assert.equal(normalizeGeneratedAt(shared), shared);
  assert.equal(normalizeGeneratedAt('not a date', () => 'fallback'), 'fallback');
  assert.equal(normalizeGeneratedAt(undefined, () => 'fallback'), 'fallback');
  assert.equal(normalizeGeneratedAt(42, () => 'fallback'), 'fallback');
});

test('export authorization allows a verified Jira administrator', async () => {
  let calls = 0;
  const result = await authorizeTrainingExport({
    context: { accountId: 'account-1' },
    checkGlobalAdmin: async () => {
      calls += 1;
      return true;
    },
  });

  assert.equal(calls, 1, 'the permission lookup must actually run');
  assert.equal(result.accountId, 'account-1');
});

test('export authorization fails closed for non-admins, missing users and lookup errors', async () => {
  await assert.rejects(
    authorizeTrainingExport({
      context: { accountId: 'account-2' },
      checkGlobalAdmin: async () => false,
    }),
    /only jira administrators/i
  );

  // Anything other than the literal boolean `true` is a denial.
  for (const value of ['true', 1, undefined, null, {}]) {
    await assert.rejects(
      authorizeTrainingExport({
        context: { accountId: 'account-3' },
        checkGlobalAdmin: async () => value,
      }),
      /only jira administrators/i
    );
  }

  await assert.rejects(
    authorizeTrainingExport({ context: {}, checkGlobalAdmin: async () => true }),
    /authenticated user/i
  );

  await assert.rejects(
    authorizeTrainingExport({ context: null, checkGlobalAdmin: async () => true }),
    /authenticated user/i
  );

  await assert.rejects(
    authorizeTrainingExport({ context: { accountId: 'account-4' } }),
    /not configured/i
  );

  await assert.rejects(
    authorizeTrainingExport({
      context: { accountId: 'account-5' },
      checkGlobalAdmin: async () => {
        throw new Error('Jira permission check returned HTTP 403.');
      },
    }),
    /could not verify jira administrator permission/i
  );
});
