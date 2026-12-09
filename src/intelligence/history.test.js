import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  closeCommitment,
  daysBetween,
  validateClosure,
} from './history.js';

function commitment(overrides = {}) {
  return {
    id: 'commitment-1',
    status: 'in_progress',
    dueDate: '2026-12-10',
    title: 'Deliver ERP integration',
    ...overrides,
  };
}

function stores(initial) {
  const commitmentRecords = new Map([['commitment-1', {
    data: initial,
    createdAt: '2026-01-01T00:00:00.000Z',
    updatedAt: '2026-01-01T00:00:00.000Z',
  }]]);
  const auditRecords = new Map();
  return {
    commitmentRecords,
    auditRecords,
    commitmentStore: {
      get: async (key) => commitmentRecords.get(key),
      set: async (key, value) => commitmentRecords.set(key, value),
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

test('fulfilled on time preserves promised date and records zero delay', () => {
  const result = validateClosure(commitment(), {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-12-10',
  });
  assert.equal(result.originalPromisedDueDate, '2026-12-10');
  assert.equal(result.actualCompletionDate, '2026-12-10');
  assert.equal(result.delayDurationDays, 0);
});

test('fulfilled late records the calculated delay duration', () => {
  const result = validateClosure(commitment(), {
    outcome: 'fulfilled',
    actualCompletionDate: '2026-12-14',
  });
  assert.equal(result.delayDurationDays, 4);
});

test('delayed outcome requires a reason and a completion after the promise date', () => {
  const result = validateClosure(commitment(), {
    outcome: 'delayed',
    actualCompletionDate: '2026-12-12',
    delayReason: 'Vendor API credentials arrived late.',
  });
  assert.equal(result.delayDurationDays, 2);
  assert.throws(() => validateClosure(commitment(), {
    outcome: 'delayed', actualCompletionDate: '2026-12-12',
  }), /delay reason/i);
  assert.throws(() => validateClosure(commitment(), {
    outcome: 'delayed', actualCompletionDate: '2026-12-10', delayReason: 'Blocking dependency.',
  }), /after the promised due date/i);
});

test('partially fulfilled requires an explanation of incomplete work', () => {
  assert.throws(() => validateClosure(commitment(), { outcome: 'partially_fulfilled' }), /remains incomplete/i);
  const result = validateClosure(commitment(), {
    outcome: 'partially_fulfilled',
    incompleteWorkExplanation: 'The historical data import remains incomplete.',
  });
  assert.equal(result.outcome, 'partially_fulfilled');
  assert.equal(result.delayDurationDays, null);
});

test('cancelled requires a reason and rejects a completion date', () => {
  assert.throws(() => validateClosure(commitment(), { outcome: 'cancelled' }), /cancellation reason/i);
  assert.throws(() => validateClosure(commitment(), {
    outcome: 'cancelled',
    cancellationReason: 'Customer withdrew the request.',
    actualCompletionDate: '2026-12-11',
  }), /cannot have an actual completion date/i);
  assert.equal(validateClosure(commitment(), {
    outcome: 'cancelled', cancellationReason: 'Customer withdrew the request.',
  }).actualCompletionDate, null);
});

test('rejects invalid calendar dates and contradictory fields', () => {
  assert.throws(() => validateClosure(commitment(), {
    outcome: 'fulfilled', actualCompletionDate: '2026-02-30',
  }), /real calendar date/i);
  assert.throws(() => validateClosure(commitment(), {
    outcome: 'fulfilled', actualCompletionDate: '2026-12-12', delayReason: 'Reason supplied for wrong outcome.',
  }), /only be recorded for a delayed outcome/i);
});

test('date arithmetic handles leap days and strict calendar values', () => {
  assert.equal(daysBetween('2024-02-28', '2024-03-01'), 2);
  assert.throws(() => daysBetween('2024-02-30', '2024-03-01'), /real calendar date/i);
});

test('closure writes one audit event and rejects a duplicate close', async () => {
  const mock = stores(commitment());
  const input = {
    ...mock,
    id: 'commitment-1',
    payload: { outcome: 'fulfilled', actualCompletionDate: '2026-12-11' },
    closedAt: '2026-12-11T10:00:00.000Z',
  };
  const closed = await closeCommitment(input);
  assert.equal(closed.status, 'fulfilled');
  assert.equal(closed.dueDate, '2026-12-10');
  assert.equal(closed.closure.delayDurationDays, 1);
  assert.equal(mock.auditRecords.size, 1);
  await assert.rejects(closeCommitment(input), /already has a final outcome/i);
  assert.equal(mock.auditRecords.size, 1);
});

test('closure retry repairs a failed commitment write from the immutable audit event', async () => {
  const mock = stores(commitment());
  const originalSet = mock.commitmentStore.set;
  let failOnce = true;
  mock.commitmentStore.set = async (...args) => {
    if (failOnce) {
      failOnce = false;
      throw new Error('temporary storage failure');
    }
    return originalSet(...args);
  };
  const input = {
    ...mock,
    id: 'commitment-1',
    payload: { outcome: 'fulfilled', actualCompletionDate: '2026-12-11' },
    closedAt: '2026-12-11T10:00:00.000Z',
  };
  await assert.rejects(closeCommitment(input), /temporary storage failure/);
  assert.equal(mock.auditRecords.size, 1);
  mock.commitmentStore.set = originalSet;
  const repaired = await closeCommitment(input);
  assert.equal(repaired.closure.closedAt, '2026-12-11T10:00:00.000Z');
  assert.equal(mock.auditRecords.size, 1);
});
