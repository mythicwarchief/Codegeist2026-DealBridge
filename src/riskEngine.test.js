
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assess, levelForScore } from './riskEngine.js';

const TODAY = '2026-12-10';

function make(overrides = {}) {
  return {
    id: 'abc',
    title: 'Deliver SSO integration',
    description:
      'Customer expects SAML SSO for all enterprise users with Okta, tested in staging.',
    customer: 'Test Corporation',
    category: 'feature',
    owner: 'Test User',
    dueDate: '2027-03-01',
    status: 'approved',
    createdAt: '2026-12-01T10:00:00.000Z',
    ...overrides,
  };
}

function ids(result) {
  return result.factors.map((f) => f.id);
}

function points(result, id) {
  return result.factors.find((f) => f.id === id)?.points;
}

// BASELINE

test('healthy commitment has no factors', () => {
  const result = assess(make(), TODAY);
  assert.equal(result.score, 0);
  assert.equal(result.level, 'low');
  assert.deepEqual(result.factors, []);
});

test('missing Jira link is reported, not scored', () => {
  const result = assess(make(), TODAY);
  assert.equal(result.score, 0);
  assert.ok(result.missingData.some((x) => x.includes('Jira')));
});

test('closed commitments are not assessed', () => {
  const result = assess(
    make({ status: 'fulfilled', dueDate: '2026-01-01' }),
    TODAY
  );
  assert.equal(result.score, 0);
  assert.deepEqual(result.factors, []);
});

test('all recorded final outcomes are treated as closed', () => {
  for (const status of ['fulfilled', 'delayed', 'partially_fulfilled', 'cancelled']) {
    const result = assess(make({ status, dueDate: '2026-01-01' }), TODAY);
    assert.equal(result.score, 0, `${status} should not be scored as open delivery work`);
    assert.equal(result.factors.length, 0);
  }
});

// DEADLINES

test('overdue open commitment', () => {
  const result = assess(
    make({ status: 'in_progress', dueDate: '2026-12-01' }),
    TODAY
  );
  assert.deepEqual(ids(result), ['overdue']);
  assert.equal(result.score, 40);
  assert.equal(result.level, 'medium');
  assert.ok(result.factors[0].evidence.includes('9 days overdue'));
});

test('due within 7 days', () => {
  const result = assess(make({ dueDate: '2026-12-15' }), TODAY);
  assert.deepEqual(ids(result), ['due_soon']);
  assert.equal(points(result, 'due_soon'), 15);
});

test('due within 14 days', () => {
  const result = assess(make({ dueDate: '2026-12-22' }), TODAY);
  assert.deepEqual(ids(result), ['due_soon']);
  assert.equal(points(result, 'due_soon'), 8);
});

test('missing due date is reported', () => {
  const result = assess(make({ dueDate: '' }), TODAY);
  assert.ok(!ids(result).includes('overdue'));
  assert.ok(result.missingData.some((x) => x.includes('dueDate')));
});

test('invalid due date is reported', () => {
  const result = assess(make({ dueDate: '31/12/2026' }), TODAY);
  assert.ok(result.missingData.some((x) => x.includes('dueDate')));
});

// APPROVALS

test('pending close to deadline is high risk', () => {
  const result = assess(
    make({
      status: 'pending',
      dueDate: '2026-12-12',
      createdAt: '2026-12-09T08:00:00.000Z',
    }),
    TODAY
  );

  assert.deepEqual(
    new Set(ids(result)),
    new Set(['due_soon', 'unapproved_near_due', 'approval_pending'])
  );
  assert.equal(result.score, 50);
  assert.equal(result.level, 'high');
});

test('overdue and unapproved is critical', () => {
  const result = assess(
    make({
      status: 'pending',
      dueDate: '2026-12-01',
      createdAt: '2026-12-01T10:00:00.000Z',
    }),
    TODAY
  );

  assert.equal(result.score, 85);
  assert.equal(result.level, 'critical');
});

test('pending for over a week is stale', () => {
  const result = assess(
    make({
      status: 'pending',
      createdAt: '2026-12-01T10:00:00.000Z',
    }),
    TODAY
  );

  assert.deepEqual(new Set(ids(result)), new Set([
    'approval_pending',
    'stale_pending',
  ]));
  assert.equal(result.level, 'medium');
});

test('under review is a small signal', () => {
  const result = assess(make({ status: 'under_review' }), TODAY);
  assert.deepEqual(ids(result), ['approval_under_review']);
  assert.equal(result.score, 8);
});

test('rejected commitment skips delivery rules', () => {
  const result = assess(
    make({
      status: 'rejected',
      dueDate: '2026-12-01',
      description: '',
    }),
    TODAY
  );

  assert.deepEqual(ids(result), ['rejected']);
  assert.equal(result.score, 35);
});

// ACCEPTANCE CRITERIA

test('empty description means no acceptance criteria', () => {
  const result = assess(make({ description: '' }), TODAY);
  assert.deepEqual(ids(result), ['no_acceptance_criteria']);
  assert.equal(points(result, 'no_acceptance_criteria'), 20);
  assert.ok(result.assumptions.some((x) => x.includes('stand-in')));
});

test('short description is vague', () => {
  const result = assess(make({ description: 'Do SSO' }), TODAY);
  assert.deepEqual(ids(result), ['vague_acceptance_criteria']);
  assert.equal(points(result, 'vague_acceptance_criteria'), 10);
});

test('explicit acceptance criteria replaces description', () => {
  const criteria =
    'SSO works for 100 test users in staging and the security team has signed off.';

  const result = assess(
    make({ description: '', acceptanceCriteria: criteria }),
    TODAY
  );

  assert.deepEqual(result.factors, []);
  assert.ok(!result.assumptions.some((x) => x.includes('stand-in')));
});

// CATEGORY

test('category prior is labelled as an assumption', () => {
  const result = assess(make({ category: 'integration' }), TODAY);
  const factor = result.factors[0];

  assert.equal(factor.id, 'category_prior');
  assert.equal(factor.basis, 'assumption');
  assert.equal(factor.points, 8);
  assert.ok(result.assumptions.some((x) => x.includes('baseline')));
});

// JIRA

test('blocked Jira issue', () => {
  const result = assess(
    make({ jira: { issueKey: 'DB-12', blocked: true } }),
    TODAY
  );

  assert.ok(ids(result).includes('jira_blocked'));
  assert.equal(points(result, 'jira_blocked'), 30);

  const factor = result.factors.find((f) => f.id === 'jira_blocked');
  assert.ok(factor.evidence.includes('DB-12'));
  assert.ok(result.missingData.some((x) =>
    x.includes('evidenceLastChecked')
  ));
});

test('Jira target later than promise', () => {
  const result = assess(
    make({
      dueDate: '2026-12-30',
      jira: { issueKey: 'DB-7', dueDate: '2027-01-15' },
      evidenceLastChecked: '2026-12-09',
    }),
    TODAY
  );

  assert.deepEqual(ids(result), ['jira_date_conflict']);
  assert.equal(points(result, 'jira_date_conflict'), 25);
});

test('stale evidence', () => {
  const result = assess(
    make({
      jira: { issueKey: 'DB-7' },
      evidenceLastChecked: '2026-11-01',
    }),
    TODAY
  );

  assert.deepEqual(ids(result), ['stale_evidence']);
});

test('fresh evidence is not flagged', () => {
  const result = assess(
    make({
      jira: { issueKey: 'DB-7' },
      evidenceLastChecked: '2026-12-08',
    }),
    TODAY
  );

  assert.deepEqual(result.factors, []);
  assert.deepEqual(result.missingData, []);
});

// SCORING

test('score is capped at 100', () => {
  const result = assess(
    make({
      status: 'pending',
      dueDate: '2026-12-01',
      description: '',
      category: 'integration',
      createdAt: '2026-12-01T10:00:00.000Z',
      jira: {
        issueKey: 'DB-1',
        blocked: true,
        dueDate: '2027-01-15',
      },
    }),
    TODAY
  );

  assert.ok(
    result.factors.reduce((sum, f) => sum + f.points, 0) > 100
  );
  assert.equal(result.score, 100);
  assert.equal(result.level, 'critical');
});

test('risk level boundaries', () => {
  assert.equal(levelForScore(0), 'low');
  assert.equal(levelForScore(24), 'low');
  assert.equal(levelForScore(25), 'medium');
  assert.equal(levelForScore(49), 'medium');
  assert.equal(levelForScore(50), 'high');
  assert.equal(levelForScore(74), 'high');
  assert.equal(levelForScore(75), 'critical');
  assert.equal(levelForScore(100), 'critical');
});

test('factors are sorted largest first', () => {
  const result = assess(
    make({ status: 'pending', dueDate: '2026-12-01' }),
    TODAY
  );

  const values = result.factors.map((f) => f.points);
  assert.deepEqual(values, [...values].sort((a, b) => b - a));
});

test('every factor is explained', () => {
  const result = assess(
    make({
      status: 'pending',
      dueDate: '2026-12-01',
      description: '',
      category: 'migration',
    }),
    TODAY
  );

  assert.ok(result.factors.length > 0);

  for (const factor of result.factors) {
    assert.ok(factor.evidence.trim());
    assert.ok(factor.explanation.trim());
    assert.ok(['fact', 'heuristic', 'assumption'].includes(factor.basis));
  }
});

test('advisory note is always present', () => {
  const result = assess(make(), TODAY);
  assert.ok(result.assumptions.some((x) => x.includes('advisory')));
});
