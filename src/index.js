import Resolver from '@forge/resolver';
import { kvs, Sort } from '@forge/kvs';
import { randomUUID } from 'crypto';
import { assess } from './riskEngine';

const resolver = new Resolver();
const commitments = kvs.entity('commitment');

const VALID_STATUSES = [
  'pending',
  'under_review',
  'approved',
  'rejected',
  'in_progress',
  'fulfilled',
  'renegotiated',
  'cancelled',
];

const VALID_CATEGORIES = [
  'feature',
  'integration',
  'customization',
  'delivery',
  'migration',
  'support',
  'training',
  'other',
];

function validateId(id) {
  if (typeof id !== 'string' || !id.trim()) {
    throw new Error('A valid commitment ID is required.');
  }

  return id.trim();
}

function validateText(value, field, maxLength = 500) {
  if (typeof value !== 'string' || !value.trim()) {
    throw new Error(`${field} is required.`);
  }

  if (value.trim().length > maxLength) {
    throw new Error(`${field} must be ${maxLength} characters or fewer.`);
  }

  return value.trim();
}

function validateOptionalText(value, field, maxLength = 500) {
  if (value === undefined) return undefined;
  if (value === null || value === '') return '';

  if (typeof value !== 'string' || value.length > maxLength) {
    throw new Error(
      `${field} must be a string of ${maxLength} characters or fewer.`
    );
  }

  return value.trim();
}

function validateDate(value, field) {
  if (value === undefined) return undefined;
  if (value === null || value === '') return '';

  if (
    typeof value !== 'string' ||
    !/^\d{4}-\d{2}-\d{2}$/.test(value) ||
    Number.isNaN(Date.parse(`${value}T00:00:00Z`))
  ) {
    throw new Error(`${field} must use the YYYY-MM-DD format.`);
  }

  return value;
}

function validateCategory(category) {
  if (!VALID_CATEGORIES.includes(category)) {
    throw new Error('Invalid commitment category.');
  }

  return category;
}

function validateStatus(status) {
  if (!VALID_STATUSES.includes(status)) {
    throw new Error('Invalid commitment status.');
  }

  return status;
}

function getPayload(req) {
  return req?.payload ?? {};
}

// RISK ASSESSMENT
async function saveAssessment(commitment, existingRecord) {
  const assessment = assess(commitment);

  const previousHistory =
    existingRecord?.data?.riskAssessmentHistory || [];

  const history = [
    ...previousHistory,
    assessment,
  ].slice(-20);

  return {
    ...commitment,
    riskLevel: assessment.level,
    riskAssessment: assessment,
    riskAssessmentHistory: history,
  };
}

// CREATE COMMITMENT
resolver.define('createCommitment', async (req) => {
  const payload = getPayload(req);
  const now = new Date().toISOString();

  const commitment = {
    id: randomUUID(),
    title: validateText(payload.title, 'Title', 150),
    description:
      validateOptionalText(payload.description, 'Description', 2000) ?? '',
    customer: validateText(payload.customer, 'Customer', 150),
    dealName:
      validateOptionalText(payload.dealName, 'Deal name', 150) ?? '',
    category: validateCategory(payload.category),
    owner: validateText(payload.owner, 'Owner', 150),
    dueDate: validateDate(payload.dueDate, 'Due date') ?? '',
    status: 'pending',
    riskLevel: 'unassessed',
    createdAt: now,
    updatedAt: now,
  };

  const assessedCommitment = await saveAssessment(commitment, null);

  await commitments.set(
    assessedCommitment.id,
    {
      data: assessedCommitment,
      createdAt: now,
      updatedAt: now,
    },
    { keyPolicy: 'FAIL_IF_EXISTS' }
  );

  return assessedCommitment;
});

// LIST COMMITMENTS
resolver.define('listCommitments', async (req) => {
  const payload = getPayload(req);

  const limit = Math.min(
    Math.max(Number(payload.limit) || 20, 1),
    100
  );

  let query = commitments
    .query()
    .index('by-created-at')
    .sort(Sort.DESC)
    .limit(limit);

  if (payload.cursor) {
    query = query.cursor(payload.cursor);
  }

  const result = await query.getMany();

  return {
    commitments: result.results.map((item) => item.value.data),
    nextCursor: result.nextCursor ?? null,
  };
});

// GET COMMITMENT BY ID
resolver.define('getCommitment', async (req) => {
  const { id } = getPayload(req);
  const key = validateId(id);

  const record = await commitments.get(key);

  if (!record) {
    throw new Error('Commitment not found.');
  }

  return record.data;
});

// UPDATE COMMITMENT
resolver.define('updateCommitment', async (req) => {
  const payload = getPayload(req);

  const id = validateId(payload.id);
  const existing = await commitments.get(id);

  if (!existing) {
    throw new Error('Commitment not found.');
  }

  const current = existing.data;
  const updated = { ...current };

  if (payload.title !== undefined) {
    updated.title = validateText(payload.title, 'Title', 150);
  }

  if (payload.description !== undefined) {
    updated.description =
      validateOptionalText(payload.description, 'Description', 2000);
  }

  if (payload.customer !== undefined) {
    updated.customer = validateText(payload.customer, 'Customer', 150);
  }

  if (payload.dealName !== undefined) {
    updated.dealName =
      validateOptionalText(payload.dealName, 'Deal name', 150);
  }

  if (payload.category !== undefined) {
    updated.category = validateCategory(payload.category);
  }

  if (payload.owner !== undefined) {
    updated.owner = validateText(payload.owner, 'Owner', 150);
  }

  if (payload.dueDate !== undefined) {
    updated.dueDate = validateDate(payload.dueDate, 'Due date');
  }

  if (payload.status !== undefined) {
    updated.status = validateStatus(payload.status);
  }

  // Risk level is always generated by the risk engine.
  // It cannot be manually overwritten through this resolver.

  updated.updatedAt = new Date().toISOString();

  const assessedCommitment = await saveAssessment(updated, existing);

  await commitments.set(
    id,
    {
      data: assessedCommitment,
      createdAt: existing.createdAt,
      updatedAt: assessedCommitment.updatedAt,
    },
    { keyPolicy: 'OVERRIDE' }
  );

  return assessedCommitment;
});

// DELETE COMMITMENT
resolver.define('deleteCommitment', async (req) => {
  const { id } = getPayload(req);
  const key = validateId(id);

  const existing = await commitments.get(key);

  if (!existing) {
    throw new Error('Commitment not found.');
  }

  await commitments.delete(key);

  return {
    success: true,
    id: key,
    message: 'Commitment deleted successfully.',
  };
});

// MANUAL RISK REASSESSMENT
resolver.define('assessCommitment', async (req) => {
  const { id } = getPayload(req);
  const key = validateId(id);

  const existing = await commitments.get(key);

  if (!existing) {
    throw new Error('Commitment not found.');
  }

  const assessedCommitment = await saveAssessment(
    existing.data,
    existing
  );

  const now = new Date().toISOString();

  assessedCommitment.updatedAt = now;

  await commitments.set(
    key,
    {
      data: assessedCommitment,
      createdAt: existing.createdAt,
      updatedAt: now,
    },
    { keyPolicy: 'OVERRIDE' }
  );

  return assessedCommitment;
});

export const handler = resolver.getDefinitions();
