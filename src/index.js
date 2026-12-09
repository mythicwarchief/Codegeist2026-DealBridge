import Resolver from '@forge/resolver';
import { kvs, Sort } from '@forge/kvs';
import { randomUUID } from 'crypto';
import { assess } from './riskEngine';
import { extractCommitmentFromText } from './intelligence/extraction';
import {
  ensureEmbedding,
} from './intelligence/embeddings';
import {
  closeCommitment as recordClosure,
} from './intelligence/history';
import { rankHistoricalCommitments } from './intelligence/similarity';
import { backfillCommitmentEmbeddings } from './intelligence/backfill';

const resolver = new Resolver();
const commitments = kvs.entity('commitment');
const auditEvents = kvs.entity('audit-event');

const VALID_STATUSES = [
  'pending',
  'under_review',
  'approved',
  'rejected',
  'in_progress',
  'fulfilled',
  'delayed',
  'partially_fulfilled',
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
    Number.isNaN(Date.parse(`${value}T00:00:00Z`)) ||
    new Date(`${value}T00:00:00Z`).toISOString().slice(0, 10) !== value
  ) {
    throw new Error(`${field} must use the YYYY-MM-DD format.`);
  }

  return value;
}

function validateObligations(value) {
  if (value === undefined) return undefined;
  if (!Array.isArray(value) || value.length > 20) {
    throw new Error('Additional obligations must be a list of up to 20 items.');
  }
  return value.map((item, index) => validateText(item, `Additional obligation ${index + 1}`, 500));
}

function isClosedStatus(status) {
  return ['fulfilled', 'delayed', 'partially_fulfilled', 'cancelled'].includes(status);
}

// Embedding vectors remain private to the resolver and storage layer.
function publicCommitment(record) {
  const { semanticEmbedding, ...publicRecord } = record;
  return publicRecord;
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
    acceptanceCriteria:
      validateOptionalText(payload.acceptanceCriteria, 'Acceptance criteria', 2000) ?? '',
    additionalObligations: validateObligations(payload.additionalObligations) ?? [],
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
  const withEmbedding = await ensureEmbedding(assessedCommitment);

  await commitments.set(
    assessedCommitment.id,
    {
      data: withEmbedding.record,
      createdAt: now,
      updatedAt: now,
    },
    { keyPolicy: 'FAIL_IF_EXISTS' }
  );

  return { ...publicCommitment(withEmbedding.record), embeddingStatus: withEmbedding.status };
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
    commitments: result.results.map((item) => publicCommitment(item.value.data)),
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

  return publicCommitment(record.data);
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

  if (payload.acceptanceCriteria !== undefined) {
    updated.acceptanceCriteria =
      validateOptionalText(payload.acceptanceCriteria, 'Acceptance criteria', 2000);
  }

  if (payload.additionalObligations !== undefined) {
    updated.additionalObligations = validateObligations(payload.additionalObligations);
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
    const nextStatus = validateStatus(payload.status);
    if (nextStatus !== current.status && (isClosedStatus(current.status) || isClosedStatus(nextStatus))) {
      throw new Error('Closed outcomes must be recorded with the closeCommitment action and cannot be changed here.');
    }
    updated.status = nextStatus;
  }

  // Risk level is always generated by the risk engine.
  // It cannot be manually overwritten through this resolver.

  updated.updatedAt = new Date().toISOString();

  const assessedCommitment = await saveAssessment(updated, existing);
  const withEmbedding = await ensureEmbedding(
    assessedCommitment,
    current.semanticEmbedding
  );

  await commitments.set(
    id,
    {
      data: withEmbedding.record,
      createdAt: existing.createdAt,
      updatedAt: withEmbedding.record.updatedAt,
    },
    { keyPolicy: 'OVERRIDE' }
  );

  return { ...publicCommitment(withEmbedding.record), embeddingStatus: withEmbedding.status };
});

// CLOSE COMMITMENT AND PRESERVE THE FINAL OUTCOME AS AN AUDIT EVENT
resolver.define('closeCommitment', async (req) => {
  const payload = getPayload(req);
  const id = validateId(payload.id);
  const closed = await recordClosure({
    commitmentStore: commitments,
    auditEventStore: auditEvents,
    id,
    payload,
  });
  return publicCommitment(closed);
});

// HISTORICAL MATCHES USE COMPLETE PAGINATION OVER THE CUSTOM ENTITY INDEX.
resolver.define('getHistoricalMatches', async (req) => {
  const { id } = getPayload(req);
  const key = validateId(id);
  const existing = await commitments.get(key);
  if (!existing) throw new Error('Commitment not found.');

  const current = existing.data;
  const embeddingState = await ensureEmbedding(current, current.semanticEmbedding);
  if (embeddingState.status !== 'current') {
    await commitments.set(
      key,
      { data: embeddingState.record, createdAt: existing.createdAt, updatedAt: existing.updatedAt },
      { keyPolicy: 'OVERRIDE' }
    );
  }

  if (embeddingState.status === 'pending') {
    return { available: false, reason: 'The local Sentence Transformer could not create an embedding. Retry or run historical backfill.', matches: [], scannedPages: 0 };
  }

  const ranked = await rankHistoricalCommitments({
    commitmentStore: commitments,
    queryCommitment: current,
    queryEmbedding: embeddingState.record.semanticEmbedding,
    maxResults: 5,
  });

  return {
    available: true,
    matches: ranked.matches.map(({ commitment, similarity, explanation }) => ({
      similarity,
      explanation,
      commitment: {
        id: commitment.id,
        title: commitment.title,
        description: commitment.description,
        acceptanceCriteria: commitment.acceptanceCriteria || '',
        additionalObligations: commitment.additionalObligations || [],
        customer: commitment.customer,
        category: commitment.category,
        dueDate: commitment.dueDate,
        status: commitment.status,
        riskLevel: commitment.riskLevel,
        riskAssessment: commitment.riskAssessment,
        riskAssessmentHistory: commitment.riskAssessmentHistory || [],
        closure: commitment.closure,
      },
    })),
    scannedPages: ranked.scannedPages,
    eligibleHistoryCount: ranked.eligibleHistoryCount,
    missingEmbeddingCount: ranked.missingEmbeddingCount,
    model: ranked.model,
  };
});

// MANAGER-TRIGGERED BACKFILL: FIVE RECORDS PER CALL WITH A CONTINUATION CURSOR.
resolver.define('backfillEmbeddings', async (req) => {
  const payload = getPayload(req);
  const retryIds = Array.isArray(payload.retryIds)
    ? payload.retryIds.map(validateId)
    : undefined;
  return backfillCommitmentEmbeddings({
    commitmentStore: commitments,
    cursor: payload.cursor ?? null,
    retryIds,
    batchSize: 5,
    ascendingSort: Sort.ASC,
  });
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

  return publicCommitment(assessedCommitment);
});

// PHASE 2: COMMITMENT EXTRACTION FROM TEXT
resolver.define('extractCommitment', async (req) => {
  const payload = getPayload(req);

  const sourceText = validateText(
    payload.text,
    'Source text',
    12000
  );

  const result = await extractCommitmentFromText(sourceText);

  return result;
});

export const handler = resolver.getDefinitions();
