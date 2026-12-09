import {
  EMBEDDING_DIMENSION,
  EMBEDDING_VERSION,
  MODEL_ID,
  MODEL_REVISION,
  fingerprintText,
  isCompatibleEmbedding,
  prepareCommitmentText,
} from './embeddings.js';
import { isCompleteClosure } from './history.js';

const PAGE_SIZE = 100;
const MAX_PAGES = 10000;

export function cosineSimilarity(first, second) {
  if (!Array.isArray(first) || !Array.isArray(second) || first.length !== second.length || !first.length) {
    throw new Error('Cosine similarity requires equal-length non-empty vectors.');
  }
  if (!first.every(Number.isFinite) || !second.every(Number.isFinite)) {
    throw new Error('Cosine similarity vectors must contain only finite numbers.');
  }

  let dot = 0;
  let firstSquared = 0;
  let secondSquared = 0;
  for (let index = 0; index < first.length; index += 1) {
    dot += first[index] * second[index];
    firstSquared += first[index] * first[index];
    secondSquared += second[index] * second[index];
  }

  if (firstSquared === 0 || secondSquared === 0) {
    throw new Error('Cosine similarity is undefined for a zero vector.');
  }

  return Math.max(-1, Math.min(1, dot / Math.sqrt(firstSquared * secondSquared)));
}

function getComparableText(record, field) {
  if (field === 'additionalObligations') {
    return Array.isArray(record.additionalObligations)
      ? record.additionalObligations.filter((item) => typeof item === 'string').join(' ')
      : '';
  }
  if (field === 'acceptanceCriteria') return record.acceptanceCriteria || '';
  return record[field] || '';
}

function tokens(text) {
  return new Set(
    String(text || '')
      .toLowerCase()
      .match(/[a-z0-9][a-z0-9+#.-]{2,}/g)
      ?.filter((word) => !['the', 'and', 'for', 'with', 'from', 'that', 'this', 'into', 'within', 'their'].includes(word)) || []
  );
}

/** Build only source-grounded explanations; no model-generated prose is used. */
export function explainMatch(query, historical) {
  const fields = ['title', 'description', 'acceptanceCriteria', 'additionalObligations'];
  const sharedTerms = new Set();
  const comparableParts = [];

  for (const queryField of fields) {
    const queryText = getComparableText(query, queryField);
    const queryTokens = tokens(queryText);
    if (!queryTokens.size) continue;

    for (const historicalField of fields) {
      const historicalText = getComparableText(historical, historicalField);
      const overlap = [...queryTokens].filter((term) => tokens(historicalText).has(term));
      if (overlap.length) {
        overlap.forEach((term) => sharedTerms.add(term));
        comparableParts.push({ queryField, historicalField, sharedTerms: overlap.slice(0, 8) });
      }
    }
  }

  const categoryOverlap = Boolean(query.category && historical.category && query.category === historical.category);
  const reasons = [];
  if (categoryOverlap) reasons.push(`Both commitments use the ${historical.category} category.`);
  if (sharedTerms.size) reasons.push(`Source text shares these terms: ${[...sharedTerms].slice(0, 8).join(', ')}.`);
  if (!reasons.length) {
    reasons.push('The model ranks the overall commitment text as similar; no shared technical terms or category were found. Review both original descriptions.');
  }

  return {
    reasons,
    comparableParts,
    sharedTerms: [...sharedTerms].slice(0, 12),
    categoryOverlap,
  };
}

export function isEligibleHistoricalRecord(record, expectedFingerprint) {
  const closure = record?.closure;
  const embedding = record?.semanticEmbedding;
  if (!record?.id || !isCompleteClosure(closure)) return false;
  if (!isCompatibleEmbedding(embedding)) return false;
  if (embedding.commitmentId !== record.id) return false;
  if (embedding.sourceTextFingerprint !== expectedFingerprint) return false;
  return true;
}

/**
 * Traverse every page of the custom entity index. Forge entity storage has no
 * vector index, so ranking is an explicit, bounded-memory linear scan.
 */
export async function rankHistoricalCommitments({
  commitmentStore,
  queryCommitment,
  queryEmbedding,
  maxResults = 5,
}) {
  const queryText = prepareCommitmentText(queryCommitment);
  const queryFingerprint = fingerprintText(queryText);
  if (!isCompatibleEmbedding(queryEmbedding) || queryEmbedding.sourceTextFingerprint !== queryFingerprint) {
    throw new Error('A current, model-compatible query embedding is required.');
  }

  const matches = [];
  const seenIds = new Set();
  let cursor = null;
  let pages = 0;
  let missingEmbeddingCount = 0;
  let eligibleHistoryCount = 0;

  do {
    let query = commitmentStore.query().index('by-created-at').sort('DESC').limit(PAGE_SIZE);
    if (cursor) query = query.cursor(cursor);
    const result = await query.getMany();
    pages += 1;
    if (pages > MAX_PAGES) throw new Error('Historical scan exceeded its safety page limit.');

    for (const item of result.results || []) {
      const record = item?.value?.data;
      if (!record?.id || record.id === queryCommitment.id || seenIds.has(record.id)) continue;
      seenIds.add(record.id);
      if (!isCompleteClosure(record.closure)) continue;

      let fingerprint;
      try {
        fingerprint = fingerprintText(prepareCommitmentText(record));
      } catch {
        continue;
      }
      if (!isEligibleHistoricalRecord(record, fingerprint)) {
        missingEmbeddingCount += 1;
        continue;
      }
      if (
        record.semanticEmbedding.modelIdentifier !== MODEL_ID ||
        record.semanticEmbedding.modelRevision !== MODEL_REVISION ||
        record.semanticEmbedding.embeddingVersion !== EMBEDDING_VERSION ||
        record.semanticEmbedding.dimension !== EMBEDDING_DIMENSION
      ) {
        missingEmbeddingCount += 1;
        continue;
      }

      const score = cosineSimilarity(queryEmbedding.vector, record.semanticEmbedding.vector);
      eligibleHistoryCount += 1;
      matches.push({
        commitment: record,
        similarity: score,
        explanation: explainMatch(queryCommitment, record),
      });
      matches.sort((a, b) => b.similarity - a.similarity || a.commitment.id.localeCompare(b.commitment.id));
      if (matches.length > 5) matches.pop();
    }

    cursor = result.nextCursor || null;
  } while (cursor);

  return {
    matches: matches.slice(0, Math.min(Math.max(Number(maxResults) || 5, 1), 5)),
    scannedPages: pages,
    eligibleHistoryCount,
    missingEmbeddingCount,
    model: { modelIdentifier: MODEL_ID, modelRevision: MODEL_REVISION, embeddingVersion: EMBEDDING_VERSION, dimension: EMBEDDING_DIMENSION },
  };
}
