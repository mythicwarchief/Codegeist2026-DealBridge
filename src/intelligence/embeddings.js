import path from 'path';
import { env, pipeline } from '@huggingface/transformers';
import { createHash } from 'crypto';

// Keep these values together so stored vectors can always be tied to the exact
// model files and preprocessing contract that produced them.
export const MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
export const MODEL_REVISION = '751bff37182d3f1213fa05d7196b954e230abad9';
export const EMBEDDING_VERSION = 'dealbridge-commitment-v1';
export const EMBEDDING_DIMENSION = 384;

const MODEL_PATH = path.join(process.cwd(), 'src', 'intelligence', 'models');
const MAX_PREPARED_TEXT_LENGTH = 10000;

let extractorPromise;

/**
 * Convert the fields that describe the work into a stable representation.
 * Customer names, owners, dates, status, and other mutable workflow values
 * are deliberately excluded because they do not describe the technical work.
 */
export function prepareCommitmentText(commitment) {
  if (!commitment || typeof commitment !== 'object' || Array.isArray(commitment)) {
    throw new Error('A commitment record is required to create an embedding.');
  }

  const clean = (value) => typeof value === 'string'
    ? value.replace(/\s+/g, ' ').trim()
    : '';
  const obligations = Array.isArray(commitment.additionalObligations)
    ? commitment.additionalObligations
        .filter((item) => typeof item === 'string')
        .map(clean)
        .filter(Boolean)
    : [];

  const fields = [
    ['Title', clean(commitment.title)],
    ['Description', clean(commitment.description)],
    ['Category', clean(commitment.category)],
    ['Acceptance criteria', clean(commitment.acceptanceCriteria)],
    ['Additional obligations', obligations.join('; ')],
  ].filter(([, value]) => value);

  const preparedText = fields.map(([label, value]) => `${label}: ${value}`).join('\n');
  if (!preparedText) {
    throw new Error('The commitment has no semantic text to compare.');
  }
  if (preparedText.length > MAX_PREPARED_TEXT_LENGTH) {
    throw new Error(`Prepared commitment text must be ${MAX_PREPARED_TEXT_LENGTH} characters or fewer.`);
  }

  return preparedText;
}

export function fingerprintText(preparedText) {
  return createHash('sha256').update(preparedText, 'utf8').digest('hex');
}

async function getExtractor() {
  if (!extractorPromise) {
    // Forge invocations have no persistent model cache. Resolve the model only
    // from app-packaged files and fail closed if any file is missing. This also
    // prevents an accidental Hugging Face download in a production invocation.
    env.localModelPath = `${MODEL_PATH}${path.sep}`;
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    env.useBrowserCache = false;

    extractorPromise = pipeline('feature-extraction', MODEL_ID, {
      revision: MODEL_REVISION,
      dtype: 'q8',
      device: 'cpu',
    }).catch((error) => {
      extractorPromise = undefined;
      throw new Error(`Sentence Transformer model could not be loaded from packaged assets: ${error.message}`);
    });
  }

  return extractorPromise;
}

/**
 * Run the pinned Sentence Transformer and return its real mean-pooled,
 * L2-normalized vector. The shape and each number are checked before storage.
 */
export async function generateEmbedding(preparedText) {
  if (typeof preparedText !== 'string' || !preparedText.trim()) {
    throw new Error('Non-empty prepared commitment text is required.');
  }

  const extractor = await getExtractor();
  const output = await extractor(preparedText, {
    pooling: 'mean',
    normalize: true,
  });
  const embedding = output?.tolist?.()?.[0];

  if (!Array.isArray(embedding) || embedding.length !== EMBEDDING_DIMENSION) {
    throw new Error(`Sentence Transformer returned an invalid vector; expected ${EMBEDDING_DIMENSION} dimensions.`);
  }
  if (!embedding.every((value) => Number.isFinite(value))) {
    throw new Error('Sentence Transformer returned a non-finite vector value.');
  }

  const norm = Math.sqrt(embedding.reduce((sum, value) => sum + value * value, 0));
  if (!Number.isFinite(norm) || norm < 0.999 || norm > 1.001) {
    throw new Error('Sentence Transformer returned a vector that is not L2 normalized.');
  }

  return embedding;
}

export async function createEmbeddingRecord(commitment, generatedAt = new Date().toISOString()) {
  const preparedText = prepareCommitmentText(commitment);
  const vector = await generateEmbedding(preparedText);

  return {
    commitmentId: commitment.id,
    vector,
    dimension: EMBEDDING_DIMENSION,
    modelIdentifier: MODEL_ID,
    modelRevision: MODEL_REVISION,
    embeddingVersion: EMBEDDING_VERSION,
    sourceTextFingerprint: fingerprintText(preparedText),
    generatedAt,
  };
}

/** Reuse a valid vector, refresh a changed source, and keep source records safe on model failure. */
export async function ensureEmbedding(commitment, previousEmbedding = commitment?.semanticEmbedding, generate = createEmbeddingRecord) {
  try {
    const preparedText = prepareCommitmentText(commitment);
    const sourceTextFingerprint = fingerprintText(preparedText);
    if (
      isCompatibleEmbedding(previousEmbedding) &&
      previousEmbedding.commitmentId === commitment.id &&
      previousEmbedding.sourceTextFingerprint === sourceTextFingerprint
    ) {
      return { record: { ...commitment, semanticEmbedding: previousEmbedding }, status: 'current' };
    }

    const semanticEmbedding = await generate(commitment);
    return { record: { ...commitment, semanticEmbedding }, status: 'ready' };
  } catch (error) {
    // A failed model call never mutates the commitment or makes its old vector
    // look current. Fingerprints cause stale vectors to be ignored and retried.
    return {
      record: { ...commitment, semanticEmbedding: previousEmbedding || null },
      status: 'pending',
      error: error.message,
    };
  }
}

export function isCompatibleEmbedding(embedding) {
  const shapeIsValid = Boolean(
    embedding &&
    embedding.dimension === EMBEDDING_DIMENSION &&
    embedding.modelIdentifier === MODEL_ID &&
    embedding.modelRevision === MODEL_REVISION &&
    embedding.embeddingVersion === EMBEDDING_VERSION &&
    Array.isArray(embedding.vector) &&
    embedding.vector.length === EMBEDDING_DIMENSION &&
    embedding.vector.every(Number.isFinite)
  );
  if (!shapeIsValid) return false;
  const norm = Math.sqrt(embedding.vector.reduce((sum, value) => sum + value * value, 0));
  return norm >= 0.999 && norm <= 1.001;
}
