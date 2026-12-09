import { ensureEmbedding } from './embeddings.js';

/** Process no more than one small cursor page so each invocation stays short. */
export async function backfillCommitmentEmbeddings({
  commitmentStore,
  cursor = null,
  retryIds,
  batchSize = 5,
  ascendingSort,
  embed = ensureEmbedding,
}) {
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 5) {
    throw new Error('Embedding backfill batches must contain between one and five records.');
  }
  if (Array.isArray(retryIds)) {
    if (retryIds.length > batchSize) throw new Error(`Retry up to ${batchSize} failed commitment IDs per call.`);
    const summary = { scanned: 0, embedded: 0, alreadyCurrent: 0, failed: [], nextCursor: null };
    for (const id of retryIds) {
      const existing = await commitmentStore.get(id);
      if (!existing) {
        summary.failed.push({ id, reason: 'Commitment not found.' });
        continue;
      }
      await processOne({ commitmentStore, id, existing, summary, embed });
    }
    return summary;
  }

  if (cursor !== null && (typeof cursor !== 'string' || cursor.length > 5000)) {
    throw new Error('Invalid embedding backfill cursor.');
  }

  let query = commitmentStore.query()
    .index('by-created-at')
    .sort(ascendingSort)
    .limit(batchSize);
  if (cursor) query = query.cursor(cursor);
  const page = await query.getMany();
  const summary = { scanned: 0, embedded: 0, alreadyCurrent: 0, failed: [], nextCursor: page.nextCursor ?? null };

  for (const item of page.results || []) {
    const record = item?.value?.data;
    if (!record?.id) continue;
    await processOne({ commitmentStore, id: record.id, existing: item.value, summary, embed });
  }

  return summary;
}

async function processOne({ commitmentStore, id, existing, summary, embed }) {
  const record = existing.data;
  summary.scanned += 1;
  const result = await embed(record, record.semanticEmbedding);
  if (result.status === 'current') {
    summary.alreadyCurrent += 1;
    return;
  }
  if (result.status === 'pending') {
    summary.failed.push({ id, reason: result.error });
    return;
  }

  try {
    await commitmentStore.set(
      id,
      {
        data: result.record,
        createdAt: existing.createdAt,
        updatedAt: existing.updatedAt,
      },
      { keyPolicy: 'OVERRIDE' }
    );
    summary.embedded += 1;
  } catch (error) {
    summary.failed.push({ id, reason: error.message });
  }
}
