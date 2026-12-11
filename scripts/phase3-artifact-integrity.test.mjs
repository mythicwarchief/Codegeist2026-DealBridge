import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { createFileManifest, compareDirectoryToManifest } from './phase3-artifact-integrity.mjs';

async function fixture(t) {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'dealbridge-integrity-'));
  t.after(() => fs.rm(directory, { recursive: true, force: true }));
  await fs.mkdir(path.join(directory, 'nested'), { recursive: true });
  await fs.writeFile(path.join(directory, 'nested', 'entry.txt'), 'candidate');
  await fs.writeFile(path.join(directory, '.hidden'), 'included');
  return directory;
}

test('accepts an unchanged candidate including hidden files', async (t) => {
  const directory = await fixture(t);
  const expected = await createFileManifest(directory);
  const result = await compareDirectoryToManifest(directory, expected);
  assert.equal(result.valid, true);
  assert.equal(expected.fileCount, 2);
});

test('reports a missing file', async (t) => {
  const directory = await fixture(t);
  const expected = await createFileManifest(directory);
  await fs.rm(path.join(directory, 'nested', 'entry.txt'));
  assert.deepEqual((await compareDirectoryToManifest(directory, expected)).missing, ['nested/entry.txt']);
});

test('reports a modified file', async (t) => {
  const directory = await fixture(t);
  const expected = await createFileManifest(directory);
  await fs.writeFile(path.join(directory, 'nested', 'entry.txt'), 'changed');
  const result = await compareDirectoryToManifest(directory, expected);
  assert.deepEqual(result.modified.map((file) => file.path), ['nested/entry.txt']);
  assert.notEqual(result.modified[0].expectedSha256, result.modified[0].actualSha256);
});

test('reports an unexpected file', async (t) => {
  const directory = await fixture(t);
  const expected = await createFileManifest(directory);
  await fs.writeFile(path.join(directory, 'extra.txt'), 'extra');
  assert.deepEqual((await compareDirectoryToManifest(directory, expected)).unexpected, ['extra.txt']);
});

test('detects a missing hidden file', async (t) => {
  const directory = await fixture(t);
  const expected = await createFileManifest(directory);
  await fs.rm(path.join(directory, '.hidden'));
  assert.deepEqual((await compareDirectoryToManifest(directory, expected)).missing, ['.hidden']);
});

test('detects an incorrect file size', async (t) => {
  const directory = await fixture(t);
  const expected = await createFileManifest(directory);
  expected.files.find((file) => file.path === 'nested/entry.txt').sizeBytes += 1;
  assert.equal((await compareDirectoryToManifest(directory, expected)).valid, false);
});

test('detects an incorrect SHA-256 hash', async (t) => {
  const directory = await fixture(t);
  const expected = await createFileManifest(directory);
  expected.files.find((file) => file.path === '.hidden').sha256 = '0'.repeat(64);
  assert.equal((await compareDirectoryToManifest(directory, expected)).valid, false);
});
