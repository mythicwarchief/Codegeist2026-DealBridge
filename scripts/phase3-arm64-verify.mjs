import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { performance } from 'node:perf_hooks';
import sharp from 'sharp';
import { env, pipeline } from '@huggingface/transformers';
import * as onnxRuntime from 'onnxruntime-node';

const require = createRequire(import.meta.url);
const root = process.cwd();
const lock = JSON.parse(fs.readFileSync(path.join(root, 'package-lock.json'), 'utf8'));
const lockedPackages = lock.packages || {};

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function packageVersion(name) {
  const packageEntry = lockedPackages[`node_modules/${name}`];
  assert(packageEntry?.version, `Could not find ${name} in package-lock.json.`);
  return packageEntry.version;
}

function cosineSimilarity(left, right) {
  assert(left.length === right.length, 'Cannot compare embedding vectors with different dimensions.');
  let dot = 0;
  let leftNormSquared = 0;
  let rightNormSquared = 0;
  for (let i = 0; i < left.length; i += 1) {
    dot += left[i] * right[i];
    leftNormSquared += left[i] ** 2;
    rightNormSquared += right[i] ** 2;
  }
  return dot / Math.sqrt(leftNormSquared * rightNormSquared);
}

function readElfMachine(filePath) {
  const header = Buffer.alloc(20);
  const fd = fs.openSync(filePath, 'r');
  try {
    fs.readSync(fd, header, 0, header.length, 0);
  } finally {
    fs.closeSync(fd);
  }
  assert(header.subarray(0, 4).equals(Buffer.from([0x7f, 0x45, 0x4c, 0x46])), `${filePath} is not an ELF binary.`);
  assert(header[4] === 2 && header[5] === 1, `${filePath} is not a 64-bit little-endian ELF binary.`);
  return header.readUInt16LE(18);
}

assert(process.platform === 'linux', `Expected Linux, got ${process.platform}.`);
assert(process.arch === 'arm64', `Expected ARM64, got ${process.arch}.`);
assert(process.versions.node.startsWith('24.'), `Expected Node.js 24, got ${process.versions.node}.`);
assert(packageVersion('@huggingface/transformers') === '4.1.0', 'Unexpected Transformers.js version in lockfile.');
assert(packageVersion('onnxruntime-node') === '1.24.3', 'Unexpected ONNX Runtime Node version in lockfile.');
assert(packageVersion('sharp') === '0.34.5', 'Unexpected Sharp version in lockfile.');

// Exercise Sharp's native image pipeline. Importing Transformers.js loads
// Sharp during module initialization, even when this app only embeds text.
const sharpStarted = performance.now();
const sharpPng = await sharp({
  create: { width: 1, height: 1, channels: 3, background: '#ffffff' },
}).png().toBuffer();
assert(sharpPng.length > 0, 'Sharp returned an empty image.');
const sharpInitializationMs = performance.now() - sharpStarted;

assert(typeof onnxRuntime.InferenceSession?.create === 'function', 'ONNX Runtime Node API did not load.');

const modelId = 'Xenova/all-MiniLM-L6-v2';
const modelRevision = '751bff37182d3f1213fa05d7196b954e230abad9';
const modelRoot = path.join(root, 'src', 'intelligence', 'models');
env.localModelPath = `${modelRoot}${path.sep}`;
env.allowLocalModels = true;
env.allowRemoteModels = false;
env.useBrowserCache = false;

const sentences = [
  "Integrate the customer's inventory management platform with the existing ERP system.",
  "Connect the client's stock control software to the current enterprise resource planning platform.",
  'Plan a wellness workshop and send a monthly employee newsletter.',
];

const loadStarted = performance.now();
const extractor = await pipeline('feature-extraction', modelId, {
  revision: modelRevision,
  dtype: 'q8',
  device: 'cpu',
});
const modelLoadMs = performance.now() - loadStarted;

const vectors = [];
const inferenceTimesMs = [];
for (const sentence of sentences) {
  const started = performance.now();
  const output = await extractor(sentence, { pooling: 'mean', normalize: true });
  const vector = output.tolist()[0];
  assert(vector.length === 384, `Expected 384 dimensions, received ${vector.length}.`);
  assert(vector.every(Number.isFinite), 'Embedding contains a non-finite value.');
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  assert(Math.abs(norm - 1) <= 0.001, `Expected a normalized embedding, received norm ${norm}.`);
  vectors.push(vector);
  inferenceTimesMs.push(performance.now() - started);
}

const similarPair = cosineSimilarity(vectors[0], vectors[1]);
const unrelatedPair = cosineSimilarity(vectors[0], vectors[2]);
assert(similarPair > unrelatedPair, 'The paraphrase pair did not rank closer than the unrelated sentence.');

const nativeFiles = process.report.getReport().sharedObjects
  .filter((filePath) => /onnxruntime(?:_binding\.node|\.so(?:\.|$))/.test(filePath));
const bindingPath = nativeFiles.find((filePath) => filePath.endsWith('onnxruntime_binding.node'));
assert(bindingPath, 'The loaded ONNX Runtime native binding was not found in the Node process report.');
assert(readElfMachine(bindingPath) === 183, `ONNX native binding is not AArch64: ${bindingPath}.`);
const runtimeLibraryPath = nativeFiles.find((filePath) => /libonnxruntime\.so(?:\.|$)/.test(filePath));
assert(runtimeLibraryPath, 'The loaded libonnxruntime shared library was not found in the Node process report.');
assert(readElfMachine(runtimeLibraryPath) === 183, `ONNX Runtime shared library is not AArch64: ${runtimeLibraryPath}.`);

console.log(JSON.stringify({
  platform: process.platform,
  architecture: process.arch,
  node: process.version,
  transformers: packageVersion('@huggingface/transformers'),
  onnxruntimeNode: packageVersion('onnxruntime-node'),
  sharp: packageVersion('sharp'),
  sharpNativeInitialization: 'passed',
  sharpInitializationMs: Number(sharpInitializationMs.toFixed(2)),
  onnxRuntimeApiLoad: 'passed',
  nativeBinding: bindingPath,
  nativeBindingElfMachine: 'AArch64 (183)',
  nativeRuntimeLibrary: runtimeLibraryPath,
  runtimeLibraryElfMachine: 'AArch64 (183)',
  model: modelId,
  revision: modelRevision,
  modelLoadMs: Number(modelLoadMs.toFixed(2)),
  tokenizerAndInference: 'passed using local model assets with remote downloads disabled',
  embeddings: vectors.map((vector, index) => ({
    label: index === 2 ? 'unrelated' : `sentence-${String.fromCharCode(65 + index)}`,
    dimensions: vector.length,
    finite: vector.every(Number.isFinite),
    normalized: true,
    inferenceMs: Number(inferenceTimesMs[index].toFixed(2)),
  })),
  cosineSimilarSentences: Number(similarPair.toFixed(6)),
  cosineUnrelatedSentence: Number(unrelatedPair.toFixed(6)),
  similarSentenceRanksCloser: true,
}, null, 2));
