import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outputDirectory = path.resolve(process.env.PHASE3_CANDIDATE_DIR || path.join(tmpdir(), 'dealbridge-phase3-arm64-package', 'function'));
const artifactRoot = path.dirname(outputDirectory);
const reportPath = path.resolve(process.env.PHASE3_REPORT_PATH || path.join(repoRoot, 'phase3-arm64-package-report.json'));
const modelRelativePath = path.join('src', 'intelligence', 'models');
const onnxRoot = path.join(outputDirectory, 'node_modules', 'onnxruntime-node');
const onnxBinRoot = path.join(onnxRoot, 'bin');
const onnxArm64Directory = path.join(onnxBinRoot, 'napi-v6', 'linux', 'arm64');
const transformersNodeEntry = path.join(repoRoot, 'node_modules', '@huggingface', 'transformers', 'dist', 'transformers.node.mjs');

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

async function directoryBytes(directory) {
  let bytes = 0;
  let files = 0;
  const entries = await fs.readdir(directory, { withFileTypes: true });
  for (const entry of entries) {
    const absolutePath = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      const nested = await directoryBytes(absolutePath);
      bytes += nested.bytes;
      files += nested.files;
    } else if (entry.isFile()) {
      const stat = await fs.stat(absolutePath);
      bytes += stat.size;
      files += 1;
    }
  }
  return { bytes, files };
}

async function removeOtherOnnxPlatforms() {
  const napiDirectory = path.join(onnxBinRoot, 'napi-v6');
  assert(await fs.stat(onnxArm64Directory).catch(() => null), 'Linux ARM64 ONNX Runtime binaries are missing from the clean npm install.');
  for (const platformEntry of await fs.readdir(napiDirectory, { withFileTypes: true })) {
    const platformPath = path.join(napiDirectory, platformEntry.name);
    if (platformEntry.name !== 'linux') {
      await fs.rm(platformPath, { recursive: true, force: true });
      continue;
    }
    for (const architectureEntry of await fs.readdir(platformPath, { withFileTypes: true })) {
      if (architectureEntry.name !== 'arm64') {
        await fs.rm(path.join(platformPath, architectureEntry.name), { recursive: true, force: true });
      }
    }
  }
  for (const entry of await fs.readdir(onnxBinRoot, { withFileTypes: true })) {
    if (entry.name !== 'napi-v6') {
      await fs.rm(path.join(onnxBinRoot, entry.name), { recursive: true, force: true });
    }
  }
}

async function findForbiddenArtifacts(directory) {
  const matches = [];
  async function visit(current) {
    for (const entry of await fs.readdir(current, { withFileTypes: true })) {
      const absolutePath = path.join(current, entry.name);
      if (entry.isDirectory()) {
        if (/^(win32|darwin|win|macos)$/i.test(entry.name)) matches.push(absolutePath);
        await visit(absolutePath);
      } else if (entry.isFile() && /\.(dll|exe)$/i.test(entry.name)) {
        matches.push(absolutePath);
      }
    }
  }
  await visit(directory);
  return matches;
}

assert(process.platform === 'linux' && process.arch === 'arm64', 'Candidate assembly must run on Linux ARM64.');
const resolverBundlePath = path.join(outputDirectory, 'index.js');
const resolverBundleStat = await fs.stat(resolverBundlePath).catch(() => null);
assert(resolverBundleStat?.isFile() && resolverBundleStat.size > 0, 'The bundled Forge resolver entrypoint index.js is missing or empty.');
const resolverBundleSource = await fs.readFile(resolverBundlePath, 'utf8');
const manifestSource = await fs.readFile(path.join(repoRoot, 'manifest.yml'), 'utf8');
const resolverSource = await fs.readFile(path.join(repoRoot, 'src', 'index.js'), 'utf8');
assert(/handler:\s*index\.handler/.test(manifestSource), 'The Forge manifest no longer points to index.handler.');
assert(/export\s+const\s+handler\s*=\s*resolver\.getDefinitions\s*\(/.test(resolverSource), 'The source resolver does not export the expected Forge handler.');
assert(/\bhandler\b/.test(resolverBundleSource), 'The bundled entrypoint does not contain the expected handler export.');

// The Node-specific Transformers.js bundle has no external import or require
// for onnxruntime-web; its WebGPU implementation is embedded in this bundle.
// Verify that package-level assumption before excluding the standalone Web
// runtime, which otherwise contributes large, unused browser/WASM assets.
const nodeEntrySource = await fs.readFile(transformersNodeEntry, 'utf8');
const externalWebRuntimeImport = /(?:\bfrom\s*|\bimport\s*\(|\brequire\s*\()\s*['"]onnxruntime-web(?:\/[^'"]*)?['"]/m;
assert(!externalWebRuntimeImport.test(nodeEntrySource), 'Transformers.js Node entrypoint has an external ONNX Runtime Web import; refusing to prune it.');

await fs.mkdir(outputDirectory, { recursive: true });
await fs.cp(path.join(repoRoot, 'node_modules'), path.join(outputDirectory, 'node_modules'), {
  recursive: true,
  filter: (sourcePath) => !sourcePath.split(path.sep).includes('onnxruntime-web'),
});
await fs.cp(path.join(repoRoot, modelRelativePath), path.join(outputDirectory, modelRelativePath), { recursive: true });
const uiResourcePath = path.join(repoRoot, 'static', 'hello-world', 'build');
assert(await fs.stat(uiResourcePath).catch(() => null), 'The existing Custom UI resource must be built before candidate assembly.');
const artifactUiResourcePath = path.join(artifactRoot, 'resources', 'main');
await fs.cp(uiResourcePath, artifactUiResourcePath, { recursive: true });

const runtimePackage = {
  name: 'dealbridge-forge-manual-arm64-candidate',
  private: true,
  version: '1.0.0',
  main: 'index.js',
  dependencies: {
    '@forge/api': '^8.6.0',
    '@forge/kvs': '^2.1.3',
    '@forge/llm': '^1.1.1',
    '@forge/resolver': '2.0.2',
    '@huggingface/transformers': '4.1.0',
  },
};
await fs.writeFile(path.join(outputDirectory, 'package.json'), `${JSON.stringify(runtimePackage, null, 2)}\n`);

await removeOtherOnnxPlatforms();

const candidateRequire = createRequire(path.join(outputDirectory, 'index.js'));
const requiredModules = [
  '@forge/api',
  '@forge/kvs',
  '@forge/llm',
  '@forge/resolver',
  '@huggingface/transformers',
  'onnxruntime-node',
  'sharp',
];
const missingModules = [];
for (const moduleName of requiredModules) {
  try {
    candidateRequire.resolve(moduleName);
  } catch {
    missingModules.push(moduleName);
  }
}
assert(missingModules.length === 0, `Missing required runtime modules: ${missingModules.join(', ')}`);

const sharpFiles = [
  path.join(outputDirectory, 'node_modules', '@img', 'sharp-linux-arm64'),
  path.join(outputDirectory, 'node_modules', '@img', 'sharp-libvips-linux-arm64'),
];
for (const sharpFile of sharpFiles) {
  assert(await fs.stat(sharpFile).catch(() => null), `Required Linux ARM64 Sharp package is missing: ${sharpFile}`);
}

// Run the existing embedding implementation from the candidate directory so
// its normal process.cwd()-relative asset path and candidate node_modules are
// exercised. Remove this temporary verification copy before measuring/upload.
const embeddingsSource = await fs.readFile(path.join(repoRoot, 'src', 'intelligence', 'embeddings.js'), 'utf8');
const temporaryEmbeddingModule = path.join(outputDirectory, '.phase3-embeddings-check.mjs');
const temporaryCheckModule = path.join(outputDirectory, '.phase3-candidate-check.mjs');
await fs.writeFile(temporaryEmbeddingModule, embeddingsSource);
await fs.writeFile(temporaryCheckModule, `
import sharp from 'sharp';
import { generateEmbedding } from './.phase3-embeddings-check.mjs';
const imageBytes = await sharp({ create: { width: 1, height: 1, channels: 3, background: '#fff' } }).png().toBuffer();
if (!imageBytes.length) throw new Error('Candidate Sharp initialization returned no data.');
const runtime = await import('onnxruntime-node');
if (typeof runtime.InferenceSession?.create !== 'function') throw new Error('Candidate ONNX Runtime API is missing.');
const a = await generateEmbedding("Integrate the customer's inventory management platform with the existing ERP system.");
const b = await generateEmbedding("Connect the client's stock control software to the current enterprise resource planning platform.");
const unrelated = await generateEmbedding('Plan a wellness workshop and send a monthly employee newsletter.');
if (![a, b, unrelated].every((vector) => vector.length === 384 && vector.every(Number.isFinite))) throw new Error('Candidate generated invalid embeddings.');
const cosine = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
if (!(cosine(a, b) > cosine(a, unrelated))) throw new Error('Candidate semantic ranking check failed.');
console.log(JSON.stringify({ candidateSharp: 'passed', candidateOnnxRuntime: 'passed', candidateModelInference: 'passed', dimensions: 384, similarRanksCloser: true }));
`);

const validation = spawnSync(process.execPath, [temporaryCheckModule], {
  cwd: outputDirectory,
  encoding: 'utf8',
  env: { ...process.env, NODE_OPTIONS: '' },
});
assert(validation.status === 0, `Candidate runtime validation failed:\n${validation.stdout}\n${validation.stderr}`);
process.stdout.write(validation.stdout);
await fs.rm(temporaryEmbeddingModule, { force: true });
await fs.rm(temporaryCheckModule, { force: true });

const forbiddenArtifacts = await findForbiddenArtifacts(outputDirectory);
assert(forbiddenArtifacts.length === 0, `Candidate contains Windows/macOS or executable artifacts: ${forbiddenArtifacts.join(', ')}`);

const onnxNative = await directoryBytes(onnxArm64Directory);
const sharpNative = (await Promise.all(sharpFiles.map(directoryBytes))).reduce((sum, size) => sum + size.bytes, 0);
const modelAssets = await directoryBytes(path.join(outputDirectory, modelRelativePath));
const productionDependencies = await directoryBytes(path.join(outputDirectory, 'node_modules'));
const candidateFiles = await directoryBytes(outputDirectory);
const uiResource = await directoryBytes(artifactUiResourcePath);
const manifestBytes = (await fs.stat(path.join(repoRoot, 'manifest.yml'))).size;
const measuredAppPayloadBytes = candidateFiles.bytes + uiResource.bytes + manifestBytes;
const measuredAppPayloadFiles = candidateFiles.files + uiResource.files + 1;
const transformersPackage = JSON.parse(await fs.readFile(path.join(outputDirectory, 'node_modules', '@huggingface', 'transformers', 'package.json'), 'utf8'));
const onnxPackage = JSON.parse(await fs.readFile(path.join(outputDirectory, 'node_modules', 'onnxruntime-node', 'package.json'), 'utf8'));
const sharpPackage = JSON.parse(await fs.readFile(path.join(outputDirectory, 'node_modules', 'sharp', 'package.json'), 'utf8'));

const report = {
  status: 'assembled-and-validated-locally-on-runner',
  platform: process.platform,
  architecture: process.arch,
  node: process.version,
  dependencyVersions: {
    transformers: transformersPackage.version,
    onnxruntimeNode: onnxPackage.version,
    sharp: sharpPackage.version,
  },
  resolverEntrypoint: 'index.js (static checks confirm non-empty bundle, manifest index.handler mapping, and resolver handler export)',
  forgeResolverRuntimeExecution: 'not run; Forge runtime is unavailable in standalone Node.js',
  runtimeDependencyResolution: 'static Node resolution checks only; the Forge resolver is not loaded',
  modelAssetPath: modelRelativePath,
  excludedRuntimePackage: 'onnxruntime-web (no external import in Transformers.js Node entrypoint; candidate inference passed without it)',
  excludedPlatformBinaries: 'All onnxruntime-node binary directories except napi-v6/linux/arm64',
  unresolvedDirectRuntimeModules: missingModules,
  forbiddenArtifacts: forbiddenArtifacts,
  modelAssetBytes: modelAssets.bytes,
  sharpNativeBytes: sharpNative,
  onnxNativeBytes: onnxNative.bytes,
  productionDependencyBytes: productionDependencies.bytes,
  functionCandidateBytes: candidateFiles.bytes,
  functionCandidateFiles: candidateFiles.files,
  uiResourceBytes: uiResource.bytes,
  manifestBytes,
  measuredAppPayloadBytes,
  measuredAppPayloadFiles,
  withinForge100MB: measuredAppPayloadBytes <= 100_000_000,
  sizeMeasurementNote: 'Measured filesystem payload: manual function directory + built UI resource + unchanged manifest; excludes Forge archive metadata and is not a Forge-produced package size.',
  candidatePath: outputDirectory,
  artifactRoot,
};
await fs.writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report, null, 2));
