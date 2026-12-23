import fs from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { normalizeNpmBinLaunchers } from './phase3-artifact-integrity.mjs';
import {
  AGENT_CANDIDATE_PROMPT_PATH,
  AGENT_INTEGRITY_ROOT,
  AGENT_PROMPT_REPOSITORY_PATH,
  stageAgentResource,
} from './phase3-agent-resource.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outputDirectory = path.resolve(process.env.PHASE3_CANDIDATE_DIR || path.join(repoRoot, 'phase3-arm64-package', 'function'));
const artifactRoot = path.dirname(outputDirectory);
const reportPath = path.resolve(process.env.PHASE3_REPORT_PATH || path.join(repoRoot, 'phase3-arm64-package-report.json'));
const integrityManifestPath = path.resolve(process.env.PHASE3_INTEGRITY_PATH || path.join(repoRoot, 'phase3-arm64-package-integrity.json'));
assert(
  reportPath === path.join(repoRoot, 'phase3-arm64-package-report.json'),
  'The candidate report must be stored at the repository root, outside the measured Forge application payload.',
);
assert(
  integrityManifestPath === path.join(repoRoot, 'phase3-arm64-package-integrity.json'),
  'The candidate integrity manifest must be stored at the repository root, outside the measured Forge application payload.',
);
const modelRelativePath = path.join('src', 'intelligence', 'models');
const manifestSchemaRelativePath = path.join('out', 'schema');
const onnxRoot = path.join(outputDirectory, 'node_modules', 'onnxruntime-node');
const onnxBinRoot = path.join(onnxRoot, 'bin');
const onnxArm64Directory = path.join(onnxBinRoot, 'napi-v6', 'linux', 'arm64');
const transformersNodeEntry = path.join(repoRoot, 'node_modules', '@huggingface', 'transformers', 'dist', 'transformers.node.mjs');

function comparePaths(left, right) {
  return left < right ? -1 : left > right ? 1 : 0;
}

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

/**
 * Remove only metadata files that the approved audit identified as unused at
 * runtime. This operates on the copied candidate, never the installed source
 * dependencies, and records every byte removed for the final size report.
 */
async function removeApprovedDependencyMetadata(candidateNodeModules) {
  const approvedDeclarationPackages = [
    path.join(candidateNodeModules, '@types', 'node'),
    path.join(candidateNodeModules, '@forge', 'manifest'),
    path.join(candidateNodeModules, '@huggingface', 'transformers'),
  ];
  const result = {
    sourceMapFiles: 0,
    sourceMapBytes: 0,
    declarationFiles: 0,
    declarationBytes: 0,
    declarationBytesByPackage: {},
  };

  async function visit(directory) {
    for (const entry of await fs.readdir(directory, { withFileTypes: true })) {
      const absolutePath = path.join(directory, entry.name);
      if (entry.isDirectory()) {
        await visit(absolutePath);
        continue;
      }
      if (!entry.isFile()) continue;

      const isSourceMap = entry.name.endsWith('.map');
      const declarationPackageIndex = approvedDeclarationPackages.findIndex((packagePath, packageIndex) => {
        const relativeToPackage = path.relative(packagePath, absolutePath);
        const isChild = relativeToPackage !== '' &&
          !relativeToPackage.startsWith(`..${path.sep}`) &&
          relativeToPackage !== '..';
        const isTransformersTypeFile = packageIndex !== 2 || relativeToPackage.split(path.sep)[0] === 'types';
        return isChild && isTransformersTypeFile && !relativeToPackage.split(path.sep).includes('node_modules');
      });
      const isApprovedDeclaration = entry.name.endsWith('.d.ts') && declarationPackageIndex >= 0;
      if (!isSourceMap && !isApprovedDeclaration) continue;

      const sizeBytes = (await fs.stat(absolutePath)).size;
      if (isSourceMap) {
        result.sourceMapFiles += 1;
        result.sourceMapBytes += sizeBytes;
      } else {
        const packageName = ['@types/node', '@forge/manifest', '@huggingface/transformers'][declarationPackageIndex];
        result.declarationFiles += 1;
        result.declarationBytes += sizeBytes;
        result.declarationBytesByPackage[packageName] =
          (result.declarationBytesByPackage[packageName] || 0) + sizeBytes;
      }
      await fs.rm(absolutePath);
    }
  }

  await visit(candidateNodeModules);
  return result;
}

/**
 * Compare JavaScript runtime files in the installed dependency tree with the
 * assembled candidate. Only the already-audited onnxruntime-web package is
 * excluded from this comparison; metadata pruning must remove no JS files.
 */
async function listRuntimeJavaScriptFiles(directory, relativeRoot = directory) {
  const files = new Map();
  for (const entry of await fs.readdir(directory, { withFileTypes: true })) {
    const absolutePath = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      await listRuntimeJavaScriptFiles(absolutePath, relativeRoot).then((nested) => {
        for (const [relativePath, sizeBytes] of nested) files.set(relativePath, sizeBytes);
      });
    } else if (entry.isFile() && /\.(?:cjs|js|mjs)$/.test(entry.name)) {
      const relativePath = path.relative(relativeRoot, absolutePath).split(path.sep).join('/');
      if (relativePath.split('/').includes('onnxruntime-web')) continue;
      files.set(relativePath, (await fs.stat(absolutePath)).size);
    }
  }
  return files;
}

async function listPackageJsonFiles(directory, relativeRoot = directory) {
  const files = new Map();
  for (const entry of await fs.readdir(directory, { withFileTypes: true })) {
    const absolutePath = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      const nested = await listPackageJsonFiles(absolutePath, relativeRoot);
      for (const [relativePath, sizeBytes] of nested) files.set(relativePath, sizeBytes);
    } else if (entry.isFile() && entry.name === 'package.json') {
      const relativePath = path.relative(relativeRoot, absolutePath).split(path.sep).join('/');
      if (relativePath.split('/').includes('onnxruntime-web')) continue;
      files.set(relativePath, (await fs.stat(absolutePath)).size);
    }
  }
  return files;
}

async function assertRuntimeJavaScriptPreserved(sourceNodeModules, candidateNodeModules) {
  const sourceFiles = await listRuntimeJavaScriptFiles(sourceNodeModules);
  const candidateFiles = await listRuntimeJavaScriptFiles(candidateNodeModules);
  const sourcePackageJsonFiles = await listPackageJsonFiles(sourceNodeModules);
  const candidatePackageJsonFiles = await listPackageJsonFiles(candidateNodeModules);
  const missingFiles = [...sourceFiles.keys()].filter((relativePath) => !candidateFiles.has(relativePath));
  const changedFiles = [...sourceFiles].filter(([relativePath, sizeBytes]) =>
    candidateFiles.has(relativePath) && candidateFiles.get(relativePath) !== sizeBytes,
  );
  const missingPackageJson = [...sourcePackageJsonFiles.keys()].filter((relativePath) =>
    !candidatePackageJsonFiles.has(relativePath),
  );
  const changedPackageJson = [...sourcePackageJsonFiles].filter(([relativePath, sizeBytes]) =>
    candidatePackageJsonFiles.has(relativePath) && candidatePackageJsonFiles.get(relativePath) !== sizeBytes,
  );
  assert(
    missingFiles.length === 0 && changedFiles.length === 0 &&
      missingPackageJson.length === 0 && changedPackageJson.length === 0,
    `Candidate dependency files changed unexpectedly. Missing runtime JavaScript: ${missingFiles.join(', ')}; changed runtime JavaScript: ${changedFiles.map(([file]) => file).join(', ')}; missing package.json: ${missingPackageJson.join(', ')}; changed package.json: ${changedPackageJson.map(([file]) => file).join(', ')}`,
  );
  return {
    sourceFiles: sourceFiles.size,
    candidateFiles: candidateFiles.size,
    removedFiles: 0,
    packageJsonFilesPreserved: sourcePackageJsonFiles.size,
  };
}

async function assertCopiedFileIsUnchanged(sourcePath, candidatePath, message) {
  const [sourceStat, candidateStat] = await Promise.all([
    fs.stat(sourcePath).catch(() => null),
    fs.stat(candidatePath).catch(() => null),
  ]);
  assert(sourceStat?.isFile() && candidateStat?.isFile(), message);
  assert(sourceStat.size === candidateStat.size, `${message} (file size changed)`);
  const [sourceBytes, candidateBytes] = await Promise.all([
    fs.readFile(sourcePath),
    fs.readFile(candidatePath),
  ]);
  assert(sourceBytes.equals(candidateBytes), `${message} (file contents changed)`);
}

async function directoryFingerprint(directory) {
  const digest = createHash('sha256');
  let files = 0;
  async function visit(current) {
    const entries = await fs.readdir(current, { withFileTypes: true });
    entries.sort((left, right) => comparePaths(left.name, right.name));
    for (const entry of entries) {
      const absolutePath = path.join(current, entry.name);
      if (entry.isDirectory()) {
        await visit(absolutePath);
      } else if (entry.isFile()) {
        digest.update(path.relative(directory, absolutePath).split(path.sep).join('/'));
        digest.update(await fs.readFile(absolutePath));
        files += 1;
      }
    }
  }
  await visit(directory);
  return { files, sha256: digest.digest('hex') };
}

/**
 * Record every regular file and symbolic link in a package directory. The
 * resulting manifest lets a developer prove that the downloaded Actions
 * artifact is byte-for-byte the candidate that passed ARM64 validation.
 */
async function directoryIntegrity(directory) {
  const files = [];
  const symbolicLinks = [];
  let bytes = 0;

  async function visit(current) {
    const entries = await fs.readdir(current, { withFileTypes: true });
    entries.sort((left, right) => comparePaths(left.name, right.name));

    for (const entry of entries) {
      const absolutePath = path.join(current, entry.name);
      const relativePath = path.relative(directory, absolutePath).split(path.sep).join('/');

      if (entry.isDirectory()) {
        await visit(absolutePath);
      } else if (entry.isSymbolicLink()) {
        symbolicLinks.push({ path: relativePath, target: await fs.readlink(absolutePath) });
      } else if (entry.isFile()) {
        const stat = await fs.stat(absolutePath);
        const hash = createHash('sha256');
        await new Promise((resolve, reject) => {
          const stream = createReadStream(absolutePath);
          stream.on('data', (chunk) => hash.update(chunk));
          stream.on('error', reject);
          stream.on('end', resolve);
        });
        files.push({ path: relativePath, sizeBytes: stat.size, sha256: hash.digest('hex') });
        bytes += stat.size;
      }
    }
  }

  await visit(directory);
  files.sort((left, right) => comparePaths(left.path, right.path));
  symbolicLinks.sort((left, right) => comparePaths(left.path, right.path));
  return { fileCount: files.length, bytes, files, symbolicLinks };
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
assert(
  path.relative(repoRoot, outputDirectory).split(path.sep).join('/') === 'phase3-arm64-package/function',
  'Candidate output must use the Forge manifest function package path: phase3-arm64-package/function.',
);
const resolverBundlePath = path.join(outputDirectory, 'index.js');
const resolverBundleStat = await fs.stat(resolverBundlePath).catch(() => null);
assert(resolverBundleStat?.isFile() && resolverBundleStat.size > 0, 'The bundled Forge resolver entrypoint index.js is missing or empty.');
const resolverBundleSource = await fs.readFile(resolverBundlePath, 'utf8');
const manifestSource = await fs.readFile(path.join(repoRoot, 'manifest.yml'), 'utf8');
const resolverSource = await fs.readFile(path.join(repoRoot, 'src', 'index.js'), 'utf8');
assert(/handler:\s*index\.handler/.test(manifestSource), 'The Forge manifest no longer points to index.handler.');
assert(/bundler:\s*manual@2026/.test(manifestSource), 'The Forge manifest must use manual@2026 packaging.');
assert(/path:\s*phase3-arm64-package\/function/.test(manifestSource), 'The manifest function path does not match the validated candidate.');
assert(/path:\s*phase3-arm64-package\/resources\/main/.test(manifestSource), 'The manifest Custom UI path does not match the validated candidate.');
assert(/memoryMB:\s*512/.test(manifestSource), 'The initial hosted model runtime allocation must be 512 MB.');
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
const sourceNodeModules = path.join(repoRoot, 'node_modules');
await fs.cp(path.join(repoRoot, 'node_modules'), path.join(outputDirectory, 'node_modules'), {
  recursive: true,
  filter: (sourcePath) => !sourcePath.split(path.sep).includes('onnxruntime-web'),
});
const normalizedNpmBinLaunchers = await normalizeNpmBinLaunchers(
  path.join(outputDirectory, 'node_modules'),
  sourceNodeModules,
);
await fs.cp(path.join(repoRoot, modelRelativePath), path.join(outputDirectory, modelRelativePath), { recursive: true });
const uiResourcePath = path.join(repoRoot, 'static', 'hello-world', 'build');
assert(await fs.stat(uiResourcePath).catch(() => null), 'The existing Custom UI resource must be built before candidate assembly.');
const artifactUiResourcePath = path.join(artifactRoot, 'resources', 'main');
await fs.cp(uiResourcePath, artifactUiResourcePath, { recursive: true });
const uiEntryPoint = path.join(artifactUiResourcePath, 'index.html');
assert((await fs.stat(uiEntryPoint).catch(() => null))?.isFile(), 'The candidate Custom UI resource is missing index.html.');

// Stage the complete Rovo Agent prompt resource using the path declared in
// manifest.yml. The candidate keeps the repository-relative path
// `resource/agent/**`, so its manifest resource declaration resolves inside
// the candidate and the prompt is covered by integrity verification, size
// measurement, and secret scanning.
const stagedAgentResource = await stageAgentResource({
  sourceRoot: repoRoot,
  candidateRoot: artifactRoot,
  manifestText: manifestSource,
});
const agentResourcePath = stagedAgentResource.candidateResolution.resourceRoot;
assert(
  stagedAgentResource.candidateFile === AGENT_CANDIDATE_PROMPT_PATH.slice(
    'phase3-arm64-package/'.length,
  ),
  `The Agent prompt was not staged at the expected relative path: ${stagedAgentResource.candidateFile}`,
);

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

const candidateNodeModules = path.join(outputDirectory, 'node_modules');
const metadataPruning = await removeApprovedDependencyMetadata(candidateNodeModules);
const runtimeJavaScriptPreservation = await assertRuntimeJavaScriptPreserved(sourceNodeModules, candidateNodeModules);

// The Forge manifest package uses these JSON schemas at runtime. Declaration
// files are removed from the candidate, but the schemas and package metadata
// must remain byte-for-byte intact.
const requiredForgeSchemaFiles = [
  'manifest-schema.json',
  'basic-manifest-schema.json',
  'display-conditions-schema.json',
];
for (const schemaName of requiredForgeSchemaFiles) {
  await assertCopiedFileIsUnchanged(
    path.join(repoRoot, 'node_modules', '@forge', 'manifest', manifestSchemaRelativePath, schemaName),
    path.join(candidateNodeModules, '@forge', 'manifest', manifestSchemaRelativePath, schemaName),
    `Required Forge manifest schema is missing or changed: ${schemaName}`,
  );
}
for (const packageName of ['@types/node', '@forge/manifest', '@huggingface/transformers']) {
  await assertCopiedFileIsUnchanged(
    path.join(sourceNodeModules, packageName, 'package.json'),
    path.join(candidateNodeModules, packageName, 'package.json'),
    `Required package.json is missing or changed for ${packageName}`,
  );
}
const unresolvedAfterMetadataPruning = requiredModules.filter((moduleName) => {
  try {
    candidateRequire.resolve(moduleName);
    return false;
  } catch {
    return true;
  }
});
assert(
  unresolvedAfterMetadataPruning.length === 0,
  `Runtime modules became unresolved after candidate metadata pruning: ${unresolvedAfterMetadataPruning.join(', ')}`,
);

const sharpFiles = [
  path.join(outputDirectory, 'node_modules', '@img', 'sharp-linux-arm64'),
  path.join(outputDirectory, 'node_modules', '@img', 'sharp-libvips-linux-arm64'),
];
for (const sharpFile of sharpFiles) {
  const stat = await fs.stat(sharpFile).catch(() => null);
  assert(stat?.isDirectory(), `Required Linux ARM64 Sharp package is missing: ${sharpFile}`);
  assert((await directoryBytes(sharpFile)).bytes > 0, `Required Linux ARM64 Sharp package is empty: ${sharpFile}`);
}
for (const nativeFile of [
  path.join(onnxArm64Directory, 'onnxruntime_binding.node'),
  path.join(onnxArm64Directory, 'libonnxruntime.so.1'),
]) {
  assert(await fs.stat(nativeFile).catch(() => null), `Required Linux ARM64 ONNX Runtime file is missing: ${nativeFile}`);
}

const sourceModelAssets = await directoryBytes(path.join(repoRoot, modelRelativePath));
const candidateModelAssets = await directoryBytes(path.join(outputDirectory, modelRelativePath));
const sourceModelFingerprint = await directoryFingerprint(path.join(repoRoot, modelRelativePath));
const candidateModelFingerprint = await directoryFingerprint(path.join(outputDirectory, modelRelativePath));
assert(
  sourceModelAssets.bytes === candidateModelAssets.bytes &&
    sourceModelAssets.files === candidateModelAssets.files &&
    sourceModelFingerprint.sha256 === candidateModelFingerprint.sha256,
  'The candidate model and tokenizer assets do not exactly match the checked-in source assets.',
);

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
const agentResource = await directoryBytes(agentResourcePath);
const manifestBytes = (await fs.stat(path.join(repoRoot, 'manifest.yml'))).size;
const measuredAppPayloadBytes =
  candidateFiles.bytes + uiResource.bytes + agentResource.bytes + manifestBytes;
const measuredAppPayloadFiles =
  candidateFiles.files + uiResource.files + agentResource.files + 1;
const functionIntegrity = await directoryIntegrity(outputDirectory);
const uiIntegrity = await directoryIntegrity(artifactUiResourcePath);
const agentIntegrity = await directoryIntegrity(agentResourcePath);
assert(
  functionIntegrity.symbolicLinks.length === 0 &&
    uiIntegrity.symbolicLinks.length === 0 &&
    agentIntegrity.symbolicLinks.length === 0,
  `Normalize all package symlinks before integrity generation; remaining: ${[
    ...functionIntegrity.symbolicLinks.map((link) => `function/${link.path}`),
    ...uiIntegrity.symbolicLinks.map((link) => `resources/main/${link.path}`),
    ...agentIntegrity.symbolicLinks.map((link) => `resource/agent/${link.path}`),
  ].join(', ')}`,
);
assert(
  functionIntegrity.fileCount === candidateFiles.files && functionIntegrity.bytes === candidateFiles.bytes,
  'Function integrity inventory does not match the measured function candidate.',
);
assert(
  uiIntegrity.fileCount === uiResource.files && uiIntegrity.bytes === uiResource.bytes,
  'Custom UI integrity inventory does not match the measured UI resource.',
);
assert(
  agentIntegrity.fileCount === agentResource.files && agentIntegrity.bytes === agentResource.bytes,
  'Agent resource integrity inventory does not match the measured Agent prompt resource.',
);
assert(
  agentIntegrity.files.some((file) => file.path === 'prompts/dealbridge-agent-prompt.txt'),
  `The Agent prompt is missing from the candidate integrity inventory: ${AGENT_PROMPT_REPOSITORY_PATH}`,
);
const integrityManifest = {
  schemaVersion: 1,
  directories: {
    function: {
      root: 'phase3-arm64-package/function',
      ...functionIntegrity,
      hiddenFiles: functionIntegrity.files.filter((file) => file.path.split('/').some((segment) => segment.startsWith('.'))),
      hiddenSymbolicLinks: functionIntegrity.symbolicLinks.filter((link) => link.path.split('/').some((segment) => segment.startsWith('.'))),
    },
    ui: {
      root: 'phase3-arm64-package/resources/main',
      ...uiIntegrity,
      hiddenFiles: uiIntegrity.files.filter((file) => file.path.split('/').some((segment) => segment.startsWith('.'))),
      hiddenSymbolicLinks: uiIntegrity.symbolicLinks.filter((link) => link.path.split('/').some((segment) => segment.startsWith('.'))),
    },
    agent: {
      root: AGENT_INTEGRITY_ROOT,
      ...agentIntegrity,
      hiddenFiles: agentIntegrity.files.filter((file) => file.path.split('/').some((segment) => segment.startsWith('.'))),
      hiddenSymbolicLinks: agentIntegrity.symbolicLinks.filter((link) => link.path.split('/').some((segment) => segment.startsWith('.'))),
    },
  },
  model: {
    relativePath: modelRelativePath.split(path.sep).join('/'),
    fileCount: candidateModelAssets.files,
    bytes: candidateModelAssets.bytes,
    treeSha256: candidateModelFingerprint.sha256,
  },
};
const integrityManifestText = `${JSON.stringify(integrityManifest, null, 2)}\n`;
await fs.writeFile(integrityManifestPath, integrityManifestText);
const integrityManifestSha256 = createHash('sha256').update(integrityManifestText).digest('hex');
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
  unresolvedModulesAfterMetadataPruning: unresolvedAfterMetadataPruning,
  runtimeJavaScriptPreservation,
  normalizedNpmBinLaunchers,
  requiredForgeSchemaFiles,
  metadataPruning,
  forbiddenArtifacts: forbiddenArtifacts,
  modelAssetBytes: modelAssets.bytes,
  sharpNativeBytes: sharpNative,
  onnxNativeBytes: onnxNative.bytes,
  productionDependencyBytes: productionDependencies.bytes,
  functionCandidateBytes: candidateFiles.bytes,
  functionCandidateFiles: candidateFiles.files,
  uiResourceBytes: uiResource.bytes,
  uiResourceFiles: uiResource.files,
  agentResourceRoot: AGENT_INTEGRITY_ROOT,
  agentPromptPath: AGENT_CANDIDATE_PROMPT_PATH,
  agentResourceBytes: agentResource.bytes,
  agentResourceFiles: agentResource.files,
  manifestBytes,
  measuredAppPayloadBytes,
  measuredAppPayloadFiles,
  withinForge100MB: measuredAppPayloadBytes <= 100_000_000,
  integrityManifest: { file: path.basename(integrityManifestPath), bytes: Buffer.byteLength(integrityManifestText), sha256: integrityManifestSha256 },
  modelAssetTreeSha256: candidateModelFingerprint.sha256,
  sizeMeasurementNote: 'Measured filesystem payload: manual function directory + built UI resource + staged Agent prompt resource + unchanged manifest; excludes Forge archive metadata and is not a Forge-produced package size.',
  candidatePath: outputDirectory,
  artifactRoot,
};
await fs.writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report, null, 2));
