import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { compareDirectoryToManifest } from './phase3-artifact-integrity.mjs';
import {
  AGENT_PROMPT_REPOSITORY_PATH,
  resolveAgentPromptFromManifest,
  verifyAgentResourceArtifact,
} from './phase3-agent-resource.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const artifactRoot = path.resolve(process.env.PHASE3_ARTIFACT_DIR || path.join(repoRoot, 'phase3-arm64-package'));
const functionRoot = path.join(artifactRoot, 'function');
const uiRoot = path.join(artifactRoot, 'resources', 'main');
const reportPath = path.resolve(process.env.PHASE3_REPORT_PATH || path.join(repoRoot, 'phase3-arm64-package-report.json'));
const integrityPath = path.resolve(process.env.PHASE3_INTEGRITY_PATH || path.join(repoRoot, 'phase3-arm64-package-integrity.json'));

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function comparePaths(left, right) {
  return left < right ? -1 : left > right ? 1 : 0;
}

async function inventory(directory) {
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
        const contents = await fs.readFile(absolutePath);
        const sizeBytes = contents.length;
        files.push({
          path: relativePath,
          sizeBytes,
          sha256: createHash('sha256').update(contents).digest('hex'),
        });
        bytes += sizeBytes;
      }
    }
  }

  await visit(directory);
  return { fileCount: files.length, bytes, files, symbolicLinks };
}

async function directoryFingerprint(directory) {
  const digest = createHash('sha256');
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
      }
    }
  }
  await visit(directory);
  return digest.digest('hex');
}

async function verifyDirectory(label, directory, expected, reportFileCount, reportBytes) {
  await fs.access(directory);
  const comparison = await compareDirectoryToManifest(directory, expected);
  if (!comparison.valid) {
    const details = [];
    if (comparison.missing.length) details.push(`missing: ${comparison.missing.join(', ')}`);
    if (comparison.unexpected.length) details.push(`unexpected: ${comparison.unexpected.join(', ')}`);
    if (comparison.modified.length) details.push(`modified (size/hash): ${comparison.modified.map((file) => file.path).join(', ')}`);
    if (comparison.missingLinks.length) details.push(`missing symbolic links: ${comparison.missingLinks.join(', ')}`);
    if (comparison.unexpectedLinks.length) details.push(`unexpected symbolic links: ${comparison.unexpectedLinks.join(', ')}`);
    if (comparison.modifiedLinks.length) details.push(`modified symbolic links: ${comparison.modifiedLinks.join(', ')}`);
    if (comparison.actual.fileCount !== expected.fileCount) details.push(`file count expected ${expected.fileCount}, found ${comparison.actual.fileCount}`);
    if (comparison.actual.bytes !== expected.bytes) details.push(`bytes expected ${expected.bytes}, found ${comparison.actual.bytes}`);
    throw new Error(`${label} integrity mismatch: ${details.join('; ')}`);
  }
  assert(comparison.actual.fileCount === reportFileCount, `${label} file count differs from candidate report: expected ${reportFileCount}, found ${comparison.actual.fileCount}.`);
  assert(comparison.actual.bytes === reportBytes, `${label} byte count differs from candidate report: expected ${reportBytes}, found ${comparison.actual.bytes}.`);
  return comparison.actual;
}

const [reportText, integrityText, manifestText] = await Promise.all([
  fs.access(reportPath).then(() => fs.readFile(reportPath, 'utf8')).catch(() => {
    throw new Error(`Candidate report is missing: ${reportPath}`);
  }),
  fs.access(integrityPath).then(() => fs.readFile(integrityPath, 'utf8')).catch(() => {
    throw new Error(`SHA-256 integrity manifest is missing: ${integrityPath}. This artifact cannot be verified.`);
  }),
  fs.readFile(path.join(repoRoot, 'manifest.yml'), 'utf8'),
]);
const report = JSON.parse(reportText);
const integrity = JSON.parse(integrityText);

assert(integrity.schemaVersion === 1, 'Unsupported artifact integrity manifest version.');
assert(integrity.directories.function.root === 'phase3-arm64-package/function', 'Integrity manifest function root does not match the Forge package path.');
assert(integrity.directories.ui.root === 'phase3-arm64-package/resources/main', 'Integrity manifest UI root does not match the Forge resource path.');
assert(integrity.directories.agent?.root === 'phase3-arm64-package/resource/agent', 'Integrity manifest Agent resource root does not match the Forge prompt resource path.');
assert(report.integrityManifest?.file === path.basename(integrityPath), 'Candidate report does not reference the expected integrity manifest.');
assert(report.integrityManifest.sha256 === createHash('sha256').update(integrityText).digest('hex'), 'Integrity manifest SHA-256 differs from the candidate report.');
assert(report.unresolvedDirectRuntimeModules.length === 0 && report.unresolvedModulesAfterMetadataPruning.length === 0, 'Candidate report records unresolved runtime modules.');
assert(report.runtimeJavaScriptPreservation?.removedFiles === 0, 'Candidate report indicates runtime JavaScript was removed.');
assert(report.forbiddenArtifacts?.length === 0, 'Candidate report records forbidden platform or executable files.');
assert(/bundler:\s*manual@2026[\s\S]*?path:\s*phase3-arm64-package\/function/.test(manifestText), 'Manifest function package settings do not target this artifact.');
assert(/key:\s*main[\s\S]*?path:\s*phase3-arm64-package\/resources\/main[\s\S]*?bundler:\s*manual@2026/.test(manifestText), 'Manifest Custom UI settings do not target this artifact.');
assert(/key:\s*resolver[\s\S]*?handler:\s*index\.handler/.test(manifestText), 'Manifest resolver handler is not index.handler.');
assert(/key:\s*dealbridge-hello-world-page[\s\S]*?resource:\s*main[\s\S]*?resolver:[\s\S]*?function:\s*resolver/.test(manifestText), 'Existing Jira global page no longer references the main resource and resolver.');

const functionInventory = await verifyDirectory(
  'Function package',
  functionRoot,
  integrity.directories.function,
  report.functionCandidateFiles,
  report.functionCandidateBytes,
);
assert(
  integrity.directories.function.files.some((file) => file.path === 'node_modules/.package-lock.json'),
  'The npm hidden lockfile is missing from the candidate integrity manifest.',
);
const uiInventory = await verifyDirectory(
  'Custom UI resource',
  uiRoot,
  integrity.directories.ui,
  report.uiResourceFiles,
  report.uiResourceBytes,
);

assert(await fs.stat(path.join(functionRoot, 'index.js')).then((stat) => stat.size > 0), 'Resolver bundle is missing or empty.');
assert(await fs.stat(path.join(uiRoot, 'index.html')).then((stat) => stat.size > 0), 'Custom UI index.html is missing or empty.');

const agentInventory = await verifyAgentResourceArtifact({
  candidateRoot: artifactRoot,
  integrity,
  manifestText,
});
assert(
  agentInventory.promptPath === 'resource/agent/prompts/dealbridge-agent-prompt.txt',
  `Candidate Agent prompt path does not match the manifest resource declaration: ${agentInventory.promptPath}`,
);
assert(
  Number.isInteger(report.agentResourceFiles) &&
    report.agentResourceFiles === agentInventory.fileCount,
  `Agent resource file count differs from candidate report: expected ${report.agentResourceFiles}, found ${agentInventory.fileCount}.`,
);
assert(
  Number.isInteger(report.agentResourceBytes) &&
    report.agentResourceBytes === agentInventory.bytes,
  `Agent resource byte count differs from candidate report: expected ${report.agentResourceBytes}, found ${agentInventory.bytes}.`,
);
const [repositoryPrompt, candidatePrompt] = await Promise.all([
  fs.readFile(
    resolveAgentPromptFromManifest(manifestText, repoRoot).promptFilePath,
  ),
  fs.readFile(path.join(artifactRoot, agentInventory.promptPath)),
]);
assert(
  repositoryPrompt.equals(candidatePrompt),
  `Candidate Agent prompt differs from the repository prompt resource: ${AGENT_PROMPT_REPOSITORY_PATH}`,
);

const requiredModules = ['@forge/api', '@forge/kvs', '@forge/llm', '@forge/resolver', '@huggingface/transformers', 'onnxruntime-node', 'sharp'];
const candidateRequire = createRequire(path.join(functionRoot, 'index.js'));
for (const moduleName of requiredModules) candidateRequire.resolve(moduleName);

async function readElfMachine(filePath) {
  const header = Buffer.alloc(20);
  const file = await fs.open(filePath, 'r');
  try {
    await file.read(header, 0, header.length, 0);
  } finally {
    await file.close();
  }
  assert(header.subarray(0, 4).equals(Buffer.from([0x7f, 0x45, 0x4c, 0x46])), `${filePath} is not an ELF binary.`);
  assert(header[4] === 2 && header[5] === 1, `${filePath} is not a 64-bit little-endian ELF binary.`);
  return header.readUInt16LE(18);
}

const nativeDirectories = [
  path.join(functionRoot, 'node_modules', 'onnxruntime-node', 'bin', 'napi-v6', 'linux', 'arm64'),
  path.join(functionRoot, 'node_modules', '@img', 'sharp-linux-arm64'),
  path.join(functionRoot, 'node_modules', '@img', 'sharp-libvips-linux-arm64'),
];
const nativeFiles = [];
async function collectNativeFiles(directory) {
  for (const entry of await fs.readdir(directory, { withFileTypes: true })) {
    const absolutePath = path.join(directory, entry.name);
    if (entry.isDirectory()) await collectNativeFiles(absolutePath);
    else if (entry.isFile() && (entry.name.endsWith('.node') || entry.name.includes('.so'))) nativeFiles.push(absolutePath);
  }
}
for (const directory of nativeDirectories) {
  await fs.access(directory);
  await collectNativeFiles(directory);
}
assert(nativeFiles.length > 0, 'Required ARM64 ONNX Runtime and Sharp native files are missing.');
for (const nativeFile of nativeFiles) assert(await readElfMachine(nativeFile) === 183, `${nativeFile} is not AArch64.`);

const modelRoot = path.join(functionRoot, 'src', 'intelligence', 'models');
const modelSize = await inventory(modelRoot);
const modelFingerprint = await directoryFingerprint(modelRoot);
assert(modelSize.fileCount === integrity.model.fileCount && modelSize.bytes === integrity.model.bytes, 'Packaged model asset count or size differs from the integrity manifest.');
assert(modelFingerprint === integrity.model.treeSha256 && modelFingerprint === report.modelAssetTreeSha256, 'Packaged model assets differ from the recorded SHA-256 fingerprint.');

const packageEntries = await fs.readdir(artifactRoot);
const expectedRootEntries = ['function', 'resource', 'resources'];
assert(JSON.stringify(packageEntries.sort()) === JSON.stringify(expectedRootEntries.sort()), `Artifact root contains unexpected or missing entries: ${packageEntries.join(', ')}.`);
const resourceEntries = await fs.readdir(path.join(artifactRoot, 'resources'));
assert(resourceEntries.length === 1 && resourceEntries[0] === 'main', `Artifact resources contain unexpected or missing entries: ${resourceEntries.join(', ')}.`);
const agentRootEntries = await fs.readdir(path.join(artifactRoot, 'resource'));
assert(agentRootEntries.length === 1 && agentRootEntries[0] === 'agent', `Artifact resource directory contains unexpected or missing entries: ${agentRootEntries.join(', ')}.`);

const manifestBytes = Buffer.byteLength(manifestText);
const measuredAppPayloadBytes =
  functionInventory.bytes + uiInventory.bytes + agentInventory.bytes + manifestBytes;
assert(measuredAppPayloadBytes === report.measuredAppPayloadBytes, `Restored candidate payload differs from its report: expected ${report.measuredAppPayloadBytes}, found ${measuredAppPayloadBytes}.`);
assert(report.withinForge100MB && measuredAppPayloadBytes < 100_000_000, `Restored candidate exceeds the 100,000,000-byte Forge limit: ${measuredAppPayloadBytes}.`);

console.log(JSON.stringify({
  status: 'artifact-integrity-verified',
  functionPath: 'phase3-arm64-package/function',
  functionFiles: functionInventory.fileCount,
  functionBytes: functionInventory.bytes,
  functionHiddenFiles: integrity.directories.function.files.filter((file) => file.path.split('/').some((segment) => segment.startsWith('.'))).length,
  uiPath: 'phase3-arm64-package/resources/main',
  uiFiles: uiInventory.fileCount,
  uiBytes: uiInventory.bytes,
  uiHiddenFiles: integrity.directories.ui.files.filter((file) => file.path.split('/').some((segment) => segment.startsWith('.'))).length,
  agentPath: agentInventory.resourcePath,
  agentPromptPath: agentInventory.promptPath,
  agentFiles: agentInventory.fileCount,
  agentBytes: agentInventory.bytes,
  agentHiddenFiles: integrity.directories.agent.files.filter((file) => file.path.split('/').some((segment) => segment.startsWith('.'))).length,
  runtimeModulesResolved: requiredModules,
  modelFiles: modelSize.fileCount,
  modelBytes: modelSize.bytes,
  modelTreeSha256: modelFingerprint,
  measuredAppPayloadBytes,
  withinForge100MB: true,
}, null, 2));
