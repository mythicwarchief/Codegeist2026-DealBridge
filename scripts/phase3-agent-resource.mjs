import fs from 'node:fs/promises';
import path from 'node:path';
import { parse as parseYaml } from 'yaml';
import { compareDirectoryToManifest, createFileManifest } from './phase3-artifact-integrity.mjs';

/**
 * STAGE 4.1: shared helpers for staging and validating the repository-level
 * Rovo Agent prompt resource in the standalone ARM64 deployment candidate.
 *
 * The manifest declares `resource:agent-resource;prompts/dealbridge-agent-prompt.txt`
 * with resource `agent-resource` at `resource/agent`. In the candidate, that
 * declaration must resolve relative to the candidate root while preserving the
 * original path: `<candidate>/resource/agent/prompts/dealbridge-agent-prompt.txt`.
 */

export const AGENT_RESOURCE_KEY = 'agent-resource';
export const AGENT_RESOURCE_PATH = 'resource/agent';
export const AGENT_PROMPT_RELATIVE_PATH = 'prompts/dealbridge-agent-prompt.txt';
export const AGENT_PROMPT_REPOSITORY_PATH =
  'resource/agent/prompts/dealbridge-agent-prompt.txt';
export const AGENT_CANDIDATE_PROMPT_PATH =
  'phase3-arm64-package/resource/agent/prompts/dealbridge-agent-prompt.txt';
export const AGENT_INTEGRITY_ROOT = 'phase3-arm64-package/resource/agent';

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function normalizeRelativePath(value, label) {
  assert(typeof value === 'string' && value.trim().length > 0, `${label} is missing.`);
  const normalized = value.trim().replaceAll('\\', '/');
  assert(!path.posix.isAbsolute(normalized), `${label} must be relative: ${value}`);
  const segments = normalized.split('/');
  assert(
    segments.length > 0 &&
      segments.every((segment) => segment.length > 0 && segment !== '.' && segment !== '..'),
    `${label} contains an unsafe path: ${value}`,
  );
  return normalized;
}

function resolveInside(baseDirectory, relativePath, label) {
  const base = path.resolve(baseDirectory);
  const resolved = path.resolve(base, relativePath);
  const relative = path.relative(base, resolved);
  assert(
    relative.length > 0 && !relative.startsWith('..') && !path.isAbsolute(relative),
    `${label} resolves outside its allowed root: ${relativePath}`,
  );
  return resolved;
}

/**
 * Read the manifest's Rovo Agent prompt reference and resolve it against the
 * supplied root directory. Callers use the repository root for source checks
 * and the candidate root for artifact checks.
 */
export function resolveAgentPromptFromManifest(manifestText, baseDirectory) {
  const manifest = parseYaml(manifestText);
  const resources = Array.isArray(manifest?.resources) ? manifest.resources : [];
  const agents = Array.isArray(manifest?.modules?.['rovo:agent'])
    ? manifest.modules['rovo:agent']
    : [];
  assert(agents.length === 1, 'The manifest must declare exactly one rovo:agent module.');
  const agent = agents[0];
  assert(typeof agent.prompt === 'string', 'The Rovo Agent prompt declaration is missing.');
  const referenceMatch = /^resource:([^;]+);(.+)$/.exec(agent.prompt);
  assert(
    referenceMatch,
    `The Rovo Agent prompt must reference a resource in the form resource:<key>;<path>: ${agent.prompt}`,
  );
  const [, resourceKey, promptRelativeRaw] = referenceMatch;
  const matchingResources = resources.filter((resource) => resource?.key === resourceKey);
  assert(
    matchingResources.length === 1,
    `The Rovo Agent prompt references an undeclared or duplicate resource: ${resourceKey}`,
  );
  const resource = matchingResources[0];
  const resourcePath = normalizeRelativePath(
    resource.path,
    `Resource ${resourceKey} path`,
  );
  const promptRelativePath = normalizeRelativePath(
    promptRelativeRaw,
    `Agent prompt path for resource ${resourceKey}`,
  );
  const resourceRoot = resolveInside(
    baseDirectory,
    resourcePath,
    `Resource ${resourceKey} path`,
  );
  const promptFilePath = resolveInside(
    resourceRoot,
    promptRelativePath,
    `Agent prompt path for resource ${resourceKey}`,
  );

  return {
    manifest,
    agent,
    resource,
    resourceKey,
    resourcePath,
    promptRelativePath,
    promptReference: agent.prompt,
    resourceRoot,
    promptFilePath,
  };
}

/**
 * Copy the complete manifest-declared resource directory from the repository
 * into the candidate, preserving its relative path, then prove the copy is
 * byte-for-byte complete.
 */
export async function stageAgentResource({ sourceRoot, candidateRoot, manifestText }) {
  const candidateResolution = resolveAgentPromptFromManifest(manifestText, candidateRoot);
  const sourceResolution = resolveAgentPromptFromManifest(manifestText, sourceRoot);
  assert(
    candidateResolution.resourcePath === sourceResolution.resourcePath &&
      candidateResolution.promptRelativePath === sourceResolution.promptRelativePath,
    'The Agent prompt resource path changed between source and candidate resolution.',
  );

  const sourceDirectoryStat = await fs.stat(sourceResolution.resourceRoot).catch(() => null);
  assert(
    sourceDirectoryStat?.isDirectory(),
    `The Agent resource directory is missing: ${sourceResolution.resourceRoot}`,
  );
  const sourcePromptStat = await fs.stat(sourceResolution.promptFilePath).catch(() => null);
  assert(
    sourcePromptStat?.isFile() && sourcePromptStat.size > 0,
    `The Agent prompt resource is missing or empty: ${sourceResolution.promptFilePath}`,
  );
  const sourceManifest = await createFileManifest(sourceResolution.resourceRoot);

  await fs.rm(candidateResolution.resourceRoot, { recursive: true, force: true });
  await fs.mkdir(path.dirname(candidateResolution.resourceRoot), { recursive: true });
  await fs.cp(sourceResolution.resourceRoot, candidateResolution.resourceRoot, {
    recursive: true,
  });

  const comparison = await compareDirectoryToManifest(
    candidateResolution.resourceRoot,
    sourceManifest,
  );
  assert(
    comparison.valid,
    `The staged Agent resource does not match the source resource. Missing: ${comparison.missing.join(', ')}; unexpected: ${comparison.unexpected.join(', ')}; modified: ${comparison.modified.map((file) => file.path).join(', ')}`,
  );
  const candidatePromptStat = await fs.stat(candidateResolution.promptFilePath).catch(() => null);
  assert(
    candidatePromptStat?.isFile() && candidatePromptStat.size > 0,
    `The staged Agent prompt resource is missing or empty: ${candidateResolution.promptFilePath}`,
  );
  const [sourcePrompt, candidatePrompt] = await Promise.all([
    fs.readFile(sourceResolution.promptFilePath),
    fs.readFile(candidateResolution.promptFilePath),
  ]);
  assert(
    sourcePrompt.equals(candidatePrompt),
    'The staged Agent prompt content does not match the repository prompt resource.',
  );

  return {
    sourceResolution,
    candidateResolution,
    sourceManifest,
    candidateFile: path
      .relative(path.resolve(candidateRoot), candidateResolution.promptFilePath)
      .split(path.sep)
      .join('/'),
  };
}

/**
 * Verify the integrity manifest explicitly records the Agent prompt resource.
 * Totals alone are not enough: the prompt path must be present with a positive
 * size and a SHA-256 digest.
 */
export function assertAgentResourceIntegrityManifest(integrity) {
  assert(
    integrity && typeof integrity === 'object',
    'The artifact integrity manifest is missing.',
  );
  const agentDirectory = integrity?.directories?.agent;
  assert(
    agentDirectory && typeof agentDirectory === 'object',
    'The integrity manifest does not include an Agent resource directory entry.',
  );
  assert(
    agentDirectory.root === AGENT_INTEGRITY_ROOT,
    `Integrity manifest Agent resource root mismatch: expected ${AGENT_INTEGRITY_ROOT}, found ${agentDirectory.root}`,
  );
  assert(
    Array.isArray(agentDirectory.files),
    'The integrity manifest Agent resource file list is missing.',
  );
  const promptFile = agentDirectory.files.find(
    (file) => file.path === AGENT_PROMPT_RELATIVE_PATH,
  );
  assert(
    promptFile,
    `The Agent prompt resource is excluded from the integrity manifest: ${AGENT_PROMPT_RELATIVE_PATH}`,
  );
  assert(
    Number.isInteger(promptFile.sizeBytes) && promptFile.sizeBytes > 0,
    `The Agent prompt integrity entry has an invalid size: ${AGENT_PROMPT_RELATIVE_PATH}`,
  );
  assert(
    typeof promptFile.sha256 === 'string' && /^[0-9a-f]{64}$/.test(promptFile.sha256),
    `The Agent prompt integrity entry has an invalid SHA-256 hash: ${AGENT_PROMPT_RELATIVE_PATH}`,
  );
  assert(
    agentDirectory.files.some(
      (file) => file.path === AGENT_PROMPT_RELATIVE_PATH && file.sizeBytes === promptFile.sizeBytes,
    ),
    'The Agent prompt integrity entry is not registered in the Agent directory manifest.',
  );
  return { agentDirectory, promptFile };
}

/**
 * Verify the staged candidate contains the manifest-declared prompt and that
 * the complete resource directory matches its integrity manifest entry.
 */
export async function verifyAgentResourceArtifact({ candidateRoot, integrity, manifestText }) {
  const resolution = resolveAgentPromptFromManifest(manifestText, candidateRoot);
  const { agentDirectory } = assertAgentResourceIntegrityManifest(integrity);

  const promptStat = await fs.stat(resolution.promptFilePath).catch(() => null);
  assert(
    promptStat?.isFile() && promptStat.size > 0,
    `The Agent prompt resource is missing or empty in the candidate: ${resolution.promptFilePath}`,
  );

  const comparison = await compareDirectoryToManifest(
    resolution.resourceRoot,
    agentDirectory,
  );
  if (!comparison.valid) {
    const details = [];
    if (comparison.missing.length) details.push(`missing: ${comparison.missing.join(', ')}`);
    if (comparison.unexpected.length) details.push(`unexpected: ${comparison.unexpected.join(', ')}`);
    if (comparison.modified.length) {
      details.push(`modified (size/hash): ${comparison.modified.map((file) => file.path).join(', ')}`);
    }
    if (comparison.missingLinks.length) details.push(`missing symbolic links: ${comparison.missingLinks.join(', ')}`);
    if (comparison.unexpectedLinks.length) details.push(`unexpected symbolic links: ${comparison.unexpectedLinks.join(', ')}`);
    if (comparison.modifiedLinks.length) details.push(`modified symbolic links: ${comparison.modifiedLinks.join(', ')}`);
    throw new Error(`Agent resource integrity mismatch: ${details.join('; ')}`);
  }

  const promptRelativeToResource = path
    .relative(resolution.resourceRoot, resolution.promptFilePath)
    .split(path.sep)
    .join('/');
  assert(
    agentDirectory.files.some((file) => file.path === promptRelativeToResource),
    `The Agent prompt resource is missing from the integrity manifest: ${promptRelativeToResource}`,
  );

  return {
    resourcePath: path
      .relative(path.resolve(candidateRoot), resolution.resourceRoot)
      .split(path.sep)
      .join('/'),
    promptPath: path
      .relative(path.resolve(candidateRoot), resolution.promptFilePath)
      .split(path.sep)
      .join('/'),
    ...comparison.actual,
  };
}
