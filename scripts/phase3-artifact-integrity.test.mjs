import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createFileManifest, compareDirectoryToManifest, normalizeNpmBinLaunchers } from './phase3-artifact-integrity.mjs';
import {
  AGENT_INTEGRITY_ROOT,
  AGENT_PROMPT_REPOSITORY_PATH,
  assertAgentResourceIntegrityManifest,
  resolveAgentPromptFromManifest,
  stageAgentResource,
  verifyAgentResourceArtifact,
} from './phase3-agent-resource.mjs';

const validAgentManifestText = `modules:
  rovo:agent:
    - key: test-commitment-advisor
      name: Test Commitment Advisor
      prompt: resource:agent-resource;prompts/dealbridge-agent-prompt.txt
      conversationStarters:
        - Test starter.
      actions: []
resources:
  - key: agent-resource
    path: resource/agent
`;

async function agentPackagingFixture(
  t,
  {
    includeResourceDirectory = true,
    includePrompt = true,
    promptContent = 'Test Rovo Agent prompt.\n',
    manifestText = validAgentManifestText,
  } = {},
) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'dealbridge-agent-package-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const sourceRoot = path.join(root, 'repository');
  const candidateRoot = path.join(root, 'phase3-arm64-package');
  const sourceResourceRoot = path.join(sourceRoot, 'resource', 'agent');
  const promptRelativePath = path.join(
    'prompts',
    'dealbridge-agent-prompt.txt',
  );
  if (includeResourceDirectory) {
    await fs.mkdir(path.dirname(path.join(sourceResourceRoot, promptRelativePath)), {
      recursive: true,
    });
    await fs.writeFile(path.join(sourceResourceRoot, 'resource-note.txt'), 'resource metadata\n');
  }
  if (includeResourceDirectory && includePrompt) {
    await fs.writeFile(path.join(sourceResourceRoot, promptRelativePath), promptContent);
  }
  return {
    root,
    sourceRoot,
    candidateRoot,
    sourceResourceRoot,
    promptRelativePath,
    promptContent,
    manifestText,
  };
}

async function createAgentIntegrity(candidateRoot) {
  const resourceRoot = path.join(candidateRoot, 'resource', 'agent');
  const manifest = await createFileManifest(resourceRoot);
  return {
    resourceRoot,
    integrity: {
      directories: {
        agent: {
          root: AGENT_INTEGRITY_ROOT,
          ...manifest,
        },
      },
    },
  };
}

async function fixture(t) {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'dealbridge-integrity-'));
  t.after(() => fs.rm(directory, { recursive: true, force: true }));
  await fs.mkdir(path.join(directory, 'nested'), { recursive: true });
  await fs.writeFile(path.join(directory, 'nested', 'entry.txt'), 'candidate');
  await fs.writeFile(path.join(directory, '.hidden'), 'included');
  return directory;
}

async function cliFixture(t) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'dealbridge-bin-launcher-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const source = path.join(root, 'source-node-modules');
  const candidate = path.join(root, 'function', 'node_modules');
  await fs.mkdir(path.join(candidate, '.bin'), { recursive: true });

  const packages = [
    {
      name: 'semver',
      bin: 'bin/semver.js',
      version: '7.8.6',
      script: "#!/usr/bin/env node\nprocess.stdout.write(require('../package.json').version + '\\n');\n",
    },
    {
      name: 'yaml',
      bin: './bin.mjs',
      version: '2.9.1',
      script: "#!/usr/bin/env node\nimport './dist/cli.mjs';\n",
      cli: "process.stdout.write('yaml-cli-ok\\n');\n",
    },
  ];

  for (const pkg of packages) {
    const sourcePackage = path.join(source, pkg.name);
    const candidatePackage = path.join(candidate, pkg.name);
    await fs.mkdir(path.dirname(path.join(sourcePackage, pkg.bin)), { recursive: true });
    await fs.mkdir(path.dirname(path.join(candidatePackage, pkg.bin)), { recursive: true });
    const metadata = { name: pkg.name, version: pkg.version, bin: { [pkg.name]: pkg.bin } };
    await fs.writeFile(path.join(sourcePackage, 'package.json'), JSON.stringify(metadata));
    await fs.writeFile(path.join(candidatePackage, 'package.json'), JSON.stringify(metadata));
    await fs.writeFile(path.join(sourcePackage, pkg.bin), pkg.script, { mode: 0o755 });
    await fs.writeFile(path.join(candidatePackage, pkg.bin), pkg.script, { mode: 0o755 });
    if (pkg.cli) {
      await fs.mkdir(path.join(sourcePackage, 'dist'), { recursive: true });
      await fs.mkdir(path.join(candidatePackage, 'dist'), { recursive: true });
      await fs.writeFile(path.join(sourcePackage, 'dist', 'cli.mjs'), pkg.cli);
      await fs.writeFile(path.join(candidatePackage, 'dist', 'cli.mjs'), pkg.cli);
    }
  }

  return { root, source, candidate, bin: path.join(candidate, '.bin') };
}

async function runCli(binPath, command, args = []) {
  const result = spawnSync(process.execPath, [path.join(binPath, command), ...args], { encoding: 'utf8', timeout: 10000 });
  assert.equal(result.status, 0, result.stderr || `CLI exited ${result.status}`);
  return result.stdout.trim();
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

test('detects an artifact ZIP materializing expected symbolic links as regular files', async (t) => {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'dealbridge-zipped-links-'));
  t.after(() => fs.rm(directory, { recursive: true, force: true }));
  await fs.mkdir(path.join(directory, 'node_modules', '.bin'), { recursive: true });
  await fs.writeFile(path.join(directory, 'node_modules', '.bin', 'semver'), 'semver target bytes');
  await fs.writeFile(path.join(directory, 'node_modules', '.bin', 'yaml'), 'yaml target bytes');

  const expected = {
    fileCount: 0,
    bytes: 0,
    files: [],
    symbolicLinks: [
      { path: 'node_modules/.bin/semver', target: '../semver/bin/semver.js' },
      { path: 'node_modules/.bin/yaml', target: '../yaml/bin.mjs' },
    ],
  };
  const result = await compareDirectoryToManifest(directory, expected);
  assert.deepEqual(result.unexpected, ['node_modules/.bin/semver', 'node_modules/.bin/yaml']);
  assert.deepEqual(result.missingLinks, ['node_modules/.bin/semver', 'node_modules/.bin/yaml']);
  assert.equal(result.valid, false);
});

test('converts npm symlinks to portable regular launchers without changing their CLI behavior', async (t) => {
  const fixture = await cliFixture(t);
  for (const command of ['semver', 'yaml']) {
    const target = path.join(fixture.source, command, command === 'semver' ? 'bin/semver.js' : 'bin.mjs');
    try {
      await fs.symlink(target, path.join(fixture.bin, command), 'file');
    } catch (error) {
      if (['EPERM', 'EACCES', 'ENOTSUP'].includes(error.code)) {
        t.skip(`This Windows account cannot create file symlinks (${error.code}); the ARM64 CI runner exercises this case.`);
        return;
      }
      throw error;
    }
  }

  await normalizeNpmBinLaunchers(fixture.candidate, fixture.source);
  for (const command of ['semver', 'yaml']) {
    const stat = await fs.lstat(path.join(fixture.bin, command));
    assert.equal(stat.isFile(), true);
    assert.equal(stat.isSymbolicLink(), false);
    if (process.platform !== 'win32') assert.notEqual(stat.mode & 0o111, 0, `${command} launcher is not executable.`);
  }
  assert.equal(await runCli(fixture.bin, 'semver', ['1.2.3', '-r', '^1']), '7.8.6');
  assert.equal(await runCli(fixture.bin, 'yaml'), 'yaml-cli-ok');
});

test('normalizes regular npm launchers and verifies a copied downloaded artifact', async (t) => {
  const fixture = await cliFixture(t);
  for (const command of ['semver', 'yaml']) {
    await fs.writeFile(path.join(fixture.bin, command), 'npm platform launcher');
  }

  await normalizeNpmBinLaunchers(fixture.candidate, fixture.source);
  assert.equal(await runCli(fixture.bin, 'semver', ['1.2.3', '-r', '^1']), '7.8.6');
  assert.equal(await runCli(fixture.bin, 'yaml'), 'yaml-cli-ok');

  const expected = await createFileManifest(fixture.candidate);
  const restored = path.join(fixture.root, 'downloaded', 'function', 'node_modules');
  await fs.cp(fixture.candidate, restored, { recursive: true });
  const comparison = await compareDirectoryToManifest(restored, expected);
  assert.equal(comparison.valid, true);
  assert.equal(comparison.actual.fileCount, expected.fileCount);
  assert.equal(comparison.actual.bytes, expected.bytes);
});

test('regular launchers still execute the installed semver and yaml package CLIs', async (t) => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'dealbridge-real-bin-launcher-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const source = path.join(repoRoot, 'node_modules');
  const candidate = path.join(root, 'node_modules');
  await fs.mkdir(path.join(candidate, '.bin'), { recursive: true });

  for (const packageName of ['semver', 'yaml']) {
    await fs.cp(path.join(source, packageName), path.join(candidate, packageName), { recursive: true });
    await fs.writeFile(path.join(candidate, '.bin', packageName), 'old launcher');
  }

  await normalizeNpmBinLaunchers(candidate, source);
  assert.equal(await runCli(path.join(candidate, '.bin'), 'semver', ['1.2.3', '-r', '^1']), '1.2.3');
  const yamlHelp = await runCli(path.join(candidate, '.bin'), 'yaml', ['--help']);
  assert.match(yamlHelp, /command-line YAML processor/);
});

test('fails when an expected npm CLI launcher is missing', async (t) => {
  const fixture = await cliFixture(t);
  await fs.writeFile(path.join(fixture.bin, 'semver'), 'legacy launcher');
  await fs.writeFile(path.join(fixture.bin, 'yaml'), 'legacy launcher');
  await fs.rm(path.join(fixture.bin, 'yaml'));
  await assert.rejects(
    normalizeNpmBinLaunchers(fixture.candidate, fixture.source),
    /Expected npm CLI launcher is missing: node_modules\/\.bin\/yaml/,
  );
});

test('stages the complete Rovo Agent prompt resource at its manifest-relative candidate path', async (t) => {
  const fixture = await agentPackagingFixture(t);
  const staged = await stageAgentResource({
    sourceRoot: fixture.sourceRoot,
    candidateRoot: fixture.candidateRoot,
    manifestText: fixture.manifestText,
  });

  assert.equal(staged.candidateFile, AGENT_PROMPT_REPOSITORY_PATH);
  const candidatePromptPath = path.join(
    fixture.candidateRoot,
    'resource',
    'agent',
    fixture.promptRelativePath,
  );
  assert.equal(staged.candidateResolution.promptFilePath, candidatePromptPath);
  assert.equal(await fs.readFile(candidatePromptPath, 'utf8'), fixture.promptContent);
  assert.equal(
    await fs.readFile(path.join(staged.candidateResolution.resourceRoot, 'resource-note.txt'), 'utf8'),
    'resource metadata\n',
  );
  assert.equal(
    resolveAgentPromptFromManifest(fixture.manifestText, fixture.candidateRoot).promptFilePath,
    candidatePromptPath,
  );

  const { integrity } = await createAgentIntegrity(fixture.candidateRoot);
  const verified = await verifyAgentResourceArtifact({
    candidateRoot: fixture.candidateRoot,
    integrity,
    manifestText: fixture.manifestText,
  });
  assert.equal(verified.promptPath, AGENT_PROMPT_REPOSITORY_PATH);
  assert.equal(verified.fileCount, 2);
  assert.ok(verified.files.some((file) => file.path === 'prompts/dealbridge-agent-prompt.txt'));
});

test('fails packaging when the Rovo Agent prompt file is absent', async (t) => {
  const fixture = await agentPackagingFixture(t, { includePrompt: false });
  await assert.rejects(
    stageAgentResource({
      sourceRoot: fixture.sourceRoot,
      candidateRoot: fixture.candidateRoot,
      manifestText: fixture.manifestText,
    }),
    /Agent prompt resource is missing or empty/,
  );
});

test('fails packaging when the Rovo Agent resource directory is absent', async (t) => {
  const fixture = await agentPackagingFixture(t, { includeResourceDirectory: false });
  await assert.rejects(
    stageAgentResource({
      sourceRoot: fixture.sourceRoot,
      candidateRoot: fixture.candidateRoot,
      manifestText: fixture.manifestText,
    }),
    /Agent resource directory is missing/,
  );
});

test('fails when the manifest references an unresolved Agent prompt resource', async (t) => {
  const manifestText = validAgentManifestText.replace(
    'resource:agent-resource;prompts/dealbridge-agent-prompt.txt',
    'resource:missing-resource;prompts/dealbridge-agent-prompt.txt',
  );
  const fixture = await agentPackagingFixture(t, { manifestText });
  assert.throws(
    () => resolveAgentPromptFromManifest(manifestText, fixture.sourceRoot),
    /undeclared or duplicate resource: missing-resource/,
  );
  await assert.rejects(
    stageAgentResource({
      sourceRoot: fixture.sourceRoot,
      candidateRoot: fixture.candidateRoot,
      manifestText,
    }),
    /undeclared or duplicate resource: missing-resource/,
  );
});

test('fails packaging when the manifest Agent prompt path is incorrect', async (t) => {
  const manifestText = validAgentManifestText.replace(
    'resource:agent-resource;prompts/dealbridge-agent-prompt.txt',
    'resource:agent-resource;prompts/wrong-agent-prompt.txt',
  );
  const fixture = await agentPackagingFixture(t, { manifestText });
  await assert.rejects(
    stageAgentResource({
      sourceRoot: fixture.sourceRoot,
      candidateRoot: fixture.candidateRoot,
      manifestText,
    }),
    /Agent prompt resource is missing or empty/,
  );
});

test('fails verification when the Agent prompt is excluded from the integrity manifest', async (t) => {
  const fixture = await agentPackagingFixture(t);
  await stageAgentResource({
    sourceRoot: fixture.sourceRoot,
    candidateRoot: fixture.candidateRoot,
    manifestText: fixture.manifestText,
  });
  const { integrity, resourceRoot } = await createAgentIntegrity(fixture.candidateRoot);
  integrity.directories.agent.files = integrity.directories.agent.files.filter(
    (file) => file.path !== 'prompts/dealbridge-agent-prompt.txt',
  );
  assert.throws(
    () => assertAgentResourceIntegrityManifest(integrity),
    /Agent prompt resource is excluded from the integrity manifest/,
  );
  await assert.rejects(
    verifyAgentResourceArtifact({
      candidateRoot: fixture.candidateRoot,
      integrity,
      manifestText: fixture.manifestText,
    }),
    /Agent prompt resource is excluded from the integrity manifest/,
  );
  assert.equal(
    await fs.stat(path.join(resourceRoot, 'prompts', 'dealbridge-agent-prompt.txt')).then((stat) => stat.isFile()),
    true,
  );
});

test('fails verification when the candidate artifact omits the Agent prompt file', async (t) => {
  const fixture = await agentPackagingFixture(t);
  const staged = await stageAgentResource({
    sourceRoot: fixture.sourceRoot,
    candidateRoot: fixture.candidateRoot,
    manifestText: fixture.manifestText,
  });
  const { integrity } = await createAgentIntegrity(fixture.candidateRoot);
  await fs.rm(staged.candidateResolution.promptFilePath);
  await assert.rejects(
    verifyAgentResourceArtifact({
      candidateRoot: fixture.candidateRoot,
      integrity,
      manifestText: fixture.manifestText,
    }),
    /Agent prompt resource is missing or empty in the candidate/,
  );
  const missingComparison = await compareDirectoryToManifest(
    path.join(fixture.candidateRoot, 'resource', 'agent'),
    integrity.directories.agent,
  );
  assert.equal(missingComparison.valid, false);
  assert.ok(missingComparison.missing.includes('prompts/dealbridge-agent-prompt.txt'));
});

test('fails verification when an unexpected file is added to the Agent resource directory', async (t) => {
  const fixture = await agentPackagingFixture(t);
  const staged = await stageAgentResource({
    sourceRoot: fixture.sourceRoot,
    candidateRoot: fixture.candidateRoot,
    manifestText: fixture.manifestText,
  });
  const { integrity } = await createAgentIntegrity(fixture.candidateRoot);
  await fs.writeFile(path.join(staged.candidateResolution.resourceRoot, 'unexpected.txt'), 'extra');
  await assert.rejects(
    verifyAgentResourceArtifact({
      candidateRoot: fixture.candidateRoot,
      integrity,
      manifestText: fixture.manifestText,
    }),
    /Agent resource integrity mismatch:.*unexpected: unexpected\.txt/,
  );
});

test('candidate builder imports exported Agent resource API and preserves staged prompt integrity', async (t) => {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const helperModule = await import('./phase3-agent-resource.mjs');
  const builderPath = path.join(repoRoot, 'scripts', 'build-phase3-arm64-candidate.mjs');
  const builderSource = await fs.readFile(builderPath, 'utf8');

  // Confirm every named symbol imported by the builder is actually exported
  // by the helper module, then execute a real ESM import of the builder in a
  // child process. Setting an invalid candidate directory makes the builder
  // stop at its post-link guard so module linking is exercised without
  // starting candidate assembly or writing files.
  const helperImportMatch =
    /import\s*\{([^{}]*)\}\s*from\s*['"]\.\/phase3-agent-resource\.mjs['"]/.exec(builderSource);
  assert.ok(
    helperImportMatch,
    'The candidate builder must import the shared Agent resource helper module.',
  );
  const importedNames = helperImportMatch[1]
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean)
    .map((item) => item.split(/\s+as\s+/)[0].trim());
  assert.ok(importedNames.length > 0, 'The candidate builder must import Agent resource symbols.');
  for (const importedName of importedNames) {
    assert.equal(
      Object.hasOwn(helperModule, importedName),
      true,
      `The Agent resource helper does not export builder import: ${importedName}`,
    );
  }

  const importCheck = spawnSync(
    process.execPath,
    [
      '--input-type=module',
      '-e',
      `import(${JSON.stringify(pathToFileURL(builderPath).href)}).then(() => console.log(JSON.stringify({ linked: true }))).catch((error) => console.log(JSON.stringify({ linked: false, name: error?.name, message: error?.message })));`,
    ],
    {
      cwd: repoRoot,
      encoding: 'utf8',
      env: {
        ...process.env,
        PHASE3_CANDIDATE_DIR: path.join(os.tmpdir(), 'dealbridge-builder-import-guard'),
      },
    },
  );
  assert.equal(
    importCheck.status,
    0,
    `Candidate builder import check process failed: ${importCheck.stderr}`,
  );
  const outputLine = importCheck.stdout.trim().split(/\r?\n/).pop();
  const outcome = JSON.parse(outputLine);
  if (!outcome.linked) {
    assert.notEqual(
      outcome.name,
      'SyntaxError',
      `Candidate builder failed during ES module linking: ${outcome.message}`,
    );
    assert.doesNotMatch(
      outcome.message ?? '',
      /does not provide an export named/,
      `Candidate builder has a missing named-export mismatch: ${outcome.message}`,
    );
  }

  assert.equal(helperModule.AGENT_RESOURCE_PATH, 'resource/agent');
  assert.equal(helperModule.AGENT_INTEGRITY_ROOT, 'phase3-arm64-package/resource/agent');
  assert.equal(
    helperModule.AGENT_CANDIDATE_PROMPT_PATH,
    'phase3-arm64-package/resource/agent/prompts/dealbridge-agent-prompt.txt',
  );
  assert.equal(
    helperModule.AGENT_CANDIDATE_PROMPT_PATH,
    path.posix.join(helperModule.AGENT_INTEGRITY_ROOT, helperModule.AGENT_PROMPT_RELATIVE_PATH),
  );

  const fixture = await agentPackagingFixture(t, {
    promptContent: 'Builder helper contract prompt.\n',
  });
  const staged = await stageAgentResource({
    sourceRoot: fixture.sourceRoot,
    candidateRoot: fixture.candidateRoot,
    manifestText: fixture.manifestText,
  });
  assert.equal(
    path
      .relative(fixture.candidateRoot, staged.candidateResolution.resourceRoot)
      .split(path.sep)
      .join('/'),
    helperModule.AGENT_RESOURCE_PATH,
  );
  assert.equal(staged.candidateFile, helperModule.AGENT_PROMPT_REPOSITORY_PATH);
  assert.equal(
    staged.candidateResolution.promptFilePath,
    path.join(
      fixture.candidateRoot,
      ...helperModule.AGENT_CANDIDATE_PROMPT_PATH.split('/').slice(1),
    ),
  );
  assert.equal(
    await fs.readFile(staged.candidateResolution.promptFilePath, 'utf8'),
    fixture.promptContent,
  );

  const { integrity } = await createAgentIntegrity(fixture.candidateRoot);
  const verified = await verifyAgentResourceArtifact({
    candidateRoot: fixture.candidateRoot,
    integrity,
    manifestText: fixture.manifestText,
  });
  assert.equal(verified.resourcePath, helperModule.AGENT_RESOURCE_PATH);
  assert.equal(verified.promptPath, helperModule.AGENT_PROMPT_REPOSITORY_PATH);
  assert.ok(
    verified.files.some((file) => file.path === helperModule.AGENT_PROMPT_RELATIVE_PATH),
  );
});

test('stages and verifies the repository manifest Rovo Agent prompt in a temporary candidate', async (t) => {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const candidateRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'dealbridge-real-agent-candidate-'));
  t.after(() => fs.rm(candidateRoot, { recursive: true, force: true }));
  const manifestText = await fs.readFile(path.join(repoRoot, 'manifest.yml'), 'utf8');
  const staged = await stageAgentResource({
    sourceRoot: repoRoot,
    candidateRoot,
    manifestText,
  });
  assert.equal(staged.candidateFile, AGENT_PROMPT_REPOSITORY_PATH);
  const repositoryPrompt = await fs.readFile(
    path.join(repoRoot, ...AGENT_PROMPT_REPOSITORY_PATH.split('/')),
  );
  const stagedPrompt = await fs.readFile(staged.candidateResolution.promptFilePath);
  assert.ok(repositoryPrompt.length > 0);
  assert.equal(stagedPrompt.equals(repositoryPrompt), true);

  const { integrity } = await createAgentIntegrity(candidateRoot);
  const verified = await verifyAgentResourceArtifact({
    candidateRoot,
    integrity,
    manifestText,
  });
  assert.equal(verified.promptPath, AGENT_PROMPT_REPOSITORY_PATH);
  assert.ok(verified.files.some((file) => file.path === 'prompts/dealbridge-agent-prompt.txt'));
});
