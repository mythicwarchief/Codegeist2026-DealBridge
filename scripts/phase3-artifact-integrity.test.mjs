import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createFileManifest, compareDirectoryToManifest, normalizeNpmBinLaunchers } from './phase3-artifact-integrity.mjs';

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
