import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';

function comparePaths(left, right) {
  return left < right ? -1 : left > right ? 1 : 0;
}

/** Build a stable inventory for one tree, including hidden files. */
export async function createFileManifest(directory) {
  const files = [];
  const symbolicLinks = [];
  let bytes = 0;

  async function visit(current) {
    const entries = await fs.readdir(current, { withFileTypes: true });
    entries.sort((left, right) => comparePaths(left.name, right.name));
    for (const entry of entries) {
      const absolutePath = path.join(current, entry.name);
      if (entry.isDirectory()) {
        await visit(absolutePath);
      } else if (entry.isFile()) {
        const contents = await fs.readFile(absolutePath);
        const relativePath = path.relative(directory, absolutePath).split(path.sep).join('/');
        files.push({ path: relativePath, sizeBytes: contents.length, sha256: createHash('sha256').update(contents).digest('hex') });
        bytes += contents.length;
      } else if (entry.isSymbolicLink()) {
        symbolicLinks.push({
          path: path.relative(directory, absolutePath).split(path.sep).join('/'),
          target: await fs.readlink(absolutePath),
        });
      }
    }
  }

  await visit(directory);
  files.sort((left, right) => comparePaths(left.path, right.path));
  symbolicLinks.sort((left, right) => comparePaths(left.path, right.path));
  return { fileCount: files.length, bytes, files, symbolicLinks };
}

/**
 * Turn the two npm-generated CLI links into portable executable launchers.
 * GitHub's artifact ZIP stores these paths as ordinary files and drops their
 * Unix symlink metadata. The shims preserve the original package entry points
 * while making the staged and restored trees have the same file types.
 */
export async function normalizeNpmBinLaunchers(candidateNodeModules, sourceNodeModules) {
  const launchers = [
    { command: 'semver', packageName: 'semver', moduleKind: 'commonjs' },
    { command: 'yaml', packageName: 'yaml', moduleKind: 'module' },
  ];
  const normalized = [];

  for (const launcher of launchers) {
    const packageRoot = path.join(candidateNodeModules, launcher.packageName);
    const packageMetadata = JSON.parse(await fs.readFile(path.join(packageRoot, 'package.json'), 'utf8'));
    const binEntry = typeof packageMetadata.bin === 'string'
      ? packageMetadata.bin
      : packageMetadata.bin?.[launcher.command];
    if (!binEntry) throw new Error(`Package ${launcher.packageName} does not declare its ${launcher.command} CLI entry.`);

    const entryRelativeToPackage = path.normalize(binEntry);
    if (path.isAbsolute(entryRelativeToPackage) || entryRelativeToPackage.split(path.sep).includes('..')) {
      throw new Error(`Package ${launcher.packageName} has an unsafe CLI target: ${binEntry}`);
    }
    const candidateTarget = path.resolve(packageRoot, entryRelativeToPackage);
    const targetStat = await fs.stat(candidateTarget).catch(() => null);
    if (!targetStat?.isFile()) throw new Error(`CLI target is missing for ${launcher.command}: ${candidateTarget}`);

    const launcherPath = path.join(candidateNodeModules, '.bin', launcher.command);
    const launcherStat = await fs.lstat(launcherPath).catch(() => null);
    if (!launcherStat) throw new Error(`Expected npm CLI launcher is missing: node_modules/.bin/${launcher.command}`);

    if (launcherStat.isSymbolicLink()) {
      const actualTarget = await fs.realpath(launcherPath);
      const expectedSourceTarget = await fs.realpath(path.join(sourceNodeModules, launcher.packageName, entryRelativeToPackage));
      const expectedCandidateTarget = await fs.realpath(candidateTarget);
      if (actualTarget !== expectedSourceTarget && actualTarget !== expectedCandidateTarget) {
        throw new Error(`Unexpected target for node_modules/.bin/${launcher.command}: ${await fs.readlink(launcherPath)}`);
      }
      await fs.rm(launcherPath);
    } else if (!launcherStat.isFile()) {
      throw new Error(`Unsupported npm CLI launcher type: node_modules/.bin/${launcher.command}`);
    }

    const relativeTarget = path.relative(path.join(candidateNodeModules, '.bin'), candidateTarget).split(path.sep).join('/');
    const moduleSpecifier = relativeTarget;
    const source = launcher.moduleKind === 'module'
      ? `#!/usr/bin/env node\nimport(${JSON.stringify(moduleSpecifier)}).catch((error) => { console.error(error); process.exitCode = 1; });\n`
      : `#!/usr/bin/env node\nrequire(${JSON.stringify(moduleSpecifier)});\n`;
    await fs.writeFile(launcherPath, source, { mode: 0o755 });
    await fs.chmod(launcherPath, 0o755);
    normalized.push(`node_modules/.bin/${launcher.command}`);
  }

  return normalized;
}

/** Return exact path-level differences without treating totals as proof. */
export async function compareDirectoryToManifest(directory, expected) {
  const actual = await createFileManifest(directory);
  const expectedByPath = new Map(expected.files.map((file) => [file.path, file]));
  const actualByPath = new Map(actual.files.map((file) => [file.path, file]));
  const expectedLinks = new Map((expected.symbolicLinks || []).map((link) => [link.path, link.target]));
  const actualLinks = new Map(actual.symbolicLinks.map((link) => [link.path, link.target]));
  const missing = [];
  const unexpected = [];
  const modified = [];
  const missingLinks = [];
  const unexpectedLinks = [];
  const modifiedLinks = [];

  for (const [relativePath, expectedFile] of expectedByPath) {
    const actualFile = actualByPath.get(relativePath);
    if (!actualFile) {
      missing.push(relativePath);
    } else if (actualFile.sizeBytes !== expectedFile.sizeBytes || actualFile.sha256 !== expectedFile.sha256) {
      modified.push({ path: relativePath, expectedSizeBytes: expectedFile.sizeBytes, actualSizeBytes: actualFile.sizeBytes, expectedSha256: expectedFile.sha256, actualSha256: actualFile.sha256 });
    }
  }
  for (const relativePath of actualByPath.keys()) if (!expectedByPath.has(relativePath)) unexpected.push(relativePath);
  for (const [relativePath, expectedTarget] of expectedLinks) {
    if (!actualLinks.has(relativePath)) missingLinks.push(relativePath);
    else if (actualLinks.get(relativePath) !== expectedTarget) modifiedLinks.push(relativePath);
  }
  for (const relativePath of actualLinks.keys()) if (!expectedLinks.has(relativePath)) unexpectedLinks.push(relativePath);

  return {
    actual,
    missing: missing.sort(),
    unexpected: unexpected.sort(),
    modified: modified.sort((left, right) => comparePaths(left.path, right.path)),
    missingLinks: missingLinks.sort(),
    unexpectedLinks: unexpectedLinks.sort(),
    modifiedLinks: modifiedLinks.sort(),
    valid: missing.length === 0 && unexpected.length === 0 && modified.length === 0 &&
      missingLinks.length === 0 && unexpectedLinks.length === 0 && modifiedLinks.length === 0 &&
      actual.fileCount === expected.fileCount && actual.bytes === expected.bytes,
  };
}
