// Native architecture verification for the isolated P4.1e compatibility workspace.
//
// This module does NOT import onnxruntime-node itself; verify.mjs calls it
// after sessions have been created so that the Node process report lists the
// native binding and ONNX Runtime shared library that were actually loaded.
// The reported files are inspected at the binary-header level (ELF, PE or
// Mach-O), so the check proves the architecture of the native package rather
// than merely the architecture of the Node.js process.

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

export const EXPECTED_RUNTIME_PACKAGE = 'onnxruntime-node';
export const EXPECTED_RUNTIME_VERSION = '1.24.3';
export const EXPECTED_NODE_MAJOR = 24;

// Node's process.report prefixes Windows paths with the extended-length marker
// "\\?\". Strip it so path.relative/fs APIs behave normally.
export function normalizeReportedPath(filePath) {
  if (filePath.startsWith('\\\\?\\UNC\\')) return `\\\\${filePath.slice(8)}`;
  if (filePath.startsWith('\\\\?\\')) return filePath.slice(4);
  return filePath;
}

function readHeaderBytes(filePath) {
  const handle = fs.openSync(filePath, 'r');
  try {
    const buffer = Buffer.alloc(65536);
    const bytesRead = fs.readSync(handle, buffer, 0, buffer.length, 0);
    return buffer.subarray(0, bytesRead);
  } finally {
    fs.closeSync(handle);
  }
}

// Return the architecture encoded in the binary header of a native module or
// shared library. Supported formats are the ones shipped by onnxruntime-node:
// ELF (Linux), PE (Windows) and 64-bit Mach-O (macOS).
export function detectBinaryArchitecture(filePath) {
  const header = readHeaderBytes(filePath);

  // ELF: magic 0x7F 'E' 'L' 'F', e_machine is a little-endian uint16 at 18.
  if (
    header.length >= 20 &&
    header[0] === 0x7f &&
    header[1] === 0x45 &&
    header[2] === 0x4c &&
    header[3] === 0x46
  ) {
    if (header[4] !== 2 || header[5] !== 1) {
      throw new Error(`${filePath} is not a 64-bit little-endian ELF binary.`);
    }
    const machine = header.readUInt16LE(18);
    const elfMachines = {
      183: { architecture: 'arm64', machine: 'AArch64 (183)' },
      62: { architecture: 'x64', machine: 'x86-64 (62)' },
      40: { architecture: 'arm', machine: 'ARM (40)' },
    };
    const match = elfMachines[machine];
    return {
      format: 'ELF',
      architecture: match ? match.architecture : `unknown-${machine}`,
      machine: match ? match.machine : `unknown ELF machine (${machine})`,
    };
  }

  // PE/COFF (Windows DLLs, including .node addons): "MZ" header, e_lfanew at
  // 0x3C points to the "PE\0\0" signature, machine is the next uint16.
  if (header.length >= 64 && header[0] === 0x4d && header[1] === 0x5a) {
    const peOffset = header.readUInt32LE(0x3c);
    if (peOffset + 6 <= header.length && header.toString('latin1', peOffset, peOffset + 4) === 'PE\0\0') {
      const machine = header.readUInt16LE(peOffset + 4);
      const peMachines = {
        0xaa64: { architecture: 'arm64', machine: 'ARM64 (0xAA64)' },
        0x8664: { architecture: 'x64', machine: 'x86-64 (0x8664)' },
        0x014c: { architecture: 'ia32', machine: 'x86 (0x014C)' },
      };
      const match = peMachines[machine];
      return {
        format: 'PE',
        architecture: match ? match.architecture : `unknown-${machine}`,
        machine: match ? match.machine : `unknown PE machine (0x${machine.toString(16)})`,
      };
    }
  }

  // 64-bit little-endian Mach-O: magic bytes CF FA ED FE, cputype at offset 4.
  if (header.length >= 8 && header.readUInt32LE(0) === 0xfeedfacf) {
    const cpuType = header.readUInt32LE(4);
    const machoArchitectures = {
      0x0100000c: { architecture: 'arm64', machine: 'arm64 (CPU_TYPE_ARM64)' },
      0x01000007: { architecture: 'x64', machine: 'x86_64 (CPU_TYPE_X86_64)' },
    };
    const match = machoArchitectures[cpuType];
    return {
      format: 'Mach-O',
      architecture: match ? match.architecture : `unknown-${cpuType}`,
      machine: match ? match.machine : `unknown Mach-O cputype (0x${cpuType.toString(16)})`,
    };
  }

  throw new Error(`Unrecognized native binary format for ${filePath}.`);
}

function isInsideDirectory(parentDir, childPath) {
  const relative = path.relative(path.resolve(parentDir), path.resolve(childPath));
  return relative === '' || (!relative.startsWith('..') && !path.isAbsolute(relative));
}

// Verify the onnxruntime-node package that was actually imported:
//   * exact pinned version;
//   * resolved from the isolated compatibility workspace, not the Forge root;
//   * native binding + runtime library loaded by this process are located in
//     that package's platform directory and their binary headers match the
//     Node process architecture.
export function verifyNativeRuntime({ workspaceRoot }) {
  if (!process.versions.node.startsWith(`${EXPECTED_NODE_MAJOR}.`)) {
    throw new Error(`Expected Node.js ${EXPECTED_NODE_MAJOR}, got ${process.versions.node}.`);
  }

  const packageJsonPath = require.resolve(`${EXPECTED_RUNTIME_PACKAGE}/package.json`);
  const packageRoot = path.dirname(packageJsonPath);
  const packageJson = JSON.parse(fs.readFileSync(packageJsonPath, 'utf8'));
  if (packageJson.version !== EXPECTED_RUNTIME_VERSION) {
    throw new Error(
      `Expected ${EXPECTED_RUNTIME_PACKAGE}@${EXPECTED_RUNTIME_VERSION}, got ${packageJson.version}.`,
    );
  }

  const isolatedPackageDir = path.join(
    path.resolve(workspaceRoot),
    'node_modules',
    EXPECTED_RUNTIME_PACKAGE,
  );
  if (!isInsideDirectory(isolatedPackageDir, packageRoot)) {
    throw new Error(
      `onnxruntime-node was resolved from ${packageRoot}, outside the isolated workspace ` +
        `package directory ${isolatedPackageDir}.`,
    );
  }

  const expectedBinDir = path.join(
    packageRoot,
    'bin',
    'napi-v6',
    process.platform,
    process.arch,
  );
  const sharedObjects = (process.report.getReport().sharedObjects || []).map(
    normalizeReportedPath,
  );

  const bindingPath = sharedObjects.find(
    (candidate) => path.basename(candidate).toLowerCase() === 'onnxruntime_binding.node',
  );
  if (!bindingPath) {
    throw new Error('The loaded onnxruntime_binding.node was not found in the Node process report.');
  }
  const runtimeLibraryPath = sharedObjects.find((candidate) =>
    /^(?:lib)?onnxruntime(?:[.\-_]\d+(?:\.\d+)*)?\.(?:so(?:\.\d+)*|dylib|dll)$/i.test(
      path.basename(candidate),
    ),
  );
  if (!runtimeLibraryPath) {
    throw new Error('The loaded ONNX Runtime shared library was not found in the Node process report.');
  }

  for (const [label, filePath] of [
    ['native binding', bindingPath],
    ['ONNX Runtime shared library', runtimeLibraryPath],
  ]) {
    if (!isInsideDirectory(expectedBinDir, filePath)) {
      throw new Error(
        `The loaded ${label} (${filePath}) is not inside the isolated package native directory ` +
          `${expectedBinDir}.`,
      );
    }
  }

  const binding = { path: bindingPath, ...detectBinaryArchitecture(bindingPath) };
  const runtimeLibrary = {
    path: runtimeLibraryPath,
    ...detectBinaryArchitecture(runtimeLibraryPath),
  };
  for (const [label, binary] of [
    ['native binding', binding],
    ['ONNX Runtime shared library', runtimeLibrary],
  ]) {
    if (binary.architecture !== process.arch) {
      throw new Error(
        `The loaded ${label} architecture (${binary.architecture}) does not match the Node ` +
          `process architecture (${process.arch}).`,
      );
    }
  }

  return {
    nodeVersion: process.version,
    platform: process.platform,
    architecture: process.arch,
    runtimePackage: {
      name: EXPECTED_RUNTIME_PACKAGE,
      version: packageJson.version,
      resolvedFrom: packageJsonPath,
      root: packageRoot,
      expectedNativeDirectory: expectedBinDir,
      isolatedFromForgeWorkspace: true,
    },
    native: {
      architectureVerified: true,
      expectedArchitecture: process.arch,
      binding,
      runtimeLibrary,
    },
  };
}
