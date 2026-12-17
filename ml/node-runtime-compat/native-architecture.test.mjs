// Unit tests for the binary-header architecture parser used by P4.1e.
//
// These tests run on any host and prove the parser reads the architecture from
// ELF, PE and Mach-O headers correctly. Actual Linux ARM64 validation still
// requires running verify.mjs on an ARM64 host/CI runner.

import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
  detectBinaryArchitecture,
  normalizeReportedPath,
} from './native-architecture.mjs';

function writeFixture(t, name, bytes) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'dealbridge-native-arch-'));
  t.after(() => fs.rmSync(directory, { recursive: true, force: true }));
  const filePath = path.join(directory, name);
  fs.writeFileSync(filePath, bytes);
  return filePath;
}

function elfHeader(machine) {
  const buffer = Buffer.alloc(64);
  buffer[0] = 0x7f;
  buffer[1] = 0x45; // E
  buffer[2] = 0x4c; // L
  buffer[3] = 0x46; // F
  buffer[4] = 2; // 64-bit
  buffer[5] = 1; // little-endian
  buffer.writeUInt16LE(machine, 18);
  return buffer;
}

function peHeader(machine) {
  const buffer = Buffer.alloc(128);
  buffer[0] = 0x4d; // M
  buffer[1] = 0x5a; // Z
  buffer.writeUInt32LE(64, 0x3c); // e_lfanew -> PE signature offset
  buffer.write('PE\0\0', 64, 'latin1');
  buffer.writeUInt16LE(machine, 68);
  return buffer;
}

function machoHeader(cpuType) {
  const buffer = Buffer.alloc(32);
  buffer.writeUInt32LE(0xfeedfacf, 0); // 64-bit Mach-O magic
  buffer.writeUInt32LE(cpuType, 4);
  return buffer;
}

test('detectBinaryArchitecture identifies Linux ARM64 ELF binaries', (t) => {
  const filePath = writeFixture(t, 'libonnxruntime.so.1', elfHeader(183));
  const detected = detectBinaryArchitecture(filePath);
  assert.equal(detected.format, 'ELF');
  assert.equal(detected.architecture, 'arm64');
  assert.match(detected.machine, /AArch64/);
});

test('detectBinaryArchitecture identifies Linux x64 and 32-bit ARM ELF binaries', (t) => {
  assert.equal(
    detectBinaryArchitecture(writeFixture(t, 'x64.node', elfHeader(62))).architecture,
    'x64',
  );
  assert.equal(
    detectBinaryArchitecture(writeFixture(t, 'arm.node', elfHeader(40))).architecture,
    'arm',
  );
});

test('detectBinaryArchitecture identifies Windows PE binaries', (t) => {
  const arm64 = detectBinaryArchitecture(writeFixture(t, 'arm64.node', peHeader(0xaa64)));
  assert.equal(arm64.format, 'PE');
  assert.equal(arm64.architecture, 'arm64');
  const x64 = detectBinaryArchitecture(writeFixture(t, 'x64.dll', peHeader(0x8664)));
  assert.equal(x64.architecture, 'x64');
});

test('detectBinaryArchitecture identifies macOS Mach-O binaries', (t) => {
  const arm64 = detectBinaryArchitecture(
    writeFixture(t, 'arm64.node', machoHeader(0x0100000c)),
  );
  assert.equal(arm64.format, 'Mach-O');
  assert.equal(arm64.architecture, 'arm64');
  const x64 = detectBinaryArchitecture(
    writeFixture(t, 'x64.dylib', machoHeader(0x01000007)),
  );
  assert.equal(x64.architecture, 'x64');
});

test('detectBinaryArchitecture rejects unknown formats and unknown ELF machines', (t) => {
  assert.throws(
    () => detectBinaryArchitecture(writeFixture(t, 'random.bin', Buffer.from('not a binary'))),
    /Unrecognized native binary format/,
  );
  const unknownElf = detectBinaryArchitecture(
    writeFixture(t, 'unknown.node', elfHeader(999)),
  );
  assert.equal(unknownElf.architecture, 'unknown-999');
});

test('normalizeReportedPath strips the Windows extended-length prefix', () => {
  assert.equal(normalizeReportedPath('\\\\?\\C:\\work\\binding.node'), 'C:\\work\\binding.node');
  assert.equal(normalizeReportedPath('\\\\?\\UNC\\server\\share\\file.dll'), '\\\\server\\share\\file.dll');
  assert.equal(normalizeReportedPath('/usr/lib/libonnxruntime.so.1'), '/usr/lib/libonnxruntime.so.1');
});
