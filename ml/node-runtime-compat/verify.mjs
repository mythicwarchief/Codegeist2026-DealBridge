// P4.1e Node.js ONNX Runtime compatibility verifier.
//
// Reads a temporary bundle produced by ml/tools/onnx_node_compat.py, runs each
// exported DealBridge ONNX model with onnxruntime-node from THIS isolated
// workspace, validates the shared graph contract, checks parity against the
// recorded Python ONNX Runtime and scikit-learn/XGBoost references, probes
// empty batches and invalid feature dimensions, and verifies that the native
// binding and runtime library actually loaded are the expected architecture.
//
// On any contract mismatch the process exits non-zero with a clear message so
// the Python harness stops instead of accepting different runtime behaviour.
//
// Usage:
//   node verify.mjs --bundle <temporary-bundle-dir>
//                   [--require-platform linux] [--require-arch arm64]

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-node';

import { verifyNativeRuntime } from './native-architecture.mjs';

const WORKSPACE_ROOT = path.dirname(fileURLToPath(import.meta.url));
const MANIFEST_FORMAT = 'dealbridge-onnx-node-compat-v1';
const REPORT_FORMAT = 'dealbridge-onnx-node-compat-report-v1';
const EXPECTED_MODEL_FAMILIES = ['logistic_regression', 'random_forest', 'xgboost'];
const EXPECTED_NODE_MAJOR = 24;

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function deepEqual(left, right) {
  return JSON.stringify(left) === JSON.stringify(right);
}

function arraysEqual(left, right) {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

function parseArgs(argv) {
  const args = { bundle: null, requirePlatform: null, requireArch: null };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    if (flag === '--bundle') {
      args.bundle = argv[index + 1];
      index += 1;
    } else if (flag === '--require-platform') {
      args.requirePlatform = argv[index + 1];
      index += 1;
    } else if (flag === '--require-arch') {
      args.requireArch = argv[index + 1];
      index += 1;
    } else {
      throw new Error(`Unknown argument: ${flag}`);
    }
  }
  if (!args.bundle) throw new Error('Missing required --bundle <directory> argument.');
  return args;
}

function decodeFloat32Matrix(entry, expectedColumns, label) {
  assert(entry && typeof entry === 'object', `Missing matrix entry ${label}.`);
  assert(entry.columns === expectedColumns, `Matrix ${label} has ${entry.columns} columns; expected ${expectedColumns}.`);
  const buffer = Buffer.from(entry.featuresBase64, 'base64');
  const expectedBytes = entry.rows * entry.columns * 4;
  assert(
    buffer.length === expectedBytes,
    `Matrix ${label} decoded to ${buffer.length} bytes; expected ${expectedBytes}.`,
  );
  // Copy into a fresh ArrayBuffer so the Float32Array view is aligned and
  // contains the exact little-endian float32 bytes written by Python.
  const bytes = Uint8Array.from(buffer);
  return { rows: entry.rows, columns: entry.columns, data: new Float32Array(bytes.buffer) };
}

function normalizeShape(shape) {
  return shape.map((dimension) =>
    dimension === '' || dimension === null || dimension === undefined || dimension === -1
      ? null
      : dimension,
  );
}

function inspectSessionContract(session, contract) {
  assert(Array.isArray(session.inputNames), 'InferenceSession did not expose inputNames.');
  assert(
    session.inputNames.length === 1 && session.inputNames[0] === contract.input.name,
    `Expected exactly one input named "${contract.input.name}", got ${JSON.stringify(session.inputNames)}.`,
  );
  assert(Array.isArray(session.outputNames), 'InferenceSession did not expose outputNames.');
  assert(
    deepEqual(session.outputNames, contract.outputs.map((output) => output.name)),
    `Expected outputs ${JSON.stringify(contract.outputs.map((output) => output.name))}, got ${JSON.stringify(session.outputNames)}.`,
  );

  const inputs = session.inputMetadata.map((entry) => ({
    name: entry.name,
    isTensor: entry.isTensor,
    type: entry.type,
    rank: normalizeShape(entry.shape).length,
    shape: normalizeShape(entry.shape),
  }));
  const outputs = session.outputMetadata.map((entry) => ({
    name: entry.name,
    isTensor: entry.isTensor,
    type: entry.type,
    rank: normalizeShape(entry.shape).length,
    shape: normalizeShape(entry.shape),
  }));

  for (const [label, actual, expected] of [
    ['input', inputs[0], contract.input],
    ...contract.outputs.map((expectedOutput) => [
      `output "${expectedOutput.name}"`,
      outputs.find((candidate) => candidate.name === expectedOutput.name),
      expectedOutput,
    ]),
  ]) {
    assert(actual, `Missing metadata for ${label}.`);
    assert(actual.isTensor === true, `Expected ${label} to be a tensor.`);
    assert(
      actual.type === expected.type,
      `Expected ${label} type "${expected.type}", got "${actual.type}".`,
    );
    assert(
      actual.rank === expected.rank,
      `Expected ${label} rank ${expected.rank}, got ${actual.rank}.`,
    );
    assert(
      deepEqual(actual.shape, expected.shape),
      `Expected ${label} shape ${JSON.stringify(expected.shape)}, got ${JSON.stringify(actual.shape)}.`,
    );
  }
  assert(inputs.length === 1, `Expected one input metadata entry, got ${inputs.length}.`);
  assert(outputs.length === contract.outputs.length, `Expected ${contract.outputs.length} output metadata entries, got ${outputs.length}.`);

  return { inputs, outputs };
}

async function runMatrixCase(session, matrix) {
  const input = new ort.Tensor('float32', matrix.data, [matrix.rows, matrix.columns]);
  const output = await session.run({ features: input });

  const labelTensor = output.label;
  const probabilityTensor = output.probabilities;
  assert(labelTensor, 'Session output is missing "label".');
  assert(probabilityTensor, 'Session output is missing "probabilities".');

  assert(labelTensor.type === 'int64', `Expected label output type int64, got ${labelTensor.type}.`);
  assert(
    labelTensor.data instanceof BigInt64Array,
    `Expected label data to be BigInt64Array, got ${labelTensor.data?.constructor?.name}.`,
  );
  assert(
    Array.isArray(labelTensor.dims) &&
      labelTensor.dims.length === 1 &&
      labelTensor.dims[0] === matrix.rows,
    `Expected label dims [${matrix.rows}], got ${JSON.stringify(labelTensor.dims)}.`,
  );
  const labels = Array.from(labelTensor.data, (value) => Number(value));
  assert(
    labels.every((value) => value === 0 || value === 1),
    `Expected binary labels 0/1, got ${JSON.stringify([...new Set(labels)])}.`,
  );

  assert(
    probabilityTensor.type === 'float32',
    `Expected probabilities output type float32, got ${probabilityTensor.type}.`,
  );
  assert(
    probabilityTensor.data instanceof Float32Array,
    `Expected probabilities data to be Float32Array, got ${probabilityTensor.data?.constructor?.name}.`,
  );
  assert(
    Array.isArray(probabilityTensor.dims) &&
      probabilityTensor.dims.length === 2 &&
      probabilityTensor.dims[0] === matrix.rows &&
      probabilityTensor.dims[1] === 2,
    `Expected probabilities dims [${matrix.rows}, 2], got ${JSON.stringify(probabilityTensor.dims)}.`,
  );
  assert(
    probabilityTensor.data.length === matrix.rows * 2,
    `Expected ${matrix.rows * 2} probability values, got ${probabilityTensor.data.length}.`,
  );

  const probabilities = [];
  for (let row = 0; row < matrix.rows; row += 1) {
    probabilities.push([
      Number(probabilityTensor.data[row * 2]),
      Number(probabilityTensor.data[row * 2 + 1]),
    ]);
  }
  return {
    labels,
    probabilities,
    labelDims: Array.from(labelTensor.dims),
    probabilitiesDims: Array.from(probabilityTensor.dims),
  };
}

function compareCase(caseResult, pythonReference, sklearnReference, contract, modelName, caseName) {
  const { labels, probabilities, labelDims, probabilitiesDims } = caseResult;
  const rows = labels.length;

  assert(
    pythonReference.labels.length === rows && sklearnReference.labels.length === rows,
    `${modelName} ${caseName}: reference label count does not match Node output.`,
  );
  assert(
    pythonReference.probabilities.length === rows && sklearnReference.probabilities.length === rows,
    `${modelName} ${caseName}: reference probability count does not match Node output.`,
  );

  let maxAbsDiffVsPythonOrt = 0;
  let maxAbsDiffVsSklearn = 0;
  let maxRowSumError = 0;
  let probabilitiesFinite = true;
  let positiveClassColumn1Match = true;
  let labelsMatchArgmax = true;
  let labelParityVsPythonOrt = arraysEqual(labels, pythonReference.labels);
  let labelParityVsSklearn = arraysEqual(labels, sklearnReference.labels);

  for (let row = 0; row < rows; row += 1) {
    const [onTimeProbability, lateProbability] = probabilities[row];
    if (!Number.isFinite(onTimeProbability) || !Number.isFinite(lateProbability)) {
      probabilitiesFinite = false;
    }
    maxRowSumError = Math.max(
      maxRowSumError,
      Math.abs(onTimeProbability + lateProbability - 1),
    );
    for (const column of [0, 1]) {
      maxAbsDiffVsPythonOrt = Math.max(
        maxAbsDiffVsPythonOrt,
        Math.abs(probabilities[row][column] - pythonReference.probabilities[row][column]),
      );
      maxAbsDiffVsSklearn = Math.max(
        maxAbsDiffVsSklearn,
        Math.abs(probabilities[row][column] - sklearnReference.probabilities[row][column]),
      );
    }
    // The positive isLate class is column 1. It must match the recorded
    // positive-class probability reference, proving class ordering did not
    // flip between runtimes.
    if (
      Math.abs(lateProbability - sklearnReference.positiveProbabilities[row]) >
      contract.probabilityAtol
    ) {
      positiveClassColumn1Match = false;
    }
    const expectedLabel = lateProbability > onTimeProbability ? 1 : 0;
    if (labels[row] !== expectedLabel) labelsMatchArgmax = false;
  }

  const problems = [];
  if (!probabilitiesFinite) problems.push('non-finite probability value');
  if (!labelParityVsPythonOrt) problems.push('labels differ from Python ONNX Runtime');
  if (!labelParityVsSklearn) problems.push('labels differ from scikit-learn/XGBoost');
  if (!labelsMatchArgmax) problems.push('labels do not match probability argmax');
  if (!positiveClassColumn1Match) problems.push('positive isLate class is not probability column 1');
  if (maxAbsDiffVsPythonOrt > contract.probabilityAtol) {
    problems.push(
      `probability difference vs Python ONNX Runtime ${maxAbsDiffVsPythonOrt} exceeds tolerance ${contract.probabilityAtol}`,
    );
  }
  if (maxAbsDiffVsSklearn > contract.probabilityAtol) {
    problems.push(
      `probability difference vs scikit-learn/XGBoost ${maxAbsDiffVsSklearn} exceeds tolerance ${contract.probabilityAtol}`,
    );
  }
  if (maxRowSumError > contract.rowSumAtol) {
    problems.push(`probability row sum error ${maxRowSumError} exceeds tolerance ${contract.rowSumAtol}`);
  }
  assert(problems.length === 0, `${modelName} ${caseName}: ${problems.join('; ')}.`);

  return {
    rows,
    labelDims,
    probabilitiesDims,
    labelParityVsPythonOrt,
    labelParityVsSklearn,
    labelsMatchArgmax,
    maxAbsDiffVsPythonOrt,
    maxAbsDiffVsSklearn,
    maxRowSumError,
    probabilitiesFinite,
    positiveClassColumn1Match,
  };
}

function maxProbabilityDifference(left, right, rows) {
  let maximum = 0;
  for (let row = 0; row < rows; row += 1) {
    for (const column of [0, 1]) {
      maximum = Math.max(
        maximum,
        Math.abs(left.probabilities[row][column] - right.probabilities[row][column]),
      );
    }
  }
  return maximum;
}

async function runEmptyBatchCase(session, expected, modelName) {
  const input = new ort.Tensor('float32', new Float32Array(0), [0, 22]);
  if (expected.supported) {
    const output = await session.run({ features: input });
    const labelShape = Array.from(output.label.dims);
    const probabilitiesShape = Array.from(output.probabilities.dims);
    assert(
      deepEqual(labelShape, expected.labelShape) &&
        deepEqual(probabilitiesShape, expected.probabilitiesShape),
      `${modelName} empty batch: expected shapes ${JSON.stringify([expected.labelShape, expected.probabilitiesShape])}, ` +
        `got ${JSON.stringify([labelShape, probabilitiesShape])}.`,
    );
    assert(
      output.label.data.length === 0 && output.probabilities.data.length === 0,
      `${modelName} empty batch: expected zero output values.`,
    );
    return {
      supported: true,
      labelShape,
      probabilitiesShape,
      matchesPythonOrt: true,
    };
  }

  let rejected = false;
  let message = null;
  try {
    await session.run({ features: input });
  } catch (error) {
    rejected = true;
    message = String(error?.message ?? error);
  }
  assert(
    rejected,
    `${modelName} empty batch: Python ONNX Runtime rejected it but Node ONNX Runtime accepted it.`,
  );
  return { supported: false, rejected: true, message, matchesPythonOrt: true };
}

async function runInvalidInputCases(session, invalidInputs, modelName) {
  const results = [];
  for (const testCase of invalidInputs) {
    const dims = testCase.dims;
    const elementCount = dims.reduce((product, value) => product * value, 1);
    let rejected = false;
    let message = null;
    try {
      const input = new ort.Tensor('float32', new Float32Array(elementCount), dims);
      await session.run({ features: input });
    } catch (error) {
      rejected = true;
      message = String(error?.message ?? error);
    }
    assert(
      rejected,
      `${modelName} invalid input ${testCase.case} with dims ${JSON.stringify(dims)} was accepted unexpectedly.`,
    );
    assert(
      message.toLowerCase().includes(testCase.expectedMessageSubstring.toLowerCase()),
      `${modelName} invalid input ${testCase.case}: expected error message to contain ` +
        `"${testCase.expectedMessageSubstring}", got: ${message}`,
    );
    results.push({ case: testCase.case, dims, rejected: true, message });
  }
  return results;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));

  if (args.requirePlatform) {
    assert(
      process.platform === args.requirePlatform,
      `This verification requires platform ${args.requirePlatform}, got ${process.platform}.`,
    );
  }
  if (args.requireArch) {
    assert(
      process.arch === args.requireArch,
      `This verification requires architecture ${args.requireArch}, got ${process.arch}.`,
    );
  }
  assert(
    process.versions.node.startsWith(`${EXPECTED_NODE_MAJOR}.`),
    `This verification requires Node.js ${EXPECTED_NODE_MAJOR}, got ${process.versions.node}.`,
  );

  const bundleDir = path.resolve(args.bundle);
  const manifest = JSON.parse(fs.readFileSync(path.join(bundleDir, 'manifest.json'), 'utf8'));
  assert(
    manifest.format === MANIFEST_FORMAT,
    `Unexpected bundle manifest format ${JSON.stringify(manifest.format)}.`,
  );
  const contract = manifest.contract;
  assert(
    deepEqual([...contract.expectedModels].sort(), [...EXPECTED_MODEL_FAMILIES].sort()),
    `Expected model families ${JSON.stringify(EXPECTED_MODEL_FAMILIES)}, got ${JSON.stringify(contract.expectedModels)}.`,
  );
  const expectedColumns = contract.input.shape[1];
  const matrices = {
    multi: decodeFloat32Matrix(manifest.matrices.multi, expectedColumns, 'multi'),
    single: decodeFloat32Matrix(manifest.matrices.single, expectedColumns, 'single'),
  };
  assert(matrices.multi.rows === manifest.synthetic.evaluationRows, 'Multi-row matrix has an unexpected row count.');
  assert(matrices.single.rows === 1, 'Single-row matrix must have exactly one row.');

  const modelReports = {};
  for (const modelName of contract.expectedModels) {
    const modelEntry = manifest.models[modelName];
    assert(modelEntry, `Bundle manifest is missing model ${modelName}.`);
    const onnxPath = path.join(bundleDir, modelEntry.file);
    const onnxBytes = fs.readFileSync(onnxPath);
    const sha256 = crypto.createHash('sha256').update(onnxBytes).digest('hex');
    assert(
      sha256 === modelEntry.sha256,
      `${modelName}: ONNX file SHA-256 ${sha256} does not match manifest ${modelEntry.sha256}.`,
    );

    // Create the session and check graph input/output metadata before inference.
    const session = await ort.InferenceSession.create(onnxBytes);
    const sessionContract = inspectSessionContract(session, contract);

    const multiRun = await runMatrixCase(session, matrices.multi);
    const multiMetrics = compareCase(
      multiRun,
      modelEntry.pythonOrt.multi,
      modelEntry.sklearn.multi,
      contract,
      modelName,
      'multi',
    );

    const singleRun = await runMatrixCase(session, matrices.single);
    const singleMetrics = compareCase(
      singleRun,
      modelEntry.pythonOrt.single,
      modelEntry.sklearn.single,
      contract,
      modelName,
      'single',
    );
    const singleVsMulti = maxProbabilityDifference(singleRun, multiRun, 1);
    assert(
      singleVsMulti <= contract.probabilityAtol,
      `${modelName}: single-row output differs from the first row of multi-row inference by ${singleVsMulti}, ` +
        `exceeding tolerance ${contract.probabilityAtol}.`,
    );
    assert(
      singleRun.labels[0] === multiRun.labels[0],
      `${modelName}: single-row label differs from the first row of multi-row inference.`,
    );

    const empty = await runEmptyBatchCase(session, contract.emptyBatch, modelName);
    const invalidInputs = await runInvalidInputCases(session, contract.invalidInputs, modelName);

    modelReports[modelName] = {
      file: modelEntry.file,
      sha256,
      contract: sessionContract,
      multi: multiMetrics,
      single: {
        ...singleMetrics,
        matchesMultiFirstRowMaxAbsDiff: singleVsMulti,
      },
      empty,
      invalidInputs,
    };
  }

  // Verify the native binaries only after sessions have loaded them, so the
  // process report reflects the library that actually executed inference.
  const runtime = verifyNativeRuntime({ workspaceRoot: WORKSPACE_ROOT });
  runtime.runtimePackage.versionExpected = '1.24.3';

  const report = {
    format: REPORT_FORMAT,
    runtime,
    contract,
    models: modelReports,
  };
  console.log(JSON.stringify(report, null, 2));
}

try {
  await main();
} catch (error) {
  console.error(error && error.stack ? error.stack : String(error));
  process.exitCode = 1;
}
