# DealBridge ML pipeline foundation (offline-only)

This directory is the standalone, **offline / build-time Python** foundation for
future DealBridge predictive modelling. It is not imported by the Forge app,
not packaged into `phase3-arm64-package/`, and does not replace or alter the
Phase 1 rule-based risk engine in `src/riskEngine.js`.

P4.1a implements the feature contract and strict dataset validator. P4.1b adds
deterministic preprocessing, temporal splitting and binary metrics. P4.1c adds
the reproducible offline training orchestrator and model factories. P4.1d adds a
validated ONNX export layer for the three model families. P4.1e adds isolated
Node.js ONNX Runtime 1.24.3 compatibility tests plus Linux ARM64 validation
automation. The pipeline still does not train a model on the site's dataset,
does not ship an ONNX file into the Forge app and makes no model-performance
claims.

## Files

| Path | Purpose |
|---|---|
| `dealbridge_ml/schema.py` | Exact `dealbridge-training-dataset-v1` contract, strict JSON types, strict dates, record-id format, cross-field invariants and standalone `features` validation |
| `dealbridge_ml/dataset.py` | Strict JSONL loader, duplicate `recordId` detection, SHA-256 provenance and summary counts |
| `dealbridge_ml/preprocess.py` | Canonical 22-column float32 feature encoding, serializable preprocessing spec, train-only scaler fitting and transform-only validation/test interface |
| `dealbridge_ml/splits.py` | Deterministic temporal train/validation/test split using creation cutoffs and outcome availability |
| `dealbridge_ml/metrics.py` | Average Precision, ROC-AUC, Brier score, calibration curve, confusion matrix at an explicit threshold and positive-prevalence baseline |
| `dealbridge_ml/models.py` | Conservative fixed model factories for Logistic Regression, Random Forest and XGBoost, plus validated positive-class probability output |
| `dealbridge_ml/train.py` | CLI training orchestrator: guardrails, temporal split, train-only preprocessing, validation-based selection, single test evaluation and artifact/provenance writing |
| `dealbridge_ml/export.py` | ONNX export layer: shared `[None, 22]` float32 contract, opset 21 / IR ≤ 13 enforcement, provenance metadata, ONNX checker and shape inference, converter-version normalization |
| `tests/test_schema.py` | Validator tests |
| `tests/test_dataset.py` | Loader/summary/CLI tests |
| `tests/test_preprocess.py` | Encoding, leakage, spec serialization and training-only fitting tests |
| `tests/test_splits.py` | Chronological boundaries, outcome availability, class distribution and deterministic ordering tests |
| `tests/test_metrics.py` | Metric arithmetic, edge cases, input validation and single-class behavior tests |
| `tests/test_models.py` | Factory configuration, fixed seeds, probability shape/class-order validation and invalid-output tests |
| `tests/test_train.py` | Guardrails, override logging, no-fit-before-approval, train-only preprocessing, validation-only selection, test isolation, provenance and split-failure tests |
| `tests/test_export.py` | Shared ONNX graph contract, opset/IR constraints, provenance metadata, ONNX checker/shape inference, ONNX Runtime parity against fitted synthetic estimators, graph-mutation rejection and invalid-input tests |
| `tools/onnx_node_compat.py` | Offline P4.1e harness: fits deterministic synthetic models, exports temporary ONNX files, compares Python ORT vs estimator predictions, runs the isolated Node verifier and deletes temporary artifacts |
| `tools/validate_onnx_node_arm64.sh` | Reproducible Linux ARM64 validation wrapper (requires Linux aarch64, Node.js 24 and Python 3.13; verifies native ELF AArch64 binaries) |
| `node-runtime-compat/` | Isolated Node.js 24 test workspace with its own `package.json`/`package-lock.json`/`node_modules`, pinning `onnxruntime-node` directly to `1.24.3`; not part of the Forge app or production bundle |
| `tests/test_onnx_node_compat.py` | Cross-runtime parity, metadata/contract, empty-batch, invalid-input, native-architecture and tampered-manifest failure tests; integration tests skip when the isolated Node workspace is not installed |
| `tests/fixtures/valid_synthetic_dataset.jsonl` | **Explicitly synthetic** five-row fixture, only for schema and validator tests |
| `requirements.txt` | Pinned offline Python dependencies for the training modules and the separate ONNX export stack; the export stack exists only in the isolated `ml/.venv-onnx` environment, nothing was installed by the code |
| `runs/` | Gitignored output directory for `run_manifest.json`, validation/test metrics, preprocessing spec and trained `.joblib` model artifacts |

## Dataset contract (`dealbridge-training-dataset-v1`)

One JSON object per line, exact envelope keys only:

```text
schemaVersion, recordId, createdAtDate, promisedDueDate,
validation { actualCompletionDate, delayDurationDays, outcome },
features { 15 fixed feature keys },
label { isLate }
```

The only accepted feature keys, in contract order, are:

```text
leadTimeDays, dueWeekday, dueDayOfMonth, dueIsMonthEnd, category,
titleLength, descriptionLength, descriptionWordCount, hasAcceptanceCriteria,
acceptanceCriteriaLength, obligationCount, obligationTotalLength,
phase1ScoreAtCreation, phase1LevelAtCreation, phase1FactorCountAtCreation
```

Strict validation rules:

- exact schema version, exact envelope keys, exact nested keys, exact 15 feature keys;
- booleans are not accepted as integers and floats are not accepted for integral fields;
- dates are strict `YYYY-MM-DD` values and real calendar dates;
- `recordId` is exactly 16 lowercase hexadecimal characters;
- `category` is one of the eight contract categories; `phase1LevelAtCreation` matches
  the score thresholds in `src/riskEngine.js`;
- derived feature checks: `leadTimeDays`, `dueWeekday` (Sunday = 0),
  `dueDayOfMonth`, `dueIsMonthEnd`, `hasAcceptanceCriteria`, score/level;
- label checks: `delayDurationDays == max(0, actualCompletionDate - promisedDueDate)`,
  `isLate == (delayDurationDays > 0)`, `outcome` is `fulfilled` or `delayed`,
  and `delayed` requires a positive delay;
- temporal check: `validation.actualCompletionDate` cannot be before
  `createdAtDate` (impossible completion-before-creation sequence); a
  `promisedDueDate` before creation remains valid as a negative lead time;
- the loader additionally rejects blank lines, malformed JSON, duplicate JSON
  object keys, `NaN`/`Infinity`, non-object rows, duplicate `recordId` values,
  empty files and invalid UTF-8.

Features remain the only model input; `label` and `validation` hold label-side
facts. The validator never reads customer/owner names, raw text, closure notes
or embeddings because those fields are not part of the export envelope.

## Canonical preprocessing (P4.1b)

`preprocess.transform_features(features, spec=None)` accepts **only** a
`features` object with the exact 15 contract keys. Passing a full row or extra
metadata (`label`, `validation`, `recordId`, dates, status, embeddings, etc.)
is rejected by the same strict schema validator. Invalid types, negative
counts, inconsistent risk level/score and unknown categories are rejected.
Upstream P4.0 maps unknown categories to `other`; P4.1b never silently remaps an
out-of-contract value.

The canonical first input feature order is exactly the P4.0 tuple:

```text
leadTimeDays
dueWeekday
dueDayOfMonth
dueIsMonthEnd
category
titleLength
descriptionLength
descriptionWordCount
hasAcceptanceCriteria
acceptanceCriteriaLength
obligationCount
obligationTotalLength
phase1ScoreAtCreation
phase1LevelAtCreation
phase1FactorCountAtCreation
```

Encoding specification (`dealbridge-preprocessing-v1`):

| Input | Encoding | Output columns |
|---|---|---|
| 11 numeric integer fields (`leadTimeDays`, `dueWeekday`, `dueDayOfMonth`, `titleLength`, `descriptionLength`, `descriptionWordCount`, `acceptanceCriteriaLength`, `obligationCount`, `obligationTotalLength`, `phase1ScoreAtCreation`, `phase1FactorCountAtCreation`) | Converted to `float32` | One column each, same name |
| `dueIsMonthEnd`, `hasAcceptanceCriteria` | Boolean to `0.0` / `1.0` | One column each, same name |
| `category` | One-hot against the fixed eight-value enum in contract order: `feature`, `integration`, `customization`, `delivery`, `migration`, `support`, `training`, `other` | `category_feature`, `category_integration`, `category_customization`, `category_delivery`, `category_migration`, `category_support`, `category_training`, `category_other` |
| `phase1LevelAtCreation` | Fixed ordinal mapping: `low=0.0`, `medium=1.0`, `high=2.0`, `critical=3.0` | `phase1LevelAtCreation_ordinal` |

Canonical output order (22 columns, dtype `float32`):

```text
0  leadTimeDays
1  dueWeekday
2  dueDayOfMonth
3  dueIsMonthEnd
4  category_feature
5  category_integration
6  category_customization
7  category_delivery
8  category_migration
9  category_support
10 category_training
11 category_other
12 titleLength
13 descriptionLength
14 descriptionWordCount
15 hasAcceptanceCriteria
16 acceptanceCriteriaLength
17 obligationCount
18 obligationTotalLength
19 phase1ScoreAtCreation
20 phase1LevelAtCreation_ordinal
21 phase1FactorCountAtCreation
```

No feature is selected out or silently removed. Encoding is independent of
input dict key order and dataset row order.

`PreprocessingSpec` is serializable with
`serialize_preprocessing_spec(spec)` / `deserialize_preprocessing_spec(text)`
and fails closed on version/order/encoding mismatches.

### Scaling and train-only fitting

The encoded vector is unscaled by default (`default_preprocessing_spec()`).
When numeric standardization is needed (for example future logistic
regression), `fit_preprocessing_spec(training_feature_rows, scale_numeric=True)`
fits one mean and population standard deviation (`ddof=0`) per numeric integer
feature **on training rows only**; constant columns store `std=1.0` and scale
to `0.0`. Booleans, one-hots and the ordinal risk level are never scaled.

Validation/test rows must use the returned spec through
`transform_features(features, spec)` or `transform_feature_rows(rows, spec)`.
Those functions never fit or update parameters.

## Temporal splitting (P4.1b)

`split_temporal(records, training_cutoff=..., validation_cutoff=...)` uses
explicit whole-day `YYYY-MM-DD` (or `datetime.date`) cutoffs and the fields
present in the P4.0 export:

| Partition | Rule |
|---|---|
| `train` | `createdAtDate <= training_cutoff` **and** `validation.actualCompletionDate <= training_cutoff` |
| `validation` | `training_cutoff < createdAtDate <= validation_cutoff` **and** `validation.actualCompletionDate <= validation_cutoff` |
| `test` | `createdAtDate > validation_cutoff` (final outcomes may be used retrospectively for final test evaluation only) |
| `excluded_unavailable_training_cutoff` | `createdAtDate <= training_cutoff` and `actualCompletionDate > training_cutoff` (right-censored for the simulated training cutoff) |
| `excluded_unavailable_validation_cutoff` | `training_cutoff < createdAtDate <= validation_cutoff` and `actualCompletionDate > validation_cutoff` (right-censored for the simulated validation cutoff) |

`validation.actualCompletionDate` is when the outcome becomes observable:

- **Training-time availability:** training rows need both creation and outcome
  on/before `training_cutoff`.
- **Validation-time availability:** validation rows are created after
  `training_cutoff` and on/before `validation_cutoff`, and their outcomes must
  also be observed by `validation_cutoff`. This ensures validation outcomes used
  for model selection, calibration and threshold choice would have been known
  at validation time. Rows created in the validation window whose outcomes
  complete after `validation_cutoff` are explicitly reported as right-censored
  for validation and excluded.
- **Retrospective test evaluation:** test rows are selected strictly by
  `createdAtDate > validation_cutoff`. Their final outcomes may be observed
  later and are used **only** for retrospective final test evaluation; they
  must never be used for preprocessing fitting, model selection, calibration or
  threshold tuning. Preprocessing is fitted on the training partition only.

Right-censored rows are exposed both as combined
`excluded_unavailable` and per-cutoff
`excluded_unavailable_training_cutoff` / `excluded_unavailable_validation_cutoff`,
and in the report under `right_censored.training_cutoff` and
`right_censored.validation_cutoff`. Cutoff comparisons use whole dates, so rows
sharing the same `createdAtDate` cannot straddle train/validation/test. Each
partition is sorted deterministically by `(createdAtDate, recordId)` ascending.

The result includes `report` with cutoffs, rules, `evaluation_policy`,
per-partition row counts, class distribution (`late_count`, `on_time_count`,
`late_prevalence`), temporal boundaries (`created_at_min/max`,
`promised_due_min/max`, `actual_completion_min/max`) and explicit
right-censored summaries for each simulated cutoff. The split raises
`SplitError` if a train/validation/test partition is empty, contains only one
class, has invalid cutoffs, or contains invalid/duplicate rows.

### Limitations

This is a documented historical simulation, **not** a leakage-proof
reconstruction of everything known at a historical time:

- dates are day-granular; exact label observation times are unavailable;
- the export has creation-time feature values but not snapshots of when source
  fields were edited or external evidence became known;
- outcome availability is approximated by `actualCompletionDate <= cutoff date`;
- rows whose outcomes completed after the training or validation cutoff are
  excluded as right-censored for that cutoff;
- test rows are chosen by creation date after `validation_cutoff`; their final
  outcomes are retrospective evaluation facts only, not historical inputs
  available for training, model selection, calibration or threshold tuning;
- deleted/never-exported commitments are absent (survivorship bias).

These limitations are also emitted in every split report.

## Metrics (P4.1b)

Positive class is always `isLate = true`. All functions validate equal lengths,
finite probabilities in `[0, 1]` and binary label values. Metrics are computed
with the locally installed `numpy` and `scikit-learn`; nothing is installed by
the code.

| Metric | Definition / behavior |
|---|---|
| Average Precision (primary PR-AUC) | `sklearn.metrics.average_precision_score`; returns `{"value": null, "reason": "..."}` for single-class labels |
| ROC-AUC | `sklearn.metrics.roc_auc_score`; returns `null` with reason for single-class labels |
| Brier score | `sklearn.metrics.brier_score_loss`; defined even for single-class labels |
| Calibration curve | Uniform probability bins over `[0, 1]`; each non-empty bin reports `bin_index`, `bin_lower`, `bin_upper`, `count`, `mean_predicted`, `fraction_positive` |
| Confusion matrix | Requires an explicitly supplied threshold; `probability >= threshold` predicts late; returns `true_negative`, `false_positive`, `false_negative`, `true_positive` counts |
| Positive-class prevalence baseline | Observed fraction of late rows (`positive_prevalence` / `positive_prevalence_baseline`) |

`evaluate_binary_metrics(y_true, y_prob, threshold=..., n_bins=10)` combines
all metrics into a JSON-serializable dictionary. It never tunes a threshold:
threshold selection belongs to validation-only model comparison in a later
stage. Tiny synthetic test arrays are only for unit tests and are never evidence
of DealBridge model performance.

## Training infrastructure (P4.1c)

`dealbridge_ml.models` provides three fixed, conservative model factories. No
automatic hyperparameter search is implemented, and preprocessing remains
separate and must be fitted on training rows only.

| Model id | Library | Initial hyperparameters |
|---|---|---|
| `logistic_regression` | `LogisticRegression` | default L2 regularization, `C=1.0`, `solver=lbfgs`, `max_iter=1000`, `tol=1e-4`, fitted intercept, fixed `random_state`; solver configured single-threaded (`n_jobs` is deprecated/not applicable in scikit-learn 1.9) |
| `random_forest` | `RandomForestClassifier` | `n_estimators=200`, `max_depth=6`, `min_samples_leaf=5`, `max_features=sqrt`, bootstrap enabled, fixed `random_state`, `n_jobs=1` |
| `xgboost` | `XGBClassifier` (lazy import) | `n_estimators=100`, `max_depth=3`, `learning_rate=0.05`, `min_child_weight=1`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `objective=binary:logistic`, `eval_metric=logloss`, `tree_method=hist`, fixed `random_state`, `n_jobs=1` |

The default seed is `42` and is recorded in the run manifest and model
hyperparameters. `predict_late_probabilities()` validates the 22-column input,
requires `classes_ == [0, 1]`, checks `predict_proba` shape `(n_samples, 2)` and
finite `[0, 1]` probabilities, and returns the positive column for
`isLate=true` (class 1).

**XGBoost dependency status:** the `xgboost` package is **not installed** in the
base local Python environment; P4.1c did not install it. The factory imports
XGBoost lazily and raises `MissingDependencyError` when unavailable; the
orchestrator records XGBoost as `ineligible` with an explicit reason rather than
scoring it zero. The isolated export environment `ml/.venv-onnx` (created
separately for P4.1d, documented in `requirements.txt`) does contain the audited
pin `xgboost==3.4.1`, so ONNX export of that family can be tested there.

### Orchestration flow (`dealbridge_ml.train`)

1. Load and strictly validate the JSONL dataset.
2. Record dataset SHA-256 and run provenance.
3. Enforce advisory guardrails **before any split, preprocessing fit or model
   fit**: default minima are **200 eligible labelled records** and **50 positive
   late-delivery records**. These are conservative engineering gates, not
   statistical guarantees. The default run refuses the current tiny synthetic
   fixture and the current 8-record operational export.
4. Create temporal train/validation/test splits with the P4.1b rules.
5. Fit preprocessing on **training features only**.
6. Transform validation and test with the frozen training specification.
7. Train each model family with the fixed configuration. A model that cannot
   build, fit, produce valid probabilities or has an undefined validation
   Average Precision is marked `ineligible` with a reason, never silently scored
   zero.
8. Evaluate validation metrics for each eligible model. The decision threshold
   is selected on **validation predictions only** (maximum positive-class F1,
   ties prefer the higher threshold). Select the model with the highest
   validation Average Precision; deterministic tie-break is lowest validation
   Brier score, then model name ascending.
9. Evaluate the selected model on the test partition **exactly once**, using the
   validation-selected threshold. Test outcomes are retrospective final
   evaluation only and are never used for preprocessing fitting, model
   selection, calibration or threshold tuning.

`--allow-below-advisory-threshold` is the explicit override for below-threshold
engineering runs. It is recorded in the manifest under `guardrails` and
`advisory_threshold_override`, emits a prominent warning to stderr, and never
bypasses schema validation or temporal split validation. Synthetic data must
never be presented as operational evidence.

### Run outputs

All outputs are written under `ml/runs/<run-id>/` (gitignored):

| Artifact | Contents |
|---|---|
| `run_manifest.json` | Pipeline version, UTC timestamp, git commit SHA if available, dataset file name and SHA-256, schema version, 15 input / 22 output feature order, preprocessing spec and version, Python and dependency versions, fixed seed, temporal cutoffs, split report, row counts and class distributions for all partitions including right-censored rows, guardrail/override status and warnings, model configurations and hyperparameters, model eligibility status, validation metrics, selection details, selected-model test metrics, known limitations and artifact paths |
| `validation_metrics.json` | Per-model eligibility, validation threshold selection and validation metrics (Average Precision, ROC-AUC, Brier score, calibration curve, confusion matrix, prevalence baseline) |
| `test_metrics.json` | Single retrospective test evaluation of the validation-selected model using the validation threshold |
| `preprocessing_spec.json` | Serialized `dealbridge-preprocessing-v1` spec with training-only fitted numeric means/stds |
| `<model>.joblib` | Trained model artifacts for eligible models (only inside the run directory; never copied into Forge packages) |

No credentials, raw commitment text or dataset rows are written to provenance.

## ONNX export (P4.1d)

`dealbridge_ml.export` converts an already fitted model into a small, validated
ONNX graph with one shared contract for all three families:

| Graph element | Contract |
|---|---|
| Input `features` | `tensor(float)`, shape `[None, 22]` (canonical preprocessed columns) |
| Output `label` | `tensor(int64)`, shape `[None]` |
| Output `probabilities` | `tensor(float)`, shape `[None, 2]`; column 1 is the positive `isLate` class |

`zipmap` is explicitly disabled, so probabilities are a tensor rather than the
default list of maps. Preprocessing remains a **versioned external step**: the
graph consumes the 22 float32 columns produced by
`dealbridge_ml.preprocess` and contains no scaler, one-hot encoder or other
Python preprocessing. The export validates that the graph contains only the
single expected `ai.onnx.ml` operator and zero default-domain operators, which
makes an accidentally embedded preprocessing step a hard failure.

### Conversion routes

| Model | Converter | Requested main opset | Notes |
|---|---|---|---|
| `logistic_regression` | `skl2onnx.to_onnx` | 21 | Emits one `LinearClassifier`; skl2onnx writes the main-domain opset entry twice, which the export de-duplicates |
| `random_forest` | `skl2onnx.to_onnx` | 21 | Emits one `TreeEnsembleClassifier` |
| `xgboost` | `onnxmltools.convert_xgboost` | min(21, onnxmltools cap) = 15 | onnxmltools 1.17.0 caps its topology at opset 15 and emits only `ai.onnx.ml` nodes, so the graph declares no main opset. The export adds the required `"" : 21` declaration because no node depends on main-domain semantics, and records this normalization in metadata |

### Opset and IR policy

- Main ONNX domain is always declared as **opset 21**, exactly once.
- `ai.onnx.ml` must be within **opset 1–4**. Opset 5 changes tree-ensemble
  attributes and is rejected rather than silently accepted.
- ONNX **IR version must be ≤ 13**, the ceiling of the audited runtime
  (onnxruntime 1.24.3 embedding ONNX 1.20.1). Exports above the ceiling are
  refused.
- Unsupported operator domains, duplicate opset entries and graphs with
  default-domain operators are rejected with explicit errors.

### Validation gates

`export_model()` refuses to return an artifact unless all of the following pass:

1. the estimator is one of the three registered families (correct library
   class), is fitted, was fitted on exactly 22 columns and exposes
   `classes_ == [0, 1]`;
2. the graph declares the opset/IR policy above with one entry per domain;
3. the single input and both outputs match the name, dtype and shape contract;
4. every node is in `ai.onnx.ml` and the expected operator for that family is
   present (`LinearClassifier` or `TreeEnsembleClassifier`);
5. `onnx.shape_inference.infer_shapes(..., strict_mode=True)` succeeds;
6. `onnx.checker.check_model(..., full_check=True)` accepts the model.

The returned `ExportResult` carries the validated `ModelProto`, the exact
serialized bytes, their SHA-256, and a JSON-safe summary. Files are written only
when an explicit `output_path` (or `export_models(output_dir=...)`) is supplied.

### Provenance metadata

Graph-level provenance is stored in ONNX `metadata_props` (no sidecar needed):

- export format version and UTC creation time;
- model type, library and fully qualified estimator class;
- dataset schema version (`dealbridge-training-dataset-v1`) and preprocessing
  spec version (`dealbridge-preprocessing-v1`), with an explicit note that
  preprocessing is external;
- the 15-name input feature order and 22-name output feature order as JSON;
- input/output names, dtypes, shapes, positive class and probability-column
  semantics;
- main opset, `ai.onnx.ml` opset, IR version, requested converter opset and
  whether the declarative main-opset normalization was applied;
- training run ID and dataset SHA-256 when supplied by the caller;
- Python, numpy, scikit-learn, ONNX, skl2onnx, XGBoost, onnxmltools and
  onnxruntime versions.

`export_models(models, output_dir=..., training_run_id=..., dataset_sha256=...)`
writes `<model>.onnx` for each supplied family plus a deterministic
`onnx_export_manifest.json` containing the shared feature contract, provenance
and one graph summary per model.

### Usage and evidence

```python
from dealbridge_ml.export import export_models

# `fitted_models` comes from the P4.1c training run; only export what was fitted.
export_models(
    fitted_models,
    output_dir=run_dir,
    training_run_id=run_id,
    dataset_sha256=dataset_hash,
)
```

The test suite fits each family on a deterministic synthetic matrix and checks
ONNX Runtime parity against the original estimator. On that synthetic data the
maximum absolute probability difference is ≤ 3.4e-7, labels match
`predict()`, probabilities sum to 1 per row and column 1 matches
`predict_late_probabilities`. This is converter-parity evidence only, **not**
evidence of real-world DealBridge performance.

Exported graphs are local build artifacts. They belong under the gitignored
`ml/runs/` directory, are never committed and are not bundled into the Forge app
by this layer. P4.1e Node.js compatibility verification is described below;
Linux ARM64 compatibility is only claimed once the ARM64 validation job passes
on a real Linux ARM64 runner.

## Node.js ONNX Runtime compatibility (P4.1e)

P4.1d exports the three model families with main opset 21, `ai.onnx.ml` opset 1,
IR ≤ 13 and the fixed input/output contract:

- input `features`: float32, rank 2, shape `[None, 22]`;
- outputs `label`: int64, rank 1, shape `[None]`; `probabilities`: float32,
  rank 2, shape `[None, 2]`;
- positive class `isLate` is always probability column 1.

P4.1e verifies that the exact same graphs produce the same contract and
predictions under Node.js `onnxruntime-node@1.24.3`. Compatibility test
dependencies live **only** in the isolated workspace `ml/node-runtime-compat/`,
which has its own `package.json`, `package-lock.json` and `node_modules`.
`onnxruntime-node` is pinned exactly to `1.24.3` as a direct dependency there;
it is not added to the root Forge `package.json`, `phase3-arm64-package/`, the
Forge manifest or any resolver code. The Node compatibility tests are not part
of the Forge app and are never bundled.

### How the compatibility check works

`tools/onnx_node_compat.py` performs the full check offline:

1. fits deterministic synthetic Logistic Regression, Random Forest and XGBoost
   models using the existing `dealbridge_ml` factories (no DealBridge site data,
   no real training claim);
2. exports each model with `dealbridge_ml.export.export_model` into a system
   temporary directory (never inside the repository);
3. runs each ONNX model with Python ONNX Runtime 1.24.3 (same version as Node)
   and compares against the original scikit-learn/XGBoost estimator;
4. launches `node-runtime-compat/verify.mjs`, which loads the ONNX bytes with
   the isolated `onnxruntime-node@1.24.3` and checks:
   - input name/type/rank/dimensions and output names/types/ranks/dimensions;
   - label parity against Python ONNX Runtime and the original estimator,
     including class ordering (`label` matches the probability argmax and positive
     `isLate` remains column 1);
   - probability parity within tolerance, finite values and row sums equal to 1;
   - single-row inference matches the first row of multi-row inference;
   - empty-batch behavior is supported with shapes `(0,)` and `(0, 2)` on both
     runtimes (explicitly asserted, not silently skipped);
   - invalid feature widths (21/23) and rank 3 are rejected with clear errors
     mentioning the expected dimension/rank;
   - the loaded `onnxruntime_binding.node` and ONNX Runtime shared library come
     from the isolated package directory and their binary headers match the
     Node process architecture (ELF, PE or Mach-O header inspection, not just
     `process.arch`).
5. any contract or parity mismatch makes the Node verifier exit non-zero and the
   Python harness fail the run; the temporary directory is always removed.

Tolerance is `1e-5` absolute for probabilities and row sums. Both runtimes run
the same ONNX graph and return float32 probabilities; float32 epsilon is about
`1.19e-7`, observed differences are a few ulps (≤ ~4e-7), and `1e-5` leaves
margin for accumulation order and threshold rounding while remaining far below
class-order swaps or wrong-model differences. In practice the same
`onnxruntime` CPU kernels give an exact 0 difference between Python and Node.

### Running locally (Windows x64 example)

```powershell
# From the repository root. Installs only the isolated workspace dependencies.
npm ci --prefix ml/node-runtime-compat
npm test --prefix ml/node-runtime-compat

# Uses the pinned offline Python export environment (ml/.venv-onnx).
& ml\.venv-onnx\Scripts\python.exe ml\tools\onnx_node_compat.py
& ml\.venv-onnx\Scripts\python.exe -m pytest ml\tests\test_onnx_node_compat.py -q
```

The full Python suite (`ml/tests`) runs the compatibility integration tests
automatically when Node.js and `ml/node-runtime-compat/node_modules` are
available; otherwise those tests are skipped with an explicit reason.
`DEALBRIDGE_SKIP_NODE_INTEGRATION=1` can suppress them deliberately. All
temporary `.onnx` files and manifests are created in the system temp directory
and deleted before the harness returns; no `ml/runs/` artifacts are produced.

### Linux ARM64 validation

A separate workflow, `.github/workflows/p41e-onnx-node-arm64.yml`, runs on
GitHub's `ubuntu-24.04-arm` runner with Node.js 24 and Python 3.13. It installs
the pinned Python stack, runs the full Python suite, then executes
`ml/tools/validate_onnx_node_arm64.sh`, which:

- refuses to run unless the host is Linux `aarch64` and Node.js is `24.x`;
- installs the isolated Node workspace with `npm ci` and runs its tests;
- runs the same synthetic compatibility suite with
  `--require-platform linux --require-arch arm64`;
- proves the loaded `onnxruntime_binding.node` and `libonnxruntime.so` are
  genuinely AArch64 ELF binaries from their ELF headers.

The workflow can also be triggered manually (`workflow_dispatch`) and uploads
the JSON compatibility report. The script can be run directly on any Linux
ARM64 host with Python 3.13:

```bash
bash ml/tools/validate_onnx_node_arm64.sh --report-file /tmp/p41e-report.json
```

Until that ARM64 validation has actually succeeded on an ARM64 runner, Linux
ARM64 compatibility is **not** claimed. Local Windows x64 verification does not
substitute for the ARM64 job.

## Fixture warning

`tests/fixtures/valid_synthetic_dataset.jsonl` is a tiny hand-constructed
synthetic fixture (5 rows: 3 late, 2 on-time) generated solely to exercise the
schema and validator. It is not operational DealBridge data and must **never**
be used to train a model or claim model performance. The current real export
has only 8 eligible records and is likewise below the advisory thresholds; no
model has been trained.

## Run locally

From the repository root:

```powershell
python -m pytest ml/tests -q
python -m pytest ml/tests/test_models.py ml/tests/test_train.py -q
$env:PYTHONPATH = "ml"
python -m dealbridge_ml.dataset ml/tests/fixtures/valid_synthetic_dataset.jsonl

# Default guardrails refuse tiny/below-threshold data before fitting. Example
# of the explicit below-threshold override (synthetic/infrastructure use only):
python -m dealbridge_ml.train --dataset ml/tests/fixtures/valid_synthetic_dataset.jsonl `
  --training-cutoff 2026-03-31 --validation-cutoff 2026-06-30 `
  --allow-below-advisory-threshold
```

Or from `ml/`:

```powershell
python -m pytest -q
python -m pytest tests/test_models.py tests/test_train.py -q
python -m dealbridge_ml.dataset tests/fixtures/valid_synthetic_dataset.jsonl
```

The ONNX export tests require the isolated export environment:

```powershell
# From the repository root:
& ml\.venv-onnx\Scripts\python.exe -m pytest ml/tests -q

# Or from ml/:
& .venv-onnx\Scripts\python.exe -m pytest -q
```

The dataset CLI exits non-zero with a line-numbered error when validation fails;
on success it prints a JSON summary with record counts, label counts, prevalence
and the dataset SHA-256. The training CLI exits non-zero when guardrails, schema
validation, temporal splitting or model evaluation fails. It refuses the tiny
5-row synthetic fixture by default because the advisory dataset-size guardrails
are not met; schema validation and temporal split validation still apply if the
override is used.

## Out of scope

Production model training on the site's dataset, Forge inference integration,
packaging ONNX artifacts or `onnxruntime-node` into the Forge production bundle,
probability calibration fitting and any deployment. Node.js/ARM64 runtime
compatibility validation was out of scope for P4.1d and is covered by P4.1e
(Windows x64 verified locally; Linux ARM64 pending the separate ARM64 workflow
or validation script succeeding on an ARM64 host). No Forge manifest, resolver
or app source, root `package.json`, Phase 3 artifact or `intelligence-service`
file is changed by P4.1a–P4.1e. Dependencies for the export tests exist only in
the isolated `ml/.venv-onnx` environment, and the isolated Node compatibility
dependency exists only in `ml/node-runtime-compat/node_modules`; the code never
installs dependencies automatically.
