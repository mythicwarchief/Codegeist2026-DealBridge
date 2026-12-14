# Phase 4 / P4.0 — training data export (read-only)

P4.0 adds the ability to measure how much labelled delivery history exists in a
development site. It **trains nothing**. No model, metric or probability is
produced by this phase.

## What was added

| File | Purpose |
|---|---|
| `src/intelligence/trainingData.js` | Pure extraction logic: closure classification, label derivation, feature construction, readiness report, authorization gate |
| `src/intelligence/trainingData.test.js` | Unit tests run by `npm test` |
| `src/index.js` | `exportTrainingData` resolver: authorization, bounded pagination, report assembly |
| `manifest.yml` | New `read:jira-work` scope (see below) |
| `static/hello-world/src/App.js` | "Training Export" page: runs the scan, shows the readiness report, downloads the JSONL |

Nothing in Phase 1 (rule engine), Phase 2 (LLM extraction) or Phase 3
(embeddings/similarity/backfill) was changed.

## Authorization

The resolver is manager-scoped **on the server**, not by hiding a UI button:

1. The invocation must carry a Forge user context (`context.accountId`).
2. The app calls Jira, as the invoking user, at
   `GET /rest/api/3/mypermissions?permissions=ADMINISTER`.
3. Only the literal boolean `true` from `permissions.ADMINISTER.havePermission`
   is accepted. Every other value, a missing user, an unconfigured check, or any
   error **fails closed** (`src/intelligence/trainingData.js`,
   `authorizeTrainingExport`).

`GET /rest/api/3/mypermissions` needs the `read:jira-work` scope, so
`manifest.yml` now declares it:

```yaml
permissions:
  scopes:
    - storage:app
    - read:jira-work
```

Adding a scope means the app must be redeployed **and** upgraded on the site:

```bash
forge deploy --non-interactive -e development
forge install --non-interactive --upgrade --site <site-url> --product jira --environment development
```

If the scan reports `Could not verify Jira administrator permission … HTTP 403`,
the most likely cause is that the app was deployed but not upgraded, so the new
scope is not yet granted. Re-run the `install --upgrade` command above.

## Why the package must be rebuilt first

The app is packaged manually from `phase3-arm64-package/` (see
`docs/phase3-arm64-deployment.md`). That candidate is produced on Linux ARM64 by
`.github/workflows/phase3-arm64-package-check.yml`, because Sharp and ONNX
Runtime native files must match `architecture: arm64`.

So P4.0 reaches a site only through a normal CI run:

1. Push/merge the change; the `Phase 3 ARM64 packaging check` workflow runs
   `npm test` (now 70 tests), rebuilds the Custom UI, bundles `src/index.js`,
   assembles and verifies the candidate.
2. Download `phase3-arm64-package` plus its report/integrity artifacts.
3. Restore them into the repository root, then deploy and upgrade as above.

The previously verified artifact no longer matches, and that is expected: the
manifest, the resolver bundle and the UI bundle all changed.

## Producing the readiness report

Open the Jira global page → **Training Export** → **Scan training dataset**.

The page loops over bounded resolver calls (50 commitments per page, 5 pages per
call, up to 200 calls / 10,000 rows in the browser) and shows:

- total commitments scanned
- total closed commitments
- complete closures
- eligible for the binary label
- labelled late / labelled on time
- late-delivery prevalence
- cancelled excluded
- partially fulfilled excluded
- excluded for incomplete or invalid closure data
- missing promised due dates
- invalid or missing actual completion dates
- inconsistent delay durations, missing creation dates
- final status without an audit event
- still open (scanned)
- dataset version and generation timestamp

Counters reconcile exactly:

```
totalCommitmentsScanned = totalClosedCommitments + finalStatusWithoutAuditEvent
                        + unclosedRecordsScanned + invalidRecordsSkipped

totalClosedCommitments  = eligibleForBinaryClassification + cancelledExcluded
                        + partiallyFulfilledExcluded + otherOutcomesExcluded
                        + excludedIncompleteOrInvalid

eligibleForBinaryClassification = labelledLate + labelledOnTime
```

**No statistics are hard-coded anywhere.** The numbers exist only after the scan
runs against a real site's Forge storage. This repository contains zero
labelled records, so nothing can be reported until then.

## Label policy (approved)

| Rule | Implementation |
|---|---|
| Target | Binary late delivery |
| Positive | `closure.delayDurationDays > 0` |
| Late but `fulfilled` | **Positive** (late fulfilment is still lateness) |
| Included outcomes | `fulfilled`, `delayed` |
| Excluded outcomes | `cancelled`, `partially_fulfilled` |
| Closure source | The immutable `audit-event` entity, key `closure:<commitmentId>` |
| Completeness | Reuses `isCompleteClosure` from `src/intelligence/history.js` |
| Delay integrity | `delayDurationDays` is recomputed from the dates and must match the stored value |

A record whose `status` is final but which has no closure audit event is
reported separately and is never labelled: without the immutable event we cannot
prove what happened.

## Dataset format

Versioned JSONL, one object per line (`schemaVersion` is
`dealbridge-training-dataset-v1`):

```json
{
  "schemaVersion": "dealbridge-training-dataset-v1",
  "recordId": "b4f1c0d9a3e2765f",
  "createdAtDate": "2026-02-01",
  "promisedDueDate": "2026-03-01",
  "validation": {
    "actualCompletionDate": "2026-03-05",
    "delayDurationDays": 4,
    "outcome": "fulfilled"
  },
  "features": {
    "leadTimeDays": 28,
    "dueWeekday": 0,
    "dueDayOfMonth": 1,
    "dueIsMonthEnd": false,
    "category": "integration",
    "titleLength": 23,
    "descriptionLength": 56,
    "descriptionWordCount": 10,
    "hasAcceptanceCriteria": true,
    "acceptanceCriteriaLength": 63,
    "obligationCount": 1,
    "obligationTotalLength": 27,
    "phase1ScoreAtCreation": 43,
    "phase1LevelAtCreation": "medium",
    "phase1FactorCountAtCreation": 3
  },
  "label": { "isLate": true }
}
```

The example above is illustrative of the shape only — it is **not** a record
from any site.

Rules the format enforces:

- `label` and `validation` hold label-side facts. Only `features` may ever be
  handed to a model.
- `actualCompletionDate`, `delayDurationDays` and `outcome` never enter
  `features`.
- `recordId` is a salted SHA-256 prefix of the commitment id. Customer, owner,
  deal names, raw title/description/notes and semantic embeddings are never
  exported.
- Features are creation-time facts. The Phase 1 score is recomputed from an
  explicit creation-time snapshot with `today = createdAtDate`, which reproduces
  the score stored when the commitment was created. Stored
  `riskAssessment`/`riskAssessmentHistory` snapshots are never read, because they
  can include assessments made after the due date.
- `status` is forced to `pending` in the snapshot, because that is the only
  status a commitment can have at creation. Reading the stored post-closure
  status would leak the label.

## Limitations that must be reported alongside any numbers

1. No model has been trained; no metric is implied by the readiness report.
2. Edits after creation are not versioned, so text features and the promised due
   date reflect the stored record (the promised date comes from the closure).
3. Deletion is permanent (`deleteCommitment` hard-deletes), so commitments
   deleted after closure are absent — survivorship bias is unknowable.
4. `partially_fulfilled` has no comparable delay duration by design, so its
   outcomes cannot join the binary label.
5. Jira signals (`commitment.jira`, `evidenceLastChecked`) are never persisted by
   the resolvers and are therefore not features.
6. The advisory thresholds surfaced in the report (200 labelled rows, 50
   positives) are decision aids from the approved audit, not automatic gates.

## Next step

Report the readiness numbers, then decide whether to proceed to P4.1 (offline
training). Do not train on fewer than the agreed minimum without an explicit
decision recorded by the product owner.
