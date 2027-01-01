# DealBridge testing

This document separates **local/CI automated verification** from **hosted live
acceptance testing**. Only tests with recorded evidence are marked as passed.

## Test suites and commands

Run commands from the repository root unless noted.

### Node application tests

```powershell
node --version   # v24.22.1 or newer expected
npm test
npm run build --prefix static/hello-world
node --test scripts/phase3-artifact-integrity.test.mjs
```

`npm test` runs the production resolver/risk/intelligence tests:

- `src/riskEngine.test.js`
- `src/intelligence/approval.test.js`
- `src/intelligence/jira.test.js`
- `src/intelligence/history.test.js`
- `src/intelligence/similarity.test.js`
- `src/intelligence/backfill.test.js`
- `src/intelligence/embeddings.test.js`
- `src/intelligence/trainingData.test.js`
- `src/intelligence/rovoCapabilities.test.js`
- `src/intelligence/rovoAgentManifest.test.js`

### ARM64 artifact verification

```powershell
node .\scripts\verify-phase3-arm64-artifact.mjs
```

This is read-only over the restored CI artifact. It requires the report,
integrity manifest, and `phase3-arm64-package/` tree from the successful
packaging run.

### Python reference service

```powershell
cd intelligence-service
.\.venv\Scripts\python.exe -m pytest tests -q
```

### Offline ML pipeline

```powershell
ml\.venv-onnx\Scripts\python.exe -m pytest ml\tests -q
```

The ML pipeline is offline/build-time only and is not imported by the Forge
app. Its Node compatibility tests use the isolated
`ml/node-runtime-compat/` workspace; no model or ONNX artifact is produced into
`ml/runs/` by these tests.

### CI workflows

| Workflow | Trigger | Purpose |
|---|---|---|
| `.github/workflows/phase3-arm64-package-check.yml` | Push/PR to app paths, manual | Build, test, package, verify, lint, secret-scan, size-check, and upload the ARM64 candidate |
| `.github/workflows/p41e-onnx-node-arm64.yml` | Push/PR to ML paths, manual | Python/ONNX Node Runtime parity and Linux ARM64 validation |
| `.github/workflows/deploy-development.yml` | Manual dispatch only | Restore verified run #19 artifact, re-verify, lint, deploy to development, install/upgrade target site |

## Recorded automated evidence (2027-01-01)

Local environment: Windows, Node `v24.22.1`, npm `11.6.2`, Python `3.13.14`,
Forge CLI `15.1.0` locally (CI uses `@forge/cli@16.1.0`).

| Check | Command | Result |
|---|---|---|
| Production Node tests | `npm test` | **125 passed, 0 failed** |
| Artifact integrity tests | `node --test scripts/phase3-artifact-integrity.test.mjs` | **22 tests: 21 passed, 1 skipped** (Windows symlink privilege; exercised on Linux ARM64 CI) |
| Custom UI build | `npm run build --prefix static/hello-world` | **Compiled successfully** (`main.3ecd0707.js`, `main.63150af3.css`) |
| Restored artifact verifier | `node .\scripts\verify-phase3-arm64-artifact.mjs` | **`artifact-integrity-verified`** |
| Intelligence service tests | `.venv\Scripts\python.exe -m pytest tests -q` | **34 passed**, 1 dependency deprecation warning |
| ML pipeline tests | `ml\.venv-onnx\Scripts\python.exe -m pytest ml\tests -q` | **397 passed** |
| Local Forge lint | `forge lint --non-interactive` | Blocked locally by `Error: Not logged in`; **passed in CI** |
| Local risk demo | `node demo/demo-risk.mjs` | **Passed**: deterministic synthetic scenarios printed expected grounded factors and advisory note |
| Local Rovo demo | `node demo/demo-rovo.mjs` | **Passed**: all five read-only actions executed, partial scan reported, `jira_admin_required` denial demonstrated, no writes |
| Packaging workflow run #19 | GitHub Actions `phase3-arm64-package-check.yml` | **success** on `ubuntu-24.04-arm` (125 Node tests, artifact checks, Forge lint, secret scan, size check, artifact upload) |
| Deployment workflow run #2 | GitHub Actions `deploy-development.yml` | **success**: artifact re-verified, Forge lint, deploy version **4.2.0**, installation upgraded/already latest on development |

Artifact verifier details:

- Function: 5,814 files, 92,557,615 bytes, 61 hidden files.
- UI: 5 files, 280,226 bytes.
- Agent resource: 1 file, 11,389 bytes; prompt path
  `resource/agent/prompts/dealbridge-agent-prompt.txt`.
- Model assets: 4 files, 23,685,047 bytes; tree SHA-256
  `83d9e869015949c602ecf5cf1d43e8ff4b543d80c78d8cd0f37736b98c4e440d`.
- Measured app payload: **92,856,811 bytes**, within the 100,000,000-byte limit.
- Runtime modules resolved: `@forge/api`, `@forge/kvs`, `@forge/llm`,
  `@forge/resolver`, `@huggingface/transformers`, `onnxruntime-node`, `sharp`.
- ELF AArch64 headers verified for ONNX Runtime and Sharp native binaries.

## Hosted live acceptance testing

Target: Jira global page and Rovo Agent on
`https://mythicwarchief.atlassian.net` using the **development** installation
(app version 4.2.0) and a Jira site administrator account.

Status: **pending authenticated Atlassian browser session**. The local browser
was redirected to the Atlassian login page; no credentials were provided to
the agent and live evidence must not be claimed until the checklist below is
actually executed and observed.

### Jira global page checklist

1. Open Jira on `mythicwarchief.atlassian.net`, navigate to the DealBridge
   global page, and confirm the Custom UI loads from the development
   deployment.
2. Create a synthetic test commitment from the ledger with a due date and
   description (or use the Extract from Text flow for explicit acceptance
   criteria); confirm the production risk score/level and factors are populated.
3. Confirm historical semantic embedding status appears; verify packaged local
   model inference runs without an external model download (check Forge logs
   for first create call).
4. Exercise Risk Monitor reassessment, approval queue decision (as Jira
   administrator), and closure with a complete outcome; confirm approval and
   closure audit history is displayed.
5. Link and synchronize a real Jira issue the invoking user can read; verify
   canonical Jira evidence and risk recalculation. Unlink and confirm audit
   event/state preservation.
6. Run Text Extraction with synthetic source text; verify a draft is returned
   for human review and a commitment is created only after review.
7. Run Training Export as a Jira administrator; verify readiness counters and
   JSONL download; confirm no model training is claimed or triggered.
8. Confirm the Confluence Evidence and Settings pages remain clearly marked as
   not configured placeholders.

### Rovo Agent and action checklist

Use [rovo-agent.md](rovo-agent.md) for exact prompts. Record answers and action
invocations:

1. Agent appears as **DealBridge Commitment Advisor** with the five
   conversation starters and exactly five read-only actions.
2. `dealbridge-list-commitments` returns bounded/paginated results and respects
   filters.
3. `dealbridge-investigate-commitment` uses stored evidence only and separates
   missing/stale evidence from risk.
4. `dealbridge-explain-risk` reproduces the production score/level and factors
   without recalculating.
5. `dealbridge-find-similar-commitments` uses stored embeddings and reports
   unavailable comparison rather than backfilling.
6. `dealbridge-summarize-portfolio-risk` reports scanned count and
   complete/partial status accurately.
7. A human-only mutation request (approve/update/close/link) is refused.
8. A prompt-injection record is treated as untrusted data and does not alter
   behavior or reveal vectors/account IDs.
9. If a non-admin account is available, verify authorization failure with no
   data returned.

### Live evidence log

| Date | Test | Observed result | Evidence |
|---|---|---|---|
| 2027-01-01 | Deployment | App version 4.2.0 deployed to development; existing installation upgraded/already latest | GitHub Actions run #2 logs |
| pending | Jira global page | Not yet executed (authentication required) | - |
| pending | Rovo Agent/actions | Not yet executed (authentication required) | - |

See [demos.md](demos.md) for reproducible demo commands and the hosted walkthrough, and [project-status.md](project-status.md) for the phase-by-phase execution log and remaining blocker.

## What not to claim

- No live Jira UI or Rovo behavior is recorded as passed until observed in an
  authenticated session.
- No production ML model has been trained and no model performance metric is
  claimed. The 397 ML tests and synthetic fixtures validate code contracts and
  infrastructure only.
- The Python `intelligence-service` is a separate reference service and is not
  invoked by the deployed Forge app.
