# DealBridge: portfolio case study

## Project snapshot

**Product:** DealBridge — commitment governance for Jira Cloud  
**Platform:** Atlassian Forge (Jira global page Custom UI, resolver functions, custom Rovo Agent, five read-only Rovo actions)  
**Status:** Deployed to the development environment on `https://mythicwarchief.atlassian.net` as app version **4.2.0**; automated verification is complete; live Jira/Rovo acceptance is pending an authenticated Atlassian session.  
**Repository:** `mythicwarchief/Codegeist2026-DealBridge`

## The problem

Sales and delivery teams make customer promises in emails, calls, and proposals, then track the actual work in Jira and spreadsheets. The promise and the delivery evidence live apart. That creates three recurring failures:

1. Risk is discovered late, after a deadline is already missed.
2. Risk scores are hard to trust when nobody can explain how they were produced.
3. Approval, renegotiation, and closure decisions lack a consistent audit trail.

DealBridge addresses the gap as a Jira-native operational system: capture the promise, ground its risk in explicit rules and authenticated Jira evidence, and keep human accountability around governance decisions.

## What the product does

- **Commitment ledger:** customer, deal, owner, due date, scope, acceptance criteria, and obligations, with search and status/risk filters.
- **Explainable risk:** deterministic 0–100 score with factors, evidence, contribution points, basis (`fact`/`heuristic`/`assumption`), missing-data notes, and explicit advisory status.
- **AI-assisted capture:** Forge LLM extracts a structured draft from up to 12,000 characters; a human must review and complete it before a record is created.
- **Authenticated Jira evidence:** Jira issue data is read server-side as the invoking user, normalized into one canonical evidence object, and used to reassess blocked work, date conflicts, and stale evidence.
- **Human-only approval and closure:** Jira site administrator permission is verified server-side; rejection requires a reason; closure recomputes delay duration and writes an immutable audit event.
- **Local semantic history:** packaged MiniLM ONNX embeddings support private cosine-similarity comparison against closed commitments without invoking a remote model at runtime.
- **Training readiness, not training:** manager-only read-only export measures whether enough labelled, complete closure history exists and produces anonymized creation-time JSONL. It makes no model-performance claim.
- **Read-only Rovo Agent:** one conversational analyst with exactly five GET-only actions, server-side administrator authorization, bounded scans, stored-evidence transparency, and strict refusal of mutations.

## Architecture and key decisions

### 1. One Forge app with a narrow runtime surface

The production app contains one Jira global page, one resolver function bundle, one Rovo Agent, and five read-only actions. The browser never computes authoritative risk, authorizes approvals, or supplies Jira evidence. All authority sits in server-side resolver logic with two scopes: `storage:app` and `read:jira-work`.

**Why:** A small surface is easier to audit, test, deploy, and keep within Forge limits. The browser is treated as a presentation layer, not a trust boundary.

### 2. Deterministic rules first, ML later and offline

The production risk engine is a readable set of weighted rules. Closed outcomes are never scored. Missing data is listed separately instead of being quietly assigned points. The repository also contains a Python feature/training/ONNX foundation and a separate FastAPI reference service, but neither replaces the production engine or is called by the deployed Forge app.

**Why:** Early production decisions need explainability and stable behavior. A predictive model cannot be honestly evaluated until enough labelled closure history exists, so the product measures dataset readiness first and keeps model work offline.

### 3. Server-side, user-bound Jira evidence

Jira reads use `asUser().requestJira`, so evidence access follows the invoking user's Jira permissions. Issue keys are validated and route-tagged. The UI sends only commitment IDs and issue keys; the server rejects client-supplied Jira snapshots.

**Why:** Evidence must be trustworthy and must not bypass Jira permissions. Using the user's identity also avoids over-scoping the app.

### 4. Governance as explicit state transitions and immutable events

Approval decisions and closures are separated from ordinary field edits. The server rejects attempts to bypass approval states through generic updates, derives the actor from Forge context rather than request payload, and writes immutable audit events before updating summaries. Closure uses a deterministic key (`closure:<commitmentId>`) to enforce at-most-once closure and supports summary repair without duplicate events.

**Why:** Auditability is a product feature, not a logging afterthought. Governance actions need different authorization and invariants from routine edits.

### 5. Read-only Rovo capabilities that are read-only in code

The five Rovo handlers use only storage reads and pure projection/risk/similarity logic. Their tests use fake stores whose write methods throw on access. Every handler authenticates `context.principal.accountId`, verifies Jira `ADMINISTER` fail-closed, ignores payload identity fields, bounds text/counts, and rejects responses over a 256 KB safety budget. The agent prompt also prohibits mutations and prompt injection.

**Why:** Prompt instructions alone are not a security control. The capability code, manifest action verbs, authorization gate, response budgeting, and prompt all reinforce the same boundary.

### 6. Local ARM64 packaging with a verifiable artifact

Sharp and ONNX Runtime ship native Linux ARM64 binaries, so the manual candidate is built on an `ubuntu-24.04-arm` runner, not on Windows. The CI pipeline:

1. Builds the existing Custom UI.
2. Verifies native modules and genuine local model inference.
3. Runs Node and artifact test suites.
4. Bundles the resolver with esbuild and assembles the manual candidate and agent prompt resource.
5. Emits a deterministic per-file SHA-256 integrity manifest and payload report.
6. Scans the candidate for secrets, runs Forge lint, enforces the 100 MB Forge limit, and uploads the artifact.

An independent verifier checks exact paths, hidden files, hashes, ELF AArch64 headers, module resolution, model fingerprint, prompt identity, and payload size. The manual deployment workflow downloads the exact verified artifact, checks source equivalence and target restrictions, re-verifies integrity, lints, deploys to `development`, and upgrades the existing installation.

**Why:** Native binary mismatches and unverifiable local packaging are common failure modes. Proving the exact artifact that reaches Forge makes the release legible and repeatable.

## Security and privacy posture

| Concern | Control |
|---|---|
| Jira permissions | User-bound `asUser()` calls; fail-closed `ADMINISTER` checks for approvals, training export, and Rovo |
| Actor identity | Derived from Forge context, never trusted from payload |
| Client tampering | Server validates fields, rejects client Jira snapshots, and owns risk calculation |
| Rovo mutations | No write path in read-only capability handlers; GET-only manifest actions; prompt refuses mutations |
| Prompt injection | Stored text is bounded and projected; prompt treats record content as untrusted data |
| Secrets / PII in Rovo | Embedding vectors, account IDs, internal keys, and unnecessary PII omitted or truncated |
| Training export | Anonymized salted record IDs; features only; no raw titles, names, notes, Jira data, or embeddings |
| CI credentials | GitHub Actions secrets only; no tokens stored in source or output |
| Deployment target | Workflow hard-pins app ID, site, Jira product, and `development` environment |

## Verification evidence

As of 2027-01-01:

- **125** Node tests passed (`npm test`).
- **21 passed, 1 skipped** artifact integrity tests (skip is the documented Windows symlink privilege case, exercised on Linux).
- **34** Python reference service tests passed.
- **397** offline ML pipeline tests passed.
- Custom UI production build succeeded (`main.3ecd0707.js`, `main.63150af3.css`).
- Restored run #19 artifact verifier returned `artifact-integrity-verified`:
  - 5,814 function files, 61 hidden files
  - 5 UI files
  - 1 Agent prompt file (11,389 bytes)
  - 4 model files (23,685,047 bytes), deterministic tree SHA-256 verified
  - 92,856,811 measured payload bytes, within the 100 MB Forge limit
- Packaging run #19 succeeded on `ubuntu-24.04-arm`, including Forge lint.
- Deployment run #2 succeeded end-to-end: integrity verification, Forge lint, Forge deploy of version 4.2.0 to `development`, and existing-installation upgrade check on `mythicwarchief.atlassian.net`.

Detailed commands, hashes, and logs are in [testing.md](testing.md) and [deployment.md](deployment.md).

## Tradeoffs and honest limitations

- **Entity scan for similarity:** Forge custom entities do not provide a native vector index, so similarity scans bounded storage pages. This is acceptable for the current scale and documented rather than hidden.
- **Stored Jira evidence in Rovo:** Rovo investigation reads stored evidence and does not refresh Jira. This preserves read-only guarantees and speed at the cost of freshness, which is surfaced explicitly as stale/missing evidence.
- **Partial scans:** List and portfolio actions are bounded for predictability and response size. Responses report `partial`, `hasMore`, `complete`, and truncation metadata instead of implying completeness.
- **No production ML claim:** The offline ML package validates feature contracts, temporal splitting, metrics, training orchestration, ONNX export, and Node/ARM64 runtime compatibility on synthetic fixtures. It has not trained on operational DealBridge history and reports no real-world performance.
- **Placeholder screens:** Confluence Evidence and Settings are deliberately marked not configured rather than mocked with non-functional integrations.
- **Live acceptance pending:** The browser environment available to this work was not signed in to Atlassian, so hosted Jira UI and Rovo Agent checks have not been claimed as passed. The deployment and automated evidence are complete; live verification remains an explicit gate.

## What I would do next

1. Sign in as a Jira site administrator on `https://mythicwarchief.atlassian.net`, execute the Jira and Rovo checklists in [testing.md](testing.md), and record observed results and artifacts.
2. Address any defects by reproducing, adding a regression test, re-running full verification, rebuilding the ARM64 candidate if app source changes, and redeploying only to `development`.
3. Operate the app on real (consented, privacy-reviewed) commitments to assess whether risk thresholds are useful and whether closure history reaches the advisory dataset thresholds.
4. Only after enough labelled history exists, decide whether to pursue offline model training and a separate, explainable prediction integration.

## Lessons learned

- **Explainability is also a test strategy.** Because risk factors are deterministic, tests can make exact assertions about points, basis, missing data, and closed-state behavior.
- **Authorization tests are strongest when storage itself punishes mistakes.** Fake stores that throw on writes catch accidental mutations in read-only code paths immediately.
- **Packaging is part of the product.** Native ARM64 binaries, secret scanning, payload budgets, and artifact hashing needed to be first-class CI steps, not manual assumptions.
- **Portfolio quality includes honest gaps.** Documenting the authenticated live-test blocker and refusing to claim unexecuted checks is better engineering evidence than a green checklist with no observation behind it.
