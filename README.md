# DealBridge

**Commitment governance for Jira Cloud.** DealBridge turns customer-facing delivery promises into a governed, evidence-backed commitment ledger. It combines an explainable rule-based risk engine with authenticated Jira evidence, human-only approval and closure workflows, local semantic history, and a read-only Rovo Agent.

DealBridge was built for the Atlassian Codegeist 2026 challenge as a production-shaped Forge app: one Jira global page Custom UI, one resolver function, one custom Rovo Agent, and five read-only Rovo actions.

## Current status

| Item | Status |
|---|---|
| Forge app | `ari:cloud:ecosystem::app/69e2bc80-7e8f-4701-a6ab-87bd27fd1abd` |
| Development deployment | **Version 4.2.0** deployed to `development` on `https://mythicwarchief.atlassian.net` (Jira) |
| ARM64 candidate | Verified from packaging run #19; **92,856,811 bytes** measured payload (within 100 MB limit) |
| Automated verification | **125** Node tests, **21 passed + 1 skipped** artifact tests (Windows symlink case), **34** Python service tests, **397** ML pipeline tests, production UI build, artifact integrity verifier, Forge lint in CI |
| Live Jira UI acceptance | **Pending authenticated Atlassian browser session** |
| Live Rovo Agent acceptance | **Pending authenticated Atlassian browser session** |

See [docs/testing.md](docs/testing.md) for exact commands, evidence, and the live acceptance checklist. Nothing blocked by authentication is claimed as passed.

## The problem

Customer commitments are usually scattered across emails, CRM notes, Jira issues, and delivery trackers. Teams often discover that a promise is risky only after the due date has passed, and approvals or closures are rarely backed by a consistent audit trail. DealBridge gives sales and delivery leaders one operational record for:

- **What was promised** and to whom, with owner, due date, scope, acceptance criteria, and additional obligations.
- **How risky it is**, using a transparent rule engine that shows points, basis, missing data, and assumptions instead of an opaque score.
- **Whether delivery evidence supports the promise**, by reading linked Jira issues as the invoking user.
- **Who made governance decisions**, with Jira administrator-only approval decisions and immutable closure/approval audit events.
- **What similar closed commitments looked like**, using locally packaged semantic embeddings and stored history.
- **Whether enough labelled history exists** for future offline ML, without training a model in the app.

## What is implemented

### Jira global page (Custom UI)

| Page | Capability |
|---|---|
| Overview | Active, awaiting-approval, high-risk, and Jira-linked commitment metrics with recent records and attention summary |
| Commitment Ledger | Create, edit, view, delete, search, filter by status/risk, and inspect full commitment detail |
| Extract from Text | Send up to 12,000 characters to Forge LLM extraction, review the structured draft, edit fields, and create a commitment only after human review |
| Approval Queue | Approve, reject, or return commitments to review; server-side Jira `ADMINISTER` authorization is mandatory |
| Risk Monitor | View explainable risk factors, missing data, assumptions, and trigger manual reassessment |
| Training Export | Jira administrator-only bounded readiness scan and anonymized JSONL download; trains nothing |
| Jira Connections | Link, synchronize, and unlink Jira issues; view canonical Jira evidence and freshness |

Confluence Evidence and Settings are visible application-shell placeholders explicitly marked **Not configured**.

### Production intelligence

- **Explainable risk engine** (`src/riskEngine.js`): deterministic 0–100 advisory score and low/medium/high/critical level. Rules cover overdue dates, near deadlines, missing approval, stale pending review, rejection, missing/vague acceptance criteria, risky categories, blocked Jira work, Jira/promise date conflict, and stale Jira evidence. Closed outcomes are not scored. Missing data is reported separately, never silently scored.
- **Text extraction** (`src/intelligence/extraction.js`): Forge LLM (`claude`) structured draft extraction with strict JSON validation, bounded fields, quoted source evidence, and human-confirmation UX.
- **Packaged semantic embeddings** (`src/intelligence/embeddings.js`): `Xenova/all-MiniLM-L6-v2` ONNX (`q8`, pinned revision) loaded from app assets; 384-dimensional normalized vectors, source-text fingerprints, private storage, and manager-triggered bounded backfill. No runtime model download.
- **Historical similarity** (`src/intelligence/similarity.js`): cosine similarity over compatible stored embeddings for complete closed outcomes; at most five matches with grounded explanations. Similarity is not a delivery probability.
- **Authenticated Jira evidence** (`src/intelligence/jira.js`): `asUser().requestJira` reads issue fields with the invoking user's permission; issue keys are validated and route-tagged. Blocked signals are limited to a `Blocked...` status, exact `blocked` label, or inward `is blocked by` link. Client-supplied Jira snapshots are rejected.
- **Human-only approval governance** (`src/intelligence/approval.js`): record approve/reject/return-to-review decisions only after server-side Jira `ADMINISTER` verification; reject requires a reason; actor identity comes from Forge context, never payload; immutable audit event per decision.
- **Closure and history** (`src/intelligence/history.js`): validated final outcomes with required dates/reasons, recomputed delay duration, immutable `closure:<commitmentId>` audit event, and summary repair from existing events without duplicate closures.
- **Training readiness export** (`src/intelligence/trainingData.js`): server-authorized read-only scan of closed commitments, complete-closure verification, label policy (`delayDurationDays > 0`), anonymized creation-time-only features, and readiness counters. No model is trained and no performance metric is claimed.
- **Read-only Rovo capabilities** (`src/intelligence/rovoCapabilities.js`): five GET-only actions with fail-closed Jira administrator authorization, bounded scans and response sizes, strict projection/truncation metadata, and no write path.

### DealBridge Commitment Advisor (Rovo Agent)

One custom Rovo Agent with five conversation starters and exactly five read-only actions:

- `dealbridge-list-commitments`
- `dealbridge-investigate-commitment`
- `dealbridge-explain-risk`
- `dealbridge-find-similar-commitments`
- `dealbridge-summarize-portfolio-risk`

The agent reports stored evidence separately from missing/stale evidence, reproduces the production risk score without recalculating it, states pagination/partial-scan limits, refuses mutation requests, ignores prompt injection in stored record text, and never exposes embedding vectors, account IDs, internal keys, or secrets. Full contracts and test prompts are in [docs/rovo-agent.md](docs/rovo-agent.md).

## Architecture at a glance

```mermaid
flowchart LR
    User[Jira user] --> UI[DealBridge Custom UI]
    Admin[Jira administrator] --> Rovo[DealBridge Commitment Advisor]
    UI -->|Forge invoke| Resolver[Resolver functions]
    Rovo -->|Five GET actions| ReadOnly[Read-only capability handlers]
    Resolver --> Store[(Forge custom entities)]
    ReadOnly --> Store
    Resolver -->|asUser REST API| Jira[Jira Cloud]
    Resolver --> Model[Packaged MiniLM ONNX model]
    Resolver --> LLM[Forge Claude model]
```

See [docs/architecture.md](docs/architecture.md) for module boundaries, storage model, security model, and packaging design.

## Security and governance boundaries

- **Least-privilege scopes:** only `storage:app` and `read:jira-work`.
- **Server-side authorization:** Jira administrator permission is checked with `asUser().requestJira` at `GET /rest/api/3/mypermissions?permissions=ADMINISTER`; errors and non-`true` results fail closed.
- **Human-only decisions:** Rovo cannot approve, reject, close, edit, delete, link, sync, unlink, backfill embeddings, or export training data.
- **No trusted client evidence:** the browser submits only commitment fields or Jira issue keys; canonical Jira evidence comes from server-side user-authenticated reads.
- **Private embeddings:** vectors are stored privately and removed from public resolver responses and Rovo projections.
- **Prompt-injection posture:** stored commitment and Jira text is treated as untrusted data by the agent prompt and bounded by server projections.
- **CI deployment guardrails:** manual deployment workflow pins the verified packaging run, source payload commit, app ID, product, site, and `development` environment; Forge credentials exist only as GitHub Actions secrets.

## Local verification

Use Node.js 24 (the verified local environment used Node `v24.22.1`).

```powershell
npm ci
npm test
npm run build --prefix static/hello-world
```

Run the Python reference service tests:

```powershell
cd intelligence-service
.\.venv\Scripts\python.exe -m pytest tests -q
```

Run the offline ML pipeline tests (optional; the pipeline is not packaged into Forge):

```powershell
ml\.venv-onnx\Scripts\python.exe -m pytest ml\tests -q
```

Verify a restored ARM64 candidate (requires the successful CI artifact restored to `phase3-arm64-package/`, `phase3-arm64-package-report.json`, and `phase3-arm64-package-integrity.json`):

```powershell
node .\scripts\verify-phase3-arm64-artifact.mjs
node --test scripts\phase3-artifact-integrity.test.mjs
```

The verifier must print `artifact-integrity-verified` before any deployment. See [docs/deployment.md](docs/deployment.md) for the verified harness, deployment workflow, and manual restore steps.

## Reproducible demos

- [docs/demos.md](docs/demos.md): local deterministic risk and Rovo capability demos, sample AI-extraction text, and the hosted Jira UI/Rovo walkthrough.
- `node demo/demo-risk.mjs`: runs the production rule engine on synthetic commitments and prints grounded factors.
- `node demo/demo-rovo.mjs`: invokes all five read-only Rovo handlers against a read-only in-memory store, including an authorization-denial example.
- [docs/rovo-agent.md](docs/rovo-agent.md): exact Rovo test prompts and expected behavior.

## Deployment

DealBridge is deployed only to the **development** environment for this project:

```text
Site:        https://mythicwarchief.atlassian.net
Product:     Jira Cloud
Environment: development
App version: 4.2.0
```

The deployment is performed by manually dispatching `.github/workflows/deploy-development.yml`, which downloads the exact verified run #19 ARM64 artifact, re-verifies integrity, runs `forge lint`, deploys to `development`, and upgrades the existing installation in place. Full details and evidence are in [docs/deployment.md](docs/deployment.md).

Do not deploy this repository to `production` and do not uninstall the app.

## Documentation index

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | System context, modules, storage, data flows, packaging, boundaries |
| [docs/deployment.md](docs/deployment.md) | Verified artifact, development deployment run, reproduction steps, troubleshooting |
| [docs/rovo-agent.md](docs/rovo-agent.md) | Agent prompt governance, action contracts, authorization, live test scripts |
| [docs/testing.md](docs/testing.md) | Automated evidence, live Jira/Rovo checklists, explicit non-claims |
| [docs/demos.md](docs/demos.md) | Reproducible local demos and hosted walkthrough |
| [docs/portfolio-case-study.md](docs/portfolio-case-study.md) | Product, engineering decisions, tradeoffs, evidence, and lessons learned |
| [docs/project-status.md](docs/project-status.md) | Phase-by-phase execution log, evidence, and remaining blocker |
| [docs/phase3-arm64-deployment.md](docs/phase3-arm64-deployment.md) | Historical ARM64 artifact restore and deployment notes |
| [docs/phase4-training-data-export.md](docs/phase4-training-data-export.md) | Training readiness export schema, authorization, and limitations |
| [ml/README.md](ml/README.md) | Offline ML pipeline foundation (not used by the Forge app) |
| [intelligence-service/README.md](intelligence-service/README.md) | Separate Python reference risk service |

## Repository layout

```text
manifest.yml                 Forge manifest: global page, Rovo Agent/actions, LLM, scopes, entities
resource/agent/              Read-only Rovo Agent prompt resource
src/index.js                 Forge resolver definitions and Rovo action exports
src/riskEngine.js            Production deterministic risk engine
src/intelligence/            Approval, Jira evidence, embeddings, similarity, history, export, Rovo
static/hello-world/          Jira global page Custom UI (React, @forge/bridge)
scripts/                     ARM64 verification, candidate assembly, integrity tooling
demo/                        Reproducible local demos and synthetic sample text
docs/                        Architecture, deployment, testing, demos, case study, status
ml/                          Offline Python feature/training/ONNX foundation (not bundled)
intelligence-service/        Separate FastAPI reference implementation
.github/workflows/           ARM64 packaging, ML compatibility, manual development deploy
```

## Explicit non-claims and limits

- No production ML model has been trained and no predictive performance metric is claimed. The ML pipeline is build-time/offline infrastructure only; the production risk engine remains deterministic and rule-based.
- Historical similarity is a comparison over stored closed histories, not a forecast.
- Confluence Evidence and Settings are not implemented.
- Live Jira UI and Rovo Agent acceptance testing requires an authenticated Atlassian session on the target site and remains pending; see [docs/project-status.md](docs/project-status.md).
- The Python `intelligence-service/` is not called by the deployed Forge app.
