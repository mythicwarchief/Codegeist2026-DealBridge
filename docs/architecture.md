# DealBridge architecture

DealBridge is a Forge app for Jira Cloud that turns customer-facing delivery
promises into a governed, evidence-backed commitment ledger. It combines a
deterministic, explainable risk engine with authenticated Jira evidence,
human-only approval and closure workflows, local semantic history, and
read-only Rovo capabilities.

The production app is deliberately small in surface area: one Jira global page
Custom UI, one resolver function, one custom Rovo Agent, and five read-only Rovo
actions. The Python ML pipeline in `ml/` and the reference service in
`intelligence-service/` are separate from the Forge production package.

## System context

```mermaid
flowchart LR
    User[Jira user] -->|Global page UI| UI[DealBridge Custom UI]
    Admin[Jira administrator / Rovo user] -->|Chat or action call| Agent[DealBridge Commitment Advisor]
    UI -->|Forge invoke| Resolver[DealBridge resolver bundle]
    Agent -->|Five GET actions| Actions[Read-only Rovo handlers]
    Actions -->|Same storage reads| Storage[(Forge KVS custom entities)]
    Resolver -->|Read/write commitments and audit events| Storage
    Resolver -->|asUser() Jira REST API| Jira[Jira Cloud]
    Resolver -->|Packaged local model| Model[Xenova/all-MiniLM-L6-v2 ONNX]
    Resolver -->|Forge LLM| Claude[Forge Claude model]
    Actions -->|Production risk engine and similarity| Risk[Risk engine and history logic]
    Resolver --> Risk
```

### Runtime boundaries

| Boundary | Implementation | Trust rule |
|---|---|---|
| Browser UI | `static/hello-world/` React Custom UI | Never trusted as an authority for Jira evidence, risk, actor identity, or approval transitions |
| Forge resolver | `src/index.js` and `src/intelligence/*` | Validates input, performs authorization, computes risk and embeddings, and owns storage writes |
| Rovo actions | Five exported resolver handlers | Strictly read-only; authenticate the invoking user and require Jira `ADMINISTER` |
| Jira Cloud | REST API v3 via `asUser().requestJira` | Uses the invoking user's permissions; the browser cannot submit Jira snapshots |
| Forge storage | `commitment` and `audit-event` custom entities | Stores commitments, immutable closure events, approval history, and private embeddings |
| Local model | Packaged `src/intelligence/models/...` | Loaded from app files only; remote model downloads are disabled |
| Forge LLM | `@forge/llm` with `claude` in the manifest | Used only for text-to-commitment-draft extraction; output is reviewed by a human before creation |

## Manifest and app configuration

`manifest.yml` declares:

- App ID `ari:cloud:ecosystem::app/69e2bc80-7e8f-4701-a6ab-87bd27fd1abd`.
- Runtime `nodejs24.x`, memory `512 MB`, architecture `arm64`.
- Manual packaging (`bundler: manual@2026`) from
  `phase3-arm64-package/function` and
  `phase3-arm64-package/resources/main`. The Rovo prompt resource is declared
  at `resource/agent` and referenced as
  `resource:agent-resource;prompts/dealbridge-agent-prompt.txt`.
- One `jira:globalPage` module named `DealBridge`, backed by resource `main`
  and function resolver `resolver`.
- One `rovo:agent` module named `DealBridge Commitment Advisor`, attached to
  exactly five GET actions. The prompt resource is
  `resource/agent/prompts/dealbridge-agent-prompt.txt`.
- One `llm` module exposing the `claude` model family to the extraction
  feature.
- Scopes `storage:app` and `read:jira-work` only.
- Custom entities `commitment` (indexed by `by-created-at`) and `audit-event`
  (partitioned by `commitmentId`, indexed by `by-created-at`).

The manifest is validated by CI and by the artifact-integrity tests. Any scope
change requires a new development deployment and an installation upgrade.

## Custom UI

The Custom UI is built from `static/hello-world/src/App.js` with Create React
App and `@forge/bridge`. The production bundle is copied into the ARM64
candidate at `phase3-arm64-package/resources/main` and is served by the Jira
global page.

Implemented pages and interactions:

- **Overview** - aggregate counts for active, awaiting approval, high-risk, and
  Jira-linked commitments.
- **Commitment Ledger** - search, status/risk filters, create/edit/delete,
  detailed view, closure, approval, and historical match controls.
- **Extract from Text** - sends source text to the Forge LLM extraction
  resolver, shows a reviewable draft, and creates a commitment only after the
  human completes customer, owner, title, and due date.
- **Approval Queue** - approve, reject, or return commitments to review
  through the dedicated approval resolver.
- **Risk Monitor** - displays explainable risk factors, missing data,
  assumptions, and supports manual reassessment.
- **Jira Connections** - link, synchronize, and unlink Jira issues; displays
  stored canonical Jira evidence and freshness.
- **Training Export** - manager-only bounded scan of closed commitments with
  readiness counters and anonymized JSONL download. It trains nothing.
- **Confluence Evidence** and **Settings** - intentionally visible application
  shell placeholders; no Confluence or settings integration is implemented in
  this milestone.

The UI removes embedding vectors from records before display, and the resolver
also omits them from public response objects.

## Resolver and intelligence modules

### 1. Deterministic rule-based risk

`src/riskEngine.js` is the single production scoring authority. The engine
returns an advisory score (0-100), level (`low`, `medium`, `high`, `critical`),
sorted factors with points and basis (`fact`, `heuristic`, or `assumption`),
missing-data notes, and assumptions.

Current rule families cover:

- Overdue commitment, deadline within 7 or 14 days, unapproved near due date.
- Pending status, long-pending review, under-review status, rejected status.
- Missing or vague acceptance criteria.
- Category prior for integration, migration, and customization work.
- Jira blocked signals, Jira due date later than the promise, stale Jira
  evidence.

Closed outcomes do not receive risk rules. Missing data (for example no Jira
link or no evidence check date) is reported separately and is never silently
scored. The engine never approves or rejects a commitment; a human does.

### 2. Text extraction

`src/intelligence/extraction.js` uses the Forge LLM module with a packaged
Claude model to extract a structured draft from up to 12,000 characters of
source text. The prompt requires JSON-only output, forbids inventing missing
dates or owners, treats source text as untrusted material, and asks for quoted
evidence. Invalid JSON or unsupported response shapes are rejected, fields are
cleaned and bounded, and the browser presents a human-review-required draft.

### 3. Packaged semantic embeddings

`src/intelligence/embeddings.js` loads the pinned
`Xenova/all-MiniLM-L6-v2` model (`revision`
`751bff37182d3f1213fa05d7196b954e230abad9`, `q8`, CPU) from packaged assets.
Remote models and browser cache are disabled. Embeddings are 384-dimensional,
mean-pooled, L2-normalized, finite-checked, and fingerprinted from the
semantic fields (title, description, category, acceptance criteria, and
additional obligations).

`ensureEmbedding` reuses a compatible current vector, refreshes changed text,
and leaves the source record unchanged if the model fails while marking the
embedding pending. Embedding vectors remain private to the resolver/storage
layer. A manager-triggered backfill processes five records per call with a
continuation cursor and supports retrying failed IDs.

### 4. Historical similarity

`src/intelligence/similarity.js` performs a bounded-memory scan over the
complete `by-created-at` index because Forge custom entities do not provide a
native vector index. It considers only other committed records with a complete
closed outcome, a current compatible embedding fingerprint, and matching model
version metadata. Ranking uses cosine similarity, returns at most five matches,
and explains matches only from shared category/technical terms and source
fields. It never generates embeddings during a read.

### 5. Jira evidence linking

`src/intelligence/jira.js` validates issue keys, rejects any client-supplied
Jira snapshot, and reads issue fields server-side as the invoking user through
`asUser().requestJira`. The issue URL is protected with a Forge `route` tag.
Evidence is normalized into a canonical `commitment.jira` object and stores
only the supported fields. Blocked detection is limited to defensible signals:
a status starting with `Blocked`, an exact `blocked` label, or an inward
`is blocked by` issue link, with completed issues excluded from current
blocked risk. Link, sync, and unlink operations recalculate risk through the
existing `saveAssessment` path; unlink records an audit event and preserves
other workflow state.

### 6. Human approval and closure governance

`src/intelligence/approval.js` separates approval decisions from ordinary
edits. `recordApprovalDecision` verifies that the invoking user is a Jira site
administrator using `GET /rest/api/3/mypermissions?permissions=ADMINISTER` as
the invoking user, fails closed, derives the actor from the Forge context
(never the payload), validates legal status transitions, requires a rejection
reason, writes an audit event, and updates approval history. Generic
`updateCommitment` rejects approval-controlled transitions and closed-status
changes.

`src/intelligence/history.js` validates closure outcomes (`fulfilled`,
`delayed`, `partially_fulfilled`, `cancelled`), required dates/reasons,
date-derived delay duration, and writes an immutable `audit-event` under the
deterministic key `closure:<commitmentId>` before updating the commitment
summary. Retry logic repairs a failed summary write from the existing audit
event without creating a second closure event.

### 7. Read-only Rovo capabilities

`src/intelligence/rovoCapabilities.js` exposes five bounded, read-only handlers
exported from `src/index.js` and bound to the manifest actions. Every handler:

- Requires `context.principal.accountId` and ignores payload identity fields.
- Verifies Jira `ADMINISTER` permission through the existing fail-closed
  authorization callback.
- Uses only storage reads and pure projection/risk/similarity helpers; it
  never calls write helpers, Jira refresh, embedding generation, or backfill.
- Projects and bounds text, omits embeddings and unnecessary PII, and enforces
  a conservative 256 KB serialized response budget with explicit truncation
  metadata.

See [rovo-agent.md](rovo-agent.md) for action contracts, examples, and
governance behavior.

### 8. Training data readiness export

`src/intelligence/trainingData.js` implements the manager-only read-only
export. It scans bounded storage pages, counts closure outcomes, checks
authoritative closure audit events and date/delay consistency, and derives
anonymized JSONL rows under schema `dealbridge-training-dataset-v1`. Only
creation-time features are exported; raw text, names, identifiers, Jira data,
and embeddings are excluded. This layer measures readiness only. It trains no
model and makes no performance claim.

## Storage model

```mermaid
flowchart TB
    C[commitment entity] --> CD[data: commitment record]
    CD --> Fields[identity, promise fields, status, risk history, approval history, closure, jira evidence, private semanticEmbedding]
    A[audit-event entity] --> E1[closure:commitmentId]
    A --> E2[approval and Jira unlink events]
    E1 --> EData[immutable closure facts]
```

- `commitment` records are keyed by generated UUID-style IDs and store
  `createdAt`/`updatedAt` metadata for index scans.
- `audit-event` records preserve immutable evidence. Closure events use the
  deterministic key `closure:<commitmentId>` to enforce at-most-once closure.
- The `commitment` custom entity has an index on `createdAt` so list,
  historical scan, and export pages are deterministic.

## ARM64 packaging and delivery

The Forge app is configured for Linux ARM64 because the packaged ONNX Runtime
and Sharp native binaries must match the Forge runtime. The packaging workflow
runs on `ubuntu-24.04-arm`, installs locked dependencies, builds the existing
Custom UI, verifies native modules and genuine model inference, runs Node and
artifact tests, bundles `src/index.js` with esbuild (packages external), prunes
production dependencies, assembles the manual candidate including the Rovo
Agent prompt resource, verifies SHA-256 integrity, scans for secrets, runs
Forge lint with the configured repository secrets, enforces the measured
100 MB payload limit, and uploads the candidate artifact.

The local Windows machine cannot build this Linux ARM64 candidate. It restores
the artifact produced by CI and runs the independent verifier, which checks
every file hash, hidden file, symbol/link layout, ELF AArch64 headers, packaged
model fingerprint, prompt resource identity, runtime module resolution, and
payload size. Deployment uses the verified candidate and targets only the
development environment on `mythicwarchief.atlassian.net`.

## Out-of-scope and future work

- Confluence evidence and workspace settings are UI shells only.
- The Python ML pipeline (`ml/`) is offline foundation work; it is not bundled
  into Forge, does not replace the rule engine, and no production model is
  trained or claimed.
- The separate `intelligence-service/` FastAPI reference service is not called
  by the Forge app.
- Historical similarity uses a full entity scan because Forge custom entities
  do not expose a vector index; scale limits are handled by bounded pages and
  explicit truncation/error behavior.
