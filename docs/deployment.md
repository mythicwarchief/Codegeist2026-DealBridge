# DealBridge deployment

DealBridge is packaged manually as a Linux ARM64 Forge app and deployed only to
the development environment for this project:

| Setting | Value |
|---|---|
| Forge app ID | `ari:cloud:ecosystem::app/69e2bc80-7e8f-4701-a6ab-87bd27fd1abd` |
| Target site | `https://mythicwarchief.atlassian.net` |
| Product | Jira Cloud |
| Environment | `development` |
| Runtime | `nodejs24.x`, 512 MB, `arm64` |
| Forge CLI used in CI | `@forge/cli@16.1.0` |

Do not deploy this project to `production` and do not uninstall the app.

## Verified packaging and deployment record

### Packaging run

- Workflow: `.github/workflows/phase3-arm64-package-check.yml`
- Run number: **19**
- Run ID: `51278335705`
- Source commit: `2266426b6fe52039222c9b85e76faca6a2eb3607`
- Artifact: `dealbridge-phase3-forge-manual-arm64-candidate`
- Result: **success** on `ubuntu-24.04-arm`

The downloaded artifact ZIP was verified locally with SHA-256:

```text
5202dd152926940948cc812d30e02d3bfcaaa8f11c28e61fdb8d64d0a5a2087c
```

The candidate contains the resolver bundle, production dependencies including
Linux ARM64 ONNX Runtime and Sharp binaries, the packaged MiniLM model assets,
the built Custom UI, the staged Rovo Agent prompt resource, and the report and
integrity manifest.

### Development deployment run

- Workflow: `.github/workflows/deploy-development.yml` (manual dispatch only)
- Run number: **2**
- Run ID: `53109222849`
- Workflow commit: `7d01319b78641687dc063e685eff70bf911a2e09`
- Result: **success** on `ubuntu-24.04-arm`
- Deployed app version: **4.2.0**
- Installation result: existing Jira installation on
  `mythicwarchief.atlassian.net` was upgraded in place (Forge reported the site
  was already at the latest version after deploy)
- Forge lint: passed with CLI 16.1.0
- Artifact integrity verifier: passed with `artifact-integrity-verified`
- Deployment note: Forge reported the deployed version eligible for the Runs on
  Atlassian program

The deployment workflow performs these gates in order:

1. Checks out full history and confirms that app payload inputs (`manifest.yml`,
   dependency files, `resource/`, `src/`, `static/hello-world/`, and `scripts/`)
   match the verified packaging commit.
2. Confirms the manifest app ID, target site, product, and `development`
   environment.
3. Downloads the exact run #19 ARM64 artifact with `gh run download`.
4. Installs root dependencies and runs
   `node ./scripts/verify-phase3-arm64-artifact.mjs`.
5. Configures Forge CLI with the repository's `FORGE_EMAIL` and
   `FORGE_API_TOKEN` secrets and runs `forge lint --non-interactive`.
6. Runs `forge deploy --non-interactive --environment development`.
7. Lists installations and runs `forge install --upgrade` when the target
   installation exists, otherwise installs it.

Secrets are referenced only through GitHub Actions `${{ secrets.* }}` bindings.
No tokens or credentials are stored in this repository or printed by the
workflow.

## What the artifact verifier checks

`scripts/verify-phase3-arm64-artifact.mjs` is deliberately independent of the
builder. It reads the candidate report, integrity manifest, and manifest and
checks:

- Exact file counts, byte counts, hidden files, and SHA-256 hashes for the
  function, UI, and Agent resource directories.
- No missing, modified, or unexpected files or symbolic links.
- Manifest staging paths and resolver handler declarations.
- Rovo Agent prompt resource declaration, candidate presence, integrity entry,
  and byte-for-byte equality with the repository prompt.
- Runtime module resolution for `@forge/api`, `@forge/kvs`, `@forge/llm`,
  `@forge/resolver`, `@huggingface/transformers`, `onnxruntime-node`, and
  `sharp`.
- ELF AArch64 headers for packaged native binaries.
- Packaged model asset count, size, and deterministic tree SHA-256.
- Measured app payload against the 100 MB Forge app limit and the report.

Local verification output from the restored run #19 artifact:

```json
{
  "status": "artifact-integrity-verified",
  "functionFiles": 5814,
  "functionBytes": 92557615,
  "uiFiles": 5,
  "uiBytes": 280226,
  "agentFiles": 1,
  "agentBytes": 11389,
  "modelFiles": 4,
  "modelBytes": 23685047,
  "modelTreeSha256": "83d9e869015949c602ecf5cf1d43e8ff4b543d80c78d8cd0f37736b98c4e440d",
  "measuredAppPayloadBytes": 92856811,
  "withinForge100MB": true
}
```

## Reproducing the development deployment

### Option A: GitHub Actions (recommended, used for run #2)

1. Push the desired app source to `main`.
2. Wait for the **Phase 3 ARM64 packaging check** workflow to succeed and
   confirm its artifact and commit.
3. Update `SOURCE_COMMIT` and `SOURCE_RUN_ID` in
   `.github/workflows/deploy-development.yml` if the verified packaging run
   changed. The current workflow is pinned to run #19 so it cannot silently
   deploy a different build.
4. Manually dispatch **Deploy DealBridge development** with GitHub CLI:

   ```powershell
   gh workflow run deploy-development.yml --ref main
   gh run list --workflow deploy-development.yml --limit 3
   ```

   Or use the GitHub Actions UI. The workflow hard-codes the development target
   and refuses unexpected app IDs, sites, environments, or source drift.

### Option B: Local Forge CLI after authentication

The local Windows machine does not currently have an Atlassian login, so local
Forge commands fail with `Error: Not logged in`. To deploy locally from an
authenticated machine with the verified candidate restored:

```powershell
# Node v24.22.1+ is required. Use the Forge CLI version used by CI.
npm exec --yes --package=@forge/cli@16.1.0 -- forge login
npm exec --yes --package=@forge/cli@16.1.0 -- forge lint --non-interactive
npm exec --yes --package=@forge/cli@16.1.0 -- forge deploy --non-interactive --environment development
npm exec --yes --package=@forge/cli@16.1.0 -- forge install --non-interactive --upgrade --site https://mythicwarchief.atlassian.net --product jira --environment development
```

You can use environment variables `FORGE_EMAIL` and `FORGE_API_TOKEN` instead
of interactive login when working in a secure environment. Never write them
into source or command history. If the app is not yet installed on the target
site, omit `--upgrade`; if scopes have changed and Forge requires explicit scope
approval, review the manifest scopes before confirming the upgrade.

### Restoring the run #19 artifact manually

The ignored local directories `phase3-arm64-package/`,
`phase3-arm64-package-report.json`, and
`phase3-arm64-package-integrity.json` are produced by CI. The verified local
copy can be restored using the instructions in
[phase3-arm64-deployment.md](phase3-arm64-deployment.md). Preserve any older
local candidate before extracting the new artifact; the old Dec 14 package was
backed up to `D:\DealBridge\backup-phase3-stale-2026-12-14` during this
deployment cycle.

Do not build the ARM64 candidate on Windows. Linux ARM64 native binaries and
the packaged model must come from the ARM64 workflow.

## Deployment troubleshooting

| Symptom | Cause | Action |
|---|---|---|
| `Error: Not logged in` | No local Forge credentials | Run `forge login` interactively or use the GitHub Actions deployment workflow |
| Forge lint fails on manifest or Agent resource | Wrong application root or missing staged prompt | Run `forge lint` from the repository root with the restored candidate; verify `phase3-arm64-package/resource/agent/prompts/dealbridge-agent-prompt.txt` exists |
| `artifact-integrity-verified` not printed | Stale, modified, or incomplete artifact | Re-download the exact successful run artifact; do not patch candidate files manually |
| `Could not verify Jira administrator permission - HTTP 403` | App deployed but installation not upgraded, or user lacks Jira `ADMINISTER` | Run `forge install --upgrade`; verify the user is a Jira site administrator |
| Rovo Agent or actions missing | Old deployment/installation or scope not upgraded | Deploy verified manifest and run `install --upgrade`; confirm app version 4.2.0 or newer in development |
| Artifact download fails | GitHub artifact expired or missing `actions:read` token | Re-run the packaging workflow for the source commit and update the deployment workflow pins |
| Windows verifier test skips symlink case | Windows account lacks symlink privilege | Expected locally; the Linux ARM64 CI runner exercises that case |
