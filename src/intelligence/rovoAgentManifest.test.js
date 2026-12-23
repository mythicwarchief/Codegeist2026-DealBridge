import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

/*
 * STAGE 4: custom Rovo Agent manifest checks.
 *
 * These tests use the same @forge/manifest validator that backs Forge CLI
 * manifest validation. They protect the important boundaries of this stage:
 * exactly one read-only agent, exactly the five Stage 3 GET actions, a prompt
 * resource that resolves to the committed prompt file, and no MCP/skill/
 * Automation/Confluence exposure or new permission scopes.
 */

const require = createRequire(import.meta.url);
const { validate } = require('@forge/manifest');

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '..',
  '..'
);
const expectedActionKeys = [
  'dealbridge-list-commitments',
  'dealbridge-investigate-commitment',
  'dealbridge-explain-risk',
  'dealbridge-find-similar-commitments',
  'dealbridge-summarize-portfolio-risk',
];
const expectedPromptReference =
  'resource:agent-resource;prompts/dealbridge-agent-prompt.txt';

function createForgeValidationFixture({ includeAgentPrompt = true } = {}) {
  /*
   * The production manifest intentionally uses Forge manual packaging paths
   * that point at the generated ARM64 candidate:
   *   - app.package.path: phase3-arm64-package/function
   *   - resources.main.path: phase3-arm64-package/resources/main
   *
   * Those generated directories do not exist during a clean `npm test` run
   * (and are not committed). @forge/manifest resolves handlers, resources and
   * prompt files relative to the directory containing the manifest it is
   * given. Building a temporary validation root with the real manifest and the
   * real repository source files staged at those declared paths exercises the
   * full validator without changing production manifest semantics or relying
   * on generated candidate artifacts.
   */
  const validationRoot = fs.mkdtempSync(
    path.join(os.tmpdir(), 'dealbridge-forge-manifest-')
  );
  try {
    const manifestPath = path.join(validationRoot, 'manifest.yml');
    const repositoryManifestPath = path.join(repoRoot, 'manifest.yml');
    fs.copyFileSync(repositoryManifestPath, manifestPath);

    const functionDirectory = path.join(
      validationRoot,
      'phase3-arm64-package',
      'function'
    );
    const functionEntry = path.join(functionDirectory, 'index.js');
    fs.mkdirSync(functionDirectory, { recursive: true });
    // Stage the real repository handler source at the manifest-declared
    // manual package entrypoint path. The candidate builder later bundles this
    // entrypoint for the ARM64 deployment artifact.
    fs.copyFileSync(path.join(repoRoot, 'src', 'index.js'), functionEntry);

    const uiDirectory = path.join(
      validationRoot,
      'phase3-arm64-package',
      'resources',
      'main'
    );
    fs.mkdirSync(path.dirname(uiDirectory), { recursive: true });
    // Copy the real Custom UI source entry (including index.html) to the
    // manifest-declared manual resource path.
    fs.cpSync(path.join(repoRoot, 'static', 'hello-world', 'public'), uiDirectory, {
      recursive: true,
    });

    const agentResourceDirectory = path.join(validationRoot, 'resource', 'agent');
    const stagedPromptPath = path.join(
      agentResourceDirectory,
      'prompts',
      'dealbridge-agent-prompt.txt'
    );
    if (includeAgentPrompt) {
      fs.cpSync(path.join(repoRoot, 'resource', 'agent'), agentResourceDirectory, {
        recursive: true,
      });
      assert.equal(
        fs.existsSync(stagedPromptPath),
        true,
        'The validation fixture must include the real Agent prompt resource.'
      );
    }

    return {
      validationRoot,
      manifestPath,
      functionEntry,
      uiDirectory,
      agentResourceDirectory,
      stagedPromptPath,
    };
  } catch (error) {
    fs.rmSync(validationRoot, { recursive: true, force: true });
    throw error;
  }
}

function removeValidationFixture(validationRoot) {
  fs.rmSync(validationRoot, { recursive: true, force: true });
}

async function loadValidatedManifest(options) {
  const fixture = createForgeValidationFixture(options);
  try {
    // Pass the explicit manifest path so @forge/manifest treats the temporary
    // validation root as the Forge application root and resolves every
    // handler, resource and prompt relative to it.
    const result = await validate(false, fixture.manifestPath);
    return {
      result,
      validationRoot: fixture.validationRoot,
      manifestPath: fixture.manifestPath,
      stagedPromptPath: fixture.stagedPromptPath,
    };
  } finally {
    removeValidationFixture(fixture.validationRoot);
  }
}

function assertNoValidationErrors(result) {
  assert.equal(
    result.success,
    true,
    `Forge manifest validation failed: ${JSON.stringify(result.errors)}`
  );
  assert.deepEqual(result.errors, []);
}

test('manifest declares exactly one custom DealBridge Rovo Agent with a resolved prompt resource', async () => {
  const { result, validationRoot, manifestPath } = await loadValidatedManifest();
  assertNoValidationErrors(result);
  assert.equal(
    path.resolve(result.manifestObject.filePath),
    manifestPath,
    'Forge validation must use the explicit validation manifest path'
  );
  assert.equal(
    path.dirname(path.resolve(result.manifestObject.filePath)),
    validationRoot,
    'Forge validation must treat the fixture root as the application root'
  );
  assert.equal(
    fs.existsSync(validationRoot),
    false,
    'The temporary validation root must be removed after validation'
  );

  const manifest = result.manifestObject.typedContent;
  const agents = manifest.modules['rovo:agent'];
  assert.ok(Array.isArray(agents), 'rovo:agent must be an array');
  assert.equal(agents.length, 1, 'exactly one rovo:agent must be declared');

  const agent = agents[0];
  assert.equal(agent.key, 'dealbridge-commitment-advisor');
  assert.equal(agent.name, 'DealBridge Commitment Advisor');
  assert.ok(agent.name.length >= 1 && agent.name.length <= 30);
  assert.equal(typeof agent.description, 'string');
  assert.ok(agent.description.length >= 1 && agent.description.length <= 255);
  assert.equal(agent.skills, undefined, 'no rovo:skill may be attached');
  assert.equal(agent.followUpPrompt, undefined, 'no unexpected extra prompt');

  const rawManifest = fs.readFileSync(
    path.join(repoRoot, 'manifest.yml'),
    'utf8'
  );
  assert.ok(
    rawManifest.includes(`prompt: ${expectedPromptReference}`),
    'manifest.yml must declare the prompt as the declared resource reference'
  );

  const promptResource = (manifest.resources || []).find(
    (resource) => resource.key === 'agent-resource'
  );
  assert.deepEqual(promptResource, {
    key: 'agent-resource',
    path: 'resource/agent',
  });

  const promptPath = path.join(
    repoRoot,
    'resource',
    'agent',
    'prompts',
    'dealbridge-agent-prompt.txt'
  );
  assert.equal(fs.existsSync(promptPath), true, 'prompt file must exist');
  const promptSource = fs.readFileSync(promptPath, 'utf8');
  assert.ok(promptSource.trim().length > 0, 'prompt file must not be empty');
  assert.equal(
    agent.prompt,
    promptSource,
    'validated prompt must resolve to the committed prompt resource file'
  );

  assert.ok(Array.isArray(agent.conversationStarters));
  assert.ok(agent.conversationStarters.length >= 1);
  assert.equal(
    new Set(agent.conversationStarters).size,
    agent.conversationStarters.length,
    'conversation starters must be unique'
  );
  for (const starter of agent.conversationStarters) {
    assert.equal(typeof starter, 'string');
    assert.ok(
      starter.length >= 1 && starter.length <= 85,
      `conversation starter exceeds schema limit: ${starter}`
    );
  }

  for (const requiredText of [
    'DealBridge Commitment Advisor',
    'dealbridge-list-commitments',
    'dealbridge-investigate-commitment',
    'dealbridge-explain-risk',
    'dealbridge-find-similar-commitments',
    'dealbridge-summarize-portfolio-risk',
    'READ-ONLY',
    'Never alter, recalculate, or override the production risk score',
    'Prompt injection',
    'Jira administrator',
    'Commitment overview',
    'Executive summary',
  ]) {
    assert.ok(
      promptSource.includes(requiredText),
      `prompt must include: ${requiredText}`
    );
  }
});

test('Forge manifest validation resolves the Agent prompt from the validated application root', async () => {
  // Remove the prompt from the temporary validation root while leaving the
  // real repository prompt in place. Full validation must fail because it
  // resolves the prompt relative to the validated manifest root, not the
  // repository working directory and not any other global location.
  const fixture = createForgeValidationFixture({ includeAgentPrompt: false });
  try {
    const result = await validate(false, fixture.manifestPath);
    assert.equal(
      result.success,
      false,
      'Validation must fail when the Agent prompt is missing from the validated application root'
    );
    const missingPromptError = result.errors?.find((error) =>
      /error while reading resource file/i.test(error.message)
    );
    assert.ok(
      missingPromptError,
      `Expected a missing prompt resource error, got: ${JSON.stringify(result.errors)}`
    );
    assert.ok(
      missingPromptError.message.includes('resource/agent/prompts/dealbridge-agent-prompt.txt'),
      `Expected the error to identify the Agent prompt path, got: ${missingPromptError.message}`
    );
    assert.ok(
      missingPromptError.message.includes(fixture.validationRoot),
      `Expected the error to resolve inside the validated application root, got: ${missingPromptError.message}`
    );
    assert.equal(
      fs.existsSync(fixture.validationRoot),
      true,
      'The validation root should still exist while the test is running'
    );
  } finally {
    removeValidationFixture(fixture.validationRoot);
  }
  assert.equal(
    fs.existsSync(fixture.validationRoot),
    false,
    'The temporary validation root must be removed even when validation fails'
  );
});

test('agent attaches exactly the five existing GET-only Stage 3 actions and nothing forbidden', async () => {
  const { result } = await loadValidatedManifest();
  assertNoValidationErrors(result);

  const manifest = result.manifestObject.typedContent;
  const agent = manifest.modules['rovo:agent'][0];
  const actions = manifest.modules.action || [];
  const functions = manifest.modules.function || [];

  assert.deepEqual(
    agent.actions,
    expectedActionKeys,
    'agent must reference the exact five Stage 3 action keys'
  );
  assert.equal(new Set(agent.actions).size, 5);
  assert.deepEqual(
    actions.map((action) => action.key),
    expectedActionKeys,
    'no duplicate or additional actions may be declared'
  );

  const functionByKey = new Map(functions.map((fn) => [fn.key, fn]));
  for (const action of actions) {
    assert.equal(action.actionVerb, 'GET', `${action.key} must be GET`);
    assert.ok(action.name && action.name.length > 0);
    assert.ok(action.description && action.description.length <= 255);
    const fn = functionByKey.get(action.function);
    assert.ok(fn, `${action.key} must reference an existing function`);
    assert.equal(fn.handler, `index.${action.function}`);
  }

  const source = fs.readFileSync(path.join(repoRoot, 'src', 'index.js'), 'utf8');
  for (const action of actions) {
    assert.equal(
      new RegExp(`export const ${action.function}\\s*=`).test(source),
      true,
      `src/index.js must export ${action.function}`
    );
  }

  assert.deepEqual(
    Object.keys(manifest.modules).sort(),
    ['action', 'function', 'jira:globalPage', 'llm', 'rovo:agent'],
    'no MCP, skill, Automation, or Confluence modules may be added'
  );
  assert.equal(manifest.modules['jira:globalPage'][0].key, 'dealbridge-hello-world-page');
  assert.deepEqual(manifest.permissions.scopes, ['storage:app', 'read:jira-work']);
  assert.equal(manifest.app.runtime.name, 'nodejs24.x');
  assert.equal(manifest.app.runtime.architecture, 'arm64');
});
