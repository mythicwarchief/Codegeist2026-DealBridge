// Reproducible local demo of the production DealBridge risk engine.
//
// All commitments below are synthetic demo data. No network, Forge runtime,
// Jira credentials, or model download is required. Run from the repository root:
//
//   node demo/demo-risk.mjs

import { assess } from '../src/riskEngine.js';

const TODAY = '2026-12-10';

const scenarios = [
  {
    label: 'Overdue, unapproved integration promise',
    commitment: {
      id: 'demo-overdue',
      title: 'Deliver warehouse integration',
      description:
        'Connect the customer warehouse to the ERP platform and provide a rollout runbook.',
      acceptanceCriteria:
        'Pilot users complete order sync in staging and operations approves the runbook.',
      customer: 'Northwind Traders (synthetic)',
      category: 'integration',
      owner: 'Demo Owner',
      dueDate: '2026-12-01',
      status: 'pending',
      createdAt: '2026-12-01T09:00:00.000Z',
    },
  },
  {
    label: 'Approved migration with stale blocked Jira evidence',
    commitment: {
      id: 'demo-blocked',
      title: 'Migrate legacy billing records',
      description:
        'Migrate all active billing records with reconciliation checks and signed acceptance.',
      acceptanceCriteria:
        'Reconciliation report matches source totals and the customer signs the acceptance record.',
      customer: 'Contoso Example (synthetic)',
      category: 'migration',
      owner: 'Demo Owner',
      dueDate: '2026-12-18',
      status: 'in_progress',
      createdAt: '2026-11-20T09:00:00.000Z',
      evidenceLastChecked: '2026-11-20',
      jira: {
        issueKey: 'DEMO-42',
        source: 'jira-rest-api-v3',
        summary: 'Migration delivery work (synthetic)',
        status: 'Blocked - awaiting vendor export',
        statusCategory: 'In Progress',
        dueDate: '2026-12-24',
        blocked: true,
        blockedSignals: ['status:Blocked - awaiting vendor export'],
        labels: [],
        retrievedAt: '2026-11-20T09:00:00.000Z',
      },
    },
  },
  {
    label: 'Healthy approved promise',
    commitment: {
      id: 'demo-healthy',
      title: 'Deliver onboarding training',
      description:
        'Run two administrator training sessions and publish the recorded walkthrough.',
      acceptanceCriteria:
        'Both sessions are delivered and the customer confirms attendance for the admin team.',
      customer: 'Fabrikam Example (synthetic)',
      category: 'training',
      owner: 'Demo Owner',
      dueDate: '2027-01-15',
      status: 'approved',
      createdAt: '2026-12-01T09:00:00.000Z',
    },
  },
  {
    label: 'Closed outcome (not scored)',
    commitment: {
      id: 'demo-closed',
      title: 'Complete historical onboarding',
      description: 'Historical synthetic record used only to show closed handling.',
      acceptanceCriteria: 'Customer confirmed completion of all onboarding steps.',
      customer: 'Historical Example (synthetic)',
      category: 'delivery',
      owner: 'Demo Owner',
      dueDate: '2026-11-01',
      status: 'fulfilled',
      createdAt: '2026-10-01T09:00:00.000Z',
    },
  },
];

console.log('DealBridge deterministic risk demo (synthetic data only)');
console.log(`Assessment date: ${TODAY}\n`);

for (const scenario of scenarios) {
  const result = assess(scenario.commitment, TODAY);
  console.log(`=== ${scenario.label} ===`);
  console.log(`Commitment: ${scenario.commitment.id} — ${scenario.commitment.title}`);
  console.log(`Score: ${result.score}/100 (${result.level})`);
  console.log(`Summary: ${result.summary}`);
  if (result.factors.length) {
    console.log('Factors:');
    for (const factor of result.factors) {
      console.log(`  - [${factor.basis}] ${factor.id}: +${factor.points} — ${factor.title}`);
      console.log(`    Evidence: ${factor.evidence}`);
    }
  } else {
    console.log('Factors: none');
  }
  if (result.missingData.length) {
    console.log('Missing data:');
    for (const item of result.missingData) console.log(`  - ${item}`);
  }
  console.log(`Advisory note: ${result.assumptions[0]}\n`);
}
