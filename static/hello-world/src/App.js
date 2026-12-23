import React, { useEffect, useMemo, useState } from 'react';
import { invoke } from '@forge/bridge';
import './App.css';

const STATUS_TO_API = {
  'Needs approval': 'pending',
  'In review': 'under_review',
  Approved: 'approved',
  Rejected: 'rejected',
  'In progress': 'in_progress',
  Fulfilled: 'fulfilled',
  Delayed: 'delayed',
  'Partially fulfilled': 'partially_fulfilled',
  Renegotiated: 'renegotiated',
  Cancelled: 'cancelled',
};

const API_TO_STATUS = Object.fromEntries(
  Object.entries(STATUS_TO_API).map(([label, value]) => [value, label])
);

const APPROVAL_DECISION_LABELS = {
  approve: 'Approve',
  reject: 'Reject',
  return_to_review: 'Return to review',
};

// Only these status changes remain available through the ordinary edit form.
// Approval-controlled changes are handled by the dedicated approval action
// and enforced again on the server by updateCommitment.
const EDITABLE_STATUS_OPTIONS = {
  'Needs approval': ['Needs approval'],
  'In review': ['In review'],
  Approved: ['Approved', 'In progress', 'Renegotiated'],
  Rejected: ['Rejected'],
  'In progress': ['In progress', 'Renegotiated'],
  Renegotiated: ['Renegotiated', 'In progress'],
};

const RISK_TO_API = {
  Unassessed: 'unassessed',
  Low: 'low',
  Medium: 'medium',
  High: 'high',
  Critical: 'critical',
};

const API_TO_RISK = Object.fromEntries(
  Object.entries(RISK_TO_API).map(([label, value]) => [value, label])
);

const CATEGORY_TO_API = {
  Feature: 'feature',
  Integration: 'integration',
  Customization: 'customization',
  Delivery: 'delivery',
  Deployment: 'delivery',
  Migration: 'migration',
  Support: 'support',
  Training: 'training',
  Other: 'other',
};

const API_TO_CATEGORY = {
  feature: 'Feature',
  integration: 'Integration',
  customization: 'Customization',
  delivery: 'Delivery',
  migration: 'Migration',
  support: 'Support',
  training: 'Training',
  other: 'Other',
};

const emptyForm = {
  title: '',
  customer: '',
  deal: '',
  category: 'Feature',
  owner: '',
  due: '',
  description: '',
  status: 'Needs approval',
};

const emptyClosureForm = {
  outcome: 'fulfilled',
  actualCompletionDate: '',
  delayReason: '',
  incompleteWorkExplanation: '',
  cancellationReason: '',
  lessonsLearned: '',
  closureNotes: '',
};

// Human-readable names for optional Jira fields that Jira did not return.
// Missing data is shown honestly instead of being replaced with a guess.
const JIRA_MISSING_LABELS = {
  summary: 'summary',
  status: 'status',
  statusCategory: 'status category',
  assignee: 'assignee',
  dueDate: 'due date',
  priority: 'priority',
  resolution: 'resolution',
  labels: 'labels',
};

function fromApi(record) {
  // `record.jira` is the single canonical Jira evidence object stored by the
  // server and read by the risk engine. The UI never reads a separate
  // `jiraIssueKey` mirror, so the displayed issue and scored evidence cannot
  // disagree.
  const jira = record.jira && typeof record.jira === 'object' ? { ...record.jira } : null;
  return {
    id: record.id,
    customer: record.customer || '',
    deal: record.dealName || '',
    title: record.title || '',
    description: record.description || '',
    category: API_TO_CATEGORY[record.category] || 'Other',
    owner: record.owner || '',
    due: record.dueDate || '',
    status: API_TO_STATUS[record.status] || 'Needs approval',
    risk: API_TO_RISK[record.riskLevel] || 'Unassessed',
    riskAssessment: record.riskAssessment || null,
    riskAssessmentHistory: record.riskAssessmentHistory || [],
    approvalHistory: Array.isArray(record.approvalHistory) ? record.approvalHistory : [],
    closure: record.closure || null,
    jira,
    evidenceLastChecked: record.evidenceLastChecked || '',
    createdAt: record.createdAt,
    updatedAt: record.updatedAt,
  };
}

function toApi(form) {
  return {
    title: form.title.trim(),
    description: form.description.trim(),
    customer: form.customer.trim(),
    dealName: form.deal.trim(),
    category: CATEGORY_TO_API[form.category] || 'other',
    owner: form.owner.trim(),
    dueDate: form.due || '',
    status: STATUS_TO_API[form.status] || 'pending',
  };
}

function displayId(id) {
  if (!id) return '—';
  return id.startsWith('DB-') ? id : `DB-${id.slice(0, 8).toUpperCase()}`;
}

function formatJiraTimestamp(value) {
  if (!value) return 'Not synchronized yet';
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? String(value) : parsed.toLocaleString();
}

const navigation = [
  { id: 'overview', label: 'Overview', group: 'WORKSPACE', icon: '▦' },
  { id: 'ledger', label: 'Commitment Ledger', group: 'WORKSPACE', icon: '▤' },
  { id: 'extraction', label: 'Extract from Text', group: 'WORKSPACE', icon: '✦' },
  { id: 'approvals', label: 'Approval Queue', group: 'GOVERNANCE', icon: '✓' },
  { id: 'risks', label: 'Risk Monitor', group: 'GOVERNANCE', icon: '◈' },
  // PHASE 4 / P4.0: read-only training data export (manager only, enforced on
  // the server by the exportTrainingData resolver).
  { id: 'training', label: 'Training Export', group: 'GOVERNANCE', icon: '⇩' },
  { id: 'connections', label: 'Jira Connections', group: 'INTEGRATIONS', icon: '↗' },
  { id: 'evidence', label: 'Confluence Evidence', group: 'INTEGRATIONS', icon: '▧' },
];

export default function App() {
  const [page, setPage] = useState('overview');
  const [commitments, setCommitments] = useState([]);
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('All statuses');
  const [risk, setRisk] = useState('All risks');
  const [modal, setModal] = useState(null);
  const [selected, setSelected] = useState(null);
  const [form, setForm] = useState(emptyForm);
  const [formError, setFormError] = useState('');
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [pageError, setPageError] = useState('');
  const [notice, setNotice] = useState('');
  const [reassessingId, setReassessingId] = useState(null);
  // PHASE 2: TEXT EXTRACTION
  const [sourceText, setSourceText] = useState('');
  const [extraction, setExtraction] = useState(null);
  const [extracting, setExtracting] = useState(false);
  const [extractionError, setExtractionError] = useState('');
  const [historical, setHistorical] = useState(null);
  const [historicalLoading, setHistoricalLoading] = useState(false);
  const [historicalError, setHistoricalError] = useState('');
  const [backfill, setBackfill] = useState({ cursor: null, running: false, summary: null });
  const [closureForm, setClosureForm] = useState(emptyClosureForm);
  const [approvalDecision, setApprovalDecision] = useState('approve');
  const [approvalReason, setApprovalReason] = useState('');
  const [approvalError, setApprovalError] = useState('');
  // Stage 2 Jira actions are tracked separately so each linked commitment can
  // show its own loading state without blocking unrelated records.
  const [jiraBusy, setJiraBusy] = useState(null);
  const [jiraError, setJiraError] = useState(null);
  // PHASE 4 / P4.0: READ-ONLY TRAINING DATA EXPORT.
  // `rows` holds the exported JSONL rows for the download button only. They are
  // never rendered, so no record detail is shown on screen.
  const [training, setTraining] = useState({
    status: 'idle',
    progress: '',
    report: null,
    error: '',
    rows: [],
  });
  async function loadCommitments() {
    setLoading(true);
    setPageError('');
    try {
      const result = await invoke('listCommitments', { limit: 100 });
      const records = Array.isArray(result?.commitments) ? result.commitments : [];
      setCommitments(records.map(fromApi));
    } catch (error) {
      setPageError(error?.message || 'Unable to load commitments from Forge storage.');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadCommitments();
  }, []);

  const title = navigation.find(x => x.id === page)?.label || 'Settings';

  const filtered = useMemo(() => commitments.filter(item => {
    const q = query.toLowerCase();
    const searchable = [
      displayId(item.id),
      item.id,
      item.customer,
      item.title,
      item.owner,
      item.jira?.issueKey || '',
      item.jira?.summary || '',
      item.jira?.status || '',
    ];
    return searchable.some(value => String(value).toLowerCase().includes(q))
      && (status === 'All statuses' || item.status === status)
      && (risk === 'All risks' || item.risk === risk);
  }), [commitments, query, status, risk]);

  function openCreate() {
    setSelected(null);
    setForm(emptyForm);
    setFormError('');
    setModal('create');
  }

  function openEdit(item) {
    setSelected(item);
    setForm({
      title: item.title,
      customer: item.customer,
      deal: item.deal || '',
      category: item.category,
      owner: item.owner,
      due: item.due || '',
      description: item.description || '',
      status: item.status,
    });
    setFormError('');
    setModal('edit');
  }

  async function saveCommitment(event) {
    event.preventDefault();
    setFormError('');

    if (!form.title.trim() || !form.customer.trim() || !form.owner.trim() || !form.due) {
      setFormError('Please complete the title, customer, owner and due date.');
      return;
    }

    setSaving(true);
    try {
      const payload = toApi(form);

      if (modal === 'create') {
        const created = await invoke('createCommitment', payload);
        setCommitments(current => [fromApi(created), ...current]);
        setNotice('Commitment created and saved to Forge storage.');
      } else if (modal === 'edit' && selected) {
        const updated = await invoke('updateCommitment', {
          id: selected.id,
          ...payload,
        });
        setCommitments(current => current.map(item =>
          item.id === selected.id ? fromApi(updated) : item
        ));
        setNotice('Commitment updated successfully.');
      }

      setModal(null);
      setSelected(null);
    } catch (error) {
      setFormError(error?.message || 'Unable to save this commitment. Please try again.');
    } finally {
      setSaving(false);
    }
  }

  async function deleteCommitment(item) {
    const confirmed = window.confirm(
      `Delete ${displayId(item.id)} – ${item.title}? This cannot be undone.`
    );
    if (!confirmed) return;

    setDeletingId(item.id);
    setPageError('');
    try {
      await invoke('deleteCommitment', { id: item.id });
      setCommitments(current => current.filter(record => record.id !== item.id));
      if (selected?.id === item.id) {
        setSelected(null);
        setModal(null);
      }
      setNotice('Commitment deleted.');
    } catch (error) {
      setPageError(error?.message || 'Unable to delete this commitment.');
    } finally {
      setDeletingId(null);
    }
  }

  async function reassessCommitment(item) {
  setReassessingId(item.id);
  setPageError('');

  try {
    const result = await invoke('assessCommitment', {
      id: item.id,
    });

    const updatedItem = fromApi(result);

    setCommitments(current =>
      current.map(record =>
        record.id === item.id ? updatedItem : record
      )
    );

    if (selected?.id === item.id) {
      setSelected(updatedItem);
    }

    setNotice(
      `Risk reassessed: ${updatedItem.risk} (${result.riskAssessment.score}/100).`
    );
  } catch (error) {
    setPageError(
      error?.message || 'Unable to reassess commitment risk.'
    );
  } finally {
    setReassessingId(null);
  }
}

function applyCommitmentUpdate(updated) {
  const mapped = fromApi(updated);
  setCommitments(current =>
    current.map(item => (item.id === mapped.id ? mapped : item))
  );
  setSelected(current => (current?.id === mapped.id ? mapped : current));
  return mapped;
}

async function linkJira(item, issueKey) {
  if (!item?.id) {
    setJiraError({ id: 'jira', message: 'Select a commitment before linking a Jira issue.' });
    return false;
  }

  if (!issueKey?.trim()) {
    setJiraError({ id: item.id, message: 'Enter a Jira issue key such as DB-123.' });
    return false;
  }

  setJiraBusy({ id: item.id, action: 'link' });
  setJiraError(null);
  setNotice('');
  try {
    // The browser sends only the commitment ID and issue key. The server reads
    // the actual Jira issue and rejects any client-supplied Jira snapshot.
    const updated = await invoke('linkJiraIssue', {
      id: item.id,
      issueKey: issueKey.trim(),
    });
    const mapped = applyCommitmentUpdate(updated);
    setNotice(
      `Jira issue ${mapped.jira?.issueKey || issueKey.trim()} linked. Risk reassessed to ${mapped.risk}.`
    );
    return true;
  } catch (error) {
    setJiraError({
      id: item.id,
      message: error?.message || 'Unable to link this Jira issue.',
    });
    return false;
  } finally {
    setJiraBusy(null);
  }
}

async function syncJira(item) {
  if (!item?.id) return;

  setJiraBusy({ id: item.id, action: 'sync' });
  setJiraError(null);
  setNotice('');
  try {
    const updated = await invoke('syncJiraIssue', { id: item.id });
    const mapped = applyCommitmentUpdate(updated);
    setNotice(
      `Jira evidence synchronized for ${mapped.jira?.issueKey || 'the linked issue'}. Risk reassessed to ${mapped.risk}.`
    );
  } catch (error) {
    setJiraError({
      id: item.id,
      message: error?.message || 'Unable to synchronize Jira evidence.',
    });
  } finally {
    setJiraBusy(null);
  }
}

async function unlinkJira(item) {
  if (!item?.id) return;

  const issueKey = item.jira?.issueKey || 'the linked issue';
  const confirmed = window.confirm(
    `Unlink ${issueKey} from ${displayId(item.id)}? Jira-specific risk signals will be removed, but the commitment and its approval or closure state will not change.`
  );
  if (!confirmed) return;

  setJiraBusy({ id: item.id, action: 'unlink' });
  setJiraError(null);
  setNotice('');
  try {
    const updated = await invoke('unlinkJiraIssue', { id: item.id });
    const mapped = applyCommitmentUpdate(updated);
    setNotice(
      `Jira issue unlinked from ${displayId(mapped.id)}. Jira-specific risk signals were removed and risk was reassessed to ${mapped.risk}.`
    );
  } catch (error) {
    setJiraError({
      id: item.id,
      message: error?.message || 'Unable to unlink this Jira issue.',
    });
  } finally {
    setJiraBusy(null);
  }
}

async function loadHistoricalMatches(item) {
  if (!item?.id) return;
  setHistoricalLoading(true);
  setHistoricalError('');
  setHistorical(null);
  try {
    const result = await invoke('getHistoricalMatches', { id: item.id });
    setHistorical(result);
  } catch (error) {
    setHistoricalError(error?.message || 'Unable to retrieve historical commitments.');
  } finally {
    setHistoricalLoading(false);
  }
}

useEffect(() => {
  if (modal === 'view' && selected?.id) loadHistoricalMatches(selected);
}, [modal, selected?.id]);

function openClose(item) {
  setSelected(item);
  setClosureForm(emptyClosureForm);
  setFormError('');
  setModal('close');
}

function openApproval(item, decision) {
  setSelected(item);
  setApprovalDecision(decision);
  setApprovalReason('');
  setApprovalError('');
  setModal('approval');
}

async function submitApproval(event) {
  event.preventDefault();
  if (!selected?.id) return;

  if (approvalDecision === 'reject' && !approvalReason.trim()) {
    setApprovalError('A rejection reason is required.');
    return;
  }

  setSaving(true);
  setApprovalError('');
  try {
    const updated = await invoke('recordApprovalDecision', {
      id: selected.id,
      decision: approvalDecision,
      reason: approvalReason,
    });
    const mapped = fromApi(updated);
    setCommitments(current =>
      current.map(item => (item.id === mapped.id ? mapped : item))
    );
    setSelected(mapped);
    setModal('view');
    setNotice(
      `Approval decision recorded: ${APPROVAL_DECISION_LABELS[approvalDecision] || approvalDecision}. Risk reassessed to ${mapped.risk}.`
    );
  } catch (error) {
    setApprovalError(
      error?.message || 'Unable to record this approval decision.'
    );
  } finally {
    setSaving(false);
  }
}

async function submitClosure(event) {
  event.preventDefault();
  if (!selected?.id) return;
  setSaving(true);
  setFormError('');
  try {
    const closed = await invoke('closeCommitment', {
      id: selected.id,
      ...closureForm,
    });
    const updated = fromApi(closed);
    setCommitments(current => current.map(item => item.id === updated.id ? updated : item));
    setSelected(updated);
    setModal('view');
    setNotice('Final outcome recorded in historical audit storage.');
  } catch (error) {
    setFormError(error?.message || 'Unable to record this commitment outcome.');
  } finally {
    setSaving(false);
  }
}

async function runEmbeddingBackfill(retryIds) {
  setBackfill(current => ({ ...current, running: true }));
  setHistoricalError('');
  try {
    const result = await invoke('backfillEmbeddings', retryIds
      ? { retryIds }
      : { cursor: backfill.cursor });
    setBackfill(current => ({
      ...current,
      cursor: retryIds ? current.cursor : result.nextCursor,
      running: false,
      summary: result,
    }));
    if (selected) await loadHistoricalMatches(selected);
  } catch (error) {
    setBackfill(current => ({ ...current, running: false }));
    setHistoricalError(error?.message || 'Embedding backfill failed. You can retry this batch.');
  }
}

async function handleExtraction() {
  if (!sourceText.trim()) {
    setExtractionError('Please enter source text first.');
    return;
  }

  setExtracting(true);
  setExtractionError('');
  setExtraction(null);

  try {
    const result = await invoke('extractCommitment', {
      text: sourceText,
    });

    setExtraction(result.extraction);
    setNotice('Commitment extraction completed. Review the draft below.');
  } catch (error) {
    setExtractionError(
      error?.message || 'Unable to extract commitment details.'
    );
  } finally {
    setExtracting(false);
  }
}


async function handleCreateFromExtraction(draft) {
  if (
    !draft.title.trim() ||
    !draft.customer.trim() ||
    !draft.owner.trim() ||
    !draft.dueDate
  ) {
    setExtractionError(
      'Title, customer, owner and due date are required before saving.'
    );
    return;
  }

  setExtractionError('');

  const descriptionParts = [
    draft.description,
  ].filter(Boolean);

  try {
    const created = await invoke('createCommitment', {
      title: draft.title,
      customer: draft.customer,
      dealName: draft.dealName,
      category: draft.category,
      owner: draft.owner,
      dueDate: draft.dueDate,
      description: descriptionParts.join('\n\n'),
      acceptanceCriteria: draft.acceptanceCriteria || '',
      additionalObligations: draft.additionalObligations || [],
    });

    setCommitments(current => [fromApi(created), ...current]);
    setExtraction(null);
    setSourceText('');
    setPage('ledger');
    setNotice('Extracted commitment reviewed and saved successfully.');
  } catch (error) {
    setExtractionError(
      error?.message || 'Unable to create the commitment.'
    );
  }
}

// PHASE 4 / P4.0: READ-ONLY TRAINING DATA EXPORT.
//
// The resolver authorizes every call (Jira site administrator) and returns one
// bounded batch per call. This loop only accumulates counters and JSONL rows; it
// never writes to storage. Caps keep browser memory bounded on large sites.
async function runTrainingExport() {
  setTraining({
    status: 'running',
    progress: 'Verifying Jira administrator permission with Forge…',
    report: null,
    error: '',
    rows: [],
  });

  const generatedAt = new Date().toISOString();
  const rows = [];
  const totals = {};
  const MAX_PAGES = 200;
  const MAX_ROWS = 10000;
  let cursor = null;
  let done = false;
  let pages = 0;
  let calls = 0;
  let datasetVersion = '';

  try {
    while (!done && calls < MAX_PAGES) {
      calls += 1;
      const result = await invoke('exportTrainingData', {
        cursor,
        pageSize: 50,
        maxPages: 5,
        includeRecords: true,
        generatedAt,
      });

      pages += Number(result?.pagesScanned) || 0;
      datasetVersion = result?.datasetVersion || datasetVersion;

      // Sum the readiness counters. `pagesScanned`, `exportedRecordCount` and
      // the derived prevalence are excluded because they are not counters.
      for (const [key, value] of Object.entries(result || {})) {
        if (typeof value !== 'number') continue;
        if (key === 'pagesScanned' || key === 'exportedRecordCount') continue;
        totals[key] = (totals[key] || 0) + value;
      }

      for (const row of result?.records || []) rows.push(row);

      cursor = result?.nextCursor ?? null;
      done = Boolean(result?.done) || !cursor;

      setTraining(current => ({
        ...current,
        progress: `${pages} page(s) scanned · ${totals.eligibleForBinaryClassification || 0} usable closure(s) · ${rows.length} row(s) collected…`,
      }));

      if (!done && rows.length >= MAX_ROWS) {
        setTraining(current => ({
          ...current,
          progress: `${pages} page(s) scanned · stopped at the ${MAX_ROWS}-row browser limit.`,
        }));
        break;
      }
    }

    const eligible = totals.eligibleForBinaryClassification || 0;
    const report = {
      ...totals,
      datasetVersion: datasetVersion || 'dealbridge-training-dataset-v1',
      generatedAt,
      complete: done,
      pagesScanned: pages,
      exportedRecordCount: rows.length,
      lateDeliveryPrevalence: eligible ? (totals.labelledLate || 0) / eligible : null,
    };

    setTraining({ status: 'complete', progress: '', report, error: '', rows });
    setNotice(
      `Training data scan complete: ${eligible} usable closure(s) in ${rows.length} row(s). No model was trained.`
    );
  } catch (error) {
    setTraining({
      status: 'error',
      progress: '',
      report: null,
      error: error?.message || 'Unable to run the training data export.',
      rows: [],
    });
  }
}

function downloadTrainingDataset() {
  if (!training.rows.length) return;

  const jsonl = `${training.rows.map(row => JSON.stringify(row)).join('\n')}\n`;
  const blob = new Blob([jsonl], { type: 'application/x-ndjson' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `dealbridge-training-dataset-${(training.report?.generatedAt || new Date().toISOString()).slice(0, 10)}.jsonl`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  setNotice(`${training.rows.length} anonymised training row(s) downloaded. No model was trained.`);
}

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand-lockup"><div className="brand-mark">D</div><div><div className="brand-name">DealBridge</div><div className="brand-caption">COMMITMENT GOVERNANCE</div></div></div>
      <div className="workspace-switcher"><div className="workspace-avatar">AC</div><div className="workspace-copy"><strong>Atlassian workspace</strong><span>Jira project space</span></div><span className="chevron">⌄</span></div>
      {['WORKSPACE', 'GOVERNANCE', 'INTEGRATIONS'].map(group => <div className="nav-group" key={group}><div className="nav-heading">{group}</div>
        {navigation.filter(x => x.group === group).map(item => <button key={item.id} className={`nav-item ${page === item.id ? 'active' : ''}`} onClick={() => setPage(item.id)}><span className="nav-icon">{item.icon}</span><span>{item.label}</span>{item.id === 'approvals' && <span className="nav-count">{commitments.filter(x => ['Needs approval', 'In review'].includes(x.status)).length}</span>}</button>)}
      </div>)}
      <div className="sidebar-bottom"><button className={`nav-item ${page === 'settings' ? 'active' : ''}`} onClick={() => setPage('settings')}><span className="nav-icon">⚙</span><span>Settings</span></button>
        <div className="profile-row"><div className="profile-avatar">DB</div><div className="profile-copy"><strong>Workspace user</strong><span>Jira account</span></div><span className="more">•••</span></div>
      </div>
    </aside>

    <main className="main-area">
      <header className="topbar"><div className="breadcrumbs">DealBridge <span>/</span> {title}</div><div className="topbar-actions"><span className="environment-pill"><i /> Forge storage connected</span><button className="icon-button" aria-label="Refresh commitments" onClick={loadCommitments}>↻</button><div className="top-avatar">DB</div></div></header>
      <div className="page-content">
        {pageError && <div className="integration-alert error-alert" role="alert"><strong>Storage connection error</strong><span>{pageError}</span><button className="text-button" onClick={loadCommitments}>Retry</button></div>}
        {notice && <div className="integration-alert success-alert" role="status"><span>{notice}</span><button className="alert-dismiss" onClick={() => setNotice('')} aria-label="Dismiss notification">×</button></div>}
        {loading ? <div className="storage-loading"><div className="loading-spinner" /><strong>Loading commitments</strong><span>Retrieving records from Forge storage…</span></div> : <>
          {page === 'overview' && <Overview commitments={commitments} onLedger={() => setPage('ledger')} onCreate={openCreate} onApprovals={() => setPage('approvals')} />}
          {page === 'ledger' && <Ledger items={filtered} query={query} setQuery={setQuery} status={status} setStatus={setStatus} risk={risk} setRisk={setRisk} onCreate={openCreate} onView={item => { setSelected(item); setModal('view'); }} onEdit={openEdit} onDelete={deleteCommitment} deletingId={deletingId} />}
          {page === 'extraction' && (
            <ExtractionPage
              sourceText={sourceText}
              setSourceText={setSourceText}
              extraction={extraction}
              setExtraction={setExtraction}
              extracting={extracting}
              error={extractionError}
              onExtract={handleExtraction}
              onCreate={handleCreateFromExtraction}
            />
          )}
          {page === 'approvals' && <Approvals items={commitments} onView={item => { setSelected(item); setModal('view'); }} onDecision={openApproval} />}
          {page === 'risks' && (
            <Risks
              items={commitments}
              onReassess={reassessCommitment}
              reassessingId={reassessingId}
            />
          )}
          {['evidence', 'settings'].includes(page) && <IntegrationPage page={page} />}
          {page === 'connections' && (
            <JiraConnectionsPage
              items={commitments}
              busy={jiraBusy}
              error={jiraError}
              onLink={linkJira}
              onSync={syncJira}
              onUnlink={unlinkJira}
              onView={item => { setSelected(item); setModal('view'); }}
            />
          )}
          {page === 'training' && (
            <TrainingExportPage
              state={training}
              onRun={runTrainingExport}
              onDownload={downloadTrainingDataset}
            />
          )}
        </>}
      </div>
    </main>

    {modal && <div className="modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget && !saving) setModal(null); }}>
      <section className="commitment-modal" role="dialog" aria-modal="true" aria-labelledby="commitment-modal-title">
        <div className="modal-heading">
          <div><div className="eyebrow">COMMITMENT MANAGEMENT</div><h2 id="commitment-modal-title">{modal === 'create' ? 'New commitment' : modal === 'edit' ? 'Edit commitment' : modal === 'close' ? 'Record final outcome' : modal === 'approval' ? 'Record approval decision' : 'Commitment details'}</h2><p>{modal === 'view' ? `Record ${displayId(selected?.id)}` : modal === 'close' ? 'Preserve the delivery outcome and lessons for future decisions.' : modal === 'approval' ? 'Human-only approval action recorded in the audit trail.' : 'Capture the customer promise and assign clear ownership.'}</p></div>
          <button className="modal-close" onClick={() => setModal(null)} aria-label="Close" disabled={saving}>×</button>
        </div>
        {modal === 'view' && selected ? <div className="detail-content">
          <div className="detail-title-row"><h3>{selected.title}</h3><Status value={selected.status} /></div>
          <div className="detail-grid">
            <Detail label="Customer" value={selected.customer} />
            <Detail label="Deal" value={selected.deal || '—'} />
            <Detail label="Category" value={selected.category} />
            <Detail label="Owner" value={selected.owner} />
            <Detail label="Due date" value={selected.due || '—'} />
            <Detail label="Risk" value={selected.risk} />
            <Detail label="Jira issue" value={selected.jira?.issueKey || 'Not linked'} />
            <Detail label="Record ID" value={displayId(selected.id)} />
          </div>
          <div className="detail-description"><strong>Description</strong><p>{selected.description || 'No description provided.'}</p></div>
          <JiraPanel
            key={selected.id}
            item={selected}
            busy={jiraBusy}
            error={jiraError}
            onLink={linkJira}
            onSync={syncJira}
            onUnlink={unlinkJira}
          />
          {selected.closure && <div className="closure-summary"><h3>Recorded outcome: {selected.closure.outcome.replaceAll('_', ' ')}</h3><p>Closed {selected.closure.closedAt ? new Date(selected.closure.closedAt).toLocaleString() : 'at an unrecorded time'} · Promised date {selected.closure.originalPromisedDueDate || 'not recorded'} · Actual completion {selected.closure.actualCompletionDate || 'not applicable'}{selected.closure.delayDurationDays > 0 ? ` · ${selected.closure.delayDurationDays} days late` : ''}</p>{selected.closure.delayReason && <p><b>Delay reason:</b> {selected.closure.delayReason}</p>}{selected.closure.incompleteWorkExplanation && <p><b>Incomplete work:</b> {selected.closure.incompleteWorkExplanation}</p>}{selected.closure.cancellationReason && <p><b>Cancellation reason:</b> {selected.closure.cancellationReason}</p>}{selected.closure.lessonsLearned && <p><b>Lessons learned:</b> {selected.closure.lessonsLearned}</p>}{selected.closure.closureNotes && <p><b>Closure notes:</b> {selected.closure.closureNotes}</p>}</div>}
          <ApprovalHistory history={selected.approvalHistory} />
          <HistoricalIntelligence result={historical} loading={historicalLoading} error={historicalError} backfill={backfill} onBackfill={() => runEmbeddingBackfill()} onRetry={ids => runEmbeddingBackfill(ids)} onInspect={item => { setHistorical(null); setSelected(fromApi(item)); }} />
          <div className="modal-actions">
            {!selected.closure && ['Needs approval', 'In review'].includes(selected.status) && <>
              <button className="primary-button" onClick={() => openApproval(selected, 'approve')}>Approve</button>
              <button className="danger-button" onClick={() => openApproval(selected, 'reject')}>Reject</button>
            </>}
            {!selected.closure && selected.status === 'Needs approval' && <button className="secondary-button" onClick={() => openApproval(selected, 'return_to_review')}>Move to review</button>}
            {!selected.closure && ['Approved', 'Rejected'].includes(selected.status) && <button className="secondary-button" onClick={() => openApproval(selected, 'return_to_review')}>Return to review</button>}
            {!selected.closure && <button className="primary-button" onClick={() => openClose(selected)}>Record outcome</button>}
            <button className="secondary-button" onClick={() => openEdit(selected)}>Edit commitment</button>
            <button className="danger-button" onClick={() => deleteCommitment(selected)}>Delete</button>
          </div>
        </div> : modal === 'close' ? <form onSubmit={submitClosure}>
          <div className="form-grid">
            <label className="form-field">Final outcome *<select value={closureForm.outcome} onChange={event => setClosureForm({ ...closureForm, outcome: event.target.value })}><option value="fulfilled">Fulfilled</option><option value="delayed">Delayed</option><option value="partially_fulfilled">Partially fulfilled</option><option value="cancelled">Cancelled</option></select></label>
            {closureForm.outcome !== 'cancelled' && <label className="form-field">Actual completion date{['fulfilled', 'delayed'].includes(closureForm.outcome) ? ' *' : ''}<input type="date" value={closureForm.actualCompletionDate} onChange={event => setClosureForm({ ...closureForm, actualCompletionDate: event.target.value })} /></label>}
            {closureForm.outcome === 'delayed' && <label className="form-field form-span-2">Delay reason *<textarea value={closureForm.delayReason} onChange={event => setClosureForm({ ...closureForm, delayReason: event.target.value })} rows="3" maxLength={2000} /></label>}
            {closureForm.outcome === 'partially_fulfilled' && <label className="form-field form-span-2">Explain the incomplete work *<textarea value={closureForm.incompleteWorkExplanation} onChange={event => setClosureForm({ ...closureForm, incompleteWorkExplanation: event.target.value })} rows="3" maxLength={2000} /></label>}
            {closureForm.outcome === 'cancelled' && <label className="form-field form-span-2">Cancellation reason *<textarea value={closureForm.cancellationReason} onChange={event => setClosureForm({ ...closureForm, cancellationReason: event.target.value })} rows="3" maxLength={2000} /></label>}
            <label className="form-field form-span-2">Lessons learned<textarea value={closureForm.lessonsLearned} onChange={event => setClosureForm({ ...closureForm, lessonsLearned: event.target.value })} rows="3" maxLength={2000} /></label>
            <label className="form-field form-span-2">Closure notes<textarea value={closureForm.closureNotes} onChange={event => setClosureForm({ ...closureForm, closureNotes: event.target.value })} rows="3" maxLength={2000} /></label>
          </div>
          {formError && <div className="form-error" role="alert">{formError}</div>}
          <div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setModal('view')} disabled={saving}>Cancel</button><button type="submit" className="primary-button" disabled={saving}>{saving ? 'Recording…' : 'Record final outcome'}</button></div>
        </form> : modal === 'approval' && selected ? <form onSubmit={submitApproval}>
          <div className="approval-decision-summary">
            <div><span>Commitment</span><strong>{selected.title}</strong></div>
            <div><span>Current status</span><Status value={selected.status} /></div>
            <div><span>Decision</span><strong>{APPROVAL_DECISION_LABELS[approvalDecision] || approvalDecision}</strong></div>
          </div>
          <label className="form-field">{approvalDecision === 'reject' ? 'Rejection reason *' : 'Decision note (optional)'}<textarea autoFocus value={approvalReason} onChange={event => setApprovalReason(event.target.value)} rows="4" maxLength={2000} placeholder={approvalDecision === 'reject' ? 'Explain why this commitment is rejected.' : 'Optional note for the audit trail.'} /></label>
          {approvalError && <div className="form-error" role="alert">{approvalError}</div>}
          <div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setModal('view')} disabled={saving}>Cancel</button><button type="submit" className={approvalDecision === 'reject' ? 'danger-button' : 'primary-button'} disabled={saving}>{saving ? 'Recording…' : approvalDecision === 'reject' ? 'Confirm rejection' : approvalDecision === 'approve' ? 'Confirm approval' : 'Confirm return to review'}</button></div>
        </form> : <form onSubmit={saveCommitment}>
          <div className="form-grid">
            <label className="form-field form-span-2">Commitment title *<input autoFocus value={form.title} onChange={e => setForm({ ...form, title: e.target.value })} placeholder="e.g. Deliver SSO integration" maxLength={150} /></label>
            <label className="form-field">Customer *<input value={form.customer} onChange={e => setForm({ ...form, customer: e.target.value })} placeholder="Customer or account name" maxLength={150} /></label>
            <label className="form-field">Deal / opportunity<input value={form.deal} onChange={e => setForm({ ...form, deal: e.target.value })} placeholder="Related deal" maxLength={150} /></label>
            <label className="form-field">Category<select value={form.category} onChange={e => setForm({ ...form, category: e.target.value })}>{['Feature', 'Integration', 'Customization', 'Delivery', 'Migration', 'Support', 'Training', 'Other'].map(x => <option key={x}>{x}</option>)}</select></label>
            <div className="form-field"><label htmlFor="commitment-owner">Owner *</label><input id="commitment-owner" value={form.owner} onChange={e => setForm({ ...form, owner: e.target.value })} placeholder="Responsible person" maxLength={150} /></div>
            <label className="form-field">Due date *<input type="date" value={form.due} onChange={e => setForm({ ...form, due: e.target.value })} /></label>
          {modal === 'edit' && (selected?.closure ? <div className="form-field"><span>Lifecycle status</span><strong>Final outcome is recorded and cannot be changed.</strong></div> : <label className="form-field">Lifecycle status<select value={form.status} onChange={e => setForm({ ...form, status: e.target.value })}>{(EDITABLE_STATUS_OPTIONS[selected?.status] || [form.status]).map(x => <option key={x}>{x}</option>)}</select>{(EDITABLE_STATUS_OPTIONS[selected?.status] || []).length === 1 && <span className="field-hint">Approval decisions are recorded from the Approval Queue or commitment details.</span>}</label>)}
            <label className="form-field form-span-2">Description<textarea value={form.description} onChange={e => setForm({ ...form, description: e.target.value })} placeholder="Describe exactly what was promised, including scope or acceptance criteria." rows="4" maxLength={2000} /></label>
          </div>
          {formError && <div className="form-error" role="alert">{formError}</div>}
          <div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setModal(null)} disabled={saving}>Cancel</button><button type="submit" className="primary-button" disabled={saving}>{saving ? 'Saving…' : modal === 'create' ? 'Create commitment' : 'Save changes'}</button></div>
        </form>}
      </section>
    </div>}
  </div>;
}

function Heading({ eyebrow, title, description, action }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action}</div>;
}

function Overview({ commitments, onLedger, onCreate, onApprovals }) {
  const active = commitments.filter(x => !['Fulfilled', 'Delayed', 'Partially fulfilled', 'Cancelled'].includes(x.status));
  const awaiting = commitments.filter(x => ['Needs approval', 'In review'].includes(x.status));
  const highRisk = commitments.filter(x => ['High', 'Critical'].includes(x.risk));
  const linked = commitments.filter(x => x.jira?.issueKey);
  return <>
    <Heading eyebrow="COMMITMENT GOVERNANCE" title="Workspace overview" description="Current health of customer commitments stored in your Atlassian workspace." action={<button className="primary-button" onClick={onCreate}>＋ New commitment</button>} />
    <div className="notice-banner"><div className="notice-icon">✓</div><div><strong>Connected to Forge storage</strong><span>Changes are saved to your app's persistent commitment store.</span></div><button onClick={onLedger}>Explore ledger →</button></div>
    <div className="section-row"><h2>Workspace overview</h2><span className="muted">Live records</span></div>
    <div className="metrics-grid"><Metric label="Active commitments" value={active.length} detail="Not yet fulfilled or cancelled" icon="▤" tone="blue" /><Metric label="Awaiting approval" value={awaiting.length} detail="Require reviewer attention" icon="◷" tone="amber" /><Metric label="High-risk commitments" value={highRisk.length} detail="Need mitigation or escalation" icon="⚑" tone="red" /><Metric label="Linked Jira issues" value={linked.length} detail="Delivery work connected" icon="↗" tone="green" /></div>
    <div className="dashboard-grid">
      <section className="panel"><div className="panel-header"><div><h2>Recent commitments</h2><p>Latest customer promises captured in DealBridge</p></div><button className="text-button" onClick={onLedger}>View ledger →</button></div>
        {commitments.length === 0 ? <div className="empty-state">No commitments yet. Create your first commitment to get started.</div> : commitments.slice(0, 4).map(x => <div className="compact-item" key={x.id}><div className="item-initial">{x.customer[0]?.toUpperCase() || '?'}</div><div className="compact-main"><strong>{x.title}</strong><span>{x.customer} · {displayId(x.id)}</span></div><Status value={x.status} /></div>)}
      </section>
      <section className="panel"><div className="panel-header"><div><h2>Needs attention</h2><p>Items that may affect delivery confidence</p></div></div>
        <div className="attention-item"><i className="attention-dot red" /><div><strong>{highRisk.length} high-risk commitments</strong><span>Review feasibility and dependencies</span></div></div>
        <div className="attention-item"><i className="attention-dot amber" /><div><strong>{awaiting.length} approvals pending</strong><span>Keep customer-facing promises governed</span></div></div>
        <button className="secondary-button full-button" onClick={onApprovals}>Review approval queue</button>
      </section>
    </div>
    <div className="bottom-note"><span className="note-check">✓</span><span><strong>Governance principle</strong> Every promise should have an owner, an approver, evidence and a delivery link.</span></div>
  </>;
}

function Metric({ label, value, detail, icon, tone }) {
  return <div className="metric-card"><div className={`metric-icon ${tone}`}>{icon}</div><div className="metric-label">{label}</div><div className="metric-value">{value}</div><div className="metric-detail">{detail}</div></div>;
}

function Status({ value }) {
  const classes = {
    'Needs approval': 'purple',
    'In review': 'blue',
    Approved: 'green',
    Rejected: 'red',
    'In progress': 'blue',
    Fulfilled: 'green',
    Delayed: 'red',
    'Partially fulfilled': 'blue',
    Renegotiated: 'blue',
    Cancelled: 'gray',
  };
  return <span className={`status-pill ${classes[value] || 'gray'}`}>{value}</span>;
}

function Risk({ value }) {
  return <span className={`risk-label ${(value || 'unassessed').toLowerCase()}`}><i />{value}</span>;
}

function Detail({ label, value }) {
  return <div className="detail-item"><span>{label}</span><strong>{value}</strong></div>;
}

function JiraEvidence({ item }) {
  const jira = item.jira || {};
  const labels = Array.isArray(jira.labels) ? jira.labels : [];
  const missingFields = Array.isArray(jira.missingFields) ? jira.missingFields : [];
  const blockedSignals = Array.isArray(jira.blockedSignals) ? jira.blockedSignals : [];
  return <div className="jira-evidence">
    <div className="jira-evidence-head">
      <div><span className="eyebrow">AUTHORITATIVE JIRA EVIDENCE</span><strong>{jira.issueKey}</strong></div>
      <span className={`status-pill ${jira.blocked ? 'red' : 'blue'}`}>{jira.blocked ? 'Blocked signal' : 'No blocking signal'}</span>
    </div>
    <p className="jira-summary">{jira.summary || 'Jira did not return a summary.'}</p>
    <div className="detail-grid jira-evidence-grid">
      <Detail label="Jira status" value={jira.status || 'Not returned'} />
      <Detail label="Status category" value={jira.statusCategory || 'Not returned'} />
      <Detail label="Assignee" value={jira.assignee || 'Unassigned / not returned'} />
      <Detail label="Priority" value={jira.priority || 'Not returned'} />
      <Detail label="Jira due date" value={jira.dueDate || 'Not returned'} />
      <Detail label="Resolution" value={jira.resolution || 'Unresolved / not returned'} />
      <Detail label="Labels" value={labels.length ? labels.join(', ') : 'No labels returned'} />
      <Detail label="Last synchronized" value={formatJiraTimestamp(item.evidenceLastChecked || jira.retrievedAt)} />
    </div>
    {jira.blocked && <div className="jira-blocked-signal"><strong>Blocked evidence</strong><span>{blockedSignals.length ? blockedSignals.join('; ') : 'Jira returned a blocking signal.'}</span></div>}
    {missingFields.length > 0 && <p className="jira-missing">Jira did not return: {missingFields.map(field => JIRA_MISSING_LABELS[field] || field).join(', ')}. These fields are left blank rather than guessed.</p>}
  </div>;
}

function JiraPanel({ item, busy, error, onLink, onSync, onUnlink }) {
  const [issueKey, setIssueKey] = useState('');
  const linked = Boolean(item?.jira?.issueKey);
  const busyForItem = busy?.id === item?.id;
  // Only one Jira mutation may run at a time because the parent tracks a
  // single busy state. Disabling every control while any operation is active
  // prevents overlapping requests and stale loading indicators.
  const controlsDisabled = Boolean(busy);
  const action = busyForItem ? busy.action : null;
  const itemError = error?.id === item?.id ? error.message : '';

  async function submitLink(event) {
    event.preventDefault();
    if (controlsDisabled || !issueKey.trim()) return;
    const succeeded = await onLink(item, issueKey);
    if (succeeded) setIssueKey('');
  }

  return <section className="jira-panel">
    <div className="jira-panel-heading">
      <div><h3>Jira delivery evidence</h3><p>Issues are read from Jira as you. DealBridge stores normalized evidence and recalculates risk with the existing engine.</p></div>
      <span className={`status-pill ${linked ? 'green' : 'gray'}`}>{linked ? 'Linked' : 'Not linked'}</span>
    </div>
    {linked ? <JiraEvidence item={item} /> : <div className="jira-empty">No Jira issue is linked to this commitment yet. Enter an issue key such as DB-123 to connect delivery work.</div>}
    {linked && <div className="jira-actions">
      <button type="button" className="secondary-button" onClick={() => onSync(item)} disabled={controlsDisabled}>{action === 'sync' ? 'Synchronizing…' : 'Sync Jira evidence'}</button>
      <button type="button" className="danger-button" onClick={() => onUnlink(item)} disabled={controlsDisabled}>{action === 'unlink' ? 'Unlinking…' : 'Unlink issue'}</button>
    </div>}
    <form className="jira-link-form" onSubmit={submitLink}>
      <label className="form-field">{linked ? 'Link a different Jira issue' : 'Jira issue key'}<input value={issueKey} onChange={event => setIssueKey(event.target.value)} placeholder="e.g. DB-123" maxLength={64} disabled={controlsDisabled} /></label>
      <button type="submit" className="primary-button" disabled={controlsDisabled || !issueKey.trim()}>{action === 'link' ? 'Linking…' : linked ? 'Replace link' : 'Link issue'}</button>
    </form>
    {itemError && <div className="form-error" role="alert">{itemError}</div>}
  </section>;
}

function JiraConnectionsPage({ items, busy, error, onLink, onSync, onUnlink, onView }) {
  const [selectedId, setSelectedId] = useState('');
  const [issueKey, setIssueKey] = useState('');
  const selected = items.find(item => item.id === selectedId) || null;
  const linked = items.filter(item => item.jira?.issueKey);
  const selectedBusy = Boolean(selected && busy?.id === selected.id);

  async function submitPageLink(event) {
    event.preventDefault();
    if (busy || !selected || !issueKey.trim()) return;
    const succeeded = await onLink(selected, issueKey);
    if (succeeded) setIssueKey('');
  }

  return <>
    <Heading eyebrow="INTEGRATIONS" title="Jira Connections" description="Link commitments to the Jira issues delivering them and synchronize authoritative Jira evidence." />
    <div className="notice-banner"><div className="notice-icon">↗</div><div><strong>Jira is read as the signed-in user</strong><span>DealBridge never accepts Jira evidence from the browser and never exposes Jira credentials or tokens.</span></div></div>
    <div className="dashboard-grid">
      <section className="panel">
        <div className="panel-header"><div><h2>Link an issue</h2><p>Choose a commitment and enter its Jira issue key. Linking or syncing never approves or rejects the commitment.</p></div><span className="status-pill blue">{linked.length} linked</span></div>
        <form className="jira-page-form" onSubmit={submitPageLink}>
          <label className="form-field">Commitment<select value={selectedId} onChange={event => setSelectedId(event.target.value)} disabled={Boolean(busy)}><option value="">Select a commitment</option>{items.map(item => <option key={item.id} value={item.id}>{displayId(item.id)} · {item.title}{item.jira?.issueKey ? ` · ${item.jira.issueKey}` : ''}</option>)}</select></label>
          <label className="form-field">Jira issue key<input value={issueKey} onChange={event => setIssueKey(event.target.value)} placeholder="e.g. DB-123" maxLength={64} disabled={Boolean(busy)} /></label>
          <button type="submit" className="primary-button" disabled={!selected || !issueKey.trim() || Boolean(busy)}>{selectedBusy && busy.action === 'link' ? 'Linking…' : 'Link issue'}</button>
        </form>
        {selected ? <JiraPanel key={selected.id} item={selected} busy={busy} error={error} onLink={onLink} onSync={onSync} onUnlink={onUnlink} /> : <div className="empty-state">Select a commitment to link or manage its Jira issue.</div>}
      </section>
      <section className="panel jira-linked-panel">
        <div className="panel-header"><div><h2>Linked Jira issues</h2><p>{linked.length} commitment(s) currently have authoritative Jira evidence.</p></div></div>
        {linked.length === 0 ? <div className="empty-state">No Jira issues are linked yet. Select a commitment and enter an issue key to get started.</div> : linked.map(item => <article className="jira-linked-item" key={item.id}>
          <div className="jira-linked-copy">
            <strong>{item.jira.issueKey} · {item.jira.summary || 'Summary not returned'}</strong>
            <span>{displayId(item.id)} · {item.title}</span>
            <div className="jira-linked-meta">
              <span>Status: {item.jira.status || 'Not returned'}</span>
              <span>Assignee: {item.jira.assignee || 'Unassigned / not returned'}</span>
              <span>Priority: {item.jira.priority || 'Not returned'}</span>
              <span>Due: {item.jira.dueDate || 'Not returned'}</span>
              <span>Last sync: {formatJiraTimestamp(item.evidenceLastChecked)}</span>
            </div>
          </div>
          <div className="jira-linked-actions">
            <button type="button" className="table-action" onClick={() => onView(item)}>Details</button>
            <button type="button" className="table-action" onClick={() => onSync(item)} disabled={Boolean(busy)}>{busy?.id === item.id && busy.action === 'sync' ? 'Syncing…' : 'Sync'}</button>
            <button type="button" className="table-action danger-link" onClick={() => onUnlink(item)} disabled={Boolean(busy)}>{busy?.id === item.id && busy.action === 'unlink' ? 'Unlinking…' : 'Unlink'}</button>
          </div>
          {error?.id === item.id && selected?.id !== item.id && <div className="form-error" role="alert">{error.message}</div>}
        </article>)}
      </section>
    </div>
  </>;
}

function ApprovalHistory({ history }) {
  const entries = Array.isArray(history) ? history : [];
  return <section className="approval-history">
    <div className="approval-history-heading"><h3>Approval decision history</h3><p>Every decision records the operator account ID and timestamp in the audit trail. Rejection reasons are preserved below.</p></div>
    {entries.length === 0 ? <div className="historical-state">No approval decisions have been recorded yet.</div> : entries.slice().reverse().map(entry => {
      const fromLabel = API_TO_STATUS[entry.fromStatus] || entry.fromStatus;
      const toLabel = API_TO_STATUS[entry.toStatus] || entry.toStatus;
      return <article className="approval-history-item" key={entry.id}>
        <div className="approval-history-item-head"><strong>{APPROVAL_DECISION_LABELS[entry.decision] || entry.decision}</strong><span>{fromLabel} → {toLabel}</span></div>
        <p>Recorded {entry.decidedAt ? new Date(entry.decidedAt).toLocaleString() : 'at an unrecorded time'} by <code>{entry.actorAccountId || 'unknown actor'}</code></p>
        {entry.reason && <p className={entry.decision === 'reject' ? 'approval-reason rejection-reason' : 'approval-reason'}><b>{entry.decision === 'reject' ? 'Rejection reason' : 'Decision note'}:</b> {entry.reason}</p>}
      </article>;
    })}
  </section>;
}

function HistoricalIntelligence({ result, loading, error, backfill, onBackfill, onRetry, onInspect }) {
  return <section className="historical-intelligence">
    <div className="historical-heading"><div><h3>Historical Intelligence</h3><p>Sentence Transformer cosine similarity ranks closed commitments. Scores are similarity measures, not delivery probabilities.</p></div></div>
    {loading && <div className="historical-state" role="status"><span className="loading-spinner" />Preparing the commitment vector and scanning stored history…</div>}
    {error && <div className="historical-state historical-error" role="alert">{error}</div>}
    {!loading && result?.available === false && <div className="historical-state">{result.reason || 'Historical matching is currently unavailable.'}</div>}
    {!loading && result?.available && result.matches.length === 0 && <div className="historical-state">{result.missingEmbeddingCount
      ? `No model-ready closed history was found. ${result.missingEmbeddingCount} closed record(s) need embeddings.`
      : 'No closed historical commitments are available yet. DealBridge will show comparable cases after managers record outcomes.'}</div>}
    {!loading && result?.available && result.matches.map(match => {
      const item = match.commitment;
      const closure = item.closure || {};
      return <article className="historical-match" key={item.id}>
        <div className="historical-match-head"><div><strong>{item.title || 'Untitled commitment'}</strong><span>{item.customer || 'Customer not recorded'} · {item.category || 'Category not recorded'} · {displayId(item.id)}</span></div><span className="similarity-score">Cosine similarity {(match.similarity * 100).toFixed(1)}%</span></div>
        <p className="historical-description">{item.description || 'No original description was recorded.'}</p>
        {item.acceptanceCriteria && <p><b>Acceptance criteria:</b> {item.acceptanceCriteria}</p>}
        {item.additionalObligations?.length > 0 && <p><b>Additional obligations:</b> {item.additionalObligations.join('; ')}</p>}
        <div className="historical-facts"><span>Outcome: <strong>{closure.outcome?.replaceAll('_', ' ') || 'Not recorded'}</strong></span><span>Promised: <strong>{closure.originalPromisedDueDate || item.dueDate || 'Not recorded'}</strong></span><span>Completed: <strong>{closure.actualCompletionDate || 'Not recorded'}</strong></span>{closure.delayDurationDays > 0 && <span>Delay: <strong>{closure.delayDurationDays} days</strong></span>}</div>
        {closure.delayReason && <p><b>Delay reason:</b> {closure.delayReason}</p>}
        {closure.incompleteWorkExplanation && <p><b>Incomplete work:</b> {closure.incompleteWorkExplanation}</p>}
        {closure.cancellationReason && <p><b>Cancellation reason:</b> {closure.cancellationReason}</p>}
        {closure.lessonsLearned && <p><b>Lessons learned:</b> {closure.lessonsLearned}</p>}
        {closure.closureNotes && <p><b>Closure notes:</b> {closure.closureNotes}</p>}
        {closure.riskAssessmentAtClosure && <p className="historical-risk"><b>Historical risk at closure:</b> {closure.riskLevelAtClosure || 'Not assessed'} ({closure.riskAssessmentAtClosure.score ?? '—'}/100). Current risk assessment and historical delivery outcome are separate records.</p>}
        <div className="historical-explanation"><b>Why it appears:</b> {match.explanation.reasons.join(' ')}{match.explanation.comparableParts.length > 0 && <span> Comparable source fields: {match.explanation.comparableParts.map(part => `${part.queryField} ↔ ${part.historicalField} (${part.sharedTerms.join(', ')})`).join('; ')}.</span>}</div>
        {closure.riskAssessmentHistoryAtClosure?.length > 1 && <p className="historical-risk-trend"><b>Prior risk snapshots:</b> {closure.riskAssessmentHistoryAtClosure.slice(-3).map(snapshot => `${snapshot.assessedOn || 'date unavailable'}: ${snapshot.level} (${snapshot.score}/100)`).join(' · ')}</p>}
        <button className="table-action" onClick={() => onInspect(item)}>Inspect original commitment</button>
      </article>;
    })}
    <div className="backfill-controls">
      <button className="secondary-button" onClick={() => onBackfill()} disabled={backfill.running}>{backfill.running ? 'Processing batch…' : backfill.cursor ? 'Continue embedding backfill' : 'Backfill missing embeddings'}</button>
      {backfill.summary && <span>Last batch: {backfill.summary.embedded} embedded, {backfill.summary.alreadyCurrent} already current, {backfill.summary.failed.length} failed{backfill.summary.nextCursor ? ' · more records remain' : ' · reached end of records'}.</span>}
      {backfill.summary?.failed?.length > 0 && <button className="table-action" onClick={() => onRetry(backfill.summary.failed.map(item => item.id))} disabled={backfill.running}>Retry failed records</button>}
    </div>
  </section>;
}

function Ledger({ items, query, setQuery, status, setStatus, risk, setRisk, onCreate, onView, onEdit, onDelete, deletingId }) {
  const statusOptions = Object.keys(STATUS_TO_API);
  return <>
    <Heading eyebrow="COMMITMENT MANAGEMENT" title="Commitment Ledger" description="A single record of what your team has promised customers, who owns it and how delivery is progressing." action={<button className="primary-button" onClick={onCreate}>＋ New commitment</button>} />
    <div className="panel ledger-panel"><div className="ledger-toolbar"><div className="search-box"><span>⌕</span><input value={query} onChange={e => setQuery(e.target.value)} placeholder="Search commitments, customers, owners..." /></div>
      <select value={status} onChange={e => setStatus(e.target.value)}><option>All statuses</option>{statusOptions.map(x => <option key={x}>{x}</option>)}</select>
      <select value={risk} onChange={e => setRisk(e.target.value)}><option>All risks</option>{Object.keys(RISK_TO_API).map(x => <option key={x}>{x}</option>)}</select><button className="secondary-button" onClick={() => { setQuery(''); setStatus('All statuses'); setRisk('All risks'); }}>Reset</button></div>
      <div className="table-meta"><span>{items.length} commitments</span><span>Forge storage · Sorted by creation date</span></div>
      <div className="table-wrap"><table><thead><tr><th>COMMITMENT</th><th>CUSTOMER / DEAL</th><th>OWNER</th><th>DUE DATE</th><th>STATUS</th><th>RISK</th><th>ACTIONS</th></tr></thead><tbody>{items.map(x => <tr key={x.id}><td><div className="commitment-cell"><strong>{x.title}</strong><span>{displayId(x.id)} · {x.category}{x.jira?.issueKey ? ` · Jira ${x.jira.issueKey}` : ''}</span></div></td><td><div className="customer-cell"><strong>{x.customer}</strong><span>{x.deal || '—'}</span></div></td><td>{x.owner}</td><td>{x.due ? new Date(`${x.due}T00:00:00`).toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' }) : '—'}</td><td><Status value={x.status} /></td><td><Risk value={x.risk} /></td><td><div className="row-actions"><button className="table-action" onClick={() => onView(x)}>View</button><button className="table-action" onClick={() => onEdit(x)}>Edit</button><button className="table-action danger-link" onClick={() => onDelete(x)} disabled={deletingId === x.id}>{deletingId === x.id ? 'Deleting…' : 'Delete'}</button></div></td></tr>)}</tbody></table>{items.length === 0 && <div className="empty-state">{query || status !== 'All statuses' || risk !== 'All risks' ? 'No commitments match these filters.' : 'No commitments have been created yet. Select “New commitment” to add one.'}</div>}</div>
      <div className="table-footer">Showing {items.length} stored records <span>Records are retrieved from Forge Custom Entity Store.</span></div>
    </div>
  </>;
}

function Approvals({ items, onView, onDecision }) {
  const pending = items.filter(x => ['Needs approval', 'In review'].includes(x.status));
  return <><Heading eyebrow="GOVERNANCE" title="Approval Queue" description="Review proposed customer commitments before they become delivery obligations. Approval decisions are restricted to Jira site administrators." /><div className="panel queue-panel"><div className="panel-header"><div><h2>Pending reviews</h2><p>{pending.length} commitments need a decision</p></div><span className="status-pill purple">Human review required</span></div>{pending.map(x => <div className="queue-item" key={x.id}><div className="queue-copy"><strong>{x.title}</strong><span>{x.customer} · {displayId(x.id)} · Owner: {x.owner}</span><div className="queue-tags"><Risk value={x.risk} /><span>Due {x.due || 'not set'}</span></div></div><div className="queue-actions"><button className="secondary-button" onClick={() => onView(x)}>View details</button><button className="primary-button" onClick={() => onDecision(x, 'approve')}>Approve</button><button className="danger-button" onClick={() => onDecision(x, 'reject')}>Reject</button></div></div>)}{pending.length === 0 && <div className="empty-state">No commitments are awaiting review.</div>}</div></>;
}


function Risks({ items, onReassess, reassessingId }) {
  const atRisk = items.filter(
    item => item.riskAssessment &&
      item.riskAssessment.score >= 25
  );

  const high = items.filter(
    item => item.riskAssessment &&
      item.riskAssessment.score >= 50
  );

  const assessed = items.filter(item => item.riskAssessment);

  return (
    <>
      <Heading
        eyebrow="GOVERNANCE"
        title="Risk Monitor"
        description="Explainable commitment risk assessments generated by the DealBridge risk engine."
      />

      <div className="risk-summary">
        <div className="panel risk-summary-card">
          <span className="eyebrow">ASSESSED COMMITMENTS</span>
          <strong>{assessed.length}</strong>
          <span>Commitments evaluated by the engine</span>
        </div>

        <div className="panel risk-summary-card">
          <span className="eyebrow">MEDIUM OR ABOVE</span>
          <strong>{atRisk.length}</strong>
          <span>Require attention or monitoring</span>
        </div>

        <div className="panel risk-summary-card">
          <span className="eyebrow">HIGH PRIORITY</span>
          <strong className="red-text">{high.length}</strong>
          <span>High and critical risk assessments</span>
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <div>
            <h2>Risk register</h2>
            <p>
              Rule-based scores with evidence and explanations.
              These are advisory, not approval decisions.
            </p>
          </div>
        </div>

        {atRisk.map(item => {
          const assessment = item.riskAssessment;

          return (
            <div className="risk-row" key={item.id}>
              <Risk value={item.risk} />

              <div style={{ flex: 1 }}>
                <strong>{item.title}</strong>
                <span>
                  {item.customer} · {displayId(item.id)}
                </span>

                <div style={{ marginTop: 8 }}>
                  <strong>
                    Score: {assessment.score}/100
                  </strong>
                  <p>{assessment.summary}</p>
                </div>

                {item.jira?.issueKey && (
                  <div className="risk-jira-evidence">
                    <div className="risk-jira-head"><strong>Jira {item.jira.issueKey}</strong><span className={`status-pill ${item.jira.blocked ? 'red' : 'blue'}`}>{item.jira.blocked ? 'Blocked signal' : 'No blocking signal'}</span></div>
                    <p>{item.jira.summary || 'Summary not returned'}</p>
                    <div className="risk-jira-facts">
                      <span>Status: {item.jira.status || 'Not returned'}</span>
                      <span>Assignee: {item.jira.assignee || 'Unassigned / not returned'}</span>
                      <span>Priority: {item.jira.priority || 'Not returned'}</span>
                      <span>Jira due: {item.jira.dueDate || 'Not returned'}</span>
                      <span>Last sync: {formatJiraTimestamp(item.evidenceLastChecked)}</span>
                    </div>
                  </div>
                )}

                {assessment.factors.map(factor => (
                  <div
                    key={factor.id}
                    style={{
                      marginTop: 12,
                      padding: 12,
                      background: 'rgba(128,128,128,0.08)',
                      borderRadius: 8,
                    }}
                  >
                    <strong>
                      {factor.title} (+{factor.points})
                    </strong>

                    <p>{factor.evidence}</p>
                    <p>{factor.explanation}</p>

                    <small>
                      Basis: {factor.basis}
                    </small>
                  </div>
                ))}

                {assessment.missingData.length > 0 && (
                  <div style={{ marginTop: 12 }}>
                    <strong>Missing information</strong>
                    <ul>
                      {assessment.missingData.map((entry, index) => (
                        <li key={index}>{entry}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <small>
                  Engine v{assessment.engineVersion} ·
                  Assessed {assessment.assessedOn} ·
                  {item.riskAssessmentHistory.length} stored assessments
                </small>
              </div>

              <div>
                <button
                  className="secondary-button"
                  onClick={() => onReassess(item)}
                  disabled={reassessingId === item.id}
                >
                  {reassessingId === item.id
                    ? 'Assessing…'
                    : 'Reassess'}
                </button>
              </div>
            </div>
          );
        })}

        {atRisk.length === 0 && (
          <div className="empty-state">
            No medium-or-higher risk assessments.
            Create or reassess commitments to populate this register.
          </div>
        )}
      </div>

      <div className="panel" style={{ marginTop: 20 }}>
        <div className="panel-header">
          <div>
            <h2>Assessment coverage</h2>
            <p>
              Commitments that have not yet received an assessment.
            </p>
          </div>
        </div>

        {items
          .filter(item => !item.riskAssessment)
          .map(item => (
            <div className="risk-row" key={item.id}>
              <div>
                <strong>{item.title}</strong>
                <span>{item.customer} · {displayId(item.id)}</span>
              </div>

              <button
                className="secondary-button"
                onClick={() => onReassess(item)}
                disabled={reassessingId === item.id}
              >
                {reassessingId === item.id
                  ? 'Assessing…'
                  : 'Assess now'}
              </button>
            </div>
          ))}

        {items.every(item => item.riskAssessment) && (
          <div className="empty-state">
            All stored commitments have an assessment.
          </div>
        )}
      </div>
    </>
  );
}

// PHASE 4 / P4.0: READ-ONLY TRAINING DATA EXPORT PAGE.
//
// This page only reports historical-closure counts and downloads the anonymised
// JSONL. No model is trained, no probability is shown and nothing is written to
// Forge storage. Server-side authorization is the real access control.
function TrainingExportPage({ state, onRun, onDownload }) {
  const report = state.report;
  const running = state.status === 'running';

  return <>
    <Heading
      eyebrow="PREDICTIVE DELAY MODELLING · P4.0"
      title="Training data export"
      description="Read-only, manager-only export of closed commitments for offline model training. Nothing is trained or written here."
    />
    <div className="notice-banner"><div className="notice-icon">⇩</div><div><strong>No model is trained by this page</strong><span>It only counts and exports historical closures so the product owner can decide whether the dataset is sufficient.</span></div></div>
    <div className="dashboard-grid">
      <section className="panel">
        <div className="panel-header"><div><h2>Run the readiness scan</h2><p>Reads every commitment and its authoritative closure audit event. Jira site administrators only.</p></div></div>
        <div className="backfill-controls">
          <button className="primary-button" onClick={onRun} disabled={running}>{running ? 'Scanning…' : 'Scan training dataset'}</button>
          <button className="secondary-button" onClick={onDownload} disabled={running || !state.rows.length}>Download JSONL</button>
        </div>
        {state.progress && <p className="table-meta">{state.progress}</p>}
        {state.error && <div className="form-error" role="alert">{state.error}</div>}
      </section>
      <section className="panel">
        <div className="panel-header"><div><h2>Approved label policy</h2><p>Fixed before any model exists.</p></div></div>
        <div className="detail-grid">
          <Detail label="Target" value="Late delivery (binary)" />
          <Detail label="Positive label" value="delayDurationDays > 0" />
          <Detail label="Included outcomes" value="Fulfilled, delayed" />
          <Detail label="Excluded outcomes" value="Cancelled, partially fulfilled" />
          <Detail label="Feature timing" value="Creation-time fields only" />
          <Detail label="Identity" value="Salted hash; no customer or owner names" />
        </div>
      </section>
    </div>
    {report && <section className="panel">
      <div className="panel-header"><div><h2>Dataset readiness report</h2><p>{report.generatedAt}{report.complete ? '' : ' · partial scan'}</p></div></div>
      <div className="detail-grid">
        <Detail label="Total commitments scanned" value={report.totalCommitmentsScanned ?? 0} />
        <Detail label="Closed commitments" value={report.totalClosedCommitments ?? 0} />
        <Detail label="Complete closures" value={report.completeClosures ?? 0} />
        <Detail label="Usable for the binary label" value={report.eligibleForBinaryClassification ?? 0} />
        <Detail label="Labelled late" value={report.labelledLate ?? 0} />
        <Detail label="Labelled on time" value={report.labelledOnTime ?? 0} />
        <Detail label="Late-delivery prevalence" value={report.lateDeliveryPrevalence == null ? 'Not computable (no usable rows)' : `${(report.lateDeliveryPrevalence * 100).toFixed(1)}%`} />
        <Detail label="Cancelled excluded" value={report.cancelledExcluded ?? 0} />
        <Detail label="Partially fulfilled excluded" value={report.partiallyFulfilledExcluded ?? 0} />
        <Detail label="Excluded: incomplete or invalid closure" value={report.excludedIncompleteOrInvalid ?? 0} />
        <Detail label="Missing promised due date" value={report.missingPromisedDueDate ?? 0} />
        <Detail label="Invalid/missing actual completion" value={report.invalidOrMissingActualCompletionDate ?? 0} />
        <Detail label="Inconsistent delay duration" value={report.inconsistentDelayDuration ?? 0} />
        <Detail label="Missing creation date" value={report.missingCreationDate ?? 0} />
        <Detail label="Final status without audit event" value={report.finalStatusWithoutAuditEvent ?? 0} />
        <Detail label="Still open (scanned)" value={report.unclosedRecordsScanned ?? 0} />
        <Detail label="Dataset version" value={report.datasetVersion || '—'} />
        <Detail label="Rows exported" value={report.exportedRecordCount ?? 0} />
      </div>
      <div className="bottom-note"><span className="note-check">i</span><span><strong>Limitations</strong> Advisory thresholds only: no model has been trained and no performance metric is implied. Edits made after creation are not versioned, so features reflect the stored record, and permanently deleted commitments are absent.</span></div>
    </section>}
  </>;
}

function IntegrationPage({ page }) {
  const config = {
    connections: ['Jira Connections', 'Connect customer commitments to the Jira work responsible for delivering them.', 'J', 'Connect Jira'],
    evidence: ['Confluence Evidence', 'Attach decision records, technical notes and acceptance evidence to each commitment.', 'C', 'Connect Confluence'],
    settings: ['Workspace Settings', 'Manage workspace preferences, roles and governance rules.', '⚙', 'Workspace configuration'],
  }[page];
  return <><Heading eyebrow="WORKSPACE CONFIGURATION" title={config[0]} description={config[1]} /><div className="panel integration-card"><div className="integration-symbol">{config[2]}</div><div><h2>{config[3]}</h2><p>This area is part of the application shell. The Forge integration and configuration flow will be implemented in a later milestone.</p><span className="status-pill gray">Not configured</span></div><button className="secondary-button" onClick={() => window.alert('Configuration flow is planned for a later milestone.')}>Configure</button></div></>;
}


function ExtractionPage({
  sourceText,
  setSourceText,
  extraction,
  setExtraction,
  extracting,
  error,
  onExtract,
  onCreate,
}) {
  const [draft, setDraft] = useState(null);
  const [saving, setSaving] = useState(false);
  const [localError, setLocalError] = useState('');

  useEffect(() => {
    if (extraction) {
      setDraft({
        ...extraction,
        additionalObligations: extraction.additionalObligations || [],
        missingInformation: extraction.missingInformation || [],
        evidence: extraction.evidence || {},
      });
      setLocalError('');
    } else {
      setDraft(null);
    }
  }, [extraction]);

  function updateField(field, value) {
    setDraft(current => ({ ...current, [field]: value }));
  }

  async function handleCreate() {
    if (
      !draft.title.trim() ||
      !draft.customer.trim() ||
      !draft.owner.trim() ||
      !draft.dueDate
    ) {
      setLocalError(
        'Complete the title, customer, owner and due date before saving.'
      );
      return;
    }

    setSaving(true);
    setLocalError('');

    try {
      await onCreate(draft);
    } finally {
      setSaving(false);
    }
  }

  return (
    <>
      <Heading
        eyebrow="AI-ASSISTED COMMITMENT CAPTURE"
        title="Extract from Text"
        description="Turn customer emails, proposals and meeting notes into structured commitment drafts."
      />

      <div className="panel" style={{ marginBottom: 20 }}>
        <div className="panel-header">
          <div>
            <h2>Source material</h2>
            <p>Paste the text containing the customer's promises.</p>
          </div>
        </div>

        <textarea
          value={sourceText}
          onChange={event => setSourceText(event.target.value)}
          placeholder="Paste an email, proposal or meeting notes here..."
          rows={9}
          maxLength={12000}
          style={{
            width: '100%',
            padding: 14,
            borderRadius: 8,
            border: '1px solid var(--border-color, #ccc)',
            resize: 'vertical',
            font: 'inherit',
          }}
        />

        <div className="modal-actions">
          <span className="muted">
            {sourceText.length}/12,000 characters
          </span>
          <button
            className="primary-button"
            onClick={onExtract}
            disabled={extracting || !sourceText.trim()}
          >
            {extracting ? 'Extracting...' : 'Extract with AI'}
          </button>
        </div>

        {error && (
          <div className="form-error" role="alert">
            {error}
          </div>
        )}
      </div>

      {draft && (
        <div className="panel">
          <div className="panel-header">
            <div>
              <h2>Review extracted commitment</h2>
              <p>
                AI-generated draft. Verify every field before creating
                the official record.
              </p>
            </div>
            <span className="status-pill purple">
              Human review required
            </span>
          </div>

          <div className="form-grid">
            <label className="form-field form-span-2">
              Commitment title *
              <input
                value={draft.title}
                onChange={e => updateField('title', e.target.value)}
                maxLength={150}
              />
            </label>

            <label className="form-field">
              Customer *
              <input
                value={draft.customer}
                onChange={e => updateField('customer', e.target.value)}
                maxLength={150}
              />
            </label>

            <label className="form-field">
              Deal / opportunity
              <input
                value={draft.dealName}
                onChange={e => updateField('dealName', e.target.value)}
                maxLength={150}
              />
            </label>

            <label className="form-field">
              Category
              <select
                value={draft.category}
                onChange={e => updateField('category', e.target.value)}
              >
                {[
                  'feature',
                  'integration',
                  'customization',
                  'delivery',
                  'migration',
                  'support',
                  'training',
                  'other',
                ].map(category => (
                  <option key={category} value={category}>
                    {category.charAt(0).toUpperCase() + category.slice(1)}
                  </option>
                ))}
              </select>
            </label>

            <label className="form-field">
              Owner *
              <input
                value={draft.owner}
                onChange={e => updateField('owner', e.target.value)}
                placeholder="Enter responsible person"
                maxLength={150}
              />
            </label>

            <label className="form-field">
              Due date *
              <input
                type="date"
                value={draft.dueDate}
                onChange={e => updateField('dueDate', e.target.value)}
              />
            </label>

            <label className="form-field form-span-2">
              Description
              <textarea
                rows={3}
                value={draft.description}
                onChange={e => updateField('description', e.target.value)}
              />
            </label>

            <label className="form-field form-span-2">
              Acceptance criteria
              <textarea
                rows={3}
                value={draft.acceptanceCriteria}
                onChange={e =>
                  updateField('acceptanceCriteria', e.target.value)
                }
                placeholder="Requirements that define successful delivery"
              />
            </label>

            <label className="form-field form-span-2">
              Additional obligations
              <textarea
                rows={3}
                value={draft.additionalObligations.join('\n')}
                onChange={e =>
                  updateField(
                    'additionalObligations',
                    e.target.value.split('\n').filter(Boolean)
                  )
                }
                placeholder="One obligation per line"
              />
            </label>
          </div>

          <div className="panel" style={{ marginTop: 20 }}>
            <h3>Extraction quality and evidence</h3>
            <p>
              Confidence: {Math.round((draft.confidence || 0) * 100)}%
            </p>

            {draft.missingInformation.length > 0 && (
              <>
                <strong>Missing or ambiguous information</strong>
                <ul>
                  {draft.missingInformation.map((item, index) => (
                    <li key={index}>{item}</li>
                  ))}
                </ul>
              </>
            )}

            <strong>Source evidence</strong>
            {Object.entries(draft.evidence || {}).map(([field, value]) =>
              value ? (
                <p key={field}>
                  <strong>{field}:</strong> {value}
                </p>
              ) : null
            )}
          </div>

          {localError && (
            <div className="form-error" role="alert">
              {localError}
            </div>
          )}

          <div className="modal-actions">
            <button
            className="secondary-button"
            onClick={() => {
              setDraft(null);
              setExtraction(null);
            }}
            disabled={saving}
          >
            Discard draft 
          </button>

            <button
              className="primary-button"
              onClick={handleCreate}
              disabled={saving}
            >
              {saving ? 'Creating...' : 'Confirm and Create Commitment'}
            </button>
          </div>
        </div>
      )}
    </>
  );
}
