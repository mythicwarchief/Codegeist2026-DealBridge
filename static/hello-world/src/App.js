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
  Renegotiated: 'renegotiated',
  Cancelled: 'cancelled',
};

const API_TO_STATUS = Object.fromEntries(
  Object.entries(STATUS_TO_API).map(([label, value]) => [value, label])
);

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

function fromApi(record) {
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
    jira: record.jiraIssueKey || 'Not linked',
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

const navigation = [
  { id: 'overview', label: 'Overview', group: 'WORKSPACE', icon: '▦' },
  { id: 'ledger', label: 'Commitment Ledger', group: 'WORKSPACE', icon: '▤' },
  { id: 'approvals', label: 'Approval Queue', group: 'GOVERNANCE', icon: '✓' },
  { id: 'risks', label: 'Risk Monitor', group: 'GOVERNANCE', icon: '◈' },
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
      item.jira || '',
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
          {page === 'approvals' && <Approvals items={commitments} onView={item => { setSelected(item); setModal('view'); }} />}
          {page === 'risks' && (
            <Risks
              items={commitments}
              onReassess={reassessCommitment}
              reassessingId={reassessingId}
            />
          )}
          {['connections', 'evidence', 'settings'].includes(page) && <IntegrationPage page={page} />}
        </>}
      </div>
    </main>

    {modal && <div className="modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget && !saving) setModal(null); }}>
      <section className="commitment-modal" role="dialog" aria-modal="true" aria-labelledby="commitment-modal-title">
        <div className="modal-heading">
          <div><div className="eyebrow">COMMITMENT MANAGEMENT</div><h2 id="commitment-modal-title">{modal === 'create' ? 'New commitment' : modal === 'edit' ? 'Edit commitment' : 'Commitment details'}</h2><p>{modal === 'view' ? `Record ${displayId(selected?.id)}` : 'Capture the customer promise and assign clear ownership.'}</p></div>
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
            <Detail label="Jira issue" value={selected.jira || 'Not linked'} />
            <Detail label="Record ID" value={displayId(selected.id)} />
          </div>
          <div className="detail-description"><strong>Description</strong><p>{selected.description || 'No description provided.'}</p></div>
          <div className="modal-actions"><button className="secondary-button" onClick={() => openEdit(selected)}>Edit commitment</button><button className="danger-button" onClick={() => deleteCommitment(selected)}>Delete</button></div>
        </div> : <form onSubmit={saveCommitment}>
          <div className="form-grid">
            <label className="form-field form-span-2">Commitment title *<input autoFocus value={form.title} onChange={e => setForm({ ...form, title: e.target.value })} placeholder="e.g. Deliver SSO integration" maxLength={150} /></label>
            <label className="form-field">Customer *<input value={form.customer} onChange={e => setForm({ ...form, customer: e.target.value })} placeholder="Customer or account name" maxLength={150} /></label>
            <label className="form-field">Deal / opportunity<input value={form.deal} onChange={e => setForm({ ...form, deal: e.target.value })} placeholder="Related deal" maxLength={150} /></label>
            <label className="form-field">Category<select value={form.category} onChange={e => setForm({ ...form, category: e.target.value })}>{['Feature', 'Integration', 'Customization', 'Delivery', 'Migration', 'Support', 'Training', 'Other'].map(x => <option key={x}>{x}</option>)}</select></label>
            <div className="form-field"><label htmlFor="commitment-owner">Owner *</label><input id="commitment-owner" value={form.owner} onChange={e => setForm({ ...form, owner: e.target.value })} placeholder="Responsible person" maxLength={150} /></div>
            <label className="form-field">Due date *<input type="date" value={form.due} onChange={e => setForm({ ...form, due: e.target.value })} /></label>
            {modal === 'edit' && <label className="form-field">Lifecycle status<select value={form.status} onChange={e => setForm({ ...form, status: e.target.value })}>{Object.keys(STATUS_TO_API).map(x => <option key={x}>{x}</option>)}</select></label>}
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
  const active = commitments.filter(x => !['Fulfilled', 'Cancelled'].includes(x.status));
  const awaiting = commitments.filter(x => ['Needs approval', 'In review'].includes(x.status));
  const highRisk = commitments.filter(x => ['High', 'Critical'].includes(x.risk));
  const linked = commitments.filter(x => x.jira && x.jira !== 'Not linked');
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

function Ledger({ items, query, setQuery, status, setStatus, risk, setRisk, onCreate, onView, onEdit, onDelete, deletingId }) {
  const statusOptions = Object.keys(STATUS_TO_API);
  return <>
    <Heading eyebrow="COMMITMENT MANAGEMENT" title="Commitment Ledger" description="A single record of what your team has promised customers, who owns it and how delivery is progressing." action={<button className="primary-button" onClick={onCreate}>＋ New commitment</button>} />
    <div className="panel ledger-panel"><div className="ledger-toolbar"><div className="search-box"><span>⌕</span><input value={query} onChange={e => setQuery(e.target.value)} placeholder="Search commitments, customers, owners..." /></div>
      <select value={status} onChange={e => setStatus(e.target.value)}><option>All statuses</option>{statusOptions.map(x => <option key={x}>{x}</option>)}</select>
      <select value={risk} onChange={e => setRisk(e.target.value)}><option>All risks</option>{Object.keys(RISK_TO_API).map(x => <option key={x}>{x}</option>)}</select><button className="secondary-button" onClick={() => { setQuery(''); setStatus('All statuses'); setRisk('All risks'); }}>Reset</button></div>
      <div className="table-meta"><span>{items.length} commitments</span><span>Forge storage · Sorted by creation date</span></div>
      <div className="table-wrap"><table><thead><tr><th>COMMITMENT</th><th>CUSTOMER / DEAL</th><th>OWNER</th><th>DUE DATE</th><th>STATUS</th><th>RISK</th><th>ACTIONS</th></tr></thead><tbody>{items.map(x => <tr key={x.id}><td><div className="commitment-cell"><strong>{x.title}</strong><span>{displayId(x.id)} · {x.category}</span></div></td><td><div className="customer-cell"><strong>{x.customer}</strong><span>{x.deal || '—'}</span></div></td><td>{x.owner}</td><td>{x.due ? new Date(`${x.due}T00:00:00`).toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' }) : '—'}</td><td><Status value={x.status} /></td><td><Risk value={x.risk} /></td><td><div className="row-actions"><button className="table-action" onClick={() => onView(x)}>View</button><button className="table-action" onClick={() => onEdit(x)}>Edit</button><button className="table-action danger-link" onClick={() => onDelete(x)} disabled={deletingId === x.id}>{deletingId === x.id ? 'Deleting…' : 'Delete'}</button></div></td></tr>)}</tbody></table>{items.length === 0 && <div className="empty-state">{query || status !== 'All statuses' || risk !== 'All risks' ? 'No commitments match these filters.' : 'No commitments have been created yet. Select “New commitment” to add one.'}</div>}</div>
      <div className="table-footer">Showing {items.length} stored records <span>Records are retrieved from Forge Custom Entity Store.</span></div>
    </div>
  </>;
}

function Approvals({ items, onView }) {
  const pending = items.filter(x => ['Needs approval', 'In review'].includes(x.status));
  return <><Heading eyebrow="GOVERNANCE" title="Approval Queue" description="Review proposed customer commitments before they become delivery obligations." /><div className="panel queue-panel"><div className="panel-header"><div><h2>Pending reviews</h2><p>{pending.length} commitments need a decision</p></div><span className="status-pill purple">Human review required</span></div>{pending.map(x => <div className="queue-item" key={x.id}><div className="queue-copy"><strong>{x.title}</strong><span>{x.customer} · {displayId(x.id)} · Owner: {x.owner}</span><div className="queue-tags"><Risk value={x.risk} /><span>Due {x.due || 'not set'}</span></div></div><div className="queue-actions"><button className="secondary-button" onClick={() => onView(x)}>View details</button></div></div>)}{pending.length === 0 && <div className="empty-state">No commitments are awaiting review.</div>}</div></>;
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

function IntegrationPage({ page }) {
  const config = {
    connections: ['Jira Connections', 'Connect customer commitments to the Jira work responsible for delivering them.', 'J', 'Connect Jira'],
    evidence: ['Confluence Evidence', 'Attach decision records, technical notes and acceptance evidence to each commitment.', 'C', 'Connect Confluence'],
    settings: ['Workspace Settings', 'Manage workspace preferences, roles and governance rules.', '⚙', 'Workspace configuration'],
  }[page];
  return <><Heading eyebrow="WORKSPACE CONFIGURATION" title={config[0]} description={config[1]} /><div className="panel integration-card"><div className="integration-symbol">{config[2]}</div><div><h2>{config[3]}</h2><p>This area is part of the application shell. The Forge integration and configuration flow will be implemented in a later milestone.</p><span className="status-pill gray">Not configured</span></div><button className="secondary-button" onClick={() => window.alert('Configuration flow is planned for a later milestone.')}>Configure</button></div></>;
}
