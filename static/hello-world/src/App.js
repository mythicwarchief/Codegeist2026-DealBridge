import React, { useMemo, useState } from 'react';
import './App.css';

const initialCommitments = [
  { id: 'DB-1042', customer: 'Northstar Health', deal: 'Enterprise rollout', title: 'Deliver SSO integration', description: 'Implement single sign-on for the enterprise rollout.', category: 'Integration', owner: 'Maya Chen', due: '2026-12-08', status: 'Needs approval', risk: 'High', jira: 'DB-218' },
  { id: 'DB-1041', customer: 'Vertex Systems', deal: 'Platform expansion', title: 'Migrate 12 months of historical data', description: 'Migrate historical customer data into the new platform.', category: 'Migration', owner: 'Arjun Rao', due: '2026-12-12', status: 'At risk', risk: 'High', jira: 'DB-214' },
  { id: 'DB-1039', customer: 'BluePeak Finance', deal: 'New logo', title: 'Provide audit export capability', description: 'Provide export functionality for audit records.', category: 'Feature', owner: 'Leah Brooks', due: '2026-12-18', status: 'In review', risk: 'Medium', jira: 'DB-207' },
  { id: 'DB-1037', customer: 'Aster Retail', deal: 'Renewal', title: 'Run administrator training', description: 'Deliver administrator onboarding and training.', category: 'Training', owner: 'Nikhil Das', due: '2026-12-04', status: 'Approved', risk: 'Low', jira: 'DB-201' },
  { id: 'DB-1034', customer: 'Cobalt Logistics', deal: 'Custom deployment', title: 'Deploy to customer-managed cloud', description: 'Deploy the solution into the customer-managed environment.', category: 'Deployment', owner: 'Maya Chen', due: '2026-12-22', status: 'Blocked', risk: 'High', jira: 'DB-196' },
  { id: 'DB-1031', customer: 'Northstar Health', deal: 'Enterprise rollout', title: 'Configure 3 custom approval workflows', description: 'Configure three approval workflows for the customer.', category: 'Customization', owner: 'Arjun Rao', due: '2027-01-05', status: 'Approved', risk: 'Low', jira: 'DB-188' },
];

const navigation = [
  { id: 'overview', label: 'Overview', group: 'WORKSPACE', icon: '▦' },
  { id: 'ledger', label: 'Commitment Ledger', group: 'WORKSPACE', icon: '▤' },
  { id: 'approvals', label: 'Approval Queue', group: 'GOVERNANCE', icon: '✓', count: 2 },
  { id: 'risks', label: 'Risk Monitor', group: 'GOVERNANCE', icon: '◈' },
  { id: 'connections', label: 'Jira Connections', group: 'INTEGRATIONS', icon: '↗' },
  { id: 'evidence', label: 'Confluence Evidence', group: 'INTEGRATIONS', icon: '▧' },
];

const emptyForm = {
  title: '', customer: '', deal: '', category: 'Feature', owner: '',
  due: '', description: '', status: 'Needs approval', risk: 'Unassessed',
};

export default function App() {
  const [page, setPage] = useState('overview');
  const [commitments, setCommitments] = useState(initialCommitments);
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('All statuses');
  const [risk, setRisk] = useState('All risks');
  const [modal, setModal] = useState(null);
  const [selected, setSelected] = useState(null);
  const [form, setForm] = useState(emptyForm);
  const [formError, setFormError] = useState('');

  const title = navigation.find(x => x.id === page)?.label || 'Settings';
  const filtered = useMemo(() => commitments.filter(x => {
    const q = query.toLowerCase();
    return [x.id, x.customer, x.title, x.owner, x.jira || ''].some(v => v.toLowerCase().includes(q))
      && (status === 'All statuses' || x.status === status)
      && (risk === 'All risks' || x.risk === risk);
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
      title: item.title, customer: item.customer, deal: item.deal || '',
      category: item.category, owner: item.owner, due: item.due || '',
      description: item.description || '', status: item.status, risk: item.risk,
    });
    setFormError('');
    setModal('edit');
  }

  function saveCommitment(event) {
    event.preventDefault();
    if (!form.title.trim() || !form.customer.trim() || !form.owner.trim() || !form.due) {
      setFormError('Please complete the title, customer, owner and due date.');
      return;
    }

    if (modal === 'create') {
      const nextNumber = Math.max(1042, ...commitments.map(x => Number(String(x.id).replace('DB-', '')) || 0)) + 1;
      const newItem = {
        ...form,
        id: `DB-${nextNumber}`,
        deal: form.deal.trim(),
        title: form.title.trim(),
        customer: form.customer.trim(),
        owner: form.owner.trim(),
        description: form.description.trim(),
        jira: 'Not linked',
      };
      setCommitments(current => [newItem, ...current]);
    } else if (modal === 'edit' && selected) {
      setCommitments(current => current.map(item => item.id === selected.id
        ? { ...item, ...form, title: form.title.trim(), customer: form.customer.trim(), owner: form.owner.trim(), deal: form.deal.trim(), description: form.description.trim() }
        : item));
    }
    setModal(null);
    setSelected(null);
  }

  function deleteCommitment(item) {
    const confirmed = window.confirm(`Delete ${item.id} – ${item.title}? This cannot be undone.`);
    if (!confirmed) return;
    setCommitments(current => current.filter(x => x.id !== item.id));
    if (selected?.id === item.id) {
      setSelected(null);
      setModal(null);
    }
  }

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand-lockup"><div className="brand-mark">D</div><div><div className="brand-name">DealBridge</div><div className="brand-caption">COMMITMENT GOVERNANCE</div></div></div>
      <div className="workspace-switcher"><div className="workspace-avatar">AC</div><div className="workspace-copy"><strong>Acme Corporation</strong><span>Workspace</span></div><span className="chevron">⌄</span></div>
      {['WORKSPACE', 'GOVERNANCE', 'INTEGRATIONS'].map(group => <div className="nav-group" key={group}><div className="nav-heading">{group}</div>
        {navigation.filter(x => x.group === group).map(item => <button key={item.id} className={`nav-item ${page === item.id ? 'active' : ''}`} onClick={() => setPage(item.id)}><span className="nav-icon">{item.icon}</span><span>{item.label}</span>{item.count && <span className="nav-count">{item.count}</span>}</button>)}
      </div>)}
      <div className="sidebar-bottom"><button className={`nav-item ${page === 'settings' ? 'active' : ''}`} onClick={() => setPage('settings')}><span className="nav-icon">⚙</span><span>Settings</span></button>
        <div className="profile-row"><div className="profile-avatar">VN</div><div className="profile-copy"><strong>Vaishnav Nair</strong><span>Product admin</span></div><span className="more">•••</span></div>
      </div>
    </aside>
    <main className="main-area">
      <header className="topbar"><div className="breadcrumbs">DealBridge <span>/</span> {title}</div><div className="topbar-actions"><span className="environment-pill"><i /> Local preview · sample data</span><button className="icon-button" aria-label="Notifications">♧</button><div className="top-avatar">VN</div></div></header>
      <div className="page-content">
        {page === 'overview' && <Overview commitments={commitments} onLedger={() => setPage('ledger')} onCreate={openCreate} onApprovals={() => setPage('approvals')} />}
        {page === 'ledger' && <Ledger items={filtered} query={query} setQuery={setQuery} status={status} setStatus={setStatus} risk={risk} setRisk={setRisk} onCreate={openCreate} onView={item => { setSelected(item); setModal('view'); }} onEdit={openEdit} onDelete={deleteCommitment} />}
        {page === 'approvals' && <Approvals items={commitments} onView={item => { setSelected(item); setModal('view'); }} />}
        {page === 'risks' && <Risks items={commitments} />}
        {['connections', 'evidence', 'settings'].includes(page) && <IntegrationPage page={page} />}
      </div>
    </main>

    {modal && <div className="modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) setModal(null); }}>
      <section className="commitment-modal" role="dialog" aria-modal="true" aria-labelledby="commitment-modal-title">
        <div className="modal-heading">
          <div><div className="eyebrow">COMMITMENT MANAGEMENT</div><h2 id="commitment-modal-title">{modal === 'create' ? 'New commitment' : modal === 'edit' ? 'Edit commitment' : 'Commitment details'}</h2><p>{modal === 'view' ? `Record ${selected?.id}` : 'Capture the customer promise and assign clear ownership.'}</p></div>
          <button className="modal-close" onClick={() => setModal(null)} aria-label="Close">×</button>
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
            <Detail label="Record ID" value={selected.id} />
          </div>
          <div className="detail-description"><strong>Description</strong><p>{selected.description || 'No description provided.'}</p></div>
          <div className="modal-actions"><button className="secondary-button" onClick={() => openEdit(selected)}>Edit commitment</button><button className="danger-button" onClick={() => deleteCommitment(selected)}>Delete</button></div>
        </div> : <form onSubmit={saveCommitment}>
          <div className="form-grid">
            <label className="form-field form-span-2">Commitment title *<input autoFocus value={form.title} onChange={e => setForm({ ...form, title: e.target.value })} placeholder="e.g. Deliver SSO integration" maxLength={150} /></label>
            <label className="form-field">Customer *<input value={form.customer} onChange={e => setForm({ ...form, customer: e.target.value })} placeholder="Customer or account name" maxLength={150} /></label>
            <label className="form-field">Deal / opportunity<input value={form.deal} onChange={e => setForm({ ...form, deal: e.target.value })} placeholder="Related deal" maxLength={150} /></label>
            <label className="form-field">Category<select value={form.category} onChange={e => setForm({ ...form, category: e.target.value })}>{['Feature', 'Integration', 'Customization', 'Delivery', 'Migration', 'Support', 'Training', 'Deployment', 'Other'].map(x => <option key={x}>{x}</option>)}</select></label>
            <div className="form-field"><label htmlFor="commitment-owner">Owner *</label><input id="commitment-owner" value={form.owner} onChange={e => setForm({ ...form, owner: e.target.value })} placeholder="Responsible person" maxLength={150} /></div>
            <label className="form-field">Due date *<input type="date" value={form.due} onChange={e => setForm({ ...form, due: e.target.value })} /></label>
            {modal === 'edit' && <label className="form-field">Status<select value={form.status} onChange={e => setForm({ ...form, status: e.target.value })}>{['Needs approval', 'In review', 'Approved', 'At risk', 'Blocked', 'Fulfilled', 'Renegotiated', 'Cancelled'].map(x => <option key={x}>{x}</option>)}</select></label>}
            {modal === 'edit' && <label className="form-field">Risk<select value={form.risk} onChange={e => setForm({ ...form, risk: e.target.value })}>{['Unassessed', 'Low', 'Medium', 'High'].map(x => <option key={x}>{x}</option>)}</select></label>}
            <label className="form-field form-span-2">Description<textarea value={form.description} onChange={e => setForm({ ...form, description: e.target.value })} placeholder="Describe exactly what was promised, including scope or acceptance criteria." rows="4" maxLength={2000} /></label>
          </div>
          {formError && <div className="form-error" role="alert">{formError}</div>}
          <div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setModal(null)}>Cancel</button><button type="submit" className="primary-button">{modal === 'create' ? 'Create commitment' : 'Save changes'}</button></div>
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
  const highRisk = commitments.filter(x => x.risk === 'High');
  const linked = commitments.filter(x => x.jira && x.jira !== 'Not linked');
  return <>
    <Heading eyebrow="COMMITMENT GOVERNANCE" title="Good morning, Vaishnav" description="Here’s the current health of customer commitments across your workspace." action={<button className="primary-button" onClick={onCreate}>＋ New commitment</button>} />
    <div className="notice-banner"><div className="notice-icon">i</div><div><strong>Local preview with sample data</strong><span>Changes made here stay in this browser session. Forge storage is not connected yet.</span></div><button onClick={onLedger}>Explore ledger →</button></div>
    <div className="section-row"><h2>Workspace overview</h2><span className="muted">Local session</span></div>
    <div className="metrics-grid"><Metric label="Active commitments" value={active.length} detail="Not yet fulfilled or cancelled" icon="▤" tone="blue" /><Metric label="Awaiting approval" value={awaiting.length} detail="Require reviewer attention" icon="◷" tone="amber" /><Metric label="High-risk commitments" value={highRisk.length} detail="Need mitigation or escalation" icon="⚑" tone="red" /><Metric label="Linked Jira issues" value={linked.length} detail="Delivery work connected" icon="↗" tone="green" /></div>
    <div className="dashboard-grid">
      <section className="panel"><div className="panel-header"><div><h2>Recent commitments</h2><p>Latest customer promises captured in DealBridge</p></div><button className="text-button" onClick={onLedger}>View ledger →</button></div>
        {commitments.slice(0, 4).map(x => <div className="compact-item" key={x.id}><div className="item-initial">{x.customer[0]}</div><div className="compact-main"><strong>{x.title}</strong><span>{x.customer} · {x.id}</span></div><Status value={x.status} /></div>)}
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

function Metric({ label, value, detail, icon, tone }) { return <div className="metric-card"><div className={`metric-icon ${tone}`}>{icon}</div><div className="metric-label">{label}</div><div className="metric-value">{value}</div><div className="metric-detail">{detail}</div></div>; }
function Status({ value }) { const c = { 'Needs approval': 'purple', 'At risk': 'red', 'In review': 'blue', 'Approved': 'green', 'Blocked': 'red', 'Fulfilled': 'green', 'Cancelled': 'gray', 'Renegotiated': 'blue' }; return <span className={`status-pill ${c[value] || 'gray'}`}>{value}</span>; }
function Risk({ value }) { return <span className={`risk-label ${(value || 'unassessed').toLowerCase()}`}><i />{value}</span>; }
function Detail({ label, value }) { return <div className="detail-item"><span>{label}</span><strong>{value}</strong></div>; }

function Ledger({ items, query, setQuery, status, setStatus, risk, setRisk, onCreate, onView, onEdit, onDelete }) {
  return <><Heading eyebrow="COMMITMENT MANAGEMENT" title="Commitment Ledger" description="A single record of what your team has promised customers, who owns it and how delivery is progressing." action={<button className="primary-button" onClick={onCreate}>＋ New commitment</button>} />
    <div className="panel ledger-panel"><div className="ledger-toolbar"><div className="search-box"><span>⌕</span><input value={query} onChange={e => setQuery(e.target.value)} placeholder="Search commitments, customers, owners..." /></div>
      <select value={status} onChange={e => setStatus(e.target.value)}><option>All statuses</option>{['Needs approval', 'At risk', 'In review', 'Approved', 'Blocked', 'Fulfilled', 'Renegotiated', 'Cancelled'].map(x => <option key={x}>{x}</option>)}</select>
      <select value={risk} onChange={e => setRisk(e.target.value)}><option>All risks</option>{['High', 'Medium', 'Low', 'Unassessed'].map(x => <option key={x}>{x}</option>)}</select><button className="secondary-button" onClick={() => { setQuery(''); setStatus('All statuses'); setRisk('All risks'); }}>Reset</button></div>
      <div className="table-meta"><span>{items.length} commitments</span><span>Local sample data · Sorted by due date</span></div>
      <div className="table-wrap"><table><thead><tr><th>COMMITMENT</th><th>CUSTOMER / DEAL</th><th>OWNER</th><th>DUE DATE</th><th>STATUS</th><th>RISK</th><th>ACTIONS</th></tr></thead><tbody>{items.map(x => <tr key={x.id}><td><div className="commitment-cell"><strong>{x.title}</strong><span>{x.id} · {x.category}</span></div></td><td><div className="customer-cell"><strong>{x.customer}</strong><span>{x.deal || '—'}</span></div></td><td>{x.owner}</td><td>{x.due ? new Date(x.due + 'T00:00:00').toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' }) : '—'}</td><td><Status value={x.status} /></td><td><Risk value={x.risk} /></td><td><div className="row-actions"><button className="table-action" onClick={() => onView(x)} title="View" aria-label={`View ${x.id}`}>View</button><button className="table-action" onClick={() => onEdit(x)} title="Edit" aria-label={`Edit ${x.id}`}>Edit</button><button className="table-action danger-link" onClick={() => onDelete(x)} title="Delete" aria-label={`Delete ${x.id}`}>Delete</button></div></td></tr>)}</tbody></table>{items.length === 0 && <div className="empty-state">No commitments match these filters.</div>}</div>
      <div className="table-footer">Showing {items.length} local records <span>Forge storage connection comes next.</span></div>
    </div>
  </>;
}

function Approvals({ items, onView }) {
  const pending = items.filter(x => ['Needs approval', 'In review'].includes(x.status));
  return <><Heading eyebrow="GOVERNANCE" title="Approval Queue" description="Review proposed customer commitments before they become delivery obligations." /><div className="panel queue-panel"><div className="panel-header"><div><h2>Pending reviews</h2><p>{pending.length} commitments need a decision</p></div><span className="status-pill purple">Human review required</span></div>{pending.map(x => <div className="queue-item" key={x.id}><div className="queue-copy"><strong>{x.title}</strong><span>{x.customer} · {x.id} · Owner: {x.owner}</span><div className="queue-tags"><Risk value={x.risk} /><span>Due {x.due}</span></div></div><div className="queue-actions"><button className="secondary-button" onClick={() => onView(x)}>View details</button></div></div>)}{pending.length === 0 && <div className="empty-state">No commitments are awaiting review.</div>}</div></>;
}

function Risks({ items }) {
  const atRisk = items.filter(x => x.risk === 'High' || x.risk === 'Medium');
  const high = items.filter(x => x.risk === 'High');
  return <><Heading eyebrow="GOVERNANCE" title="Risk Monitor" description="Surface delivery risks early, with a clear path from signal to accountable action." />
    <div className="risk-summary"><div className="panel risk-summary-card"><span className="eyebrow">OPEN RISK SIGNALS</span><strong>{atRisk.length}</strong><span>Sample commitments rated medium or high risk</span></div><div className="panel risk-summary-card"><span className="eyebrow">HIGH PRIORITY</span><strong className="red-text">{high.length}</strong><span>Require mitigation review</span></div></div>
    <div className="panel"><div className="panel-header"><div><h2>Risk register</h2><p>Illustrative risk classification, not an automated feasibility verdict</p></div></div>{atRisk.map(x => <div className="risk-row" key={x.id}><Risk value={x.risk} /><div><strong>{x.title}</strong><span>{x.customer} · {x.id}</span></div><Status value={x.status} /><span className="risk-owner">{x.owner}</span></div>)}{atRisk.length === 0 && <div className="empty-state">No open risk signals.</div>}</div>
  </>;
}

function IntegrationPage({ page }) {
  const config = { connections: ['Jira Connections', 'Connect customer commitments to the Jira work responsible for delivering them.', 'J', 'Connect Jira'], evidence: ['Confluence Evidence', 'Attach decision records, technical notes and acceptance evidence to each commitment.', 'C', 'Connect Confluence'], settings: ['Workspace Settings', 'Manage workspace preferences, roles and governance rules.', '⚙', 'Workspace configuration'] }[page];
  return <><Heading eyebrow="WORKSPACE CONFIGURATION" title={config[0]} description={config[1]} /><div className="panel integration-card"><div className="integration-symbol">{config[2]}</div><div><h2>{config[3]}</h2><p>This area is part of the application shell. The Forge integration and configuration flow will be implemented in a later milestone.</p><span className="status-pill gray">Not configured</span></div><button className="secondary-button" onClick={() => window.alert('Configuration flow is planned for a later milestone.')}>Configure</button></div></>;
}
