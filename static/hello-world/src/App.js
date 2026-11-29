import React, { useMemo, useState } from 'react';
import './App.css';

const sampleCommitments = [
  { id:'DB-1042', customer:'Northstar Health', deal:'Enterprise rollout', title:'Deliver SSO integration', category:'Integration', owner:'Maya Chen', due:'2026-12-08', status:'Needs approval', risk:'High', jira:'DB-218' },
  { id:'DB-1041', customer:'Vertex Systems', deal:'Platform expansion', title:'Migrate 12 months of historical data', category:'Migration', owner:'Arjun Rao', due:'2026-12-12', status:'At risk', risk:'High', jira:'DB-214' },
  { id:'DB-1039', customer:'BluePeak Finance', deal:'New logo', title:'Provide audit export capability', category:'Feature', owner:'Leah Brooks', due:'2026-12-18', status:'In review', risk:'Medium', jira:'DB-207' },
  { id:'DB-1037', customer:'Aster Retail', deal:'Renewal', title:'Run administrator training', category:'Training', owner:'Nikhil Das', due:'2026-12-04', status:'Approved', risk:'Low', jira:'DB-201' },
  { id:'DB-1034', customer:'Cobalt Logistics', deal:'Custom deployment', title:'Deploy to customer-managed cloud', category:'Deployment', owner:'Maya Chen', due:'2026-12-22', status:'Blocked', risk:'High', jira:'DB-196' },
  { id:'DB-1031', customer:'Northstar Health', deal:'Enterprise rollout', title:'Configure 3 custom approval workflows', category:'Customization', owner:'Arjun Rao', due:'2027-01-05', status:'Approved', risk:'Low', jira:'DB-188' },
];

const navigation = [
  { id:'overview', label:'Overview', group:'WORKSPACE', icon:'▦' },
  { id:'ledger', label:'Commitment Ledger', group:'WORKSPACE', icon:'▤' },
  { id:'approvals', label:'Approval Queue', group:'GOVERNANCE', icon:'✓', count:2 },
  { id:'risks', label:'Risk Monitor', group:'GOVERNANCE', icon:'◈' },
  { id:'connections', label:'Jira Connections', group:'INTEGRATIONS', icon:'↗' },
  { id:'evidence', label:'Confluence Evidence', group:'INTEGRATIONS', icon:'▧' },
];

export default function App() {
  const [page, setPage] = useState('overview');
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('All statuses');
  const [risk, setRisk] = useState('All risks');
  const title = navigation.find(x => x.id === page)?.label || 'Settings';
  const filtered = useMemo(() => sampleCommitments.filter(x => {
    const q = query.toLowerCase();
    return [x.id,x.customer,x.title,x.owner,x.jira].some(v => v.toLowerCase().includes(q))
      && (status === 'All statuses' || x.status === status)
      && (risk === 'All risks' || x.risk === risk);
  }), [query,status,risk]);

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand-lockup"><div className="brand-mark">D</div><div><div className="brand-name">DealBridge</div><div className="brand-caption">COMMITMENT GOVERNANCE</div></div></div>
      <div className="workspace-switcher"><div className="workspace-avatar">AC</div><div className="workspace-copy"><strong>Acme Corporation</strong><span>Workspace</span></div><span className="chevron">⌄</span></div>
      {['WORKSPACE','GOVERNANCE','INTEGRATIONS'].map(group => <div className="nav-group" key={group}><div className="nav-heading">{group}</div>
        {navigation.filter(x => x.group === group).map(item => <button key={item.id} className={`nav-item ${page===item.id?'active':''}`} onClick={() => setPage(item.id)}><span className="nav-icon">{item.icon}</span><span>{item.label}</span>{item.count && <span className="nav-count">{item.count}</span>}</button>)}
      </div>)}
      <div className="sidebar-bottom"><button className={`nav-item ${page==='settings'?'active':''}`} onClick={() => setPage('settings')}><span className="nav-icon">⚙</span><span>Settings</span></button>
        <div className="profile-row"><div className="profile-avatar">VN</div><div className="profile-copy"><strong>Vaishnav Nair</strong><span>Product admin</span></div><span className="more">•••</span></div>
      </div>
    </aside>
    <main className="main-area">
      <header className="topbar"><div className="breadcrumbs">DealBridge <span>/</span> {title}</div><div className="topbar-actions"><span className="environment-pill"><i/> Development workspace</span><button className="icon-button" aria-label="Notifications">♧</button><div className="top-avatar">VN</div></div></header>
      <div className="page-content">
        {page==='overview' && <Overview onLedger={()=>setPage('ledger')} onApprovals={()=>setPage('approvals')}/>}
        {page==='ledger' && <Ledger items={filtered} query={query} setQuery={setQuery} status={status} setStatus={setStatus} risk={risk} setRisk={setRisk}/>}
        {page==='approvals' && <Approvals/>}
        {page==='risks' && <Risks/>}
        {['connections','evidence','settings'].includes(page) && <IntegrationPage page={page}/>}
      </div>
    </main>
  </div>;
}

function Heading({ eyebrow, title, description, action }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action}</div>;
}
function Overview({onLedger,onApprovals}) {
  return <>
    <Heading eyebrow="MONDAY, 30 NOVEMBER 2026" title="Good morning, Vaishnav" description="Here’s the current health of customer commitments across your workspace." action={<button className="primary-button" onClick={onLedger}>＋ New commitment</button>}/>
    <div className="notice-banner"><div className="notice-icon">i</div><div><strong>Sample workspace data</strong><span>These records are illustrative. Connect Jira and configure storage to work with live commitments.</span></div><button onClick={onLedger}>Explore ledger →</button></div>
    <div className="section-row"><h2>Workspace overview</h2><span className="muted">Last updated just now</span></div>
    <div className="metrics-grid"><Metric label="Active commitments" value="6" detail="Across 5 customer accounts" icon="▤" tone="blue"/><Metric label="Awaiting approval" value="2" detail="Require reviewer attention" icon="◷" tone="amber"/><Metric label="High-risk commitments" value="3" detail="Need mitigation or escalation" icon="⚑" tone="red"/><Metric label="Linked Jira issues" value="6" detail="Delivery work connected" icon="↗" tone="green"/></div>
    <div className="dashboard-grid">
      <section className="panel"><div className="panel-header"><div><h2>Recent commitments</h2><p>Latest customer promises captured in DealBridge</p></div><button className="text-button" onClick={onLedger}>View ledger →</button></div>
        {sampleCommitments.slice(0,4).map(x=><div className="compact-item" key={x.id}><div className="item-initial">{x.customer[0]}</div><div className="compact-main"><strong>{x.title}</strong><span>{x.customer} · {x.id}</span></div><Status value={x.status}/></div>)}
      </section>
      <section className="panel"><div className="panel-header"><div><h2>Needs attention</h2><p>Items that may affect delivery confidence</p></div></div>
        <div className="attention-item"><i className="attention-dot red"/><div><strong>3 high-risk commitments</strong><span>Review feasibility and dependencies</span></div></div>
        <div className="attention-item"><i className="attention-dot amber"/><div><strong>2 approvals pending</strong><span>Keep customer-facing promises governed</span></div></div>
        <button className="secondary-button full-button" onClick={onApprovals}>Review approval queue</button>
      </section>
    </div>
    <div className="bottom-note"><span className="note-check">✓</span><span><strong>Governance principle</strong> Every promise should have an owner, an approver, evidence and a delivery link.</span></div>
  </>;
}
function Metric({label,value,detail,icon,tone}) { return <div className="metric-card"><div className={`metric-icon ${tone}`}>{icon}</div><div className="metric-label">{label}</div><div className="metric-value">{value}</div><div className="metric-detail">{detail}</div></div>; }
function Status({value}) { const c={'Needs approval':'purple','At risk':'red','In review':'blue','Approved':'green','Blocked':'red'};return <span className={`status-pill ${c[value]||'gray'}`}>{value}</span>; }
function Risk({value}) { return <span className={`risk-label ${value.toLowerCase()}`}><i/>{value}</span>; }

function Ledger({items,query,setQuery,status,setStatus,risk,setRisk}) {
  return <><Heading eyebrow="COMMITMENT MANAGEMENT" title="Commitment Ledger" description="A single record of what your team has promised customers, who owns it and how delivery is progressing." action={<button className="primary-button" onClick={()=>window.alert('Commitment creation will be connected to Forge storage in the next milestone.')}>＋ New commitment</button>}/>
    <div className="panel ledger-panel"><div className="ledger-toolbar"><div className="search-box"><span>⌕</span><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search commitments, customers, owners..."/></div>
      <select value={status} onChange={e=>setStatus(e.target.value)}><option>All statuses</option>{['Needs approval','At risk','In review','Approved','Blocked'].map(x=><option key={x}>{x}</option>)}</select>
      <select value={risk} onChange={e=>setRisk(e.target.value)}><option>All risks</option>{['High','Medium','Low'].map(x=><option key={x}>{x}</option>)}</select><button className="secondary-button" onClick={()=>{setQuery('');setStatus('All statuses');setRisk('All risks');}}>Reset</button></div>
      <div className="table-meta"><span>{items.length} commitments</span><span>Sample data · Sorted by due date</span></div>
      <div className="table-wrap"><table><thead><tr><th>COMMITMENT</th><th>CUSTOMER / DEAL</th><th>OWNER</th><th>DUE DATE</th><th>STATUS</th><th>RISK</th><th>JIRA</th></tr></thead><tbody>{items.map(x=><tr key={x.id}><td><div className="commitment-cell"><strong>{x.title}</strong><span>{x.id} · {x.category}</span></div></td><td><div className="customer-cell"><strong>{x.customer}</strong><span>{x.deal}</span></div></td><td>{x.owner}</td><td>{new Date(x.due+'T00:00:00').toLocaleDateString('en-IN',{day:'2-digit',month:'short',year:'numeric'})}</td><td><Status value={x.status}/></td><td><Risk value={x.risk}/></td><td><span className="jira-link">{x.jira} ↗</span></td></tr>)}</tbody></table>{items.length===0&&<div className="empty-state">No commitments match these filters.</div>}</div>
      <div className="table-footer">Showing {items.length} sample records <span>Pagination will be added with live data.</span></div>
    </div>
  </>;
}
function Approvals() {
  const items=sampleCommitments.filter(x=>['Needs approval','In review'].includes(x.status));
  return <><Heading eyebrow="GOVERNANCE" title="Approval Queue" description="Review proposed customer commitments before they become delivery obligations."/><div className="panel queue-panel"><div className="panel-header"><div><h2>Pending reviews</h2><p>{items.length} commitments need a decision</p></div><span className="status-pill purple">Human review required</span></div>{items.map(x=><div className="queue-item" key={x.id}><div className="queue-copy"><strong>{x.title}</strong><span>{x.customer} · {x.id} · Owner: {x.owner}</span><div className="queue-tags"><Risk value={x.risk}/><span>Due {x.due}</span></div></div><div className="queue-actions"><button className="secondary-button" onClick={()=>window.alert('Commitment detail view is planned for the next milestone.')}>View details</button><button className="primary-button" onClick={()=>window.alert('Approval decisions will be persisted through Forge in the next milestone.')}>Review</button></div></div>)}</div></>;
}
function Risks() {
  const items=sampleCommitments.filter(x=>x.risk!=='Low');
  return <><Heading eyebrow="GOVERNANCE" title="Risk Monitor" description="Surface delivery risks early, with a clear path from signal to accountable action."/>
    <div className="risk-summary"><div className="panel risk-summary-card"><span className="eyebrow">OPEN RISK SIGNALS</span><strong>4</strong><span>Sample commitments rated medium or high risk</span></div><div className="panel risk-summary-card"><span className="eyebrow">HIGH PRIORITY</span><strong className="red-text">3</strong><span>Require mitigation review</span></div></div>
    <div className="panel"><div className="panel-header"><div><h2>Risk register</h2><p>Illustrative risk classification, not an automated feasibility verdict</p></div></div>{items.map(x=><div className="risk-row" key={x.id}><Risk value={x.risk}/><div><strong>{x.title}</strong><span>{x.customer} · {x.id}</span></div><Status value={x.status}/><span className="risk-owner">{x.owner}</span></div>)}</div>
  </>;
}
function IntegrationPage({page}) {
  const config={connections:['Jira Connections','Connect customer commitments to the Jira work responsible for delivering them.','J','Connect Jira'],evidence:['Confluence Evidence','Attach decision records, technical notes and acceptance evidence to each commitment.','C','Connect Confluence'],settings:['Workspace Settings','Manage workspace preferences, roles and governance rules.','⚙','Workspace configuration']}[page];
  return <><Heading eyebrow="WORKSPACE CONFIGURATION" title={config[0]} description={config[1]}/><div className="panel integration-card"><div className="integration-symbol">{config[2]}</div><div><h2>{config[3]}</h2><p>This area is part of the application shell. The Forge integration and configuration flow will be implemented in the next milestone.</p><span className="status-pill gray">Not configured</span></div><button className="secondary-button" onClick={()=>window.alert('Configuration flow is planned for the next milestone.')}>Configure</button></div></>;
}
