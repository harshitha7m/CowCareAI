import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, fmtDate } from '../services/api.js'
import { Badge, Card, StatusBadge, usePoll } from '../components/ui.jsx'

export default function Alerts() {
  const [data, err] = usePoll(api.alerts, [], 8000)
  const [test, setTest] = useState(null)
  const [busy, setBusy] = useState(false)
  const runTest = async () => {
    setBusy(true)
    try { setTest(await api.telegramTest()) } catch (e) { setTest({ sent: false, error: e.message }) }
    setBusy(false)
  }
  const rule = data?.rule
  return (
    <div className="stack">
      <div className="page-head"><div><h1>Alerts</h1><p>Telegram notifications triggered by the audio rule.</p></div></div>
      {err && <div className="notice danger">{err}</div>}
      <div className="grid grid-2">
        <Card title="Telegram" actions={data && (data.telegram_configured ? <Badge tone="ok">configured</Badge> : <Badge tone="warn">not configured</Badge>)}>
          {data && !data.telegram_configured && (
            <div className="notice warn">Set <code>TELEGRAM_BOT_TOKEN</code> and <code>TELEGRAM_CHAT_ID</code> as environment variables
              (e.g. in <code>.env</code>, see <code>.env.example</code>) and restart the backend. Alerts are still evaluated and logged.</div>
          )}
          <div className="btn-row" style={{ marginTop: 12 }}>
            <button className="btn" onClick={runTest} disabled={busy}>{busy ? 'Sending…' : 'Send test alert'}</button>
          </div>
          {test && (test.sent ? <div className="notice info" style={{ marginTop: 10 }}>Test message sent.</div>
            : <div className="notice danger" style={{ marginTop: 10 }}>Not sent: {test.error}</div>)}
        </Card>
        <Card title="Active rule">
          {rule && (
            <dl className="kv">
              <dt>Rule</dt><dd>{rule.name.replace(/_/g, ' ')}</dd>
              <dt>Condition</dt><dd>one 2 s window with P(stressed) ≥ {rule.stress_threshold} and P(HFC) ≥ {rule.hfc_threshold}</dd>
              <dt>Cooldown</dt><dd>{rule.cooldown_s} s between sent alerts</dd>
              <dt>De-duplication</dt><dd>the same audio file (SHA-256) alerts at most once</dd>
            </dl>
          )}
          <p className="small muted" style={{ marginBottom: 0 }}>File-level alert: audio and video are not synchronised to an individual cow.</p>
        </Card>
      </div>
      <Card title="Alert log">
        {!data?.items?.length ? <div className="empty">No alerts yet.</div> : (
          <div className="table-wrap"><table>
            <thead><tr><th>Time</th><th>Job</th><th>Rule</th><th>Status</th><th>Detail</th></tr></thead>
            <tbody>{data.items.map((a) => (
              <tr key={a.id}>
                <td className="small">{fmtDate(a.created_at)}</td>
                <td className="small">{a.job_id ? <Link to={`/jobs/${a.job_id}/combined`}>{a.job_id.slice(0, 8)}</Link> : '–'}</td>
                <td className="small">{a.rule.replace(/_/g, ' ')}</td>
                <td><StatusBadge status={a.status} /></td>
                <td className="small">{a.error || (a.message || '').split('\n')[3] || ''}</td>
              </tr>))}
            </tbody></table></div>
        )}
      </Card>
    </div>
  )
}
