import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, fmtDate, fmtNum } from '../services/api.js'
import { Card, Progress, StatusBadge, usePoll } from '../components/ui.jsx'

export default function Jobs() {
  const nav = useNavigate()
  const [page, setPage] = useState(0)
  const [data, err, setData] = usePoll(() => api.jobs(25, page * 25), [page], 4000)
  const [msg, setMsg] = useState(null)

  const del = async (e, id) => {
    e.stopPropagation()
    if (!confirm('Delete this job and its files?')) return
    try { await api.deleteJob(id); setData({ ...data, items: data.items.filter((j) => j.id !== id) }) }
    catch (ex) { setMsg(ex.message) }
  }
  const cleanup = async () => {
    const days = prompt('Delete finished jobs older than how many days?', '7')
    if (!days) return
    try { const r = await api.cleanup(Number(days)); setMsg(`Removed ${r.removed} old job(s).`) } catch (ex) { setMsg(ex.message) }
  }
  const pages = data ? Math.ceil(data.total / 25) : 0
  return (
    <div className="stack">
      <div className="page-head">
        <div><h1>Analysis jobs</h1><p>{data ? `${data.total} job(s)` : 'Loading…'}</p></div>
        <div className="btn-row"><button className="btn" onClick={cleanup}>Clean up old jobs</button><Link className="btn primary" to="/new">＋ New</Link></div>
      </div>
      {err && <div className="notice danger">{err}</div>}
      {msg && <div className="notice info">{msg}</div>}
      <Card>
        {!data?.items?.length ? <div className="empty">No jobs yet.</div> : (
          <div className="table-wrap"><table>
            <thead><tr><th>Created</th><th>Video</th><th>Audio</th><th>Status</th><th>Progress</th><th className="num">Runtime</th><th>Alert</th><th /></tr></thead>
            <tbody>{data.items.map((j) => (
              <tr key={j.id} className="clickable" onClick={() => nav(`/jobs/${j.id}`)}>
                <td className="small">{fmtDate(j.created_at)}</td>
                <td className="small">{j.video_name || <span className="muted">–</span>}</td>
                <td className="small">{j.audio_name || <span className="muted">–</span>}</td>
                <td><StatusBadge status={j.status} />{j.error && <div className="small" style={{ color: 'var(--danger)' }}>{j.error.slice(0, 80)}</div>}</td>
                <td style={{ minWidth: 110 }}>{j.status === 'running' ? <><Progress value={j.progress} /><div className="small muted">{j.stage}</div></> : <span className="small muted">{j.stage}</span>}</td>
                <td className="num small">{j.runtime_s ? `${fmtNum(j.runtime_s, 1)} s` : '–'}</td>
                <td>{j.alert_status ? <StatusBadge status={j.alert_status} /> : <span className="muted">–</span>}</td>
                <td><button className="btn danger small" onClick={(e) => del(e, j.id)} disabled={j.status === 'running'}>Delete</button></td>
              </tr>))}
            </tbody></table></div>
        )}
        {pages > 1 && (
          <div className="btn-row" style={{ marginTop: 12 }}>
            <button className="btn" disabled={page === 0} onClick={() => setPage(page - 1)}>← Prev</button>
            <span className="small muted" style={{ alignSelf: 'center' }}>Page {page + 1} / {pages}</span>
            <button className="btn" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next →</button>
          </div>
        )}
      </Card>
    </div>
  )
}
