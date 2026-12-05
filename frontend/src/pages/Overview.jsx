import { Fragment } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, fmtDate, fmtNum } from '../services/api.js'
import { Badge, Card, Stat, StatusBadge, usePoll } from '../components/ui.jsx'

export default function Overview() {
  const nav = useNavigate()
  const [health, hErr] = usePoll(api.health, [], 10000)
  const [jobs] = usePoll(() => api.jobs(8), [], 5000)
  const [alerts] = usePoll(api.alerts, [], 15000)
  const js = health?.jobs_by_status || {}
  const models = health?.models_available || {}
  const sentAlerts = (alerts?.items || []).filter((a) => a.status === 'sent').length

  return (
    <div className="stack">
      <div className="page-head">
        <div><h1>Overview</h1><p>Audio and video analysis of cattle behaviour and vocalisations.</p></div>
        <Link className="btn primary" to="/new">＋ New analysis</Link>
      </div>
      {hErr && <div className="notice danger">Backend unreachable: {hErr}. Start it with <code>run_backend.bat</code>.</div>}
      <div className="grid grid-4">
        <Stat label="Completed jobs" value={js.completed || 0} sub={`${js.running || 0} running · ${js.queued || 0} queued`} />
        <Stat label="Failed jobs" value={js.failed || 0} />
        <Stat label="Alerts sent" value={sentAlerts} sub={health?.telegram_configured ? 'Telegram configured' : 'Telegram not configured'} />
        <Stat label="Models ready" value={`${Object.values(models).filter(Boolean).length}/${Object.keys(models).length || '–'}`}
          sub={health ? `CPU · ${health.cpu_threads} threads · torch ${health.torch}` : ''} />
      </div>

      <div className="grid grid-2">
        <Card title="Recent jobs" actions={<Link to="/jobs">All jobs →</Link>}>
          {!jobs?.items?.length ? <div className="empty">No analyses yet. <Link to="/new">Start one</Link>.</div> : (
            <div className="table-wrap"><table>
              <thead><tr><th>Created</th><th>Inputs</th><th>Status</th><th>Alert</th></tr></thead>
              <tbody>{jobs.items.map((j) => (
                <tr key={j.id} className="clickable" onClick={() => nav(`/jobs/${j.id}`)}>
                  <td className="small">{fmtDate(j.created_at)}</td>
                  <td className="small">{[j.video_name && '🎬 ' + j.video_name, j.audio_name && '🔊 ' + j.audio_name].filter(Boolean).join(' · ')}</td>
                  <td><StatusBadge status={j.status} /></td>
                  <td>{j.alert_status ? <StatusBadge status={j.alert_status} /> : <span className="muted">–</span>}</td>
                </tr>))}
              </tbody></table></div>
          )}
        </Card>
        <Card title="System status">
          {!health ? <div className="empty">Loading…</div> : (
            <dl className="kv">
              <dt>FFmpeg</dt><dd>{health.ffmpeg ? <Badge tone="ok">available</Badge> : <Badge tone="danger">missing</Badge>}</dd>
              <dt>Telegram</dt><dd>{health.telegram_configured ? <Badge tone="ok">configured</Badge> : <Badge tone="warn">not configured</Badge>}</dd>
              <dt>Compute</dt><dd>{health.cuda_available ? 'CUDA' : 'CPU only'} · {health.cpu_threads} threads</dd>
              {Object.entries(models).map(([k, v]) => (
                <Fragment key={k}><dt>{k.replace(/_/g, ' ')}</dt><dd>{v ? <Badge tone="ok">ready</Badge> : <Badge tone="danger">missing</Badge>}</dd></Fragment>
              ))}
              <dt>Uptime</dt><dd>{fmtNum(health.uptime_s / 60, 1)} min</dd>
            </dl>
          )}
          {health && !health.ffmpeg && <div className="notice warn" style={{ marginTop: 12 }}>{health.ffmpeg_help}</div>}
        </Card>
      </div>
      <div className="notice info">
        The combined score weights video 70 % and audio 30 % as an <b>experimental monitoring score</b>. It is not a calibrated
        probability of stress or disease, and audio and video are not linked to the same individual cow. Model details: <code>docs/MODELS_AND_TECH_STACK.md</code>.
      </div>
    </div>
  )
}

