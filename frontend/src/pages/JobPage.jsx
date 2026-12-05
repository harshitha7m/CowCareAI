import { Fragment, useEffect, useState } from 'react'
import { NavLink, Navigate, useParams } from 'react-router-dom'
import { api, fmtDate, fmtNum, fmtPct, prettyLabel } from '../services/api.js'
import { BEHAVIOR_COLORS, Badge, BarList, Card, LineChart, Progress, Stat, StackedBars, StatusBadge, usePoll } from '../components/ui.jsx'

const BEHAVIORS = ['Standing', 'Lying_Down', 'Foraging', 'Drinking_Water', 'Rumination']

export default function JobPage() {
  const { id, tab } = useParams()
  const [finished, setFinished] = useState(false)
  useEffect(() => setFinished(false), [id])
  // poll every 1.5 s until the job finishes; the effect re-runs once more when polling stops
  const [job, err] = usePoll(() => api.job(id), [id], 1500, !finished)
  const done = !!job && job.id === id && (job.status === 'completed' || job.status === 'failed')
  useEffect(() => { if (done) setFinished(true) }, [done])
  const j = job && job.id === id ? job : null

  if (err && !j) return <div className="notice danger">{err}</div>
  if (!j) return <div className="empty">Loading…</div>
  const r = j.result || {}
  if (!tab && done) {
    const first = r.video?.status && r.video.status !== 'not_provided' ? 'video' : 'audio'
    return <Navigate to={`/jobs/${id}/${first}`} replace />
  }
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Analysis {id.slice(0, 8)}</h1>
          <p>{fmtDate(j.created_at)} · {[j.video_name && `🎬 ${j.video_name}`, j.audio_name && `🔊 ${j.audio_name}`].filter(Boolean).join(' · ')}</p>
        </div>
        <div className="btn-row"><StatusBadge status={j.status} />{j.runtime_s && <Badge>{fmtNum(j.runtime_s, 1)} s</Badge>}</div>
      </div>
      {!done && (
        <Card title="Processing">
          <Progress value={j.progress} />
          <div className="small muted" style={{ marginTop: 6 }}>{Math.round((j.progress || 0) * 100)}% · {j.stage}</div>
        </Card>
      )}
      {j.error && <div className="notice danger">{j.error}</div>}
      {done && (
        <>
          <div className="tabs">
            <NavLink to={`/jobs/${id}/video`}>Video results</NavLink>
            <NavLink to={`/jobs/${id}/audio`}>Audio results</NavLink>
            <NavLink to={`/jobs/${id}/combined`}>Combined findings</NavLink>
          </div>
          {tab === 'video' && <VideoTab id={id} v={r.video} />}
          {tab === 'audio' && <AudioTab a={r.audio} />}
          {tab === 'combined' && <CombinedTab r={r} versions={j.model_versions} />}
        </>
      )}
    </div>
  )
}

function Unavailable({ m, what }) {
  if (!m || m.status === 'not_provided') return <div className="notice info">No {what} was uploaded for this job – {what} results are unavailable.</div>
  if (m.status === 'failed') return <div className="notice danger">{what} analysis failed: {m.error}</div>
  return null
}

function VideoTab({ id, v }) {
  if (!v || v.status !== 'completed') return <Unavailable m={v} what="video" />
  const d = v.detection, b = v.behavior, info = v.video_info
  const fr = BEHAVIORS.map((k) => ({ label: k, value: b.observation_fractions?.[k] || 0 }))
  return (
    <div className="stack">
      <div className="grid grid-4">
        <Stat label="Tracked cows" value={d.unique_tracks} sub={`max ${d.max_cows_in_frame} in one frame`} />
        <Stat label="Mean cows / frame" value={fmtNum(d.mean_cows_per_frame, 1)} sub={`${d.frames_analysed} frames analysed`} />
        <Stat label="Detection conf." value={fmtNum(d.mean_detection_conf, 2)} sub={`threshold ${d.conf_threshold}`} />
        <Stat label="Speed" value={`${fmtNum(v.timing.realtime_factor, 2)}×`} sub={`real-time · ${fmtNum(v.timing.total_s, 1)} s total`} />
      </div>
      <Card title="Annotated video" actions={<div className="btn-row">
        <a className="btn" href={api.artifactUrl(id, 'video', true)}>Download video</a>
        <a className="btn" href={api.artifactUrl(id, 'detections', true)}>Detections CSV</a></div>}>
        <video controls preload="metadata" src={api.artifactUrl(id, 'video')} />
        <div className="small muted" style={{ marginTop: 8 }}>
          {info.width}×{info.height} @ {info.fps} fps, {fmtNum(info.duration_s, 1)} s · models run on every {info.sample_every_n_frames} frame(s)
          ({info.analysed_fps} fps) · output {info.output_resolution} · {v.encoder}
        </div>
      </Card>
      <div className="grid grid-2">
        <Card title="Behaviour distribution">
          {b.available ? <BarList items={fr} colorFor={(k) => BEHAVIOR_COLORS[k]} /> : <div className="notice warn">Behaviour model not available.</div>}
          <p className="small muted" style={{ marginBottom: 0 }}>Share of cow observations (track-smoothed). {b.note}</p>
        </Card>
        <Card title="Cows detected over time">
          <LineChart series={[{ name: 'cows in frame', color: 'var(--primary)', points: v.counts_timeline.map((c) => ({ x: c.time_s, y: c.cows })) }]} />
        </Card>
      </div>
      <Card title="Behaviour timeline"><StackedBars rows={v.behavior_timeline} keys={BEHAVIORS} /></Card>
      <Card title={`Per-cow tracks (${v.tracks.length})`}>
        {!v.tracks.length ? <div className="empty">No tracks</div> : (
          <div className="table-wrap"><table>
            <thead><tr><th>Track</th><th className="num">From</th><th className="num">To</th><th className="num">Obs.</th><th>Dominant behaviour</th><th>Breakdown</th><th className="num">Det. conf</th></tr></thead>
            <tbody>{v.tracks.map((t) => (
              <tr key={t.track_id}><td>#{t.track_id}</td><td className="num">{t.first_s}s</td><td className="num">{t.last_s}s</td><td className="num">{t.observations}</td>
                <td>{t.dominant_behavior ? <span className="badge" style={{ background: BEHAVIOR_COLORS[t.dominant_behavior], color: '#fff' }}>{prettyLabel(t.dominant_behavior)}</span> : '–'}</td>
                <td className="small">{Object.entries(t.behavior_fractions).sort((a, b) => b[1] - a[1]).map(([k, x]) => `${prettyLabel(k)} ${fmtPct(x, 0)}`).join(' · ')}</td>
                <td className="num">{fmtNum(t.mean_det_conf, 2)}</td></tr>))}
            </tbody></table></div>
        )}
        <p className="small muted" style={{ marginBottom: 0 }}>Track IDs come from ByteTrack and can switch when cows occlude each other; they are not persistent animal identities.</p>
      </Card>
    </div>
  )
}

function ModelResult({ title, m, posColor }) {
  if (!m?.available) return <Card title={title}><div className="notice warn">Model unavailable: {m?.error || 'not trained'}</div></Card>
  return (
    <Card title={title} actions={<Badge tone="muted">v{m.version}</Badge>}>
      {m.prediction === null ? <div className="notice warn">No active audio windows were classified.</div> : (
        <>
          <div className="big-pred" style={{ color: m.prediction === m.positive_label ? posColor : 'var(--ok)' }}>{prettyLabel(m.prediction)}</div>
          <div className="small muted">
            P({prettyLabel(m.positive_label)}) = {fmtPct(m.file_probability_positive)} · decision threshold {fmtPct(m.threshold, 0)}
            {' '}→ {m.file_probability_positive >= m.threshold ? prettyLabel(m.positive_label) : 'not ' + prettyLabel(m.positive_label)}
          </div>
          <div className="small muted">Probabilities come from a class-weighted model and are not calibrated; the threshold was tuned on training data.</div>
          <div style={{ marginTop: 12 }}><BarList items={Object.entries(m.probabilities).map(([k, v]) => ({ label: k, value: v }))} /></div>
          <dl className="kv" style={{ marginTop: 12 }}>
            <dt>Highest window probability</dt><dd>{fmtPct(m.max_window_probability)}</dd>
            <dt>Windows above threshold</dt><dd>{fmtPct(m.fraction_windows_positive)}</dd>
          </dl>
        </>
      )}
    </Card>
  )
}

function AudioTab({ a }) {
  if (!a || a.status !== 'completed') return <Unavailable m={a} what="audio" />
  const s = a.models.stress, c = a.models.call_type
  const series = []
  if (s?.available) series.push({ name: 'P(stressed)', color: 'var(--danger)', points: a.timeline.map((w) => ({ x: w.start_s + a.window_s / 2, y: w.p_stressed ?? null })) })
  if (c?.available) series.push({ name: 'P(high-frequency call)', color: 'var(--info)', points: a.timeline.map((w) => ({ x: w.start_s + a.window_s / 2, y: w.p_HFC ?? null })) })
  series.push({ name: 'animal-sound score (AudioSet, weak cue)', color: 'var(--muted)', points: a.timeline.map((w) => ({ x: w.start_s + a.window_s / 2, y: w.cattle_sound_score })) })
  return (
    <div className="stack">
      {a.warnings.map((w) => <div key={w} className="notice warn">{w}</div>)}
      <div className="grid grid-4">
        <Stat label="Duration" value={`${fmtNum(a.file_info.duration_s, 1)} s`} sub={`${a.file_info.samplerate || '?'} Hz · ${a.file_info.channels || '?'} ch`} />
        <Stat label="Windows" value={`${a.windows_active}/${a.windows_total}`} sub={`active · ${a.window_s} s window, ${a.hop_s} s hop`} />
        <Stat label="Animal-sound score" value={fmtNum(a.cattle_sound_score_max, 2)} sub="max, AudioSet tagger (weak cue)" />
        <Stat label="Status" value={<StatusBadge status={a.status} />} />
      </div>
      <div className="grid grid-2">
        <ModelResult title="Stress vs calm (CowRumIA)" m={s} posColor="var(--danger)" />
        <ModelResult title="High vs low frequency call (BovineTalk)" m={c} posColor="var(--info)" />
      </div>
      <Card title="Window-level timeline">
        <LineChart series={series} yMax={1} thresholds={[
          s?.available && { value: s.threshold, color: 'var(--danger)', label: `stress threshold ${s.threshold}` },
          c?.available && { value: c.threshold, color: 'var(--info)', label: `HFC threshold ${c.threshold}` }].filter(Boolean)} />
      </Card>
      <div className="notice info">{a.interpretation}</div>
    </div>
  )
}

function CombinedTab({ r, versions }) {
  const c = r.combined || {}
  const [alertState, setAlertState] = useState(null)
  const [sending, setSending] = useState(false)
  const [sendError, setSendError] = useState(null)
  const al = alertState || r.alert || {}
  const canSend = al.triggered && ['cooldown', 'duplicate', 'failed', 'not_configured'].includes(al.status)
  const sendNow = async () => {
    setSending(true); setSendError(null)
    try { setAlertState(await api.sendJobAlert(r.job_id)) } catch (e) { setSendError(e.message) }
    setSending(false)
  }
  return (
    <div className="stack">
      <div className="grid grid-3">
        <Card title="Experimental monitoring score">
          <div className="score-ring">{c.available ? fmtNum(c.score, 2) : '–'}</div>
          <div className="small muted">{c.formula} · policy: {c.policy}</div>
          {c.single_modality && <div className="notice warn" style={{ marginTop: 8 }}>{c.note}</div>}
          {!c.available && <div className="notice info" style={{ marginTop: 8 }}>{c.note}</div>}
        </Card>
        <Card title="Video component (70 %)">
          <div className="score-ring" style={{ fontSize: '1.8rem' }}>{c.video_component !== null && c.video_component !== undefined ? fmtNum(c.video_component, 2) : '–'}</div>
          <div className="small muted">{c.video_unavailable_reason || 'weighted share of idle observations (heuristic)'}</div>
        </Card>
        <Card title="Audio component (30 %)">
          <div className="score-ring" style={{ fontSize: '1.8rem' }}>{c.audio_component !== null && c.audio_component !== undefined ? fmtNum(c.audio_component, 2) : '–'}</div>
          <div className="small muted">{c.audio_unavailable_reason || 'file-level P(stressed) from the audio classifier'}</div>
        </Card>
      </div>
      <div className="notice warn">
        <b>{c.label}.</b> {c.scope}. Video and audio confidences are not on a calibrated common scale; keep the separate results in view.
      </div>
      <div className="grid grid-2">
        <Card title="Separate findings">
          <dl className="kv">
            <dt>Video</dt><dd>{r.video?.status === 'completed'
              ? `${r.video.detection.unique_tracks} tracked cows; most common behaviour: ${prettyLabel(Object.entries(r.video.behavior.observation_fractions || {}).sort((a, b) => b[1] - a[1])[0]?.[0])}`
              : prettyLabel(r.video?.status)}</dd>
            <dt>Audio: stress</dt><dd>{r.audio?.models?.stress?.prediction ? `${prettyLabel(r.audio.models.stress.prediction)} (P(stressed) ${fmtPct(r.audio.models.stress.file_probability_positive)}, threshold ${fmtPct(r.audio.models.stress.threshold, 0)})` : prettyLabel(r.audio?.status)}</dd>
            <dt>Audio: call type</dt><dd>{r.audio?.models?.call_type?.prediction ? `${r.audio.models.call_type.prediction} (P(HFC) ${fmtPct(r.audio.models.call_type.file_probability_positive)}, threshold ${fmtPct(r.audio.models.call_type.threshold, 0)})` : prettyLabel(r.audio?.status)}</dd>
          </dl>
          <h3 style={{ marginTop: 16 }}>Video behaviour weights</h3>
          <div className="small muted">{Object.entries(c.video_behavior_weights || {}).map(([k, w]) => `${prettyLabel(k)} ${w}`).join(' · ')}</div>
        </Card>
        <Card title="Alert rule">
          <dl className="kv">
            <dt>Rule</dt><dd>{prettyLabel(al.rule || 'stress_and_high_frequency_call')}</dd>
            <dt>Triggered</dt><dd>{al.triggered ? 'yes' : 'no'}</dd>
            <dt>Status</dt><dd><StatusBadge status={al.status} /></dd>
            {al.matching_windows !== undefined && <><dt>Matching windows</dt><dd>{al.matching_windows}</dd></>}
            {al.reason && <><dt>Detail</dt><dd>{al.reason}</dd></>}
          </dl>
          {canSend && (
            <div className="btn-row" style={{ marginTop: 10 }}>
              <button className="btn primary" onClick={sendNow} disabled={sending}>{sending ? 'Sending…' : 'Send this alert now'}</button>
            </div>
          )}
          {sendError && <div className="notice danger" style={{ marginTop: 8 }}>{sendError}</div>}
          {alertState?.status === 'sent' && <div className="notice info" style={{ marginTop: 8 }}>Alert sent to Telegram.</div>}
          {al.snapshot && <img src={api.artifactUrl(r.job_id, 'alert_frame')} alt="Annotated frame attached to the alert"
            style={{ width: '100%', borderRadius: 8, marginTop: 10 }} />}
          {al.message && <pre className="small" style={{ whiteSpace: 'pre-wrap', background: 'var(--surface-2)', padding: 10, borderRadius: 8 }}>{al.message}</pre>}
        </Card>
      </div>
      <Card title="Model versions used">
        <dl className="kv">{Object.entries(versions || {}).map(([k, v]) => <Fragment key={k}><dt>{prettyLabel(k)}</dt><dd>{v || '–'}</dd></Fragment>)}</dl>
      </Card>
    </div>
  )
}
