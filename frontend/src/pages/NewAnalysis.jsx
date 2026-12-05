import { useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../services/api.js'
import { Card, Progress } from '../components/ui.jsx'

const VIDEO_EXT = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
const AUDIO_EXT = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
const LIMIT_MB = { video: 500, audio: 100 }

function Drop({ kind, file, setFile, setError }) {
  const ref = useRef(null)
  const [drag, setDrag] = useState(false)
  const exts = kind === 'video' ? VIDEO_EXT : AUDIO_EXT
  const accept = (f) => {
    if (!f) return
    const ext = f.name.slice(f.name.lastIndexOf('.')).toLowerCase()
    if (!exts.includes(ext)) return setError(`${kind}: unsupported type ${ext}. Allowed: ${exts.join(', ')}`)
    if (f.size > LIMIT_MB[kind] * 1024 * 1024) return setError(`${kind}: file larger than ${LIMIT_MB[kind]} MB`)
    setError(null); setFile(f)
  }
  return (
    <div className={`dropzone ${drag ? 'drag' : ''}`} onClick={() => ref.current.click()}
      onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); accept(e.dataTransfer.files[0]) }}>
      <input ref={ref} type="file" accept={exts.join(',')} onChange={(e) => accept(e.target.files[0])} />
      <div className="dz-icon">{kind === 'video' ? '🎬' : '🔊'}</div>
      {file ? (
        <>
          <div className="dz-file">{file.name}</div>
          <div className="small muted">{(file.size / 1024 / 1024).toFixed(1)} MB ·{' '}
            <a href="#" onClick={(e) => { e.preventDefault(); e.stopPropagation(); setFile(null) }}>remove</a></div>
        </>
      ) : (
        <>
          <div><b>{kind === 'video' ? 'Video file' : 'Audio file'}</b> (optional)</div>
          <div className="small muted">Drop here or click · {exts.join(' ')} · max {LIMIT_MB[kind]} MB</div>
        </>
      )}
    </div>
  )
}

export default function NewAnalysis() {
  const nav = useNavigate()
  const [video, setVideo] = useState(null)
  const [audio, setAudio] = useState(null)
  const [error, setError] = useState(null)
  const [upload, setUpload] = useState(null)

  const submit = async () => {
    setError(null); setUpload(0)
    try {
      const r = await api.createJob({ video, audio }, setUpload)
      nav(`/jobs/${r.job_id}`)
    } catch (e) { setError(e.message); setUpload(null) }
  }

  return (
    <div className="stack">
      <div className="page-head"><div><h1>New analysis</h1>
        <p>Upload a video, an audio recording, or both. Each modality is analysed independently.</p></div></div>
      <div className="grid grid-2">
        <Drop kind="video" file={video} setFile={setVideo} setError={setError} />
        <Drop kind="audio" file={audio} setFile={setAudio} setError={setError} />
      </div>
      {error && <div className="notice danger">{error}</div>}
      <Card title="What will run">
        <ul className="small" style={{ margin: 0, paddingLeft: 18 }}>
          <li><b>Video</b> → cow detection (YOLO11n, COCO "cow"), ByteTrack tracking, per-cow behaviour
            (standing, lying down, foraging, drinking, rumination), annotated H.264 video.</li>
          <li><b>Audio</b> → stress vs calm vocalisation classifier (CowRumIA) and high- vs low-frequency call classifier
            (BovineTalk) on 2 s windows.</li>
          <li><b>Both</b> → separate results plus an experimental 70/30 monitoring score and the Telegram alert rule.</li>
        </ul>
        {!video && !audio && <p className="small muted" style={{ marginBottom: 0 }}>Select at least one file.</p>}
        {(video && !audio) && <p className="small muted" style={{ marginBottom: 0 }}>Audio not supplied – only video results will be produced.</p>}
        {(!video && audio) && <p className="small muted" style={{ marginBottom: 0 }}>Video not supplied – only audio results will be produced.</p>}
      </Card>
      {upload !== null && (
        <Card title="Uploading"><Progress value={upload} /><div className="small muted" style={{ marginTop: 6 }}>{Math.round(upload * 100)}%</div></Card>
      )}
      <div className="btn-row">
        <button className="btn primary" disabled={(!video && !audio) || upload !== null} onClick={submit}>Start analysis</button>
      </div>
    </div>
  )
}
