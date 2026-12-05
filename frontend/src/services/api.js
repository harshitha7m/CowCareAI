// Thin API client. All routes are same-origin (/api) - proxied by Vite in dev,
// served by FastAPI in production.

async function request(path, options = {}) {
  const res = await fetch(path, options)
  const isJson = (res.headers.get('content-type') || '').includes('application/json')
  const body = isJson ? await res.json() : await res.text()
  if (!res.ok) {
    const detail = isJson ? body.detail || JSON.stringify(body) : body
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return body
}

export const api = {
  health: () => request('/api/health'),
  models: () => request('/api/models'),
  jobs: (limit = 50, offset = 0) => request(`/api/jobs?limit=${limit}&offset=${offset}`),
  job: (id) => request(`/api/jobs/${id}`),
  jobStatus: (id) => request(`/api/jobs/${id}/status`),
  deleteJob: (id) => request(`/api/jobs/${id}`, { method: 'DELETE' }),
  alerts: () => request('/api/alerts'),
  telegramStatus: () => request('/api/telegram/status'),
  telegramTest: () => request('/api/telegram/test', { method: 'POST' }),
  sendJobAlert: (id) => request(`/api/jobs/${id}/alert/send`, { method: 'POST' }),
  cleanup: (days) => request(`/api/maintenance/cleanup?older_than_days=${days}`, { method: 'POST' }),
  artifactUrl: (id, name, download = false) => `/api/jobs/${id}/artifacts/${name}${download ? '?download=true' : ''}`,

  // XHR so we can report upload progress.
  createJob({ video, audio }, onProgress) {
    return new Promise((resolve, reject) => {
      const form = new FormData()
      if (video) form.append('video', video)
      if (audio) form.append('audio', audio)
      const xhr = new XMLHttpRequest()
      xhr.open('POST', '/api/jobs')
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total)
      xhr.onload = () => {
        let body = {}
        try { body = JSON.parse(xhr.responseText) } catch { /* non-JSON */ }
        if (xhr.status >= 200 && xhr.status < 300) resolve(body)
        else reject(new Error(body.detail || `Upload failed (${xhr.status})`))
      }
      xhr.onerror = () => reject(new Error('Network error - is the backend running on port 8000?'))
      xhr.send(form)
    })
  },
}

export const fmtPct = (v, d = 1) => (v === null || v === undefined ? '–' : `${(v * 100).toFixed(d)}%`)
export const fmtNum = (v, d = 2) => (v === null || v === undefined ? '–' : Number(v).toFixed(d))
export const fmtDate = (iso) => (iso ? new Date(iso).toLocaleString() : '–')
export const prettyLabel = (s) => (s ? String(s).replace(/_/g, ' ') : '–')
