import { useEffect, useRef, useState } from 'react'
import { fmtPct, prettyLabel } from '../services/api.js'

export const BEHAVIOR_COLORS = {
  Standing: 'var(--b-standing)', Lying_Down: 'var(--b-lying)', Foraging: 'var(--b-foraging)',
  Drinking_Water: 'var(--b-drinking)', Rumination: 'var(--b-rumination)', unknown: 'var(--muted)',
}

export function Stat({ label, value, sub }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  )
}

const STATUS_TONE = {
  completed: 'ok', running: 'info', queued: 'muted', failed: 'danger', not_provided: 'muted',
  sent: 'ok', test: 'ok', not_configured: 'warn', cooldown: 'warn', duplicate: 'muted', not_triggered: 'muted',
}
export function StatusBadge({ status }) {
  return <span className={`badge ${STATUS_TONE[status] || 'muted'}`}>{prettyLabel(status)}</span>
}

export function Badge({ tone = 'muted', children }) {
  return <span className={`badge ${tone}`}>{children}</span>
}

export function Progress({ value }) {
  return <div className="progress"><div style={{ width: `${Math.round((value || 0) * 100)}%` }} /></div>
}

export function Card({ title, actions, children }) {
  return (
    <section className="card">
      {(title || actions) && <div className="card-head"><h2>{title}</h2>{actions}</div>}
      {children}
    </section>
  )
}

export function BarList({ items, colorFor = () => 'var(--primary)', format = (v) => fmtPct(v) }) {
  const max = Math.max(1e-9, ...items.map((i) => i.value))
  return (
    <div>
      {items.map((i) => (
        <div className="bar-row" key={i.label}>
          <span>{prettyLabel(i.label)}</span>
          <div className="bar-track"><div className="bar-fill" style={{ width: `${(i.value / max) * 100}%`, background: colorFor(i.label) }} /></div>
          <span className="num" style={{ textAlign: 'right' }}>{format(i.value)}</span>
        </div>
      ))}
    </div>
  )
}

// Responsive SVG line chart: series = [{name, color, points:[{x,y}]}]
export function LineChart({ series, height = 180, yMax, yLabel, xLabel = 'time (s)', thresholds = [] }) {
  const ref = useRef(null)
  const [w, setW] = useState(600)
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(280, e.contentRect.width)))
    if (ref.current) ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  const pad = { l: 38, r: 10, t: 10, b: 26 }
  const xs = series.flatMap((s) => s.points.map((p) => p.x))
  const ys = series.flatMap((s) => s.points.map((p) => p.y)).filter((v) => v !== null && v !== undefined)
  const xMin = Math.min(0, ...xs), xMax = Math.max(1, ...xs)
  const top = yMax ?? Math.max(1, ...ys)
  const X = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * (w - pad.l - pad.r)
  const Y = (y) => pad.t + (1 - y / (top || 1)) * (height - pad.t - pad.b)
  const ticks = [0, top / 2, top]
  return (
    <div ref={ref}>
      <svg className="chart" viewBox={`0 0 ${w} ${height}`} role="img" aria-label={yLabel}>
        {ticks.map((t) => (
          <g key={t}>
            <line className="grid-line" x1={pad.l} x2={w - pad.r} y1={Y(t)} y2={Y(t)} />
            <text x={pad.l - 6} y={Y(t) + 4} textAnchor="end">{Number.isInteger(t) ? t : t.toFixed(2)}</text>
          </g>
        ))}
        {thresholds.map((t) => (
          <line key={t.value} x1={pad.l} x2={w - pad.r} y1={Y(t.value)} y2={Y(t.value)} stroke={t.color} strokeDasharray="4 4" />
        ))}
        {series.map((s) => {
          const pts = s.points.filter((p) => p.y !== null && p.y !== undefined)
          if (!pts.length) return null
          const d = pts.map((p, i) => `${i ? 'L' : 'M'}${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(' ')
          return (
            <g key={s.name}>
              <path d={d} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" />
              {pts.length < 40 && pts.map((p, i) => <circle key={i} cx={X(p.x)} cy={Y(p.y)} r="2.5" fill={s.color} />)}
            </g>
          )
        })}
        <text x={w - pad.r} y={height - 6} textAnchor="end">{xLabel}</text>
        <text x={pad.l} y={height - 6}>{xMin.toFixed(0)}</text>
      </svg>
      <div className="legend">
        {series.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}
        {thresholds.map((t) => <span key={t.label}><i style={{ background: t.color }} />{t.label}</span>)}
      </div>
    </div>
  )
}

// Stacked area-ish bars of behaviour counts over time
export function StackedBars({ rows, keys, height = 160 }) {
  const ref = useRef(null)
  const [w, setW] = useState(600)
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(280, e.contentRect.width)))
    if (ref.current) ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  if (!rows.length) return <div className="empty">No observations</div>
  const pad = { l: 30, r: 6, t: 8, b: 22 }
  const max = Math.max(1, ...rows.map((r) => keys.reduce((s, k) => s + (r[k] || 0), 0)))
  const bw = (w - pad.l - pad.r) / rows.length
  return (
    <div ref={ref}>
      <svg className="chart" viewBox={`0 0 ${w} ${height}`}>
        <line className="grid-line" x1={pad.l} x2={w - pad.r} y1={height - pad.b} y2={height - pad.b} />
        <text x={pad.l - 4} y={pad.t + 8} textAnchor="end">{max}</text>
        <text x={pad.l - 4} y={height - pad.b} textAnchor="end">0</text>
        {rows.map((r, i) => {
          let acc = 0
          return keys.map((k) => {
            const v = r[k] || 0
            if (!v) return null
            const h = (v / max) * (height - pad.t - pad.b)
            const y = height - pad.b - acc - h
            acc += h
            return <rect key={`${i}-${k}`} x={pad.l + i * bw} y={y} width={Math.max(1, bw - 1)} height={h} fill={BEHAVIOR_COLORS[k] || 'var(--muted)'} />
          })
        })}
        <text x={w - pad.r} y={height - 6} textAnchor="end">time (s) → {rows[rows.length - 1].time_s}</text>
      </svg>
      <div className="legend">{keys.map((k) => <span key={k}><i style={{ background: BEHAVIOR_COLORS[k] }} />{prettyLabel(k)}</span>)}</div>
    </div>
  )
}

export function ConfusionMatrix({ cm }) {
  if (!cm) return null
  const n = cm.labels.length
  const max = Math.max(1, ...cm.matrix.flat())
  return (
    <div className="table-wrap">
      <div className="cm" style={{ gridTemplateColumns: `auto repeat(${n}, minmax(46px, auto))` }}>
        <div className="h">true \ pred</div>
        {cm.labels.map((l) => <div key={l} className="h">{prettyLabel(l)}</div>)}
        {cm.matrix.map((row, i) => [
          <div key={`l${i}`} className="h" style={{ textAlign: 'right' }}>{prettyLabel(cm.labels[i])}</div>,
          ...row.map((v, j) => (
            <div key={`${i}-${j}`} style={{
              background: i === j ? `rgba(46,125,50,${0.12 + 0.6 * v / max})` : v ? `rgba(179,38,30,${0.08 + 0.5 * v / max})` : 'var(--surface-2)',
            }}>{v}</div>
          )),
        ])}
      </div>
    </div>
  )
}

export function PerClassTable({ perClass }) {
  if (!perClass) return null
  return (
    <div className="table-wrap">
      <table>
        <thead><tr><th>Class</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th><th className="num">Support</th></tr></thead>
        <tbody>
          {Object.entries(perClass).map(([k, v]) => (
            <tr key={k}><td>{prettyLabel(k)}</td><td className="num">{v.precision.toFixed(3)}</td><td className="num">{v.recall.toFixed(3)}</td>
              <td className="num">{v.f1.toFixed(3)}</td><td className="num">{v.support}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function usePoll(fn, deps, intervalMs, active = true) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => {
    let stop = false, timer
    const tick = async () => {
      try { const d = await fn(); if (!stop) { setData(d); setError(null) } }
      catch (e) { if (!stop) setError(e.message) }
      if (!stop && active && intervalMs) timer = setTimeout(tick, intervalMs)
    }
    tick()
    return () => { stop = true; clearTimeout(timer) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, active])
  return [data, error, setData]
}
