import { NavLink, Navigate, Route, Routes } from 'react-router-dom'
import Overview from './pages/Overview.jsx'
import NewAnalysis from './pages/NewAnalysis.jsx'
import Jobs from './pages/Jobs.jsx'
import JobPage from './pages/JobPage.jsx'
import Alerts from './pages/Alerts.jsx'

const NAV = [
  { to: '/', label: 'Overview', icon: '◉', end: true },
  { to: '/new', label: 'New analysis', icon: '＋' },
  { to: '/jobs', label: 'Analysis jobs', icon: '☰' },
  { to: '/alerts', label: 'Alerts', icon: '⚑' },
]

export default function App() {
  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">🐄</div>
          <div>CowCareAI<small>sensor-free cattle monitoring</small></div>
        </div>
        <nav className="nav">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end}>
              <span className="nav-icon">{n.icon}</span>{n.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot">
          Research prototype. Outputs are monitoring cues, not veterinary diagnoses.
        </div>
      </aside>
      <main className="main">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/new" element={<NewAnalysis />} />
          <Route path="/jobs" element={<Jobs />} />
          <Route path="/jobs/:id" element={<JobPage />} />
          <Route path="/jobs/:id/:tab" element={<JobPage />} />
          <Route path="/alerts" element={<Alerts />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  )
}
