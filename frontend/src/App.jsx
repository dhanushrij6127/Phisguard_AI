import Login from './Login'
import { useState, useEffect } from 'react'

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  PieChart,
  Pie,
  Cell,
  Legend,
} from 'recharts'

import {
  ShieldCheck,
  LayoutDashboard,
  ScanSearch,
  MessageSquareText,
  History,
  ChartNoAxesCombined,
  Settings,
  Bell,
  Search,
  ShieldAlert,
  Activity,
  Globe,
  ArrowUpRight,
  Menu,
  X,
  Link,
  LockKeyhole,
  CircleHelp,
  ChevronRight,
  Trash2,
  Mail,
  LogOut,
} from 'lucide-react'

import './App.css'

const navigation = [
  { label: 'Overview', icon: LayoutDashboard },
  { label: 'URL Scanner', icon: ScanSearch },
  { label: 'SMS Scanner', icon: MessageSquareText },
  { label: 'Email Scanner', icon: Mail },
  { label: 'Scan History', icon: History },
  { label: 'Analytics', icon: ChartNoAxesCombined },
]

const colorMap = {
  Phishing: '#fb7185',
  Smishing: '#f97316',
  Spam: '#fbbf24',
  Legitimate: '#34d399',
}

const pageSubtitles = {
  Overview: 'Monitor suspicious URLs and messages and understand potential online threats.',
  'URL Scanner': 'Check website addresses for potential phishing threats.',
  'SMS Scanner': 'Check text messages for smishing and spam.',
  'Email Scanner': 'Check email content for potential phishing threats.',
  'Scan History': 'Review every URL and SMS scan in one place.',
  Analytics: 'Combined statistics for URL and SMS scans.',
}

/* ---------- Helpers ---------- */

const toPercent = (value) => {
  const number = Number(value)
  if (Number.isNaN(number)) return null
  return number <= 1 ? number * 100 : number
}

const prettify = (text) =>
  String(text)
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())

// Reads model scores whether the backend sends an object or an array

const getModelScores = (result) => {
  const raw =
    result?.probabilities ||
    result?.model_scores ||
    result?.scores ||
    result?.models

  if (!raw) return []

  // SMS API probabilities are already percentages.
  const isClassProbabilities = raw === result?.probabilities

  const formatScore = (value) => {
    if (isClassProbabilities) {
      const number = Number(value)
      return Number.isFinite(number) ? number : 0
    }

    return toPercent(value)
  }

  if (Array.isArray(raw)) {
    return raw.map((item, index) => ({
      name: prettify(item.name || item.model || `Model ${index + 1}`),
      label: item.prediction || item.label || '',
      value: formatScore(
        item.score ?? item.probability ?? item.confidence
      ),
    }))
  }

  return Object.entries(raw).map(([name, value]) => {
    if (value && typeof value === 'object') {
      return {
        name: prettify(name),
        label: value.prediction || value.label || '',
        value: formatScore(
          value.score ?? value.probability ?? value.confidence
        ),
      }
    }

    return {
      name: prettify(name),
      label: '',
      value: formatScore(value),
    }
  })
}

// Reads suspicious indicators whether strings or objects are sent
const getIndicators = (result) => {
  const raw =
    result?.indicators ||
    result?.suspicious_indicators ||
    result?.reasons ||
    []

  if (!Array.isArray(raw)) return []

  return raw
    .map((item) =>
      typeof item === 'string'
        ? item
        : item?.description || item?.name || item?.label || ''
    )
    .filter(Boolean)
}

const getRiskCategory = (result) =>
  result?.risk_category || result?.risk_level || result?.risk || ''

const getStatusClass = (prediction) => {
  if (prediction === 'LEGITIMATE') return 'legitimate'
  if (prediction === 'SPAM') return 'spam'
  return 'phishing' // PHISHING and SMISHING
}

const getResultClass = (prediction) => {
  if (prediction === 'LEGITIMATE') return 'result-safe'
  if (prediction === 'SPAM') return 'result-warning'
  return 'result-danger'
}

const getResultLabel = (prediction) => {
  if (prediction === 'PHISHING') return 'PHISHING DETECTED'
  if (prediction === 'SMISHING') return 'SMISHING DETECTED'
  if (prediction === 'SPAM') return 'SPAM'
  return 'LEGITIMATE'
}

const truncate = (text, length = 90) =>
  text && text.length > length ? `${text.slice(0, length)}…` : text || ''

const getHistoryLabel = (scan) => {
  if (scan.scanType === 'SMS') return truncate(scan.message)
  if (scan.scanType === 'EMAIL') return truncate(scan.email)
  return scan.url
}

function App() {
  const [activePage, setActivePage] = useState('Overview')
  const [currentUser, setCurrentUser] = useState({
  name: 'Demo User',
  email: 'demo@phishguard.local',
})

  // Add this function here
  const handleAuthenticated = (user) => {
    setCurrentUser(user)
  }

  // Display the details returned by the Login component.
  const currentUserName =
    currentUser?.name ||
    currentUser?.username ||
    currentUser?.email?.split('@')[0] ||
    'User'

  const currentUserEmail = currentUser?.email || ''
  const userInitials = currentUserName
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map(part => part[0].toUpperCase())
    .join('') || 'U'
  console.log('PHISHGUARD UPDATED APP IS RUNNING')
  const [url, setUrl] = useState('')
  const [menuOpen, setMenuOpen] = useState(false)
  const [notice, setNotice] = useState('')
  const [loading, setLoading] = useState(false)
  const [scanResult, setScanResult] = useState(null)

  // SMS Scanner state
  const [smsMessage, setSmsMessage] = useState('')
  const [smsLoading, setSmsLoading] = useState(false)
  const [smsResult, setSmsResult] = useState(null)
  const [smsNotice, setSmsNotice] = useState('')

    // Email Scanner state
  const [emailText, setEmailText] = useState('')
  const [emailLoading, setEmailLoading] = useState(false)
  const [emailResult, setEmailResult] = useState(null)
  const [emailNotice, setEmailNotice] = useState('')

  const [searchTerm, setSearchTerm] = useState('')
  const [historyFilter, setHistoryFilter] = useState('All')

  // Load saved scan history (shared by URL and SMS scans)
  const [scanHistory, setScanHistory] = useState(() => {
    try {
      const saved = JSON.parse(
        localStorage.getItem('phishguard_history')
      )
      return Array.isArray(saved) ? saved : []
    } catch {
      return []
    }
  })

  // Save history whenever it changes
  useEffect(() => {
    localStorage.setItem(
      'phishguard_history',
      JSON.stringify(scanHistory)
    )
  }, [scanHistory])

  // Dashboard statistics (URL + SMS)
  const totalScans = scanHistory.length

    const urlScans = scanHistory.filter(
    scan => scan.scanType === 'URL' || !scan.scanType
  ).length

  const emailScans = scanHistory.filter(
    scan => scan.scanType === 'EMAIL'
  ).length

  const smsScans = scanHistory.filter(
    scan => scan.scanType === 'SMS'
  ).length

  const phishingCount = scanHistory.filter(
    scan => scan.prediction === 'PHISHING'
  ).length

  const smishingCount = scanHistory.filter(
    scan => scan.prediction === 'SMISHING'
  ).length

  const threatsDetected = phishingCount + smishingCount

  const suspiciousSpam = scanHistory.filter(
    scan => scan.prediction === 'SPAM'
  ).length

  const legitimateScans = scanHistory.filter(
    scan => scan.prediction === 'LEGITIMATE'
  ).length

  const threatRate = totalScans > 0
    ? ((threatsDetected / totalScans) * 100).toFixed(1)
    : '—'

  // Scan URL through Flask backend
  const handleScan = async (event) => {
    event.preventDefault()

    if (!url.trim()) {
      setNotice('Please enter a URL to continue.')
      return
    }

    setLoading(true)
    setNotice('')
    setScanResult(null)

    try {
      const response = await fetch(
        'http://127.0.0.1:5000/api/scan-url',
        {
          method: 'POST',
          credentials: 'include',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            url: url.trim(),
          }),
        }
      )

      const data = await response.json()
      console.log('LATEST SMS API RESPONSE:', data)

      if (!response.ok) {
        throw new Error(data.error || 'Unable to scan URL.')
      }

      setScanResult(data)

      const newScan = {
        ...data,
        prediction: String(data.prediction).toUpperCase(),
        scanType: 'URL',
        id: `${Date.now()}-${Math.random()}`,
        scannedAt: new Date().toISOString(),
      }

      setScanHistory(previous => [
        newScan,
        ...previous,
      ])

    } catch (error) {
      setNotice(
        error.message || 'Unable to connect to the backend.'
      )
    } finally {
      setLoading(false)
    }
  }

  // Scan SMS through Flask backend
  const handleSmsScan = async (event) => {
    event.preventDefault()

    if (!smsMessage.trim()) {
      setSmsNotice('Please enter an SMS message to continue.')
      return
    }

    setSmsLoading(true)
    setSmsNotice('')
    setSmsResult(null)

    try {
      const response = await fetch(
        'http://127.0.0.1:5000/api/scan-sms',
        {
          method: 'POST',
          credentials: 'include',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            message: smsMessage.trim(),
          }),
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.error || 'Unable to scan SMS.')
      }

      const normalized = {
  ...data,
  ml_prediction: String(data.ml_prediction).toUpperCase(),
  prediction: String(data.final_prediction).toUpperCase(),
  message: smsMessage.trim(),
}
      setSmsResult(normalized)

      const newScan = {
        ...normalized,
        scanType: 'SMS',
        id: `${Date.now()}-${Math.random()}`,
        scannedAt: new Date().toISOString(),
      }

      setScanHistory(previous => [
        newScan,
        ...previous,
      ])

    } catch (error) {
      setSmsNotice(
        error.message || 'Unable to connect to the backend.'
      )
    } finally {
      setSmsLoading(false)
    }
  }

  // Log out and return to the login screen.

  // Scan Email through Flask backend
  const handleEmailScan = async (event) => {
    event.preventDefault()

    if (!emailText.trim()) {
      setEmailNotice('Please enter email content to continue.')
      return
    }

    setEmailLoading(true)
    setEmailNotice('')
    setEmailResult(null)

    try {
      const response = await fetch(
        'http://127.0.0.1:5000/api/scan-email',
        {
          method: 'POST',
          credentials: 'include',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            email: emailText.trim(),
          }),
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.error || 'Unable to scan email.')
      }

      // Convert backend SAFE into the frontend's LEGITIMATE label.
      const normalized = {
        ...data,
        prediction:
          String(data.prediction).toUpperCase() === 'SAFE'
            ? 'LEGITIMATE'
            : String(data.prediction).toUpperCase(),
        email: emailText.trim(),
      }

      setEmailResult(normalized)

      const newScan = {
        ...normalized,
        scanType: 'EMAIL',
        id: `${Date.now()}-${Math.random()}`,
        scannedAt: new Date().toISOString(),
      }

      setScanHistory(previous => [
        newScan,
        ...previous,
      ])

    } catch (error) {
      setEmailNotice(
        error.message || 'Unable to connect to the backend.'
      )
    } finally {
      setEmailLoading(false)
    }
  }

  const handleLogout = () => {
    setCurrentUser(null)
    setActivePage('Overview')
    setMenuOpen(false)

    // Clear temporary scanner state, but preserve scan history.
    setUrl('')
    setNotice('')
    setLoading(false)
    setScanResult(null)
    setSmsMessage('')
    setSmsNotice('')
    setSmsLoading(false)
    setSmsResult(null)
    setEmailText('')
    setEmailNotice('')
    setEmailLoading(false)
    setEmailResult(null)
    setSearchTerm('')
    setHistoryFilter('All')
  }

  // Clear history
  const handleClearHistory = () => {
    if (
      window.confirm(
        'Are you sure you want to clear all scan history?'
      )
    ) {
      setScanHistory([])
      setScanResult(null)
      setSmsResult(null)
      setScanHistory([])
      setScanResult(null)
      setSmsResult(null)
      setEmailResult(null)
      setSearchTerm('')
      setHistoryFilter('All')
      setSearchTerm('')
      setHistoryFilter('All')
    }
  }

  // Date helper
  const getDateKey = (date) => {
    const year = date.getFullYear()
    const month = String(date.getMonth() + 1).padStart(2, '0')
    const day = String(date.getDate()).padStart(2, '0')

    return `${year}-${month}-${day}`
  }

    // Seven-day scan activity (URL, SMS and Email)
  const threatActivity = Array.from(
    { length: 7 },
    (_, index) => {
      const date = new Date()
      date.setDate(date.getDate() - (6 - index))

      const dateKey = getDateKey(date)

      const dayScans = scanHistory.filter(scan => {
        return getDateKey(
          new Date(scan.scannedAt || scan.id)
        ) === dateKey
      })

      return {
        day: date.toLocaleDateString('en-US', {
          weekday: 'short',
        }),
        url: dayScans.filter(
          scan => !scan.scanType || scan.scanType === 'URL'
        ).length,
        sms: dayScans.filter(
          scan => scan.scanType === 'SMS'
        ).length,
        email: dayScans.filter(
          scan => scan.scanType === 'EMAIL'
        ).length,
      }
    }
  )

  // Pie chart data
  const threatDistribution = [
    { name: 'Phishing', value: phishingCount },
    { name: 'Smishing', value: smishingCount },
    { name: 'Spam', value: suspiciousSpam },
    { name: 'Legitimate', value: legitimateScans },
  ].filter(item => item.value > 0)

  // Search and filter history (URL, SMS and Email)
const filteredHistory = scanHistory.filter(scan => {
  const matchesSearch =
    `${scan.url || ''} ${scan.message || ''} ${scan.email || ''}`
      .toLowerCase()
      .includes(searchTerm.toLowerCase())

    const matchesFilter =
      historyFilter === 'All' ||
      scan.prediction === historyFilter.toUpperCase()

    return matchesSearch && matchesFilter
  })

  const formatDate = (date) => {
    const parsed = new Date(date)
    return Number.isNaN(parsed.getTime())
      ? 'Date unavailable'
      : parsed.toLocaleString()
  }

  // SMS result details
  const smsScores = getModelScores(smsResult)
const smsIndicators = getIndicators(smsResult)
const smsRisk = getRiskCategory(smsResult)


// Login temporarily bypassed for local development.

// Show the dashboard after successful login
return (
  <div className="app-shell">

    {/* Sidebar */}
    <aside className={`sidebar ${menuOpen ? 'sidebar-open' : ''}`}>


        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={25} />
          </div>

          <div>
            <h2>PhishGuard<span> AI</span></h2>
            <p>THREAT INTELLIGENCE</p>
          </div>

          <button
            className="mobile-close"
            onClick={() => setMenuOpen(false)}
          >
            <X size={20} />
          </button>
        </div>

        <div className="nav-section">
          <p className="nav-heading">WORKSPACE</p>

          {navigation.map(item => {
            const Icon = item.icon

            return (
              <button
                key={item.label}
                className={`nav-item ${
                  activePage === item.label ? 'active' : ''
                }`}
                onClick={() => {
                  setActivePage(item.label)
                  setMenuOpen(false)
                }}
              >
                <Icon size={19} />
                <span>{item.label}</span>

                {activePage === item.label && (
                  <ChevronRight size={16} />
                )}
              </button>
            )
          })}
        </div>

        <div className="sidebar-bottom">

          <div className="security-card">
            <div className="security-card-icon">
              <LockKeyhole size={18} />
            </div>

            <h3>Stay protected</h3>

            <p>
              Analyze suspicious URLs and messages before you trust them.
            </p>

            <button
              onClick={() => {
                setActivePage('URL Scanner')
                setMenuOpen(false)
              }}
            >
              Open scanner <ArrowUpRight size={15} />
            </button>
          </div>

              

          

          <div className="profile">
            <div className="profile-avatar">{userInitials}</div>

            <div className="profile-details">
              <strong>{currentUserName}</strong>
              <span>{currentUserEmail || 'Personal workspace'}</span>
            </div>
          </div>

          <button
            type="button"
            className="logout-button"
            onClick={handleLogout}
          >
            <LogOut size={17} />
            <span>Logout</span>
          </button>

        </div>
      </aside>

      {/* Mobile overlay */}
      {menuOpen && (
        <button
          className="mobile-overlay"
          aria-label="Close navigation"
          onClick={() => setMenuOpen(false)}
        />
      )}

      {/* Main Content */}
      <main className="main-content">

        {/* Topbar */}
        <header className="topbar">

          <button
            className="menu-button"
            onClick={() => setMenuOpen(true)}
          >
            <Menu size={22} />
          </button>

          <div className="breadcrumb">
            Workspace <span>/</span>
            <strong>{activePage}</strong>
          </div>

          <div className="topbar-actions">

            <div className="system-status">
  <span className="status-dot" />
  Local workspace
</div>

            

            <div className="top-avatar" title={currentUserName}>{userInitials}</div>

          </div>
        </header>

        <div className="page-content">

          {/* Welcome */}
          <section className="welcome-section">

            <div>
              <div className="eyebrow">
                <Activity size={14} />
                SECURITY OVERVIEW
              </div>

              <h1>
                {activePage === 'Overview'
                  ? 'Good to see you.'
                  : activePage}
              </h1>

              <p>{pageSubtitles[activePage]}</p>
            </div>

            <div className="date-label">
              PHISHGUARD AI WORKSPACE
            </div>

          </section>

          {/* URL Scanner page */}
          {activePage === 'URL Scanner' && (
            <section className="scanner-panel">

              <div className="scanner-heading">

                <div className="scanner-icon">
                  <ScanSearch size={22} />
                </div>

                <div>
                  <h2>Scan a suspicious URL</h2>
                  <p>
                    Check a website address for potential phishing threats.
                  </p>
                </div>

                <span className="scanner-tag">
                  URL ANALYSIS
                </span>

              </div>

              <form
                className="scanner-form"
                onSubmit={handleScan}
              >

                <div className="url-input-wrap">
                  <Link size={19} />

                  <input
                    type="text"
                    value={url}
                    onChange={event => {
                      setUrl(event.target.value)
                      setNotice('')
                    }}
                    placeholder="Paste a website URL (e.g. https://example.com)"
                  />
                </div>

                <button
                  type="submit"
                  className="scan-button"
                  disabled={loading}
                >
                  <ScanSearch size={18} />
                  {loading ? 'Analyzing...' : 'Analyze URL'}
                </button>

              </form>

              {notice && (
                <p className="scanner-notice">
                  {notice}
                </p>
              )}

             
{/* URL Scan Result */}
{scanResult && (
  <div
    className={`scan-result ${
      scanResult.prediction === 'PHISHING'
        ? 'result-danger'
        : 'result-safe'
    }`}
  >
    <div className="result-header">
      <div>
        <span className="result-eyebrow">
          ANALYSIS COMPLETE
        </span>
        <h3>URL Scan Result</h3>
      </div>

      <span className="result-status">
        {scanResult.prediction === 'PHISHING'
          ? 'PHISHING DETECTED'
          : 'LEGITIMATE'}
      </span>
    </div>

    <div className="result-url">
      <span>SCANNED URL</span>
      <p>{scanResult.url}</p>
    </div>

    <div className="sms-risk">
      <span>FINAL CLASSIFICATION</span>
      <strong>{scanResult.prediction}</strong>
    </div>

    <div className="sms-risk">
      <span>RANDOM FOREST PREDICTION</span>
      <strong>{scanResult.ml_prediction || scanResult.prediction}</strong>
    </div>

    <div className="sms-risk">
      <span>ASSESSMENT METHOD</span>
      <strong>
        {scanResult.assessment_source || 'Random Forest model'}
      </strong>
    </div>

    <p className="sms-section-title">
      Random Forest model probabilities
    </p>

    <div className="result-probabilities">
      <div className="probability-card phishing-prob">
        <span>Phishing Probability</span>
        <h2>
          {Number(scanResult.phishing_probability).toFixed(2)}%
        </h2>
      </div>

      <div className="probability-card legitimate-prob">
        <span>Legitimate Probability</span>
        <h2>
          {Number(scanResult.legitimate_probability).toFixed(2)}%
        </h2>
      </div>
    </div>

    {scanResult.reasons?.length > 0 && (
      <div className="result-url">
        <span>EXPLANATION</span>
        <ul>
          {scanResult.reasons.map((reason, index) => (
            <li key={index}>{reason}</li>
          ))}
        </ul>
      </div>
    )}

    <p className="result-disclaimer">
      Model-estimated probabilities. The final assessment may
      include additional hostname recognition rules. This result
      does not guarantee that a website is safe or malicious.
    </p>
  </div>
)}
              <div className="scanner-footnote">
                <LockKeyhole size={13} />
                URL-only analysis · Do not enter passwords or private information
              </div>

            </section>
          )}

          {/* SMS Scanner page */}
          {activePage === 'SMS Scanner' && (
            <section className="scanner-panel">

              <div className="scanner-heading">

                <div className="scanner-icon">
                  <MessageSquareText size={22} />
                </div>

                <div>
                  <h2>Scan a suspicious SMS</h2>
                  <p>
                    Check a text message for smishing and spam.
                  </p>
                </div>

                <span className="scanner-tag">
                  SMS ANALYSIS
                </span>

              </div>

              <form
                className="sms-form"
                onSubmit={handleSmsScan}
              >

                <div className="sms-input-wrap">
                  <textarea
  rows={5}
  maxLength={5000}
  value={smsMessage}
  onChange={event => {
    setSmsMessage(event.target.value)
    setSmsNotice('')
  }}
  placeholder="Paste the SMS message here..."
/>
                </div>

                <div className="sms-form-footer">
                  <span className="sms-counter">
  {smsMessage.length} / 5000 characters
</span>

                  <button
                    type="submit"
                    className="scan-button"
                    disabled={smsLoading}
                  >
                    <MessageSquareText size={18} />
                    {smsLoading ? 'Analyzing...' : 'Analyze SMS'}
                  </button>
                </div>

              </form>

              {smsNotice && (
                <p className="scanner-notice">
                  {smsNotice}
                </p>
              )}

              {/* SMS Scan Result */}
              {smsResult && (
                <div
                  className={`scan-result ${getResultClass(smsResult.prediction)}`}
                >

                  <div className="result-header">

                    <div>
                      <span className="result-eyebrow">
                        ANALYSIS COMPLETE
                      </span>

                      <h3>SMS Scan Result</h3>
                    </div>

                    <span className="result-status">
                      {getResultLabel(smsResult.prediction)}
                    </span>

                  </div>

                  <div className="result-url">
                    <span>SCANNED MESSAGE</span>
                    <p>{smsResult.message}</p>
                  </div>

                  {smsRisk && (
                    <div className="sms-risk">
                      <span>RISK CATEGORY</span>
                      <strong>{prettify(smsRisk)}</strong>
                    </div>
                  )}

                  {smsScores.length > 0 && (
                    <>
                      <p className="sms-section-title">Class probabilities</p>

                      <div className="score-grid">
                        {smsScores.map(score => (
                          <div className="score-card" key={score.name}>
                            <span>{score.name}</span>

                            <h2>
                              {score.value === null
                                ? '—'
                                : `${score.value.toFixed(2)}%`}
                            </h2>

                            {score.label && (
                              <small>{score.label}</small>
                            )}

                            <div className="score-bar">
                              <div
                                className="score-bar-fill"
                                style={{
                                  width: `${Math.min(score.value || 0, 100)}%`,
                                }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </>
                  )}

                  <p className="sms-section-title">Suspicious indicators</p>

                  {smsIndicators.length > 0 ? (
                    <div className="indicator-list">
                      {smsIndicators.map((indicator, index) => (
                        <span className="indicator-chip" key={`${indicator}-${index}`}>
                          {indicator}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p className="indicator-empty">
                      No suspicious indicators were reported.
                    </p>
                  )}

                  <p className="result-disclaimer">
                    Model-estimated results. This analysis does not
                    guarantee that a message is safe or malicious.
                  </p>

                </div>
              )}

              <div className="scanner-footnote">
                <LockKeyhole size={13} />
                Message-only analysis · Do not paste OTPs, passwords or private information
              </div>

            </section>
          )}

          {/* Overview: statistics and charts */}


          {/* Email Scanner page */}
          {activePage === 'Email Scanner' && (
            <section className="scanner-panel">

              <div className="scanner-heading">
                <div className="scanner-icon">
                  <Mail size={22} />
                </div>

                <div>
                  <h2>Scan a suspicious Email</h2>
                  <p>
                    Check email content for potential phishing threats.
                  </p>
                </div>

                <span className="scanner-tag">
                  EMAIL ANALYSIS
                </span>
              </div>

              <form
                className="sms-form"
                onSubmit={handleEmailScan}
              >
                <div className="sms-input-wrap">
                  <textarea
                    rows={8}
                    maxLength={20000}
                    value={emailText}
                    onChange={event => {
                      setEmailText(event.target.value)
                      setEmailNotice('')
                    }}
                    placeholder="Paste the email subject and message content here..."
                  />
                </div>

                <div className="sms-form-footer">
                  <span className="sms-counter">
                    {emailText.length} / 20000 characters
                  </span>

                  <button
                    type="submit"
                    className="scan-button"
                    disabled={emailLoading}
                  >
                    <Mail size={18} />
                    {emailLoading ? 'Analyzing...' : 'Analyze Email'}
                  </button>
                </div>
              </form>

              {emailNotice && (
                <p className="scanner-notice">
                  {emailNotice}
                </p>
              )}

              {/* Email Scan Result */}
              {emailResult && (
                <div
                  className={`scan-result ${
                    getResultClass(emailResult.prediction)
                  }`}
                >
                  <div className="result-header">
                    <div>
                      <span className="result-eyebrow">
                        ANALYSIS COMPLETE
                      </span>
                      <h3>Email Scan Result</h3>
                    </div>

                    <span className="result-status">
                      {getResultLabel(emailResult.prediction)}
                    </span>
                  </div>

                  <div className="result-url">
                    <span>SCANNED EMAIL CONTENT</span>
                    <p>{emailResult.email}</p>
                  </div>

                  <div className="sms-risk">
                    <span>RISK LEVEL</span>
                    <strong>{emailResult.risk_level}</strong>
                  </div>

                  <div className="result-url">
                    <span>ANALYSIS MESSAGE</span>
                    <p>{emailResult.message}</p>
                  </div>

                  <p className="result-disclaimer">
                    Model-based results. This analysis does not
                    guarantee that an email is safe or malicious.
                  </p>
                </div>
              )}

              <div className="scanner-footnote">
                <LockKeyhole size={13} />
                Email-only analysis · Do not paste passwords, OTPs or private information
              </div>

            </section>
          )}

          {activePage === 'Overview' && (
            <>
              <section className="stats-grid">

                <div className="stat-card">
                  <div className="stat-top">
                    <span>Total scans</span>
                    <div className="stat-icon blue">
                      <Globe size={19} />
                    </div>
                  </div>
                  <h2>{totalScans}</h2>
                  <p>{urlScans} URL · {smsScans} SMS</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top">
                    <span>Threats detected</span>
                    <div className="stat-icon red">
                      <ShieldAlert size={19} />
                    </div>
                  </div>
                  <h2>{threatsDetected}</h2>
                  <p>Phishing and smishing</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top">
                    <span>Legitimate</span>
                    <div className="stat-icon green">
                      <ShieldCheck size={19} />
                    </div>
                  </div>
                  <h2>{legitimateScans}</h2>
                  <p>URLs and messages classified as legitimate</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top">
                    <span>Threat rate</span>
                    <div className="stat-icon purple">
                      <ChartNoAxesCombined size={19} />
                    </div>
                  </div>
                  <h2>
                    {totalScans > 0 ? `${threatRate}%` : '—'}
                  </h2>
                  <p>Threats / total scans</p>
                </div>

              </section>

              <section className="dashboard-grid">

                <div className="panel chart-panel">

                  <div className="panel-heading">
                    <div>
                      <h3>Scan activity</h3>
                      <p>URL and SMS scans over the last 7 days</p>
                    </div>

                    <span className="period-label">
                      LAST 7 DAYS
                    </span>
                  </div>

                  {totalScans === 0 ? (
                    <div className="empty-chart">
                      <div className="empty-chart-icon">
                        <ChartNoAxesCombined size={25} />
                      </div>
                      <h4>No scan activity yet</h4>
                      <p>Your activity chart will appear here after scans.</p>
                    </div>
                  ) : (
                    <div className="analytics-chart">
                      <ResponsiveContainer width="100%" height={300}>
                        <BarChart data={threatActivity}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#263244" />
                          <XAxis dataKey="day" stroke="#94a3b8" />
                          <YAxis allowDecimals={false} stroke="#94a3b8" />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: '#111827',
                              border: '1px solid #334155',
                              borderRadius: '10px',
                              color: '#fff',
                            }}
                          />
                          <Legend />
                          <Bar
                            dataKey="url"
                            name="URL"
                            stackId="scans"
                            fill="#38bdf8"
                            isAnimationActive={false}
                          />
                          <Bar
                            dataKey="sms"
                            name="SMS"
                            stackId="scans"
                            fill="#a78bfa"
                            radius={[6, 6, 0, 0]}
                            isAnimationActive={false}
                          />

                                                    <Bar
                            dataKey="email"
                            name="Email"
                            stackId="scans"
                            fill="#34d399"
                            radius={[6, 6, 0, 0]}
                            isAnimationActive={false}
                          />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                </div>

                <div className="panel distribution-panel">

                  <div className="panel-heading">
                    <div>
                      <h3>Classification distribution</h3>
                      <p>URL and SMS scan outcomes</p>
                    </div>
                  </div>

                  {totalScans === 0 ? (
                    <div className="distribution-empty">
                      <div className="empty-ring">
                        <ShieldCheck size={30} />
                      </div>
                      <h4>Waiting for scan data</h4>
                      <p>Results will be grouped by classification.</p>
                    </div>
                  ) : (
                    <div className="analytics-chart">
                      <ResponsiveContainer width="100%" height={300}>
                        <PieChart>
                          <Pie
                            data={threatDistribution}
                            dataKey="value"
                            nameKey="name"
                            cx="50%"
                            cy="50%"
                            outerRadius={90}
                            innerRadius={55}
                            paddingAngle={4}
                            isAnimationActive={false}
                          >
                            {threatDistribution.map(entry => (
                              <Cell
                                key={entry.name}
                                fill={colorMap[entry.name]}
                              />
                            ))}
                          </Pie>
                          <Tooltip />
                          <Legend />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                </div>

              </section>
            </>
          )}

          {/* Analytics page */}
          {activePage === 'Analytics' && (
            <section className="panel chart-panel">

              <div className="panel-heading">
                <div>
                  <h3>Security analytics</h3>
                  <p>Combined URL and SMS scan statistics</p>
                </div>
              </div>

              <div className="stats-grid">

                <div className="stat-card">
                  <div className="stat-top"><span>Total scans</span></div>
                  <h2>{totalScans}</h2>
                  <p>{urlScans} URL · {smsScans} SMS</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top"><span>Phishing / smishing</span></div>
                  <h2>{threatsDetected}</h2>
                  <p>{phishingCount} phishing · {smishingCount} smishing</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top"><span>Spam</span></div>
                  <h2>{suspiciousSpam}</h2>
                  <p>Unwanted messages</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top"><span>Legitimate</span></div>
                  <h2>{legitimateScans}</h2>
                  <p>Classified as safe</p>
                </div>

              </div>

              {totalScans === 0 ? (
                <div className="empty-chart">
                  <h4>No analytics available yet</h4>
                  <p>Complete URL or SMS scans to populate these statistics.</p>
                </div>
              ) : (
                <div className="analytics-chart">
                  <ResponsiveContainer width="100%" height={300}>
                    <PieChart>
                      <Pie
                        data={threatDistribution}
                        dataKey="value"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        outerRadius={110}
                        innerRadius={60}
                        paddingAngle={4}
                        isAnimationActive={false}
                      >
                        {threatDistribution.map(entry => (
                          <Cell
                            key={entry.name}
                            fill={colorMap[entry.name]}
                          />
                        ))}
                      </Pie>
                      <Tooltip />
                      <Legend />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              )}

            </section>
          )}

          {/* Shared scan history */}
          {(activePage === 'Scan History' || activePage === 'Overview') && (
            <section className="panel history-panel">

              <div className="panel-heading">

                <div>
                  <h3>
                    {activePage === 'Scan History'
                      ? 'All Scan History'
                      : 'Recent scans'}
                  </h3>
                  <p>Your latest URL and SMS analysis results</p>
                </div>

                {activePage === 'Scan History' ? (
                  <button
                    className="danger-button"
                    onClick={handleClearHistory}
                    disabled={scanHistory.length === 0}
                  >
                    <Trash2 size={15} />
                    Clear History
                  </button>
                ) : (
                  <button
                    className="text-button"
                    onClick={() => setActivePage('Scan History')}
                  >
                    View history <ArrowUpRight size={15} />
                  </button>
                )}

              </div>

              {activePage === 'Scan History' && (
                <div className="history-toolbar">

                  <div className="history-search">
                    <Search size={18} />
                    <input
                      type="text"
                      placeholder="Search URL or message..."
                      value={searchTerm}
                      onChange={event => setSearchTerm(event.target.value)}
                    />
                  </div>

                  <div className="history-filters">
                    {['All', 'Phishing', 'Smishing', 'Spam', 'Legitimate'].map(filter => (
                      <button
                        key={filter}
                        className={`filter-button ${
                          historyFilter === filter ? 'selected' : ''
                        }`}
                        onClick={() => setHistoryFilter(filter)}
                      >
                        {filter}
                      </button>
                    ))}
                  </div>

                </div>
              )}

              {scanHistory.length === 0 ? (
                <div className="history-empty">
                  <div className="history-icon">
                    <Search size={22} />
                  </div>
                  <div>
                    <h4>No scans yet</h4>
                    <p>Your URL, SMS and Email analysis history will appear here.</p>
                  </div>
                </div>
              ) : activePage === 'Scan History' && filteredHistory.length === 0 ? (
                <div className="history-empty">
                  <div className="history-icon">
                    <Search size={22} />
                  </div>
                  <div>
                    <h4>No matching scans</h4>
                    <p>Try another search or filter.</p>
                  </div>
                </div>
              ) : (
                <div className="scan-history-list">

                  {(activePage === 'Scan History'
                    ? filteredHistory
                    : scanHistory.slice(0, 5)
                  ).map(scan => (
                    <div
                      className="history-row"
                      key={scan.id}
                    >

                      <div>
                        <strong>
                          {scan.scanType || 'URL'} · {getHistoryLabel(scan)}
                        </strong>
                        <p>
                          {formatDate(scan.scannedAt || scan.id)}
                        </p>
                      </div>

                      <span
                        className={`history-status ${getStatusClass(scan.prediction)}`}
                      >
                        {scan.prediction}
                      </span>

                    </div>
                  ))}

                </div>
              )}

            </section>
          )}

          {/* Footer */}
          <footer className="footer">
            <span>© 2026 PhishGuard AI</span>
            <span>
              <span className="status-dot" />
              Protection workspace
            </span>
          </footer>

        </div>
      </main>
    </div>
  )
}

export default App