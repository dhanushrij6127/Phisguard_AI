
import { useState } from 'react'
import { ShieldCheck, Mail, Lock, User, Eye, EyeOff } from 'lucide-react'
import './Login.css'

function Login({ onAuthenticated }) {
  const [isRegister, setIsRegister] = useState(false)
  const [showPassword, setShowPassword] = useState(false)

  const [formData, setFormData] = useState({
    name: '',
    email: '',
    password: ''
  })

  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const handleChange = (e) => {
    setFormData({
      ...formData,
      [e.target.name]: e.target.value
    })
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')

    if (!formData.email.trim() || !formData.password) {
      setError('Please enter your email and password.')
      return
    }

    if (isRegister && !formData.name.trim()) {
      setError('Please enter your name.')
      return
    }

    if (isRegister && formData.password.length < 8) {
      setError('Password must be at least 8 characters.')
      return
    }

    setLoading(true)

    try {
      const endpoint = isRegister
        ? 'http://127.0.0.1:5001/api/auth/register'
        : 'http://127.0.0.1:5001/api/auth/login'

      const payload = isRegister
        ? {
            name: formData.name.trim(),
            email: formData.email.trim(),
            password: formData.password
          }
        : {
            email: formData.email.trim(),
            password: formData.password
          }

      const response = await fetch(endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        credentials: 'include',
        body: JSON.stringify(payload)
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.message || data.error || 'Authentication failed.'
        )
      }

      if (data.user && onAuthenticated) {
        onAuthenticated(data.user)
      } else {
        throw new Error('Authentication succeeded, but user details were not returned.')
      }

    } catch (err) {
      setError(
        err.message || 'Unable to connect to the server. Please try again.'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="login-page">
      <div className="login-card">

        <div className="login-logo">
          <div className="logo-icon">
            <ShieldCheck size={32} />
          </div>

          <h1>PhishGuard <span>AI</span></h1>
          <p>Your intelligent phishing protection</p>
        </div>

        <div className="login-heading">
          <h2>{isRegister ? 'Create Account' : 'Welcome Back'}</h2>

          <p>
            {isRegister
              ? 'Create an account to protect yourself from online threats.'
              : 'Sign in to continue to your security dashboard.'}
          </p>
        </div>

        <form onSubmit={handleSubmit}>

          {isRegister && (
            <div className="login-input-group">
              <label>Full Name</label>

              <div className="login-input-wrapper">
                <User size={18} />

                <input
                  type="text"
                  name="name"
                  placeholder="Enter your name"
                  value={formData.name}
                  onChange={handleChange}
                  autoComplete="name"
                />
              </div>
            </div>
          )}

          <div className="login-input-group">
            <label>Email Address</label>

            <div className="login-input-wrapper">
              <Mail size={18} />

              <input
                type="email"
                name="email"
                placeholder="Enter your email"
                value={formData.email}
                onChange={handleChange}
                autoComplete="email"
              />
            </div>
          </div>

          <div className="login-input-group">
            <label>Password</label>

            <div className="login-input-wrapper">
              <Lock size={18} />

              <input
                type={showPassword ? 'text' : 'password'}
                name="password"
                placeholder="Enter your password"
                value={formData.password}
                onChange={handleChange}
                autoComplete={isRegister ? 'new-password' : 'current-password'}
              />

              <button
                type="button"
                className="password-toggle"
                onClick={() => setShowPassword(!showPassword)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
              >
                {showPassword
                  ? <EyeOff size={18} />
                  : <Eye size={18} />}
              </button>
            </div>
          </div>

          {error && (
            <p className="login-error">
              {error}
            </p>
          )}

          <button
            type="submit"
            className="login-submit"
            disabled={loading}
          >
            {loading
              ? 'Please wait...'
              : isRegister
                ? 'Create Account'
                : 'Sign In'}
          </button>

        </form>

        <div className="login-switch">
          {isRegister
            ? 'Already have an account?'
            : "Don't have an account?"}

          <button
            type="button"
            onClick={() => {
              setIsRegister(!isRegister)
              setError('')
              setShowPassword(false)
            }}
          >
            {isRegister ? 'Sign In' : 'Register'}
          </button>
        </div>

        <div className="login-footer">
          <ShieldCheck size={15} />
          <span>Protected by PhishGuard AI</span>
        </div>

      </div>
    </div>
  )
}

export default Login


