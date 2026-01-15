import { useState, useEffect } from 'react'
import { Link } from 'react-router-dom'
import './App.css'

const API_URL = 'http://localhost:8000'

function App() {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: 'Hallo! Ik ben je Nederlandse taalassistent. Typ iets in het Nederlands en ik zal je helpen met grammatica en woordenschat!' }
  ])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [backendStatus, setBackendStatus] = useState('checking')

  // Check if backend is running
  useEffect(() => {
    checkBackendHealth()
  }, [])

  const checkBackendHealth = async () => {
    try {
      const response = await fetch(`${API_URL}/health`)
      if (response.ok) {
        setBackendStatus('connected')
      } else {
        setBackendStatus('error')
      }
    } catch (error) {
      setBackendStatus('disconnected')
    }
  }

  const handleSendMessage = async () => {
    if (!input.trim() || loading) return

    const userMessage = { role: 'user', content: input }
    setMessages(prev => [...prev, userMessage])
    const userInput = input
    setInput('')
    setLoading(true)

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ message: userInput })
      })

      if (!response.ok) {
        throw new Error(`API error: ${response.status}`)
      }

      const data = await response.json()

      const assistantMessage = {
        role: 'assistant',
        content: data.response
      }

      setMessages(prev => [...prev, assistantMessage])
    } catch (error) {
      console.error('Error:', error)
      const errorMessage = {
        role: 'assistant',
        content: `Fout: Kan niet verbinden met de backend. Zorg ervoor dat de Python server draait op ${API_URL}`
      }
      setMessages(prev => [...prev, errorMessage])
    } finally {
      setLoading(false)
    }
  }

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSendMessage()
    }
  }

  return (
    <div className="chat-container">
      <div className="chat-header">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', width: '100%' }}>
          <div>
            <h1>🇳🇱 Nederlandse Chatbot</h1>
            <p>Oefen je Nederlands - Ik corrigeer je fouten! (AI backend op je computer)</p>
          </div>
          <Link to="/admin" style={{
            padding: '10px 20px',
            backgroundColor: '#4a90e2',
            color: 'white',
            textDecoration: 'none',
            borderRadius: '5px',
            fontSize: '0.9em'
          }}>
            Admin
          </Link>
        </div>
        {backendStatus === 'disconnected' && (
          <div style={{ color: '#ff6b6b', fontSize: '0.85em', marginTop: '5px' }}>
            ⚠️ Backend niet verbonden. Start de Python server in /backend
          </div>
        )}
        {backendStatus === 'connected' && (
          <div style={{ color: '#51cf66', fontSize: '0.85em', marginTop: '5px' }}>
            ✓ Backend verbonden
          </div>
        )}
      </div>

      <div className="messages-container">
        {messages.map((message, index) => (
          <div key={index} className={`message ${message.role}`}>
            <div className="message-content">
              {message.content}
            </div>
          </div>
        ))}
        {loading && (
          <div className="message assistant">
            <div className="message-content loading">
              <span className="dot"></span>
              <span className="dot"></span>
              <span className="dot"></span>
            </div>
          </div>
        )}
      </div>

      <div className="input-container">
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyPress={handleKeyPress}
          placeholder="Typ iets in het Nederlands..."
          disabled={loading || backendStatus === 'disconnected'}
          rows="2"
        />
        <button
          onClick={handleSendMessage}
          disabled={loading || !input.trim() || backendStatus === 'disconnected'}
        >
          Verstuur
        </button>
      </div>
    </div>
  )
}

export default App
