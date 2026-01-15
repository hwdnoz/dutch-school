import { useState, useEffect } from 'react'
import { Link } from 'react-router-dom'
import './Admin.css'

const API_URL = 'http://localhost:8000'

function Admin() {
  const [currentModel, setCurrentModel] = useState('')
  const [availableModels, setAvailableModels] = useState([])
  const [loading, setLoading] = useState(false)
  const [message, setMessage] = useState('')
  const [backendStatus, setBackendStatus] = useState('checking')

  useEffect(() => {
    fetchModelConfig()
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

  const fetchModelConfig = async () => {
    try {
      const response = await fetch(`${API_URL}/model`)
      if (response.ok) {
        const data = await response.json()
        setCurrentModel(data.current_model)
        setAvailableModels(data.available_models)
      }
    } catch (error) {
      console.error('Error fetching model config:', error)
      setMessage('Error loading model configuration')
    }
  }

  const handleModelChange = async (e) => {
    const selectedModel = e.target.value
    setLoading(true)
    setMessage('')

    try {
      const response = await fetch(`${API_URL}/model`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ model: selectedModel })
      })

      if (response.ok) {
        const data = await response.json()
        setCurrentModel(selectedModel)
        setMessage(`Model updated to ${selectedModel}`)
      } else {
        const error = await response.json()
        setMessage(`Error: ${error.detail}`)
      }
    } catch (error) {
      console.error('Error updating model:', error)
      setMessage('Error updating model. Make sure the backend is running.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="admin-container">
      <div className="admin-header">
        <h1>Admin Panel</h1>
        <Link to="/" className="back-link">Back to Chat</Link>
      </div>

      {backendStatus === 'disconnected' && (
        <div className="status-message error">
          Backend not connected. Please start the Python server.
        </div>
      )}

      {backendStatus === 'connected' && (
        <div className="status-message success">
          Backend connected
        </div>
      )}

      <div className="admin-content">
        <div className="section">
          <h2>Model Selection</h2>
          <p>Choose which model to use for the Dutch chatbot:</p>

          <div className="model-selector">
            <label htmlFor="model-dropdown">Current Model:</label>
            <select
              id="model-dropdown"
              value={currentModel}
              onChange={handleModelChange}
              disabled={loading || backendStatus === 'disconnected'}
            >
              <option value="">Select a model...</option>
              {availableModels.map((model) => (
                <option key={model} value={model}>
                  {model}
                </option>
              ))}
            </select>
          </div>

          {loading && <div className="loading-indicator">Loading model...</div>}
          {message && (
            <div className={`message ${message.includes('Error') ? 'error' : 'success'}`}>
              {message}
            </div>
          )}
        </div>

        <div className="section info">
          <h3>Available Models:</h3>
          <ul>
            <li>
              <strong>google/flan-t5-base</strong> - FLAN-T5 base model, good for instruction following
            </li>
            <li>
              <strong>yhavinga/t5-base-dutch</strong> - T5 base model specifically trained on Dutch text
            </li>
          </ul>
        </div>
      </div>
    </div>
  )
}

export default Admin
