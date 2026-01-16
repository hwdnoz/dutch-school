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
  const [evaluating, setEvaluating] = useState(false)
  const [evaluations, setEvaluations] = useState([])
  const [evaluationMessage, setEvaluationMessage] = useState('')

  useEffect(() => {
    fetchModelConfig()
    checkBackendHealth()
    fetchEvaluations()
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

  const fetchEvaluations = async () => {
    try {
      const response = await fetch(`${API_URL}/evaluations`)
      if (response.ok) {
        const data = await response.json()
        setEvaluations(data.evaluations)
      }
    } catch (error) {
      console.error('Error fetching evaluations:', error)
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

  const handleEvaluate = async () => {
    setEvaluating(true)
    setEvaluationMessage('Running evaluation... This may take a few minutes.')

    try {
      const response = await fetch(`${API_URL}/evaluate`, {
        method: 'POST',
      })

      if (response.ok) {
        setEvaluationMessage('Evaluation started. Results will appear below when complete.')

        // Poll for new evaluations every 5 seconds
        const pollInterval = setInterval(async () => {
          await fetchEvaluations()
        }, 5000)

        // Stop polling after 5 minutes
        setTimeout(() => {
          clearInterval(pollInterval)
          setEvaluating(false)
          fetchEvaluations()
        }, 300000)
      } else {
        const error = await response.json()
        setEvaluationMessage(`Error: ${error.detail}`)
        setEvaluating(false)
      }
    } catch (error) {
      console.error('Error running evaluation:', error)
      setEvaluationMessage('Error running evaluation. Make sure the backend is running.')
      setEvaluating(false)
    }
  }

  const getScoreSummary = (evaluationResults) => {
    const scores = {}
    evaluationResults.forEach(result => {
      const evaluatorName = result.evaluator.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())
      const avgPct = result.summary?.average_percentage
      if (avgPct !== undefined) {
        scores[evaluatorName] = avgPct
      }
    })
    return scores
  }

  const formatDate = (isoString) => {
    const date = new Date(isoString)
    return date.toLocaleString()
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

        <div className="section">
          <h2>Model Evaluation</h2>
          <p>Run evaluations to test model performance on Dutch language tasks:</p>

          <button
            className="evaluate-button"
            onClick={handleEvaluate}
            disabled={evaluating || backendStatus === 'disconnected'}
          >
            {evaluating ? 'Evaluating...' : 'Run Evaluation'}
          </button>

          {evaluationMessage && (
            <div className={`message ${evaluationMessage.includes('Error') ? 'error' : 'info'}`}>
              {evaluationMessage}
            </div>
          )}
        </div>

        <div className="section">
          <h2>Past Evaluations</h2>
          {evaluations.length === 0 ? (
            <p className="no-data">No evaluations yet. Run your first evaluation above!</p>
          ) : (
            <div className="evaluations-list">
              {evaluations.map((evaluation) => {
                const scores = getScoreSummary(evaluation.evaluation_results)
                return (
                  <div key={evaluation.id} className="evaluation-card">
                    <div className="evaluation-header">
                      <h3>{evaluation.model_name}</h3>
                      <span className="evaluation-date">{formatDate(evaluation.created_at)}</span>
                    </div>
                    <div className="evaluation-info">
                      <p><strong>Test Cases:</strong> {evaluation.total_test_cases}</p>
                    </div>
                    <div className="evaluation-scores">
                      <h4>Scores:</h4>
                      {Object.entries(scores).map(([evaluator, score]) => (
                        <div key={evaluator} className="score-item">
                          <span className="score-label">{evaluator}:</span>
                          <span className={`score-value ${score >= 80 ? 'good' : score >= 50 ? 'medium' : 'poor'}`}>
                            {score.toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                    <details className="evaluation-details">
                      <summary>View Raw Results</summary>
                      <pre className="raw-results">
                        {JSON.stringify(evaluation.evaluation_results, null, 2)}
                      </pre>
                    </details>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default Admin
