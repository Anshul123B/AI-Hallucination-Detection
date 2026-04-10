import React, { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();

    if (!question.trim()) {
      setError("Please enter a question");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await axios.post("http://127.0.0.1:8000/analyze", {
        question: question,
      });

      setResult(response.data);
      setQuestion("");
    } catch (err) {
      if (err.response) {
        setError(`Error: ${err.response.data.detail || "Could not analyze question"}`);
      } else if (err.request) {
        setError("Error: Cannot connect to backend. Make sure the server is running on http://127.0.0.1:8000");
      } else {
        setError(`Error: ${err.message}`);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="card">
        <div className="header">
          <h1>🧠 AI Hallucination Detector</h1>
          <p>Detect if AI-generated answers are accurate or hallucinated</p>
        </div>

        <form onSubmit={handleSubmit} className="form">
          <div className="input-group">
            <textarea
              className="textarea"
              rows="5"
              placeholder="Enter your question here..."
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={loading}
            />
          </div>

          <button 
            type="submit" 
            className="button" 
            disabled={loading || !question.trim()}
          >
            {loading ? "Analyzing..." : "Analyze"}
          </button>
        </form>

        {error && (
          <div className="error-box">
            <strong>❌ Error:</strong> {error}
          </div>
        )}

        {result && (
          <div className="result-box">
            <div className="result-header">
              <h3>📊 Analysis Result</h3>
              <div className={`result-badge ${result.result.toLowerCase()}`}>
                {result.result}
              </div>
            </div>

            <div className="result-content">
              <div className="result-item">
                <label>📝 Question:</label>
                <p className="result-text">{result.question}</p>
              </div>

              <div className="result-item">
                <label>💡 LLM Answer:</label>
                <p className="result-text">{result.llm_answer}</p>
              </div>

              {result.wiki_summary && (
                <div className="result-item">
                  <label>📚 Wikipedia Summary:</label>
                  <p className="result-text">{result.wiki_summary}</p>
                </div>
              )}

              <div className="result-item">
                <label>📈 Similarity Score:</label>
                <div className="similarity-bar">
                  <div 
                    className="similarity-fill" 
                    style={{ width: `${result.similarity * 100}%` }}
                  >
                    <span className="similarity-text">
                      {(result.similarity * 100).toFixed(2)}%
                    </span>
                  </div>
                </div>
              </div>

              <div className="interpretation">
                {result.similarity > 0.8 && (
                  <p className="info">✓ High similarity - Answer appears to be accurate</p>
                )}
                {result.similarity > 0.6 && result.similarity <= 0.8 && (
                  <p className="warning">⚠ Moderate similarity - Answer may have some inaccuracies</p>
                )}
                {result.similarity <= 0.6 && (
                  <p className="error">✗ Low similarity - Answer appears to be hallucinated</p>
                )}
              </div>
            </div>
          </div>
        )}

        {!result && !error && (
          <div className="placeholder">
            <p>Enter a question above to get started</p>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
