import { useState, useCallback, useRef } from 'react'
import './index.css'

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

const LABEL_NOTES = {
  Atelectasis: 'Partial lung collapse',
  Cardiomegaly: 'Enlarged heart silhouette',
  Effusion: 'Fluid in pleural space',
  Infiltration: 'Substance density in lung tissue',
  Mass: 'Localised abnormal growth',
  Nodule: 'Small rounded opacity',
  Pneumonia: 'Lung tissue infection/inflammation',
  Pneumothorax: 'Collapsed lung, air in pleural space',
  Consolidation: 'Air replaced by fluid/tissue',
  Edema: 'Fluid accumulation in lungs',
  Emphysema: 'Damaged alveolar air sacs',
  Fibrosis: 'Scarring of lung tissue',
  Pleural_Thickening: 'Thickened pleural lining',
  Hernia: 'Diaphragmatic herniation',
}

function Bar({ label, probability, highlight }) {
  const pct = Math.round(probability * 100)
  return (
    <div className={`bar-row ${highlight ? 'bar-row--highlight' : ''}`}>
      <div className="bar-row__label">
        <span className="bar-row__name">{label.replace('_', ' ')}</span>
        <span className="bar-row__note">{LABEL_NOTES[label] || ''}</span>
      </div>
      <div className="bar-row__track">
        <div className="bar-row__fill" style={{ width: `${pct}%` }} />
      </div>
      <span className="bar-row__pct">{pct.toString().padStart(2, '0')}%</span>
    </div>
  )
}

function UploadStage({ onFileSelected, isDragging, setIsDragging }) {
  const inputRef = useRef(null)

  const handleDrop = useCallback(
    (e) => {
      e.preventDefault()
      setIsDragging(false)
      const file = e.dataTransfer.files?.[0]
      if (file) onFileSelected(file)
    },
    [onFileSelected, setIsDragging]
  )

  return (
    <div
      className={`dropzone ${isDragging ? 'dropzone--active' : ''}`}
      onDragOver={(e) => {
        e.preventDefault()
        setIsDragging(true)
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click()
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg"
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0]
          if (file) onFileSelected(file)
        }}
      />
      <svg width="40" height="40" viewBox="0 0 40 40" fill="none" className="dropzone__icon">
        <rect x="6" y="4" width="28" height="32" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
        <path d="M13 14h14M13 20h14M13 26h9" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
      </svg>
      <p className="dropzone__title">Drop a chest X-ray, or click to browse</p>
      <p className="dropzone__hint">PNG or JPEG · frontal view · up to 15&nbsp;MB</p>
    </div>
  )
}

function Scanline() {
  return (
    <div className="scanline-wrap" aria-hidden="true">
      <div className="scanline" />
    </div>
  )
}

export default function App() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const [stage, setStage] = useState('idle') // idle | loading | result | error
  const [result, setResult] = useState(null)
  const [errorMsg, setErrorMsg] = useState('')
  const [showHeatmap, setShowHeatmap] = useState(true)

  const handleFileSelected = useCallback((selected) => {
    setFile(selected)
    setPreviewUrl(URL.createObjectURL(selected))
    setResult(null)
    setStage('idle')
    setErrorMsg('')
  }, [])

  const runAnalysis = useCallback(async () => {
    if (!file) return
    setStage('loading')
    setErrorMsg('')
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await fetch(`${API_BASE}/api/gradcam`, { method: 'POST', body: form })
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body.detail || `Request failed (${res.status})`)
      }
      const data = await res.json()
      setResult(data)
      setStage('result')
    } catch (err) {
      setErrorMsg(err.message || 'Something went wrong while analysing the image.')
      setStage('error')
    }
  }, [file])

  const reset = useCallback(() => {
    setFile(null)
    setPreviewUrl(null)
    setResult(null)
    setStage('idle')
    setErrorMsg('')
  }, [])

  const topFinding = result?.findings?.[0]
  const pneumoniaProb = result ? Math.round(result.pneumonia_probability * 100) : null

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar__mark">
          <span className="topbar__mark-glyph">⌖</span>
          <span className="topbar__mark-text">PULMO</span>
        </div>
        <div className="topbar__meta">
          <span>Section 3.5 reference implementation</span>
          <span className="topbar__divider">/</span>
          <span>ResNet50 + SE</span>
        </div>
      </header>

      <main className="layout">
        <section className="panel panel--viewer">
          <div className="panel__label">
            <span>01</span>
            <span>Specimen</span>
          </div>

          <div className="viewer">
            {!previewUrl && (
              <UploadStage
                onFileSelected={handleFileSelected}
                isDragging={isDragging}
                setIsDragging={setIsDragging}
              />
            )}

            {previewUrl && (
              <div className="viewer__frame">
                <img
                  src={
                    stage === 'result' && showHeatmap
                      ? `data:image/png;base64,${result.heatmap_png_base64}`
                      : previewUrl
                  }
                  alt="Uploaded chest X-ray"
                  className="viewer__image"
                />
                {stage === 'loading' && <Scanline />}
                <div className="viewer__corner viewer__corner--tl" />
                <div className="viewer__corner viewer__corner--tr" />
                <div className="viewer__corner viewer__corner--bl" />
                <div className="viewer__corner viewer__corner--br" />
              </div>
            )}
          </div>

          {previewUrl && (
            <div className="viewer__controls">
              <button className="btn btn--ghost" onClick={reset}>
                Clear
              </button>
              {stage === 'result' && (
                <label className="toggle">
                  <input
                    type="checkbox"
                    checked={showHeatmap}
                    onChange={(e) => setShowHeatmap(e.target.checked)}
                  />
                  <span>Grad-CAM overlay</span>
                </label>
              )}
              {stage !== 'result' && (
                <button
                  className="btn btn--primary"
                  onClick={runAnalysis}
                  disabled={stage === 'loading'}
                >
                  {stage === 'loading' ? 'Analysing…' : 'Run analysis'}
                </button>
              )}
              {stage === 'result' && (
                <button className="btn btn--primary" onClick={runAnalysis}>
                  Re-run
                </button>
              )}
            </div>
          )}

          {stage === 'error' && <p className="error-text">{errorMsg}</p>}
        </section>

        <section className="panel panel--readout">
          <div className="panel__label">
            <span>02</span>
            <span>Readout</span>
          </div>

          {stage !== 'result' && (
            <div className="readout-empty">
              <p>
                Upload a frontal chest radiograph and run the model to see a
                14-class finding probability breakdown and a Grad-CAM
                localisation map for the pneumonia class.
              </p>
            </div>
          )}

          {stage === 'result' && result && (
            <>
              <div className="headline">
                <div className="headline__figure">
                  <span className="headline__number">{pneumoniaProb}</span>
                  <span className="headline__percent">%</span>
                </div>
                <div className="headline__caption">
                  <span className="headline__label">Pneumonia probability</span>
                  <span className="headline__sub">
                    {result.inference_ms.toFixed(0)} ms on {result.device.toUpperCase()}
                  </span>
                </div>
              </div>

              <div className="bars">
                {result.findings.map((f) => (
                  <Bar
                    key={f.label}
                    label={f.label}
                    probability={f.probability}
                    highlight={f.label === 'Pneumonia'}
                  />
                ))}
              </div>
            </>
          )}
        </section>
      </main>

      {result?.is_demo_mode && (
        <div className="demo-banner">
          <span className="demo-banner__tag">Demo mode</span>
          <p>
            This instance is running the ResNet50 + SE architecture from
            Section&nbsp;3.5 with an ImageNet-pretrained backbone and an{' '}
            <strong>untrained classification head</strong> — no fine-tuning
            checkpoint has been loaded. Probabilities above are not
            diagnostic and will look close to chance. Mount a trained{' '}
            <code>resnet50_se_best.pt</code> checkpoint to the backend's{' '}
            <code>/app/weights</code> volume to enable real predictions.
          </p>
        </div>
      )}

      <footer className="footer">
        <span>
          Reference implementation of the multi-model pneumonia detection
          system described in Mautsa (H240798C), Ch. 3 — single base model
          (ResNet50 + SE), demo scope.
        </span>
      </footer>
    </div>
  )
}
