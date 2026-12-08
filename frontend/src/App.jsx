import React, { useMemo, useRef, useState } from "react";
import {
  AlignLeft, ArrowDownToLine, BarChart3, Check, ChevronDown, FileText,
  Files, LoaderCircle, Sparkles, Upload, X,
} from "lucide-react";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
const MODEL_NAMES = {
  distilbart: "DistilBART · best balance",
  t5: "T5 Small · lightweight",
  pegasus: "PEGASUS XSum · concise",
};

async function readError(response) {
  try {
    const body = await response.json();
    return body.detail || "The request failed.";
  } catch {
    return "The request failed. Check that the backend is running.";
  }
}

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [text, setText] = useState("");
  const [method, setMethod] = useState("both");
  const [length, setLength] = useState("medium");
  const [model, setModel] = useState("distilbart");
  const [reference, setReference] = useState("");
  const [bertscore, setBertscore] = useState(false);
  const [results, setResults] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const fileInput = useRef(null);

  const allDocuments = useMemo(() => {
    const uploaded = documents.map(({ name, text: content }) => ({ name, text: content }));
    return text.trim() ? [...uploaded, { name: "Pasted text", text: text.trim() }] : uploaded;
  }, [documents, text]);
  const totalWords = allDocuments.reduce((sum, document) => sum + document.text.trim().split(/\s+/).filter(Boolean).length, 0);

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    setError("");
    setBusy(true);
    try {
      const body = new FormData();
      files.forEach((file) => body.append("files", file));
      const response = await fetch(`${API_URL}/api/extract`, { method: "POST", body });
      if (!response.ok) throw new Error(await readError(response));
      const payload = await response.json();
      setDocuments((current) => [...current, ...payload.documents]);
      setResults(null);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleFiles(event) {
    await uploadFiles(event.target.files);
    event.target.value = "";
  }

  function removeDocument(index) {
    setDocuments((current) => current.filter((_, itemIndex) => itemIndex !== index));
    setResults(null);
  }

  async function generateSummary() {
    if (!allDocuments.length) {
      setError("Upload a PDF or TXT document, or paste text to get started.");
      return;
    }
    setBusy(true);
    setError("");
    setResults(null);
    try {
      const response = await fetch(`${API_URL}/api/summarize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          documents: allDocuments,
          method,
          length,
          model,
          reference: reference.trim() || null,
          include_bertscore: bertscore,
        }),
      });
      if (!response.ok) throw new Error(await readError(response));
      setResults(await response.json());
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  async function downloadSummary(summary, format) {
    try {
      const response = await fetch(`${API_URL}/api/download`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ summary, format }),
      });
      if (!response.ok) throw new Error(await readError(response));
      const blob = await response.blob();
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `summary.${format}`;
      link.click();
      URL.revokeObjectURL(link.href);
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  const summaries = results?.summaries || {};
  const evaluation = results?.evaluation;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" aria-label="Briefly home">
          <span className="brand-mark"><AlignLeft size={19} /></span>
          <span>briefly<span className="brand-period">.</span></span>
        </a>
        <div className="workspace-label">WORKSPACE</div>
        <button className="nav-item active"><Sparkles size={17} /> Summarize</button>
        <div className="sidebar-note">
          <div className="note-icon"><Files size={16} /></div>
          <strong>Research, made clear.</strong>
          <p>Bring documents together and find the ideas that matter.</p>
        </div>
        <div className="sidebar-footer"><span className="status-dot" /> Local workspace</div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumbs">Workspace <span>/</span> <strong>New summary</strong></div>
          <div className="topbar-tag"><span className="status-dot" /> NLP workspace</div>
        </header>

        <div className="page-wrap">
          <section className="page-heading">
            <div className="eyebrow"><span className="eyebrow-line" /> MULTI-DOCUMENT INTELLIGENCE</div>
            <h1>Make sense of <em>everything.</em></h1>
            <p>Bring your documents together. Get the whole story, not just the highlights.</p>
          </section>

          <section className="workspace-grid">
            <div className="input-column">
              <div className="panel source-panel">
                <div className="panel-heading">
                  <div><span className="step-number">01</span><h2>Your sources</h2></div>
                  <span className="subtle-count">{allDocuments.length} added</span>
                </div>
                <div
                  className="upload-zone"
                  onDragOver={(event) => event.preventDefault()}
                  onDrop={(event) => { event.preventDefault(); uploadFiles(event.dataTransfer.files); }}
                >
                  <button type="button" className="upload-trigger" onClick={() => fileInput.current?.click()} disabled={busy}>
                    <span className="upload-icon"><Upload size={19} /></span>
                    <span className="upload-copy"><strong>Drop files here, or <u>browse</u></strong><small>PDF or TXT · up to 10 files · 20 MB each</small></span>
                  </button>
                  <input ref={fileInput} type="file" accept=".pdf,.txt,application/pdf,text/plain" multiple onChange={handleFiles} />
                </div>
                {documents.length > 0 && (
                  <div className="file-list">
                    {documents.map((document, index) => (
                      <div key={`${document.name}-${index}`}>
                        <div className="file-row">
                          <span className="file-icon"><FileText size={15} /></span>
                          <span className="file-details"><strong>{document.name}</strong><small>{document.text.split(/\s+/).filter(Boolean).length.toLocaleString()} words extracted</small></span>
                          <button className="icon-button" aria-label={`Remove ${document.name}`} onClick={() => removeDocument(index)}><X size={15} /></button>
                        </div>
                        <details className="extracted-preview">
                          <summary>Preview extracted text</summary>
                          <pre>{document.text}</pre>
                        </details>
                      </div>
                    ))}
                  </div>
                )}
                <div className="input-divider"><span>OR PASTE TEXT</span></div>
                <textarea className="text-input" value={text} onChange={(event) => { setText(event.target.value); setResults(null); }} placeholder="Paste an article, report, or notes here…" aria-label="Paste document text" />
                {allDocuments.length > 0 && <div className="source-count">{allDocuments.length} source{allDocuments.length !== 1 ? "s" : ""} <span>·</span> {totalWords.toLocaleString()} words</div>}
              </div>

              <div className="panel settings-panel">
                <div className="panel-heading">
                  <div><span className="step-number">02</span><h2>Summary settings</h2></div>
                </div>
                <div className="field-group">
                  <label>SUMMARIZE WITH</label>
                  <div className="choice-row">
                    {[["both", "Both methods"], ["extractive", "Extractive"], ["abstractive", "Abstractive"]].map(([value, label]) => (
                      <button key={value} className={`choice-button ${method === value ? "selected" : ""}`} onClick={() => { setMethod(value); setResults(null); }}>{label}</button>
                    ))}
                  </div>
                </div>
                <div className="field-row">
                  <div className="field-group">
                    <label htmlFor="length">SUMMARY LENGTH</label>
                    <div className="select-wrap"><select id="length" value={length} onChange={(event) => setLength(event.target.value)}><option value="short">Short · ~100 words</option><option value="medium">Medium · ~200 words</option><option value="long">Long · ~350 words</option></select><ChevronDown size={15} /></div>
                  </div>
                  {method !== "extractive" && <div className="field-group">
                    <label htmlFor="model">TRANSFORMER MODEL</label>
                    <div className="select-wrap"><select id="model" value={model} onChange={(event) => setModel(event.target.value)}>{Object.entries(MODEL_NAMES).map(([key, name]) => <option value={key} key={key}>{name}</option>)}</select><ChevronDown size={15} /></div>
                  </div>}
                </div>
                <div className="reference-field">
                  <label htmlFor="reference">REFERENCE SUMMARY <span>OPTIONAL · FOR EVALUATION</span></label>
                  <textarea id="reference" value={reference} onChange={(event) => setReference(event.target.value)} placeholder="Add a human-written reference to calculate ROUGE scores…" />
                  <label className="check-label"><input type="checkbox" checked={bertscore} onChange={(event) => setBertscore(event.target.checked)} /> Calculate BERTScore too <span className="optional-tag">optional model download</span></label>
                </div>
                {error && <div className="error-banner" role="alert">{error}</div>}
                <button className="generate-button" onClick={generateSummary} disabled={busy}>
                  {busy ? <><LoaderCircle size={17} className="spin" /> Working through your sources…</> : <><Sparkles size={16} /> Generate summary <span>→</span></>}
                </button>
                <div className="privacy-note"><Check size={13} /> Documents are processed by your local backend.</div>
              </div>
            </div>

            <div className="results-column">
              {results ? (
                <Results
                  results={results}
                  summaries={summaries}
                  evaluation={evaluation}
                  downloadSummary={downloadSummary}
                />
              ) : (
                <div className="empty-result">
                  <div className="empty-art"><div className="art-page page-back" /><div className="art-page page-front"><span /><span /><span /><span /></div><div className="art-spark"><Sparkles size={18} /></div></div>
                  <span className="empty-kicker">YOUR RESULTS, IN CONTEXT</span>
                  <h2>The full picture<br />starts here.</h2>
                  <p>Your unified summary, source comparisons, and evaluation metrics will appear here.</p>
                  <div className="result-features"><span><Check size={13} /> Key ideas, together</span><span><Check size={13} /> Redundancy removed</span><span><Check size={13} /> Results you can measure</span></div>
                </div>
              )}
            </div>
          </section>
          <footer className="page-footer"><span>BRIEFLY <i>·</i> CONTEXT-AWARE SUMMARIZATION</span><span>Built for thoughtful research</span></footer>
        </div>
      </main>
    </div>
  );
}

function Results({ results, summaries, evaluation, downloadSummary }) {
  const entries = Object.entries(summaries);
  return (
    <div className="results-stack">
      <div className="results-title-row"><div><div className="eyebrow"><span className="eyebrow-line" /> SYNTHESIS COMPLETE</div><h2>Your summary</h2></div><span className="complete-tag"><Check size={13} /> READY</span></div>
      <div className="stats-grid">
        <Stat label="SOURCE WORDS" value={results.original_word_count.toLocaleString()} icon={<Files size={15} />} />
        <Stat label="DOCUMENTS" value={results.documents.length} icon={<FileText size={15} />} />
        <Stat label="METHODS" value={entries.length} icon={<BarChart3 size={15} />} />
      </div>
      {entries.map(([key, summary]) => (
        <article className="summary-card" key={key}>
          <div className="summary-card-head"><div className="summary-heading"><span className="summary-mark"><Sparkles size={14} /></span><div><h3>{key === "extractive" ? "Extractive summary" : "Abstractive summary"}</h3><span>{key === "extractive" ? "TF-IDF + TextRank · source sentences" : results.model}</span></div></div><div className="download-menu"><button className="download-button" onClick={() => downloadSummary(summary, "txt")}><ArrowDownToLine size={14} /> TXT</button><button className="download-button" onClick={() => downloadSummary(summary, "pdf")}><ArrowDownToLine size={14} /> PDF</button></div></div>
          <p className="summary-text">{summary}</p>
          <div className="summary-meta"><span>{results.summary_stats[key].word_count} words</span><span>·</span><span>{results.summary_stats[key].compression_ratio}% compression</span></div>
        </article>
      ))}
      <div className="comparison-card">
        <div className="evaluation-title"><div><BarChart3 size={16} /><h3>Length comparison</h3></div><span>RELATIVE TO SOURCE</span></div>
        <div className="length-chart">
          <LengthBar label="Original documents" words={results.original_word_count} originalWords={results.original_word_count} original />
          {entries.map(([key]) => <LengthBar key={key} label={key === "extractive" ? "Extractive" : "Abstractive"} words={results.summary_stats[key].word_count} originalWords={results.original_word_count} />)}
        </div>
      </div>
      <div className="evaluation-card">
        <div className="evaluation-title"><div><BarChart3 size={16} /><h3>Quality evaluation</h3></div><span>{evaluation?.rouge ? "REFERENCE-BASED" : "HOW TO READ THIS"}</span></div>
        {evaluation?.rouge ? (
          <>
            <p className="evaluation-intro">ROUGE compares summary n-gram and sequence overlap against your reference. Higher F1 means more overlap; it does not prove factual correctness.</p>
            <div className="rouge-table">
              <div className="rouge-row rouge-header"><span>METRIC</span>{entries.map(([key]) => <span key={key}>{key === "extractive" ? "EXTRACTIVE" : "ABSTRACTIVE"}</span>)}</div>
              {["rouge1", "rouge2", "rougeL"].map((metric) => <div className="rouge-row" key={metric}><strong>{metric.toUpperCase()}</strong>{entries.map(([key]) => <span key={key}>{evaluation.rouge[key]?.[metric]?.f1?.toFixed(3) ?? "—"}</span>)}</div>)}
            </div>
            {evaluation.bertscore?.available ? <p className="metric-note">BERTScore F1: {Object.entries(evaluation.bertscore.scores).map(([name, score]) => `${name} ${score.f1.toFixed(3)}`).join(" · ")}</p> : evaluation.bertscore?.reason && evaluation.bertscore.reason !== "Not requested." ? <p className="metric-note">{evaluation.bertscore.reason}</p> : null}
          </>
        ) : <p className="evaluation-intro">Add a human-written reference above to calculate ROUGE-1, ROUGE-2, and ROUGE-L. ROUGE measures text overlap, not factual accuracy. BERTScore can be enabled separately.</p>}
      </div>
    </div>
  );
}

function Stat({ label, value, icon }) {
  return <div className="stat-card"><span className="stat-icon">{icon}</span><span className="stat-label">{label}</span><strong>{value}</strong></div>;
}

function LengthBar({ label, words, originalWords, original = false }) {
  const width = originalWords ? Math.max(2, Math.min(100, (words / originalWords) * 100)) : 0;
  return (
    <div className="length-row">
      <span>{label}</span>
      <div className="length-track"><div className={original ? "length-fill original" : "length-fill"} style={{ width: `${width}%` }} /></div>
      <strong>{words.toLocaleString()} <small>words</small></strong>
    </div>
  );
}
