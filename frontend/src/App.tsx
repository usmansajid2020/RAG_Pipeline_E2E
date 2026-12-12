import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  ArrowDown,
  ArrowUp,
  BookOpenText,
  FileText,
  FileUp,
  LoaderCircle,
  MessageSquareText,
  Plus,
  Sparkles,
  Trash2,
} from "lucide-react";

type DocumentSummary = {
  id: string;
  filename: string;
  content_type: string;
  chunks: number;
};

type Source = {
  document_id: string;
  filename: string;
  chunk_index: number;
  text: string;
  score: number;
};

type Message = {
  question: string;
  answer: string;
  sources: Source[];
};

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.detail ?? `Request failed (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

function App() {
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [workspaceStatus, setWorkspaceStatus] = useState<"checking" | "connected" | "offline">("checking");
  const fileInput = useRef<HTMLInputElement>(null);
  const transcript = useRef<HTMLDivElement>(null);

  async function refreshDocuments() {
    try {
      setDocuments(await request<DocumentSummary[]>("/api/documents"));
      setWorkspaceStatus("connected");
    } catch (reason) {
      setWorkspaceStatus("offline");
      setError(reason instanceof Error ? reason.message : "Could not load documents.");
    }
  }

  useEffect(() => {
    void refreshDocuments();
  }, []);

  useEffect(() => {
    transcript.current?.scrollTo({ top: transcript.current.scrollHeight, behavior: "smooth" });
  }, [messages, busy]);

  async function uploadFile(file?: File) {
    if (!file) return;
    setUploading(true);
    setError("");
    try {
      const body = new FormData();
      body.append("file", file);
      await request<DocumentSummary>("/api/documents", { method: "POST", body });
      await refreshDocuments();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Upload failed.");
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function deleteDocument(document: DocumentSummary) {
    setError("");
    try {
      await request<void>(`/api/documents/${document.id}`, { method: "DELETE" });
      setDocuments((current) => current.filter((item) => item.id !== document.id));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not remove document.");
    }
  }

  async function ask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const prompt = question.trim();
    if (!prompt || busy) return;
    setQuestion("");
    setError("");
    setBusy(true);
    try {
      const result = await request<{ answer: string; sources: Source[] }>("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: prompt }),
      });
      setMessages((current) => [...current, { question: prompt, ...result }]);
    } catch (reason) {
      setQuestion(prompt);
      setError(reason instanceof Error ? reason.message : "Could not get an answer.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Fieldnotes home">
          <span className="brand-mark"><BookOpenText size={18} strokeWidth={2.2} /></span>
          <span>fieldnotes<span className="brand-period">.</span></span>
        </a>
        <div className="topbar-right">
          <span className={`system-status ${workspaceStatus}`}>
            <i /> {workspaceStatus === "checking" ? "Checking workspace" : workspaceStatus === "connected" ? "Local workspace" : "Workspace offline"}
          </span>
          <a className="api-link" href="http://localhost:8000/docs" target="_blank" rel="noreferrer">API docs <ArrowUp size={13} /></a>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <div className="sidebar-heading">
            <div>
              <span className="eyebrow">YOUR KNOWLEDGE BASE</span>
              <h1>Library <span className="count">{documents.length}</span></h1>
            </div>
            <button className="icon-button" aria-label="Add a document" onClick={() => fileInput.current?.click()}>
              {uploading ? <LoaderCircle className="spin" size={18} /> : <Plus size={19} />}
            </button>
            <input
              ref={fileInput}
              className="visually-hidden"
              type="file"
              accept=".pdf,.docx,.md,.txt"
              onChange={(event) => void uploadFile(event.target.files?.[0])}
            />
          </div>

          <button
            className="upload-card"
            onClick={() => fileInput.current?.click()}
            onDragOver={(event) => event.preventDefault()}
            onDrop={(event) => {
              event.preventDefault();
              void uploadFile(event.dataTransfer.files?.[0]);
            }}
            disabled={uploading}
          >
            <span className="upload-icon"><FileUp size={18} /></span>
            <span className="upload-copy">
              <strong>{uploading ? "Adding to library…" : "Add a document"}</strong>
              <small>PDF, DOCX, Markdown, TXT</small>
            </span>
            <ArrowDown className="upload-arrow" size={15} />
          </button>

          <div className="document-list">
            {documents.length === 0 ? (
              <div className="empty-library">
                <span className="empty-icon"><FileText size={20} /></span>
                <strong>Your library is empty</strong>
                <p>Add a document to start asking questions about your knowledge.</p>
              </div>
            ) : documents.map((document) => (
              <article className="document-row" key={document.id}>
                <span className="file-icon"><FileText size={16} /></span>
                <span className="document-copy">
                  <strong title={document.filename}>{document.filename}</strong>
                  <small>{document.chunks} {document.chunks === 1 ? "passage" : "passages"}</small>
                </span>
                <button
                  className="delete-button"
                  aria-label={`Remove ${document.filename}`}
                  onClick={() => void deleteDocument(document)}
                >
                  <Trash2 size={15} />
                </button>
              </article>
            ))}
          </div>

          <div className="sidebar-foot">
            <span className="privacy-dot" />
            <span>Documents stay in your workspace</span>
          </div>
        </aside>

        <section className="chat-panel" aria-label="Ask your knowledge base">
          <div className="chat-heading">
            <div className="chat-title-icon"><MessageSquareText size={18} /></div>
            <div>
              <span className="eyebrow">YOUR RESEARCH ASSISTANT</span>
              <h2>Ask your library</h2>
            </div>
            <span className="grounded-badge"><Sparkles size={13} /> Grounded answers</span>
          </div>

          <div className="transcript" ref={transcript}>
            {messages.length === 0 ? (
              <div className="welcome">
                <div className="welcome-art">
                  <div className="art-page page-back" />
                  <div className="art-page page-front"><span /><span /><span /><span /></div>
                  <span className="art-sparkle"><Sparkles size={17} /></span>
                </div>
                <span className="eyebrow">A LITTLE LESS SEARCHING</span>
                <h3>Good questions<br />start with good sources.</h3>
                <p>Ask a question about the documents in your library. Answers are grounded in the passages they cite.</p>
                <div className="suggestions">
                  <span>Try asking</span>
                  {["What are the key themes?", "Summarize the main points"].map((suggestion) => (
                    <button key={suggestion} onClick={() => setQuestion(suggestion)}>{suggestion} <ArrowUp size={12} /></button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="message-list">
                {messages.map((message, index) => (
                  <article className="exchange" key={`${index}-${message.question}`}>
                    <div className="question-bubble">{message.question}</div>
                    <div className="answer-block">
                      <span className="answer-avatar"><Sparkles size={14} /></span>
                      <div className="answer-content">
                        <div className="answer-label">FIELDNOTES <span>·</span> GROUNDED RESPONSE</div>
                        <p className="answer-text">{message.answer}</p>
                        {message.sources.length > 0 && (
                          <div className="sources">
                            <span className="sources-heading">SOURCES <span>{message.sources.length}</span></span>
                            {message.sources.map((source, sourceIndex) => (
                              <details className="source-card" key={`${source.document_id}-${source.chunk_index}`}>
                                <summary>
                                  <span className="citation-number">[{sourceIndex + 1}]</span>
                                  <FileText size={14} />
                                  <span className="source-name">{source.filename}</span>
                                  <span className="source-score">{source.score.toFixed(2)} score</span>
                                </summary>
                                <p>{source.text}</p>
                              </details>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </article>
                ))}
                {busy && <div className="thinking"><span className="answer-avatar"><Sparkles size={14} /></span><LoaderCircle className="spin" size={16} /> Searching your sources…</div>}
              </div>
            )}
          </div>

          {error && <div className="error-banner" role="alert">{error}</div>}
          <div className="composer-wrap">
            <form className="composer" onSubmit={(event) => void ask(event)}>
              <textarea
                aria-label="Your question"
                placeholder="Ask a question about your documents…"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    event.currentTarget.form?.requestSubmit();
                  }
                }}
                rows={1}
              />
              <button className="send-button" type="submit" disabled={!question.trim() || busy} aria-label="Send question">
                {busy ? <LoaderCircle className="spin" size={16} /> : <ArrowUp size={17} />}
              </button>
            </form>
            <p className="composer-hint">Answers are generated from your documents and may need verification. <span>↵ to send · shift + ↵ for a new line</span></p>
          </div>
        </section>
      </div>
    </main>
  );
}

export default App;
