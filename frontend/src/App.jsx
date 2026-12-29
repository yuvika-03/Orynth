import NeuralBackground from "./components/NeuralBackground";
import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import {
  Atom,
  Plus,
  Search,
  PanelLeftClose,
  FileText,
  MessageSquare,
  Settings,
  Sparkles,
  ArrowUp,
  Paperclip,
  BookOpen,
  BrainCircuit,
  ShieldCheck,
  Menu,
  X,
  UploadCloud,
  CheckCircle2,
  LoaderCircle,
  AlertCircle,
} from "lucide-react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const suggestions = [
  {
    icon: BookOpen,
    title: "Understand a research paper",
    description: "Summarize findings, methods and contributions.",
  },
  {
    icon: BrainCircuit,
    title: "Explore technical concepts",
    description: "Ask complex questions about your documents.",
  },
  {
    icon: FileText,
    title: "Compare research findings",
    description: "Discover similarities, differences and insights.",
  },
];

function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [conversations, setConversations] = useState([]);
  const [activeConversationId, setActiveConversationId] = useState(null);
  const [chatMessages, setChatMessages] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [question, setQuestion] = useState("");
  const [file, setFile] = useState(null);
  const [apiKey, setApiKey] = useState(
    () => localStorage.getItem("orynth_gemini_api_key") || ""
  );
  const [keySaved, setKeySaved] = useState(
    () => Boolean(localStorage.getItem("orynth_gemini_api_key"))
  );  
  const [documentId, setDocumentId] = useState("");
  const [documentInfo, setDocumentInfo] = useState(null);
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState([]);
  const [loading, setLoading] = useState(false);
  const [indexing, setIndexing] = useState(false);
  const [error, setError] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);

  const loadConversations = async () => {
    try {
      setHistoryLoading(true);
      const response = await fetch(`${API_URL}/api/conversations`);
      if (!response.ok) {
        throw new Error("Failed to load conversation history.");
      }
      const data = await response.json();
      setConversations(data);
    } catch (err) {
      console.error("Conversation history error:", err);
    } finally {
      setHistoryLoading(false);
    }
  };

  useEffect(() => {
    loadConversations();
  }, []);

  const handleSaveApiKey = () => {
    const trimmedKey = apiKey.trim();

    if (!trimmedKey) {
      setError("Please enter a valid Gemini API key.");
      return;
    }

    localStorage.setItem("orynth_gemini_api_key", trimmedKey);
    setApiKey(trimmedKey);
    setKeySaved(true);
    setError("");

    alert("Gemini API key saved successfully.");
  };

  const handleRemoveApiKey = () => {
    localStorage.removeItem("orynth_gemini_api_key");
    setApiKey("");
    setKeySaved(false);
  };

  const handleUpload = (event) => {
    const selected = event.target.files?.[0];

    if (selected) {
      setFile(selected);
      setDocumentInfo(null);
      setDocumentId("");
      setAnswer("");
      setSources([]);
      setError("");
    }
  };

  const handleIndexDocument = async () => {
    if (!file) {
      setError("Please select a PDF document first.");
      return;
    }

    const savedApiKey = localStorage.getItem("orynth_gemini_api_key");
    if (!savedApiKey) {
      setSettingsOpen(true);
      setError("Please save your Gemini API key in Settings first.");
      return;
    }

    setIndexing(true);
    setError("");
    setAnswer("");
    setSources([]);

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("api_key", savedApiKey);

      const response = await fetch(`${API_URL}/api/index`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Document indexing failed.");
      }

      setDocumentId(data.document_id);
      setDocumentInfo(data);
    } catch (err) {
      setError(err.message || "Unable to connect to the backend.");
    } finally {
      setIndexing(false);
    }
  };

  const handleSubmit = async () => {
    const submittedQuestion = question.trim();

    if (!submittedQuestion) return;

    if (!documentId) {
      setError("Upload and index a PDF before asking questions.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      let conversationId = activeConversationId;

      // Create a conversation automatically if the user hasn't started one.
      if (!conversationId) {
        const createResponse = await fetch(
          `${API_URL}/api/conversations`,
          { method: "POST" }
        );

        const created = await createResponse.json();

        if (!createResponse.ok) {
          throw new Error(
            created.detail || "Unable to create conversation."
          );
        }

        conversationId = created.id;
        setActiveConversationId(conversationId);
      }

      const response = await fetch(`${API_URL}/api/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          document_id: documentId,
          question: submittedQuestion,
          conversation_id: conversationId,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to generate an answer.");
      }

      const newMessages = [
        ...chatMessages,
        {
          role: "user",
          content: submittedQuestion,
        },
        {
          role: "assistant",
          content: data.answer || "",
        },
      ];

      setChatMessages(newMessages);
      setAnswer(data.answer || "");
      setSources(data.sources || []);
      setQuestion("");

      await loadConversations();
    } catch (err) {
      setError(err.message || "Unable to connect to the backend.");
    } finally {
      setLoading(false);
    }
  };

  const handleOpenConversation = async (conversationId) => {
    try {
      setError("");

      const response = await fetch(
        `${API_URL}/api/conversations/${conversationId}`
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to open conversation.");
      }

      setActiveConversationId(data.id);
      setChatMessages(data.messages || []);

      // Show the latest assistant response in the existing answer panel.
      const lastAssistantMessage = [...(data.messages || [])]
        .reverse()
        .find((message) => message.role === "assistant");

      setAnswer(lastAssistantMessage?.content || "");
      setQuestion("");
      setSources([]);

      // Document indexes currently live in backend memory.
      // Restoring a chat restores its messages, not its old document index.
      setFile(null);
      setDocumentInfo(null);
      setDocumentId("");
    } catch (err) {
      setError(err.message || "Unable to open conversation.");
    }
  };

  const handleDeleteConversation = async (conversationId) => {
    try {
      const response = await fetch(
        `${API_URL}/api/conversations/${conversationId}`,
        { method: "DELETE" }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to delete conversation.");
      }

      if (activeConversationId === conversationId) {
        setActiveConversationId(null);
        setChatMessages([]);
        setAnswer("");
        setSources([]);
      }

      await loadConversations();
    } catch (err) {
      setError(err.message || "Unable to delete conversation.");
    }
  };

  const handleNewChat = async () => {
    try {
      const response = await fetch(`${API_URL}/api/conversations`, {
        method: "POST",
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Unable to create conversation.");
      }
      setActiveConversationId(data.id);
      setChatMessages([]);
      setQuestion("");
      setAnswer("");
      setSources([]);
      setError("");
      setDocumentInfo(null);
      setDocumentId("");
      setFile(null);
      await loadConversations();
    } catch (err) {
      setError(err.message || "Unable to create conversation.");
    }
  };

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "" : "collapsed"}`}>
        <div className="brand">
          <div className="brand-icon">
            <Atom size={23} />
          </div>

          {sidebarOpen && (
            <div>
              <h2>Orynth</h2>
              <span>KNOWLEDGE INTELLIGENCE</span>
            </div>
          )}

          <button
            className="icon-button sidebar-toggle"
            onClick={() => setSidebarOpen(!sidebarOpen)}
            title="Toggle sidebar"
          >
            {sidebarOpen ? (
              <PanelLeftClose size={19} />
            ) : (
              <Menu size={19} />
            )}
          </button>
        </div>

        <button className="new-chat" onClick={handleNewChat}>
          <Plus size={18} />
          {sidebarOpen && <span>New conversation</span>}
        </button>

        {sidebarOpen && (
          <>
            <div className="sidebar-section">
              <p className="section-label">WORKSPACE</p>

              <button className="nav-item active">
                <MessageSquare size={18} />
                <span>Research assistant</span>
              </button>

              <button
                className="nav-item"
                onClick={() => document.getElementById("pdf-upload")?.click()}
              >
                <FileText size={18} />
                <span>My documents</span>
              </button>

              <button className="nav-item" onClick={handleNewChat}>
                <Search size={18} />
                <span>Search library</span>
              </button>
            </div>

            <div className="sidebar-section recent">
              <p className="section-label">CURRENT DOCUMENT</p>

              <div className="empty-history">
                <FileText size={17} />
                <span>
                  {documentInfo
                    ? file?.name
                    : "Your research document will appear here."}
                </span>
              </div>

              <p className="section-label conversation-label">
                CONVERSATIONS
              </p>

              <div className="conversation-history">
                {historyLoading && (
                  <span className="history-message">Loading history...</span>
                )}

                {!historyLoading && conversations.length === 0 && (
                  <span className="history-message">
                    Your saved conversations will appear here.
                  </span>
                )}

                {conversations.map((conversation) => (
                  <div
                    className={`history-item ${
                      activeConversationId === conversation.id ? "active" : ""
                    }`}
                    key={conversation.id}
                  >
                    <button
                      className="history-open"
                      onClick={() => handleOpenConversation(conversation.id)}
                      title={conversation.title}
                    >
                      <MessageSquare size={15} />
                      <span>{conversation.title}</span>
                    </button>

                    <button
                      className="history-delete"
                      onClick={() => handleDeleteConversation(conversation.id)}
                      title="Delete conversation"
                    >
                      <X size={14} />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}

        <div className="sidebar-bottom">
          <button
            className="nav-item"
            onClick={() => setSettingsOpen(!settingsOpen)}
          >
            <Settings size={18} />
            {sidebarOpen && <span>Settings</span>}
          </button>

          <div className="profile">
            <div className="avatar">O</div>

            {sidebarOpen && (
              <div className="profile-info">
                <strong>Orynth Workspace</strong>
                <span>AI research environment</span>
              </div>
            )}
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Orynth</span>
            <span className="breadcrumb-divider">/</span>
            <strong>Research assistant</strong>
          </div>

          <div className="topbar-right">
            <div className="status">
              <span className="status-dot" />
              <span>AI workspace</span>
            </div>

            <button
              className="icon-button"
              onClick={() => setSettingsOpen(!settingsOpen)}
              title="Settings"
            >
              <Settings size={18} />
            </button>
          </div>
        </header>

        {settingsOpen && (
          <div className="settings-panel">
            <div className="settings-heading">
              <strong>Workspace settings</strong>
              <button
                className="icon-button"
                onClick={() => setSettingsOpen(false)}
              >
                <X size={17} />
              </button>
            </div>

            <label htmlFor="gemini-key">Gemini API key</label>
            <input
              id="gemini-key"
              type="password"
              placeholder="Enter your Gemini API key"
              value={apiKey}
              onChange={(e) => {
                setApiKey(e.target.value);
                setKeySaved(false);
              }}
            />

            <div className="settings-actions">
              <button
                className="index-button"
                onClick={handleSaveApiKey}
              >
                Save API key
              </button>

              {keySaved && (
                <button
                  className="attach-button"
                  onClick={handleRemoveApiKey}
                >
                  Remove key
                </button>
              )}
            </div>

            <p>
              {keySaved
                ? "Your API key is saved locally and will be reused automatically."
                : "Save your API key once to use it for future document indexing."}
            </p>
          </div>
        )}

        <div className="workspace">
          <motion.div
            className="welcome"
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
          >
            <div className="welcome-badge">
              <Sparkles size={14} />
              YOUR INTELLIGENT RESEARCH SPACE
            </div>

            <div className="hero-icon">
              <div className="hero-glow" />
              <div className="orbit orbit-one" />
              <div className="orbit orbit-two" />
              <div className="orbit orbit-three" />
              <Atom size={46} strokeWidth={1.5} />
            </div>

            <h1>
              Discover beyond
              <br />
              <span>what you know.</span>
            </h1>

            <p className="welcome-description">
              Upload your research, explore complex ideas, and uncover
              meaningful insights across your documents with AI.
            </p>

            {!answer && (
              <div className="suggestion-grid">
                {suggestions.map((item, index) => {
                  const Icon = item.icon;

                  return (
                    <motion.button
                      key={item.title}
                      className="suggestion-card"
                      whileHover={{ y: -4 }}
                      transition={{ duration: 0.2 }}
                      onClick={() => setQuestion(item.title)}
                    >
                      <div className="suggestion-icon">
                        <Icon size={19} />
                      </div>

                      <h3>{item.title}</h3>
                      <p>{item.description}</p>

                      <span className="suggestion-number">
                        0{index + 1}
                      </span>
                    </motion.button>
                  );
                })}
              </div>
            )}

            {documentInfo && (
              <div className="indexed-status">
                <CheckCircle2 size={18} />
                <div>
                  <strong>Document indexed successfully</strong>
                  <span>
                    {documentInfo.page_count} pages ·{" "}
                    {documentInfo.chunk_count} searchable chunks
                  </span>
                </div>
              </div>
            )}
            
            {chatMessages.length > 0 && (
              <div className="chat-transcript">
                {chatMessages.map((message, index) => (
                  <motion.div
                    key={`${activeConversationId}-${index}`}
                    className={`message-row ${
                      message.role === "user" ? "user-row" : "assistant-row"
                    }`}
                    initial={{ opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.25 }}
                  >
                    {message.role === "assistant" && (
                      <div className="message-avatar">
                        <Atom size={17} />
                      </div>
                    )}

                    <div className="message-content">
                      <span className="message-role">
                        {message.role === "user" ? "You" : "Orynth"}
                      </span>

                      <div className="message-bubble">
                        {message.content}
                      </div>

                      {message.role === "assistant" &&
                        index === chatMessages.length - 1 &&
                        sources.length > 0 && (
                          <div className="source-section">
                            <h3>
                              <BookOpen size={16} />
                              Retrieved sources
                            </h3>

                            {sources.map((source, sourceIndex) => (
                              <div
                                className="source-card"
                                key={`${source.document_id || ""}-${source.chunk_id || sourceIndex}`}
                              >
                                <strong>
                                  {source.filename || `Source ${sourceIndex + 1}`}
                                  {source.page ? ` · Page ${source.page}` : ""}
                                </strong>

                                <p>{source.text}</p>
                              </div>
                            ))}
                          </div>
                        )}
                    </div>

                    {message.role === "user" && (
                      <div className="user-avatar">
                        Y
                      </div>
                    )}
                  </motion.div>
                ))}

                {loading && (
                  <div className="message-row assistant-row">
                    <div className="message-avatar">
                      <Atom size={17} />
                    </div>

                    <div className="message-content">
                      <span className="message-role">Orynth</span>

                      <div className="message-bubble typing-bubble">
                        <LoaderCircle className="spin" size={17} />
                        <span>Analyzing your research...</span>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {error && (
              <div className="error-message">
                <AlertCircle size={17} />
                <span>{error}</span>
              </div>
            )}

            <div className="chat-container">
              {file && (
                <div className="file-chip">
                  <FileText size={17} />
                  <span>{file.name}</span>

                  <button
                    onClick={() => {
                      setFile(null);
                      setDocumentInfo(null);
                      setDocumentId("");
                    }}
                  >
                    <X size={15} />
                  </button>
                </div>
              )}

              <textarea
                placeholder="Ask anything about your research..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit();
                  }
                }}
                rows={2}
              />

              <div className="chat-actions">
                <label className="attach-button">
                  <Paperclip size={17} />
                  <span>Add PDF</span>

                  <input
                    id="pdf-upload"
                    type="file"
                    accept=".pdf"
                    hidden
                    onChange={handleUpload}
                  />
                </label>

                {file && !documentInfo && (
                  <button
                    className="index-button"
                    onClick={handleIndexDocument}
                    disabled={indexing}
                  >
                    {indexing ? (
                      <LoaderCircle className="spin" size={16} />
                    ) : (
                      <UploadCloud size={16} />
                    )}
                    {indexing ? "Indexing..." : "Index document"}
                  </button>
                )}

                <button
                  className="send-button"
                  onClick={handleSubmit}
                  disabled={!question.trim() || loading || !documentId}
                  title="Ask Orynth"
                >
                  {loading ? (
                    <LoaderCircle className="spin" size={19} />
                  ) : (
                    <ArrowUp size={19} />
                  )}
                </button>
              </div>
            </div>

            <div className="privacy-note">
              <ShieldCheck size={14} />
              AI-powered research · Answers grounded in your documents
            </div>
          </motion.div>
        </div>

        <footer className="footer">
          <span>ORYNTH · KNOWLEDGE INTELLIGENCE</span>
          <span>Turn knowledge into discovery.</span>
        </footer>
      </main>
    </div>
  );
}

export default App;