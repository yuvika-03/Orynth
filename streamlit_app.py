import os
import tempfile
import hashlib
import html

import streamlit as st
from dotenv import load_dotenv

from rag.pdf_processor import extract_text_from_pdf
from rag.chunker import create_chunks
from rag.embeddings import load_embedding_model, create_embeddings
from rag.vector_store import create_faiss_index
from rag.retriever import retrieve_relevant_chunks
from rag.generator import configure_gemini, generate_answer


# =========================================================
# CONFIGURATION
# =========================================================
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Nexus | AI Research Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM DESIGN SYSTEM
# =========================================================
st.markdown(
    """
    <style>
    :root {
        --bg: #0b1020;
        --panel: #11182b;
        --panel-soft: #151e33;
        --border: rgba(148, 163, 184, .16);
        --text: #edf2ff;
        --muted: #9aa8c4;
        --accent: #8b5cf6;
        --accent2: #38bdf8;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(91, 63, 180, .20), transparent 34%),
            radial-gradient(ellipse at 92% 8%, rgba(14, 165, 233, .10), transparent 28%),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    /* Use the full main canvas instead of a narrow centered column */
    [data-testid="stMain"] > div,
    [data-testid="stMain"] .block-container {
        width: 100% !important;
        max-width: 100% !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
    }
    .block-container {
        padding-top: 1.05rem !important;
        padding-bottom: 5rem !important;
        padding-left: clamp(1rem, 3vw, 3rem) !important;
        padding-right: clamp(1rem, 3vw, 3rem) !important;
    }
    [data-testid="stHorizontalBlock"] {
        width: 100%;
        gap: 1rem;
    }

    h1, h2, h3 { letter-spacing: -.035em; }
    h1 { font-weight: 750 !important; }
    p, li { line-height: 1.65; }

    [data-testid="stSidebar"] {
        background: rgba(12, 18, 34, .96);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: .7rem;
        margin: .2rem 0 1.8rem;
    }
    .brand-mark {
        width: 42px;
        height: 42px;
        border-radius: 14px;
        display: grid;
        place-items: center;
        font-size: 1.3rem;
        background: linear-gradient(135deg, #7c3aed, #2563eb);
        box-shadow: 0 8px 30px rgba(99, 102, 241, .28);
    }
    .brand-name { font-weight: 800; font-size: 1.08rem; color: #f5f7ff; }
    .brand-sub { font-size: .72rem; color: var(--muted); margin-top: .12rem; }

    .eyebrow {
        color: #a5b4fc;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: .5rem;
    }
    .hero-title {
        font-size: clamp(1.9rem, 4vw, 2.65rem);
        font-weight: 800;
        line-height: 1.15;
        letter-spacing: -.055em;
        margin-bottom: .45rem;
        color: #f8faff;
    }
    .hero-copy {
        color: #a6b3ce;
        max-width: 720px;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .dashboard-banner {
        display:flex; align-items:center; justify-content:space-between; gap:1rem;
        border:1px solid rgba(139,92,246,.24); border-radius:18px; padding:1rem 1.25rem;
        background:linear-gradient(110deg,rgba(91,63,180,.16),rgba(17,24,43,.75) 55%,rgba(14,165,233,.08));
        margin:.8rem 0 1.1rem;
    }
    .banner-title { color:#f3f4ff; font-size:1rem; font-weight:750; }
    .banner-copy { color:#9eacc8; font-size:.82rem; margin-top:.2rem; }
    .banner-icon { flex:0 0 48px; height:48px; border-radius:15px; display:grid; place-items:center; font-size:1.35rem; background:linear-gradient(135deg,#7c3aed,#2563eb); }
    .prompt-card { background:rgba(17,24,43,.82); border:1px solid rgba(148,163,184,.14); border-radius:15px; padding:.9rem 1rem; color:#dbe5ff; min-height:88px; }
    .prompt-label { color:#8fa0bf; font-size:.72rem; margin-bottom:.4rem; }
    .prompt-text { font-size:.88rem; font-weight:650; }
    .paper-overview {
        display:grid; grid-template-columns:minmax(0, 1.7fr) minmax(220px, 1fr);
        gap:1rem; border:1px solid rgba(148,163,184,.15); border-radius:18px;
        padding:1.1rem 1.25rem; background:linear-gradient(120deg,rgba(17,24,43,.92),rgba(20,30,51,.72));
        margin:.9rem 0 1.2rem;
    }
    .paper-kicker { color:#8fa0bf; font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
    .paper-name { color:#f2f5ff; font-size:1.02rem; font-weight:750; margin:.3rem 0; overflow-wrap:anywhere; }
    .paper-description { color:#9eacc8; font-size:.82rem; }
    .paper-stat { display:flex; justify-content:space-between; gap:.5rem; padding:.38rem 0; border-bottom:1px solid rgba(148,163,184,.10); font-size:.78rem; }
    .paper-stat:last-child { border-bottom:0; }
    .paper-stat-label { color:#8fa0bf; }
    .paper-stat-value { color:#dbe5ff; font-weight:650; text-align:right; }
    .quick-prompt-caption { color:#91a0bd; font-size:.76rem; margin:.2rem 0 .65rem; }
    .dashboard-section { font-size:1.05rem; font-weight:780; color:#f1f5ff; margin:1.2rem 0 .65rem; }
    .surface {
        background: linear-gradient(145deg, rgba(21, 30, 51, .92), rgba(15, 22, 39, .92));
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 1.2rem 1.35rem;
        box-shadow: 0 18px 55px rgba(0, 0, 0, .12);
    }
    .surface-title {
        font-size: 1rem;
        font-weight: 750;
        color: #f0f4ff;
        margin-bottom: .35rem;
    }
    .surface-copy {
        color: var(--muted);
        font-size: .84rem;
        margin-bottom: .9rem;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: .4rem;
        padding: .35rem .65rem;
        border-radius: 999px;
        border: 1px solid rgba(52, 211, 153, .25);
        background: rgba(16, 185, 129, .10);
        color: #6ee7b7;
        font-size: .76rem;
        font-weight: 650;
    }
    .metric-card {
        background: rgba(17, 24, 43, .82);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        min-height: 100px;
    }
    .metric-label { color: #98a7c3; font-size: .78rem; margin-bottom: .4rem; }
    .metric-value { color: #f4f7ff; font-size: 1.65rem; font-weight: 800; line-height: 1; }
    .metric-note { color: #7485a5; font-size: .72rem; margin-top: .45rem; }

    .section-heading {
        font-size: 1.18rem;
        font-weight: 780;
        letter-spacing: -.025em;
        margin: 1.5rem 0 .25rem;
        color: #f2f5ff;
    }
    .section-subheading {
        color: #94a3bd;
        font-size: .85rem;
        margin-bottom: 1rem;
    }

    .welcome-card {
        border: 1px solid rgba(139, 92, 246, .25);
        border-radius: 20px;
        padding: 1.35rem;
        background: linear-gradient(120deg, rgba(91, 63, 180, .14), rgba(17, 24, 43, .72));
        margin: .8rem 0 1.2rem;
    }
    .welcome-title { color: #f4f3ff; font-size: 1.08rem; font-weight: 750; }
    .welcome-copy { color: #a7b3ce; font-size: .88rem; margin-top: .35rem; }

    .source-chip {
        display: inline-block;
        padding: .28rem .55rem;
        margin: .15rem .2rem .15rem 0;
        background: rgba(56, 189, 248, .09);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, .18);
        border-radius: 8px;
        font-size: .74rem;
        font-weight: 650;
    }

    .stButton > button {
        border-radius: 11px;
        border: 1px solid rgba(139, 92, 246, .35);
        background: linear-gradient(135deg, #7c3aed, #4f46e5);
        color: white;
        font-weight: 700;
        transition: all .18s ease;
    }
    .stButton > button:hover {
        border-color: #a78bfa;
        box-shadow: 0 8px 24px rgba(99, 102, 241, .22);
        transform: translateY(-1px);
    }

    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(139, 92, 246, .35);
        border-radius: 14px;
        background: rgba(10, 15, 29, .42);
        padding: .5rem;
    }
    [data-testid="stChatMessage"] {
        width: 100%;
        background: rgba(17, 24, 43, .64);
        border: 1px solid rgba(148, 163, 184, .13);
        border-radius: 16px;
        padding: .9rem 1.1rem;
        margin: 0 0 .9rem 0;
        box-sizing: border-box;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        max-width: 100%;
        overflow-wrap: anywhere;
    }
    [data-testid="stChatMessage"] h1,
    [data-testid="stChatMessage"] h2,
    [data-testid="stChatMessage"] h3,
    [data-testid="stChatMessage"] h4 {
        margin-top: .8rem;
        margin-bottom: .45rem;
    }
    [data-testid="stChatMessage"] ul,
    [data-testid="stChatMessage"] ol {
        padding-left: 1.35rem;
        margin-top: .3rem;
        margin-bottom: .65rem;
    }
    [data-testid="stChatMessage"] p {
        margin-bottom: .55rem;
    }
    [data-testid="stChatMessage"] h3 {
        font-size: 1.12rem;
    }
    [data-testid="stChatMessage"] h4 {
        font-size: .98rem;
    }
    [data-testid="stChatInput"] {
        border-color: rgba(139, 92, 246, .28);
    }
    [data-testid="stExpander"] {
        width: 100%;
        border: 1px solid var(--border);
        border-radius: 13px;
        background: rgba(17, 24, 43, .52);
        margin-bottom: .55rem;
    }
    [data-testid="stExpander"] details summary {
        padding: .65rem .9rem;
        font-weight: 650;
    }
    [data-testid="stExpander"] details div[role="region"] {
        padding: .3rem .9rem .8rem;
    }
    [data-testid="stChatInput"] {
        width: 100%;
        max-width: 100%;
    }
    [data-testid="stBottom"] {
        background: linear-gradient(180deg, rgba(11, 16, 32, 0), rgba(11, 16, 32, .96) 24%);
        padding-top: .45rem;
    }
    [data-testid="stBottom"] [data-testid="stChatInput"] {
        border: 1px solid rgba(139, 92, 246, .30);
        border-radius: 15px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, .24);
    }
    [data-testid="stBottom"] > div {
        padding-bottom: .65rem;
    }
    hr { border-color: var(--border) !important; }
    .footer-note {
        text-align: center;
        color: #65738f;
        font-size: .75rem;
        padding-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD ENVIRONMENT AND API KEY
# =========================================================
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None


# =========================================================
# SIDEBAR / PRODUCT NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">🧠</div>
            <div>
                <div class="brand-name">Nexus Research</div>
                <div class="brand-sub">AI knowledge workspace</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="eyebrow">Workspace</div>', unsafe_allow_html=True)
    st.markdown("**📄 Research chat**")
    st.caption("Ask grounded questions about your uploaded paper.")

    st.divider()
    st.markdown('<div class="eyebrow">Your document</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload a research paper",
        type=["pdf"],
        help="PDF text is extracted, chunked, embedded, and indexed for retrieval.",
    )

    st.divider()
    st.markdown('<div class="eyebrow">Retrieval settings</div>', unsafe_allow_html=True)
    st.caption(f"Embedding model: `{EMBEDDING_MODEL_NAME}`")
    st.caption(f"Top-K context: **{TOP_K} chunks**")
    st.caption(f"Chunk size: **{CHUNK_SIZE}** · overlap: **{CHUNK_OVERLAP}**")

    if st.button("🧹 Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        '<div class="footer-note">Private document workspace · Source-grounded responses</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# HEADER
# =========================================================
st.markdown('<div class="eyebrow">YOUR PERSONAL RESEARCH COPILOT</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Understand papers.<br>Get to the evidence faster.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-copy">Ask technical questions, explore key findings, and trace every answer back to the document passages that support it.</div>',
    unsafe_allow_html=True,
)

if not api_key:
    st.error("GEMINI_API_KEY is missing. Add it to your .env file or Streamlit secrets.")
    st.stop()

if uploaded_file is None:
    st.markdown(
        """
        <div class="dashboard-banner">
          <div>
            <div class="banner-title">👋 Your research workspace is ready</div>
            <div class="banner-copy">Upload a paper from the sidebar to create a searchable, source-grounded AI workspace.</div>
          </div>
          <div class="banner-icon">📚</div>
        </div>
        """, unsafe_allow_html=True
    )
    st.markdown('<div class="dashboard-section">How Nexus works</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-label">STEP 01</div><div class="metric-value">📄 PDF</div><div class="metric-note">Upload your paper and extract its text.</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-label">STEP 02</div><div class="metric-value">🔎 RAG</div><div class="metric-note">Retrieve relevant passages from the index.</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-label">STEP 03</div><div class="metric-value">✨ Q&A</div><div class="metric-note">Ask questions and trace answers to evidence.</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-section">Explore with a research question</div>', unsafe_allow_html=True)
    prompts = [
        ("CORE CONTRIBUTIONS", "What problem does this paper solve, and what are its main contributions?"),
        ("METHODOLOGY", "Explain the proposed methodology step by step."),
        ("RESULTS & LIMITATIONS", "Summarize the key results and limitations reported in the paper."),
    ]
    cols = st.columns(3)
    for col, (label, prompt) in zip(cols, prompts):
        with col:
            st.markdown(f'<div class="prompt-card"><div class="prompt-label">{label}</div><div class="prompt-text">{prompt}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-section">Built for evidence-first research</div>', unsafe_allow_html=True)
    features = [
        ("🧠", "Context-grounded answers", "Responses generated from retrieved paper passages."),
        ("📌", "Source traceability", "Inspect pages and chunks supporting each answer."),
        ("⚡", "Searchable document", "Embedding-based retrieval over indexed chunks."),
        ("🔐", "Focused workspace", "A clean space to work through your research."),
    ]
    fcols = st.columns(4)
    for col, (emoji, title, desc) in zip(fcols, features):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{emoji} FEATURE</div><div class="surface-title">{title}</div><div class="metric-note">{desc}</div></div>', unsafe_allow_html=True)
    st.stop()


# DOCUMENT CHANGE DETECTION AND CHAT STATE
# =========================================================
pdf_bytes = uploaded_file.getvalue()
document_id = hashlib.md5(pdf_bytes).hexdigest()

if "document_id" not in st.session_state or st.session_state.document_id != document_id:
    st.session_state.document_id = document_id
    st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================================
# BUILD KNOWLEDGE BASE
# =========================================================
@st.cache_resource(show_spinner=False)
def build_knowledge_base(pdf_bytes, api_key):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(pdf_bytes)
        pdf_path = temp_file.name

    try:
        page_records = extract_text_from_pdf(pdf_path)
        chunk_records = create_chunks(
            page_records,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        if not chunk_records:
            raise ValueError("No chunks were created from the PDF.")

        embedding_model = load_embedding_model(EMBEDDING_MODEL_NAME)
        vectors, chunk_records = create_embeddings(chunk_records, embedding_model)
        faiss_index = create_faiss_index(vectors)
        gemini_client = configure_gemini(api_key)

        return (
            embedding_model,
            faiss_index,
            chunk_records,
            gemini_client,
            len(page_records),
        )
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)


# =========================================================
# PROCESS DOCUMENT
# =========================================================
with st.spinner("Building your document knowledge base…"):
    try:
        (
            embedding_model,
            faiss_index,
            chunk_records,
            gemini_client,
            page_count,
        ) = build_knowledge_base(pdf_bytes, api_key)
    except Exception as error:
        st.error(f"Could not process the PDF: {type(error).__name__}: {error}")
        st.stop()


# =========================================================
# DOCUMENT STATUS / METRICS
# =========================================================
file_size_mb = len(pdf_bytes) / (1024 * 1024)
first_chunk_text = ""
if chunk_records:
    first_chunk_text = str(chunk_records[0].get("text", "")).strip()
preview_text = first_chunk_text[:420] + ("…" if len(first_chunk_text) > 420 else "")
safe_filename = html.escape(uploaded_file.name)
safe_preview = html.escape(preview_text)

st.markdown(
    f"""
    <div class="paper-overview">
      <div>
        <div class="paper-kicker">📄 Current research paper</div>
        <div class="paper-name">{safe_filename}</div>
        <div class="status-pill">● Knowledge base ready</div>
        <div class="paper-description" style="margin-top:.7rem;">{safe_preview if safe_preview else "PDF processed and indexed for document-grounded question answering."}</div>
      </div>
      <div>
        <div class="paper-stat"><span class="paper-stat-label">Processing</span><span class="paper-stat-value">Complete</span></div>
        <div class="paper-stat"><span class="paper-stat-label">PDF size</span><span class="paper-stat-value">{file_size_mb:.2f} MB</span></div>
        <div class="paper-stat"><span class="paper-stat-label">Pages extracted</span><span class="paper-stat-value">{page_count}</span></div>
        <div class="paper-stat"><span class="paper-stat-label">Indexed chunks</span><span class="paper-stat-value">{len(chunk_records)}</span></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Document pages</div><div class="metric-value">{page_count}</div><div class="metric-note">Text-extracted pages</div></div>', unsafe_allow_html=True)
with metric2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Indexed chunks</div><div class="metric-value">{len(chunk_records)}</div><div class="metric-note">Searchable passages</div></div>', unsafe_allow_html=True)
with metric3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Context retrieval</div><div class="metric-value">{TOP_K}</div><div class="metric-note">Chunks sent to answer generation</div></div>', unsafe_allow_html=True)
with metric4:
    st.markdown('<div class="metric-card"><div class="metric-label">Answer grounding</div><div class="metric-value">On</div><div class="metric-note">Retrieved context + source refs</div></div>', unsafe_allow_html=True)


# =========================================================
# CHAT WORKSPACE
# =========================================================
st.markdown('<div class="section-heading">Research conversation</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subheading">Explore the paper through questions. Open the evidence panel to inspect the retrieved passages.</div>', unsafe_allow_html=True)

if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-card">
            <div class="welcome-title">✨ Start exploring this paper</div>
            <div class="welcome-copy">Choose a research question below to launch your first grounded conversation, or type your own question in the chat box.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="quick-prompt-caption">QUICK START QUESTIONS · CLICK TO ASK</div>', unsafe_allow_html=True)
    prompt_cols = st.columns(3)
    suggestions = [
        "What are the main contributions of this paper?",
        "Explain the proposed methodology.",
        "What are the key limitations?",
    ]
    for col, suggestion in zip(prompt_cols, suggestions):
        with col:
            if st.button(suggestion, use_container_width=True, key=f"quick_prompt_{suggestion}"):
                st.session_state.pending_question = suggestion
                st.rerun()


# =========================================================
# DISPLAY CHAT HISTORY
# =========================================================
for message_index, message in enumerate(st.session_state.messages):
    if message["role"] == "assistant":
        with st.chat_message("assistant"):
            with st.expander(
                f"Previous answer · {message_index // 2 + 1}",
                expanded=False,
            ):
                st.markdown(message["content"])
    else:
        with st.chat_message("user"):
            st.markdown(message["content"])


# =========================================================
# CHAT INPUT
# =========================================================
pending_question = st.session_state.pop("pending_question", None)
question = st.chat_input("Ask a question about your paper…")

if pending_question:
    question = pending_question


# =========================================================
# PROCESS QUESTION
# =========================================================
if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    # Use the current question for retrieval. Previous turns are retained
    # in chat display, but are not concatenated into the semantic query.
    retrieval_query = question

    try:
        with st.spinner("Searching the paper for relevant evidence…"):
            retrieved_records = retrieve_relevant_chunks(
                retrieval_query,
                embedding_model,
                faiss_index,
                chunk_records,
                TOP_K,
            )
    except Exception as error:
        st.error(f"Retrieval error: {type(error).__name__}: {error}")
        st.stop()

    with st.expander("🔎 Inspect retrieved evidence", expanded=False):
        st.caption(f"Search query: {retrieval_query}")
        st.caption(f"Retrieved {len(retrieved_records)} passages")
        for record in retrieved_records:
            st.markdown(
                f"**Rank {record.get('rank', '?')} · Page {record.get('page', '?')} · Chunk {record.get('chunk_number', '?')}**"
            )
            st.write(record.get("text", ""))
            details = []
            if record.get("similarity") is not None:
                details.append(f"Dense similarity: {record['similarity']:.4f}")
            if record.get("bm25_score") is not None:
                details.append(f"BM25: {record['bm25_score']:.4f}")
            if record.get("rrf_score") is not None:
                details.append(f"RRF: {record['rrf_score']:.5f}")
            if details:
                st.caption(" · ".join(details))
            st.divider()

    with st.chat_message("assistant"):
        try:
            with st.spinner("Synthesizing a source-grounded answer…"):
                answer = generate_answer(
                    question,
                    retrieved_records,
                    gemini_client,
                )

            st.markdown("### ✨ Answer")
            st.markdown(answer)

            st.markdown("#### 📚 Evidence sources")
            for record in retrieved_records:
                with st.expander(
                    f"Page {record.get('page', '?')} · Chunk {record.get('chunk_number', '?')}"
                ):
                    st.write(record.get("text", ""))
                    if record.get("similarity") is not None:
                        st.caption(f"Dense similarity: {record['similarity']:.4f}")
                    if record.get("bm25_score") is not None:
                        st.caption(f"BM25 score: {record['bm25_score']:.4f}")
                    if record.get("rrf_score") is not None:
                        st.caption(f"Fusion rank score: {record['rrf_score']:.5f}")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )

        except Exception as error:
            error_text = str(error)
            if "429" in error_text:
                st.warning("Gemini API quota reached. Your retrieved evidence remains available; try again after the quota resets.")
            elif "503" in error_text:
                st.warning("Gemini is temporarily busy. Please try again shortly.")
            else:
                st.error(f"Answer generation error: {type(error).__name__}: {error}")


st.markdown(
    '<div class="footer-note">Nexus Research · Answers are generated from retrieved document context. Always verify critical findings against the original paper.</div>',
    unsafe_allow_html=True,
)
