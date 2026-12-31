# Orynth — AI Research & Knowledge Intelligence

\<p align="center">
&#x20; \<img src="docs/images/orynth-interface.png" alt="Orynth AI Research Workspace" width="100%"/>
\</p>

\<p align="center">
&#x20; \<strong>Discover beyond what you know.\</strong>
&#x20; \<br/>
&#x20; An AI-powered research workspace for exploring, understanding, and extracting insights from scientific papers and technical documents.
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.11+-blue?logo=python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)" />
&#x20; \<img src="[https://img.shields.io/badge/React-Vite-61DAFB?logo=react](https://img.shields.io/badge/React-Vite-61DAFB?logo=react)" />
&#x20; \<img src="[https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)" />
&#x20; \<img src="[https://img.shields.io/badge/AI-Gemini-8E75B2](https://img.shields.io/badge/AI-Gemini-8E75B2)" />
&#x20; \<img src="[https://img.shields.io/badge/RAG-Hybrid%20Retrieval-purple](https://img.shields.io/badge/RAG-Hybrid%20Retrieval-purple)" />
\</p>

---

## Overview

**Orynth** is a full-stack AI research assistant designed to make technical reading and document analysis more efficient.

It combines Retrieval-Augmented Generation (RAG), semantic search, keyword-based retrieval, and large language models to help users interact with their research documents using natural language.

Instead of manually searching through lengthy PDFs, users can upload documents, index their contents, and ask questions to retrieve relevant information and generate context-grounded responses.

Orynth provides a dedicated research workspace with document management, persistent conversations, source retrieval, and an interactive interface designed for technical exploration.

## Features

### AI-Powered Document Question Answering

- Ask natural-language questions about indexed PDF documents.
- Generate answers using retrieved document context.
- Ground responses in relevant research content.
- Identify supporting source sections and chunks.

### Hybrid Retrieval Pipeline

- Dense semantic retrieval using Sentence Transformers.
- Sparse keyword retrieval using BM25.
- FAISS-based vector similarity search.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Cross-encoder reranking to improve relevance.

### Research Workspace

- Upload and index PDF research papers.
- Explore technical concepts and paper findings.
- Maintain conversations for different research tasks.
- Store conversation messages using SQLite.
- Associate documents with research conversations.
- Restore saved documents and indexes during backend startup.

### Modern User Interface

- React and Vite-based frontend.
- Dark, violet-themed research workspace.
- Animated neural-inspired background.
- Interactive document upload and question interface.
- Conversation history and document status indicators.
- Responsive workspace layout.

### Full-Stack Architecture

- React frontend.
- FastAPI backend.
- Modular document processing and retrieval pipeline.
- Gemini-powered answer generation.
- Persistent document storage and conversation database.

## Architecture

```mermaid
flowchart TD
    A[User] --> B[React + Vite Frontend]
    B --> C[FastAPI Backend]

    C --> D[PDF Processing]
    D --> E[Text Extraction]
    E --> F[Chunking]

    F --> G[Sentence Transformer Embeddings]
    G --> H[FAISS Vector Index]

    F --> I[BM25 Keyword Index]

    H --> J[Hybrid Retrieval]
    I --> J

    J --> K[Reciprocal Rank Fusion]
    K --> L[Cross Encoder Reranking]
    L --> M[Relevant Document Context]

    M --> N[Gemini Answer Generation]
    N --> O[Grounded Answer + Sources]
    O --> B

    C --> P[SQLite Conversation Store]
    C --> Q[Persistent PDF Storage]
```

## Technology Stack

| Component        | Technologies                 |
| ---------------- | ---------------------------- |
| Frontend         | React, Vite, JavaScript, CSS |
| Backend          | Python, FastAPI, Uvicorn     |
| PDF Processing   | PyPDF                        |
| Text Chunking    | LangChain Text Splitters     |
| Embeddings       | Sentence Transformers        |
| Vector Search    | FAISS                        |
| Keyword Search   | BM25                         |
| Retrieval Fusion | Reciprocal Rank Fusion       |
| Reranking        | Cross Encoder                |
| LLM              | Google Gemini API            |
| Database         | SQLite                       |
| Deployment       | Railway                      |

## Project Structure

```text
Orynth/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── conversation_store.py
│   │   └── ...
│   │
│   ├── rag/
│   │   ├── pdf_processor.py
│   │   ├── chunker.py
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   ├── generator.py
│   │   └── ...
│   │
│   ├── storage/
│   └── ...
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── ...
│   ├── public/
│   ├── package.json
│   └── ...
│
├── docs/
│   └── images/
│       └── orynth-interface.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

*Note: The structure above is a simplified overview. Some implementation files may differ.*

## Getting Started

### Prerequisites

- Python 3.11 or compatible version
- Node.js and npm
- Git
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/yuvika-03/mini-ai-knowledge-assistant.git
cd mini-ai-knowledge-assistant
```

### 2. Set Up the Backend

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Start the backend:

```bash
python -m uvicorn backend.app.main:app --reload --port 8000
```

Backend API:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 3. Set Up the Frontend

Open a new terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local frontend URL provided by Vite, typically:

```text
http://localhost:5173
```

### 4. Configure AI Access

Configure your Gemini API key using the application's supported settings or backend configuration.

**Never commit API keys, passwords, or other credentials to GitHub.**

## Application Workflow

1. Open the Orynth research workspace.
2. Upload a research paper in PDF format.
3. Index the document to extract text, generate chunks, and build retrieval indexes.
4. Enter a natural-language research question.
5. Retrieve relevant document passages using the hybrid retrieval pipeline.
6. Generate a context-grounded answer using the configured Gemini model.
7. Explore the response and its supporting source information.
8. Continue research through saved conversations.

## API Overview

| Endpoint                  | Method | Purpose                                  |
| ------------------------- | ------ | ---------------------------------------- |
| `/api/index`              | POST   | Upload and index a PDF                   |
| `/api/ask`                | POST   | Ask a question about an indexed document |
| `/api/conversations`      | GET    | Retrieve saved conversations             |
| `/api/conversations`      | POST   | Create a conversation                    |
| `/api/conversations/{id}` | GET    | Retrieve conversation messages           |
| `/api/conversations/{id}` | DELETE | Delete a conversation                    |

Additional endpoints may be available in the FastAPI application.

## Deployment

Orynth uses a separately hosted frontend and backend architecture.

- Frontend: React/Vite web application.
- Backend: FastAPI service.
- Persistent storage: PDF documents and SQLite data.
- AI generation: Gemini API.

The backend requires persistent storage for uploaded PDFs and application data. Deployment environments should be configured accordingly.

**Cloud deployment note:** The public interface and document indexing have been deployed, but cloud question-answering is currently being debugged. The local RAG pipeline and public API should be tested independently before claiming the hosted application is fully operational.

## Future Enhancements

- Reliable public-cloud AI question answering.
- Multi-document research and comparison.
- Improved conversation transcript restoration.
- Advanced source citation and page-level navigation.
- Document collections and research library.
- Exportable research summaries.
- Improved retrieval evaluation and answer quality.
- More efficient model loading and deployment.
- Authentication and user-specific workspaces.

## Motivation

Orynth was developed to explore the practical integration of information retrieval, vector databases, large language models, and full-stack application development into a unified research assistant.

The project demonstrates how modern AI systems can transform document-centric workflows into interactive knowledge exploration.

---

\<p align="center">   \<strong>Orynth — Turn knowledge into discovery.\</strong> \</p>
