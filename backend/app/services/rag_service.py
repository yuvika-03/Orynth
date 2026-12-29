
import hashlib
import os
import tempfile
from typing import Any

from dotenv import load_dotenv

from rag.pdf_processor import extract_text_from_pdf
from rag.chunker import create_chunks
from rag.embeddings import load_embedding_model, create_embeddings
from rag.vector_store import create_faiss_index
from rag.generator import configure_gemini, generate_answer
from rag.retriever import build_bm25_index, retrieve_relevant_chunks

# Load API key from project-root .env
load_dotenv()

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def index_pdf(pdf_bytes: bytes) -> dict[str, Any]:
    """Extract, chunk, embed and index a PDF into a reusable RAG session."""

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Configure it in the project .env file."
        )

    document_id = hashlib.sha256(pdf_bytes).hexdigest()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(pdf_bytes)
        pdf_path = temp_file.name

    try:
        page_records = extract_text_from_pdf(pdf_path)

        if not page_records:
            raise ValueError("No readable text was extracted from the PDF.")

        chunk_records = create_chunks(
            page_records,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        if not chunk_records:
            raise ValueError("No chunks were created from the PDF.")

        embedding_model = load_embedding_model(EMBEDDING_MODEL_NAME)

        vectors, chunk_records = create_embeddings(
            chunk_records,
            embedding_model,
        )

        faiss_index = create_faiss_index(vectors)
        bm25_index = build_bm25_index(chunk_records)

        gemini_client = configure_gemini(api_key)

        return {
            "document_id": document_id,
            "embedding_model": embedding_model,
            "faiss_index": faiss_index,
            "chunk_records": chunk_records,
            "gemini_client": gemini_client,
            "page_count": len(page_records),
            "chunk_count": len(chunk_records),
            "bm25_index": bm25_index,
        }

    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)


def ask_question(
    question: str,
    knowledge_base: dict[str, Any],
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """Retrieve relevant chunks and generate a grounded answer."""

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if not knowledge_base:
        raise ValueError("Please index a document before asking questions.")

    retrieved_records = retrieve_relevant_chunks(
        question,
        knowledge_base["embedding_model"],
        knowledge_base["faiss_index"],
        knowledge_base["chunk_records"],
        top_k,
        bm25_index=knowledge_base["bm25_index"],
    )

    answer = generate_answer(
        question,
        retrieved_records,
        knowledge_base["gemini_client"],
    )

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_records,
    }


def ask_multiple_documents(
    question: str,
    knowledge_bases: list[dict[str, Any]],
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """Retrieve evidence across multiple PDFs and generate one answer."""

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if not knowledge_bases:
        raise ValueError("No indexed documents are available.")

    all_sources = []

    for knowledge_base in knowledge_bases:
        if not knowledge_base:
            continue

        retrieved_records = retrieve_relevant_chunks(
            question,
            knowledge_base["embedding_model"],
            knowledge_base["faiss_index"],
            knowledge_base["chunk_records"],
            top_k,
            bm25_index=knowledge_base["bm25_index"],
        )

        for record in retrieved_records:
            source_record = record.copy()

            source_record["document_id"] = knowledge_base["document_id"]
            source_record["filename"] = knowledge_base.get(
                "filename",
                knowledge_base["document_id"],
            )

            all_sources.append(source_record)

    if not all_sources:
        raise ValueError("No relevant evidence was retrieved.")

    # Sort by the retrieval rank, keeping evidence from all PDFs.
    all_sources.sort(key=lambda record: record.get("rank", 999))

    # Keep a manageable evidence context for Gemini.
    final_sources = all_sources[:top_k * len(knowledge_bases)]

    gemini_client = knowledge_bases[0]["gemini_client"]

    answer = generate_answer(
        question,
        final_sources,
        gemini_client,
    )

    return {
        "question": question,
        "answer": answer,
        "sources": final_sources,
        "document_count": len(knowledge_bases),
    }
