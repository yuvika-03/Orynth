
import os
import logging
from typing import Any
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from uuid import uuid4
from backend.app.conversation_store import (
    initialize_database,
    create_conversation,
    save_message,
    list_conversations,
    get_conversation,
    delete_conversation,
    register_document,
    attach_document_to_conversation,
    list_documents,
    get_conversation_documents,
)
from backend.app.services.rag_service import (
    index_pdf, ask_question, ask_multiple_documents
)
logger = logging.getLogger(__name__)
app = FastAPI(
    title="Mini AI Knowledge Assistant API",
    description="PDF-based RAG question-answering backend",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://orynth-production-fa9a095b.up.railway.app",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Temporary in-memory knowledge base
knowledge_bases: dict[str, dict[str, Any]] = {}
initialize_database()

@app.on_event("startup")
def restore_saved_documents():
    restore_enabled = os.getenv(
        "ORYNTH_RESTORE_DOCUMENTS",
        "true",
    ).lower() == "true"

    if not restore_enabled:
        print("Skipping saved PDF restoration (cloud lightweight mode).")
        return

    documents = list_documents()
    print(f"Restoring {len(documents)} saved documents...")
    
    for document in documents:
        document_id = document["id"]
        file_path = document["file_path"]

        if not os.path.exists(file_path):
            print(f"Missing PDF: {file_path}")
            continue

        try:
            with open(file_path, "rb") as pdf_file:
                pdf_bytes = pdf_file.read()

            knowledge_base = index_pdf(pdf_bytes)

            # Preserve the original registered document ID.
            knowledge_base["document_id"] = document_id

            knowledge_bases[document_id] = knowledge_base

            print(
                f"Restored: {document['filename']} "
                f"({knowledge_base['chunk_count']} chunks)"
            )

        except Exception as exc:
            print(
                f"Failed to restore {document['filename']}: {exc}"
            )

    print(
        f"Document restoration complete. "
        f"Active knowledge bases: {len(knowledge_bases)}"
    )

class AskRequest(BaseModel):
    document_id: str
    question: str
    conversation_id: str | None = None

class AskConversationRequest(BaseModel):
    conversation_id: str
    question: str

@app.get("/")
def root():
    return {
        "status": "online",
        "message": "Mini AI Knowledge Assistant API is running",
    }


@app.post("/api/conversations")
def new_conversation():
    conversation_id = str(uuid4())
    create_conversation(conversation_id)

    return {
        "id": conversation_id,
        "title": "New conversation",
    }


@app.get("/api/conversations")
def get_conversations():
    return list_conversations()


@app.get("/api/conversations/{conversation_id}")
def get_saved_conversation(conversation_id: str):
    conversation = get_conversation(conversation_id)

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return conversation


@app.delete("/api/conversations/{conversation_id}")
def remove_conversation(conversation_id: str):
    deleted = delete_conversation(conversation_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return {"message": "Conversation deleted successfully."}



@app.post("/api/index")
async def index_document(
    file: UploadFile = File(...),
    conversation_id: str | None = Form(default=None),):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file.",
        )
    if conversation_id:
        conversation = get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )
    pdf_bytes = await file.read()
    try:
        # Keep the existing RAG indexing pipeline.
        knowledge_base = index_pdf(pdf_bytes)
        document_id = knowledge_base["document_id"]

        # Preserve the active in-memory knowledge base.
        knowledge_bases[document_id] = knowledge_base

        # Store the original PDF permanently.
        storage_dir = os.path.join(
            os.getenv(
                "ORYNTH_DATA_DIR",
                os.path.join(os.path.dirname(__file__), "..", "storage"),
            ),
            "documents",
        )
        storage_dir = os.path.abspath(storage_dir)
        os.makedirs(storage_dir, exist_ok=True)
        file_path = os.path.join(
            storage_dir,
            f"{document_id}.pdf",
        )
        with open(file_path, "wb") as pdf_file:
            pdf_file.write(pdf_bytes)
        print("PDF STORAGE PATH:", file_path)
        print("PDF EXISTS:", os.path.exists(file_path))
        print("PDF SIZE:", os.path.getsize(file_path))
        # Register document metadata in SQLite.
        register_document(
            document_id=document_id,
            filename=os.path.basename(file.filename),
            file_path=file_path,
            page_count=knowledge_base["page_count"],
            chunk_count=knowledge_base["chunk_count"],
        )

        # Associate this PDF with the active conversation.
        if conversation_id:
            attach_document_to_conversation(
                conversation_id,
                document_id,
            )
        return {
            "message": "PDF indexed and saved successfully",
            "document_id": document_id,
            "page_count": knowledge_base["page_count"],
            "chunk_count": knowledge_base["chunk_count"],
            "conversation_id": conversation_id,
        }
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Indexing failed: {exc}",
        )


@app.post("/api/ask-conversation")
def ask_conversation(request: AskConversationRequest):
    conversation = get_conversation(request.conversation_id)

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    documents = get_conversation_documents(
        request.conversation_id
    )

    if not documents:
        raise HTTPException(
            status_code=400,
            detail="No PDFs are attached to this conversation.",
        )

    active_knowledge_bases = []

    for document in documents:
        knowledge_base = knowledge_bases.get(document["id"])

        if knowledge_base:
            knowledge_base["filename"] = document["filename"]
            active_knowledge_bases.append(knowledge_base)

    if not active_knowledge_bases:
        raise HTTPException(
            status_code=404,
            detail="No attached PDFs are currently indexed.",
        )

    try:
        result = ask_multiple_documents(
            request.question,
            active_knowledge_bases,
        )

        save_message(
            request.conversation_id,
            "user",
            request.question,
        )

        save_message(
            request.conversation_id,
            "assistant",
            result.get("answer", ""),
        )

        return result

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Multi-document question failed: {exc}",
        )


@app.post("/api/ask")
def ask_document(request: AskRequest):
    print("ASK REQUEST RECEIVED")
    print("Document ID:", request.document_id)
    print("Question length:", len(request.question))

    knowledge_base = knowledge_bases.get(request.document_id)

    if knowledge_base is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found. Please index the PDF first.",
        )

    try:
        print("Starting retrieval and generation...")

        result = ask_question(
            request.question,
            knowledge_base,
        )

        print("Answer generation completed.")

        if request.conversation_id:
            conversation = get_conversation(
                request.conversation_id
            )

            if conversation is None:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found.",
                )

            save_message(
                request.conversation_id,
                "user",
                request.question,
            )

            save_message(
                request.conversation_id,
                "assistant",
                result.get("answer", ""),
            )

        print("Returning answer successfully.")
        return result

    except HTTPException:
        raise

    except Exception as exc:
        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Question failed: {str(exc)}",
        )
