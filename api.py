"""FastAPI wrapper for the LangChain + ChromaDB + Gemini RAG chatbot."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from rag_app import (
    DATA_DIR,
    EMBEDDING_MODEL,
    LLM_MODELS,
    NOT_FOUND_MESSAGE,
    SYSTEM_INSTRUCTION,
    TOP_K,
    extract_text,
    find_document,
    get_vector_store,
    index_chunks,
    load_and_split_document,
    load_api_key,
)

# Number of recent chat messages (user + assistant) kept per session.
MAX_HISTORY_MESSAGES = 6
ALLOWED_EXTENSIONS = {".pdf", ".txt"}

REWRITE_INSTRUCTION = (
    "Given the conversation history and the user's latest question, rewrite the "
    "latest question into a standalone search query that can be understood without "
    "the conversation history. Do NOT answer the question. Return only the "
    "rewritten question."
)

app = FastAPI(
    title="RAG Document Chatbot API",
    description="Ask document-grounded questions using LangChain, ChromaDB, and Gemini.",
    version="1.0.0",
)

# Simple in-memory conversation store keyed by session_id.
CHAT_SESSIONS: dict[str, list[dict]] = {}
INDEXED_VERSIONS: dict[str, int] = {}


# --- Request / Response Schemas ---
class PredictRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask about the document.")
    document: Optional[str] = Field(
        default=None,
        description='Filename inside "data/" (optional; defaults to the first document).',
    )
    session_id: str = Field(
        default="default",
        description="Conversation ID used to keep multi-turn chat memory.",
    )


class PredictResponse(BaseModel):
    answer: str
    sources: list[str]
    document: str
    session_id: str


class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_total: int
    chunks_added: int


# --- Helpers ---
def list_documents(data_dir: Path = DATA_DIR) -> list[str]:
    """Return sorted PDF and TXT filenames currently inside the data folder."""
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
    return sorted(
        path.name
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
    )


@lru_cache(maxsize=1)
def get_runtime():
    """Initialize and cache the Chroma vector store and LangChain chains once."""
    api_key = load_api_key()
    vector_store = get_vector_store(api_key)

    llms = [
        ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            max_retries=1,
            timeout=20,
        )
        for model_name in LLM_MODELS
    ]
    llm = llms[0].with_fallbacks(llms[1:])

    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", REWRITE_INSTRUCTION),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ]
    )
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_INSTRUCTION),
            MessagesPlaceholder("chat_history"),
            (
                "human",
                "Context chunks:\n\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer using only the context chunks above.",
            ),
        ]
    )
    return vector_store, rewrite_prompt | llm, answer_prompt | llm


def ensure_indexed(vector_store, file_path: Path) -> tuple[int, int]:
    """Index a document if new/changed; returns (total_chunks, added_chunks)."""
    stat = file_path.stat()
    version_key = f"{file_path.name}:{stat.st_size}:{int(stat.st_mtime)}"
    if version_key in INDEXED_VERSIONS:
        return INDEXED_VERSIONS[version_key], 0

    chunks = load_and_split_document(file_path)
    added = index_chunks(vector_store, file_path.name, chunks)
    INDEXED_VERSIONS[version_key] = len(chunks)
    return len(chunks), added


def to_lc_history(messages: list[dict]) -> list:
    """Convert recent messages into LangChain HumanMessage / AIMessage objects."""
    history = []
    for msg in messages[-MAX_HISTORY_MESSAGES:]:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            history.append(AIMessage(content=msg["content"]))
    return history


def format_citations(results: list[tuple[Document, float]]) -> list[str]:
    """Return sorted, deduplicated page citations (or chunk labels for TXT files)."""
    citations: set[tuple[str, int, int]] = set()
    for doc, _distance in results:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        if page is not None:
            citations.add((source, 0, int(page)))
        else:
            chunk_num = doc.metadata.get("chunk_index", -1) + 1
            citations.add((source, 1, chunk_num))

    return [
        f"{source}, page {num}" if kind == 0 else f"{source} (chunk {num})"
        for source, kind, num in sorted(citations)
    ]


# --- Endpoints ---
@app.get("/")
def home():
    """Home endpoint showing API status, available endpoints, and documents."""
    return {
        "message": "RAG Document Chatbot API is running.",
        "endpoints": {
            "home": "GET /",
            "predict": "POST /predict",
            "upload": "POST /upload",
            "docs": "GET /docs",
        },
        "models": {
            "llm": LLM_MODELS[0],
            "fallbacks": LLM_MODELS[1:],
            "embeddings": EMBEDDING_MODEL,
        },
        "documents": list_documents(),
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or TXT file, save it to data/, and index it in ChromaDB."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    safe_name = Path(file.filename).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Only .pdf and .txt are allowed.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target_path = DATA_DIR / safe_name
    target_path.write_bytes(content)

    try:
        vector_store, _, _ = get_runtime()
        chunks_total, chunks_added = ensure_indexed(vector_store, target_path)
    except ValueError as exc:
        target_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

    return UploadResponse(
        message=f"Uploaded and indexed '{safe_name}'.",
        filename=safe_name,
        chunks_total=chunks_total,
        chunks_added=chunks_added,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Run the RAG chatbot for a question and return a grounded answer with citations."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        vector_store, rewrite_chain, answer_chain = get_runtime()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if request.document:
        safe_name = Path(request.document).name
        doc_path = DATA_DIR / safe_name
        if not doc_path.is_file() or doc_path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{safe_name}' not found in data/.",
            )
    else:
        try:
            doc_path = find_document(DATA_DIR)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        ensure_indexed(vector_store, doc_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

    session_history = CHAT_SESSIONS.setdefault(request.session_id, [])
    chat_history = to_lc_history(session_history)

    # Rewrite follow-up questions only when prior conversation exists.
    search_query = question
    if chat_history:
        try:
            rewritten = rewrite_chain.invoke(
                {"chat_history": chat_history, "question": question}
            )
            candidate = extract_text(rewritten.content)
            if candidate:
                search_query = candidate
        except Exception:
            search_query = question

    results = vector_store.similarity_search_with_score(
        query=search_query,
        k=TOP_K,
        filter={"source": doc_path.name},
    )

    if not results:
        answer = NOT_FOUND_MESSAGE
        sources: list[str] = []
    else:
        context_blocks = []
        for rank, (doc, _score) in enumerate(results, start=1):
            source = doc.metadata.get("source", doc_path.name)
            page = doc.metadata.get("page")
            location = (
                f"page {page}"
                if page is not None
                else f"chunk {doc.metadata.get('chunk_index', 0) + 1}"
            )
            context_blocks.append(
                f"[Source {rank} | {source} | {location}]\n{doc.page_content}"
            )

        context_text = "\n\n---\n\n".join(context_blocks)
        try:
            response = answer_chain.invoke(
                {
                    "chat_history": chat_history,
                    "context": context_text,
                    "question": question,
                }
            )
            answer = extract_text(response.content) or NOT_FOUND_MESSAGE
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"LLM error: {exc}") from exc

        sources = format_citations(results)

    # Save turn to session memory (trimming old messages to keep prompts compact).
    session_history.append({"role": "user", "content": question})
    session_history.append({"role": "assistant", "content": answer})
    if len(session_history) > MAX_HISTORY_MESSAGES:
        CHAT_SESSIONS[request.session_id] = session_history[-MAX_HISTORY_MESSAGES:]

    return PredictResponse(
        answer=answer,
        sources=sources,
        document=doc_path.name,
        session_id=request.session_id,
    )
