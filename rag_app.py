"""Simple document-only RAG chatbot built with LangChain, Gemini, and local ChromaDB."""

import hashlib
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# --- Configuration ---
DATA_DIR = Path("data")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "documents"

EMBEDDING_MODEL = "gemini-embedding-2"
# Ordered list of available Gemini chat models; falls back automatically on 503/timeout.
LLM_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4

NOT_FOUND_MESSAGE = "I don't know based on the document."

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant that answers questions strictly using the "
    "provided document excerpts.\n"
    "Rules:\n"
    "1. Use ONLY facts explicitly stated in the provided context chunks.\n"
    "2. Do NOT use outside knowledge, guess, or fill in missing details.\n"
    f'3. If the answer is not in the context chunks, reply with exactly: "{NOT_FOUND_MESSAGE}"\n'
    "4. Keep your answer clear and concise."
)


def load_api_key() -> str:
    """Read GEMINI_API_KEY from .env."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "Missing GEMINI_API_KEY. Copy .env.example to .env and add your real API key."
        )

    return api_key


def find_document(data_dir: Path) -> Path:
    """Find the first PDF or TXT file inside the data folder."""
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)

    supported = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
    )

    if not supported:
        raise FileNotFoundError(
            f'No PDF or TXT file found in "{data_dir}/". Add one and run this script again.'
        )

    if len(supported) > 1:
        print(f'Multiple files found in "{data_dir}/". Using: {supported[0].name}')

    return supported[0]


def load_and_split_document(file_path: Path) -> list[Document]:
    """Load a PDF or TXT file and split it into overlapping LangChain Documents."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        raw_docs = [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": file_path.name, "page": page_num},
            )
            for page_num, page in enumerate(reader.pages, start=1)
        ]
    elif suffix == ".txt":
        text = file_path.read_text(encoding="utf-8-sig", errors="replace")
        raw_docs = [Document(page_content=text, metadata={"source": file_path.name})]
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(raw_docs)

    # Filter empty chunks and store consistent filename + chunk index metadata.
    clean_chunks: list[Document] = []
    for idx, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        if not text:
            continue
        metadata = {"source": file_path.name, "chunk_index": idx}
        if "page" in chunk.metadata:
            metadata["page"] = chunk.metadata["page"]
        clean_chunks.append(Document(page_content=text, metadata=metadata))

    if not clean_chunks:
        raise ValueError(f'No readable text found in "{file_path.name}".')

    return clean_chunks


def make_chunk_id(
    source_name: str,
    chunk_index: int,
    chunk_text: str,
    page: int | None = None,
) -> str:
    """Create a deterministic ID so reruns skip already-indexed chunks."""
    page_tag = f":p{page}" if page is not None else ""
    digest = hashlib.sha256(
        f"{source_name}{page_tag}:{chunk_index}:{chunk_text}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{source_name}::chunk_{chunk_index}::{digest}"


def get_vector_store(api_key: str) -> Chroma:
    """Open (or create) the persistent local ChromaDB store via LangChain."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def index_chunks(
    vector_store: Chroma,
    source_name: str,
    chunks: list[Document],
) -> int:
    """Embed each chunk separately and store new ones without duplicates."""
    chunk_ids = [
        make_chunk_id(source_name, idx, chunk.page_content, chunk.metadata.get("page"))
        for idx, chunk in enumerate(chunks)
    ]
    chunk_id_set = set(chunk_ids)

    # Remove stale chunks for this same file if its content or chunking changed.
    saved_for_source = set(
        vector_store.get(where={"source": source_name}, include=[])["ids"]
    )
    stale_ids = sorted(saved_for_source - chunk_id_set)
    if stale_ids:
        vector_store.delete(ids=stale_ids)

    existing_ids = saved_for_source & chunk_id_set
    added_count = 0

    for idx, (chunk_id, chunk) in enumerate(zip(chunk_ids, chunks)):
        if chunk_id in existing_ids:
            continue

        print(f"Embedding chunk {idx + 1}/{len(chunks)}...")
        vector_store.add_documents(documents=[chunk], ids=[chunk_id])
        added_count += 1

    return added_count


def build_qa_chain(api_key: str):
    """Build a LangChain prompt | Gemini LLM chain grounded in the retrieved context."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_INSTRUCTION),
            (
                "human",
                "Context chunks:\n\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer using only the context chunks above.",
            ),
        ]
    )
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
    return prompt | llm


def extract_text(content) -> str:
    """Extract plain text from a LangChain AIMessage content field."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return "".join(parts).strip()
    return str(content).strip()


def ask_question(
    vector_store: Chroma,
    qa_chain,
    source_name: str,
    question: str,
) -> tuple[str, list[tuple[Document, float]]]:
    """Retrieve the top 4 chunks and generate a document-only answer."""
    results = vector_store.similarity_search_with_score(
        query=question,
        k=TOP_K,
        filter={"source": source_name},
    )
    if not results:
        return NOT_FOUND_MESSAGE, []

    context_blocks = []
    for rank, (doc, _score) in enumerate(results, start=1):
        source = doc.metadata.get("source", source_name)
        page = doc.metadata.get("page")
        location = f"page {page}" if page is not None else f"chunk {doc.metadata.get('chunk_index', 0) + 1}"
        context_blocks.append(f"[Source {rank} | {source} | {location}]\n{doc.page_content}")
    context_text = "\n\n---\n\n".join(context_blocks)

    response = qa_chain.invoke({"context": context_text, "question": question})
    answer = extract_text(response.content) or NOT_FOUND_MESSAGE
    return answer, results


def print_sources(results: list[tuple[Document, float]]) -> None:
    """Display only unique page citations beneath the answer."""
    print("\nSources:")
    if not results:
        print("  (none)")
        return

    citations: set[tuple[str, int, int]] = set()
    for doc, _distance in results:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        if page is not None:
            citations.add((source, 0, int(page)))
        else:
            chunk_num = doc.metadata.get("chunk_index", -1) + 1
            citations.add((source, 1, chunk_num))

    for source, kind, num in sorted(citations):
        if kind == 0:
            print(f"  - {source}, page {num}")
        else:
            print(f"  - {source} (chunk {num})")


def chat_loop(vector_store: Chroma, qa_chain, source_name: str) -> None:
    """Run an interactive Q&A loop in the terminal."""
    print(f"\nReady! Using {LLM_MODELS[0]} (with fallbacks) + {EMBEDDING_MODEL} via LangChain.")
    print('Ask questions about your document. Type "exit" or "quit" to stop.\n')

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        answer, results = ask_question(vector_store, qa_chain, source_name, question)
        print(f"\nAssistant:\n{answer}")
        print_sources(results)
        print()


def main() -> None:
    """Load the document, index it in ChromaDB, and answer questions."""
    try:
        api_key = load_api_key()
        doc_path = find_document(DATA_DIR)

        print(f"Loading document: {doc_path.name}")
        chunks = load_and_split_document(doc_path)
        print(
            f"Split into {len(chunks)} chunk(s) "
            f"(~{CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap)."
        )

        vector_store = get_vector_store(api_key)
        added = index_chunks(vector_store, doc_path.name, chunks)
        skipped = len(chunks) - added
        print(f"Indexed {added} new chunk(s) ({skipped} already in ChromaDB).")

        # Stop after indexing if --ingest-only is passed.
        if "--ingest-only" in sys.argv[1:]:
            print("Done. Document is stored in ChromaDB.")
            return

        qa_chain = build_qa_chain(api_key)

        # Allow a single non-interactive question via: python rag_app.py --ask "..."
        if "--ask" in sys.argv[1:]:
            ask_idx = sys.argv.index("--ask")
            if ask_idx + 1 >= len(sys.argv):
                raise ValueError('Provide a question after "--ask".')
            question = sys.argv[ask_idx + 1]
            answer, results = ask_question(vector_store, qa_chain, doc_path.name, question)
            print(f"\nQuestion: {question}")
            print(f"\nAssistant:\n{answer}")
            print_sources(results)
            return

        chat_loop(vector_store, qa_chain, doc_path.name)
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
