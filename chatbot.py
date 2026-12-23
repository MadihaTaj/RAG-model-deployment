"""Streamlit RAG chatbot with multi-turn memory, PDF/TXT upload, and citations."""

from pathlib import Path

import streamlit as st
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from rag_app import (
    DATA_DIR,
    EMBEDDING_MODEL,
    LLM_MODELS,
    NOT_FOUND_MESSAGE,
    SYSTEM_INSTRUCTION,
    TOP_K,
    extract_text,
    get_vector_store,
    index_chunks,
    load_and_split_document,
    load_api_key,
)

# Number of recent chat messages (user + assistant) passed as memory.
MAX_HISTORY_MESSAGES = 6

REWRITE_INSTRUCTION = (
    "Given the conversation history and the user's latest question, rewrite the "
    "latest question into a standalone search query that can be understood without "
    "the conversation history. Do NOT answer the question. Return only the "
    "rewritten question."
)


def list_documents(data_dir: Path) -> list[Path]:
    """List all supported PDF and TXT files inside the data folder."""
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
    return sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
    )


def save_uploaded_file(uploaded_file, data_dir: Path) -> Path:
    """Save an uploaded PDF or TXT file safely into the data folder."""
    data_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    target_path = data_dir / safe_name
    target_path.write_bytes(uploaded_file.getvalue())
    return target_path


@st.cache_resource(show_spinner=False)
def cached_vector_store(api_key: str):
    """Cache the local ChromaDB vector store across Streamlit reruns."""
    return get_vector_store(api_key)


@st.cache_resource(show_spinner=False)
def cached_chains(api_key: str):
    """Build and cache the question-rewriting and grounded-answer LangChain chains."""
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

    return rewrite_prompt | llm, answer_prompt | llm


def to_lc_history(messages: list[dict]) -> list:
    """Convert recent session messages to LangChain HumanMessage/AIMessage objects."""
    recent = messages[-MAX_HISTORY_MESSAGES:]
    history = []
    for msg in recent:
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

    formatted: list[str] = []
    for source, kind, num in sorted(citations):
        if kind == 0:
            formatted.append(f"{source}, page {num}")
        else:
            formatted.append(f"{source} (chunk {num})")
    return formatted


def answer_with_memory(
    vector_store,
    rewrite_chain,
    answer_chain,
    source_name: str,
    question: str,
    prior_messages: list[dict],
) -> tuple[str, list[str]]:
    """Contextualize follow-ups, retrieve top chunks, and generate a cited answer."""
    chat_history = to_lc_history(prior_messages)

    # Only rewrite when there is prior chat history so turn 1 stays fast.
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
        filter={"source": source_name},
    )
    if not results:
        return NOT_FOUND_MESSAGE, []

    context_blocks = []
    for rank, (doc, _score) in enumerate(results, start=1):
        source = doc.metadata.get("source", source_name)
        page = doc.metadata.get("page")
        location = (
            f"page {page}"
            if page is not None
            else f"chunk {doc.metadata.get('chunk_index', 0) + 1}"
        )
        context_blocks.append(f"[Source {rank} | {source} | {location}]\n{doc.page_content}")

    context_text = "\n\n---\n\n".join(context_blocks)
    response = answer_chain.invoke(
        {
            "chat_history": chat_history,
            "context": context_text,
            "question": question,
        }
    )
    answer = extract_text(response.content) or NOT_FOUND_MESSAGE
    return answer, format_citations(results)


def file_cache_key(file_path: Path) -> str:
    """Build a session cache key from filename, size, and modification time."""
    stat = file_path.stat()
    return f"{file_path.name}:{stat.st_size}:{int(stat.st_mtime)}"


def ensure_indexed(vector_store, file_path: Path) -> int:
    """Index the selected document once per file version and return its chunk count."""
    indexed_docs: dict[str, int] = st.session_state.setdefault("indexed_docs", {})
    cache_key = file_cache_key(file_path)
    if cache_key not in indexed_docs:
        with st.spinner(f"Indexing {file_path.name}..."):
            chunks = load_and_split_document(file_path)
            index_chunks(vector_store, file_path.name, chunks)
            indexed_docs[cache_key] = len(chunks)
    return indexed_docs[cache_key]


def render_citations(citations: list[str]) -> None:
    """Display compact source citations underneath an assistant message."""
    if not citations:
        return
    st.caption("Sources: " + " · ".join(citations))


def main() -> None:
    st.set_page_config(page_title="RAG Document Chatbot", page_icon="📄", layout="centered")
    st.title("📄 RAG Document Chatbot")
    st.caption("Answers questions strictly from your selected PDF or TXT document.")

    try:
        api_key = load_api_key()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    vector_store = cached_vector_store(api_key)
    rewrite_chain, answer_chain = cached_chains(api_key)

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("selected_doc", None)
    st.session_state.setdefault("last_upload_id", None)

    with st.sidebar:
        st.header("Documents")
        uploaded = st.file_uploader("Upload a PDF or TXT", type=["pdf", "txt"])

        if uploaded is not None and uploaded.file_id != st.session_state.last_upload_id:
            try:
                saved_path = save_uploaded_file(uploaded, DATA_DIR)
                ensure_indexed(vector_store, saved_path)
                st.session_state.selected_doc = saved_path.name
                st.session_state.last_upload_id = uploaded.file_id
                st.session_state.messages = []
                st.success(f"Loaded {saved_path.name}")
            except Exception as exc:
                st.error(f"Could not index {uploaded.name}: {exc}")

        docs = list_documents(DATA_DIR)
        doc_names = [path.name for path in docs]

        if doc_names:
            default_index = (
                doc_names.index(st.session_state.selected_doc)
                if st.session_state.selected_doc in doc_names
                else 0
            )
            chosen_name = st.selectbox("Active document", doc_names, index=default_index)
            if chosen_name != st.session_state.selected_doc:
                st.session_state.selected_doc = chosen_name
                st.session_state.messages = []
        else:
            st.info('Upload a file above or place a PDF/TXT inside the "data/" folder.')

        st.divider()
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.caption(f"LLM: `{LLM_MODELS[0]}` (+ fallbacks)")
        st.caption(f"Embeddings: `{EMBEDDING_MODEL}`")

    if not docs or not st.session_state.selected_doc:
        st.info("Add or upload a PDF or TXT document in the sidebar to start chatting.")
        st.stop()

    active_path = DATA_DIR / st.session_state.selected_doc
    chunk_count = ensure_indexed(vector_store, active_path)

    with st.sidebar:
        st.caption(f"Chunks stored: `{chunk_count}`")

    if not st.session_state.messages:
        st.info(f"Ask anything about **{active_path.name}**. Follow-up questions are supported.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_citations(msg.get("sources", []))

    question = st.chat_input(f"Ask about {active_path.name}...")
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)

    prior_messages = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, citations = answer_with_memory(
                    vector_store=vector_store,
                    rewrite_chain=rewrite_chain,
                    answer_chain=answer_chain,
                    source_name=active_path.name,
                    question=question,
                    prior_messages=prior_messages,
                )
            except Exception as exc:
                st.session_state.messages.pop()
                st.error(f"Error generating answer: {exc}")
                return

        st.markdown(answer)
        render_citations(citations)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": citations}
    )


if __name__ == "__main__":
    main()
