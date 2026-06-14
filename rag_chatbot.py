# =============================================================================
# RAG Chatbot — Deployment-Ready for Streamlit Cloud with Gemini API
# =============================================================================
#
# REQUIRED INSTALLATION:
#
#   pip install streamlit langchain langchain-community \
#               langchain-text-splitters faiss-cpu pypdf docx2txt \
#               sentence-transformers google-genai python-dotenv
#
# LAUNCH:
#   streamlit run rag_chatbot.py
#
# =============================================================================

import os
import time
import tempfile
import sys
from pathlib import Path
from typing import Generator

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment file if it exists (local development fallback)
env_path = Path(".env")
if env_path.exists():
    load_dotenv(env_path)

# =============================================================================
# CONFIGURATION
# =============================================================================

APP_TITLE             = "RAG Chatbot"
APP_ICON              = "🧠"
CHUNK_SIZE            = 1000
CHUNK_OVERLAP         = 200
TOP_K_RESULTS         = 8      # Phase 1: Increased retrieval depth from 4 to 8
LLM_MODEL             = "gemini-2.5-flash"  # Migrated to Gemini 2.5 Flash
EMBEDDING_MODEL       = "all-MiniLM-L6-v2"
MAX_HISTORY           = 10
WEAK_MATCH_THRESHOLD  = 1.1    # Phase 1: L2 Distance threshold for warning

# Safeguards config
MAX_FILE_SIZE_MB      = 10     # Max upload file size limit
MAX_PAGES             = 15     # Max PDF page limit
MAX_CHAR_LIMIT        = 45000  # Max character limit for TXT/DOCX

SYSTEM_PROMPT = """You are a strict QA assistant. Answer the user's question ONLY and strictly using the retrieved document context below.

Rules:
1. If the context does not contain enough information to answer the question, reply EXACTLY: "I cannot find the answer in the uploaded documents." Do not try to answer using general or pre-trained knowledge.
2. Cite the source files and page numbers/information (e.g., "(synthetic_test.txt, page 1)" or "(document.docx)") for every fact in your response.
3. Do not make up or extrapolate any information. Focus strictly on the facts directly stated.

Retrieved Context:
------------------
{context}
------------------
"""

# =============================================================================
# PAGE CONFIG & STYLING
# =============================================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
section[data-testid="stSidebar"] { background: #0f1117; border-right: 1px solid #2a2d3a; }
section[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
code { font-family: 'IBM Plex Mono', monospace !important; font-size: 0.85em !important; }
.badge { display:inline-flex; align-items:center; gap:6px; padding:4px 10px;
         border-radius:20px; font-size:0.78rem; font-weight:500; }
.badge-ready   { background:#0e3a26; color:#4cde96; border:1px solid #1a5c3e; }
.badge-pending { background:#2a1f00; color:#f5c842; border:1px solid #5c4500; }
.mode-banner-grounded { background-color: #0c2b1a; border: 1px solid #1c5436; padding: 12px; border-radius: 8px; margin-bottom: 15px; color: #6be3a1; font-weight: 500; }
.mode-banner-general { background-color: #2b260c; border: 1px solid #54491c; padding: 12px; border-radius: 8px; margin-bottom: 15px; color: #e3d16b; font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# SECRETS & DOTENV KEY RETRIEVAL
# =============================================================================

def get_gemini_api_key() -> str | None:
    """Read GEMINI_API_KEY from st.secrets first, then fall back to environment / .env."""
    # 1. Try Streamlit Secrets (for cloud deployment)
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    
    # 2. Try OS Environment or loaded via dotenv (for local fallback)
    key = os.environ.get("GEMINI_API_KEY")
    if key and key.strip():
        return key.strip()
        
    return None

# =============================================================================
# STREAMLIT CACHING
# =============================================================================

@st.cache_resource
def load_embedding_model(model_name: str):
    """Cache embedding model initialization using st.cache_resource."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def get_embeddings():
    """Embedding loader wrapper."""
    return load_embedding_model(EMBEDDING_MODEL)

@st.cache_resource
def get_gemini_client(api_key: str):
    """Cache Gemini Client initialization using st.cache_resource."""
    return genai.Client(api_key=api_key)

# =============================================================================
# SESSION STATE
# =============================================================================

def init_session_state() -> None:
    defaults = {
        "chat_history":    [],
        "lc_messages":     [],
        "vector_store":    None,
        "processed_files": [],
        "total_chunks":    0,
        # Phase 1 Settings
        "retrieval_verification": False,
        "keep_chat_history_on_upload": False,
        "show_debug_info": False,  # Hides debug info by default in production
        # Phase 1 Retrieval Debug Logs
        "last_query": None,
        "last_retrieved_chunks": [],
        "last_context_length": 0,
        "last_final_context": "",
        "last_final_system_prompt": "",
        "last_final_messages": [],
        "last_weak_match": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

# =============================================================================
# DOCUMENT PROCESSING
# =============================================================================

def load_document(uploaded_file) -> list:
    """Load a Streamlit UploadedFile into LangChain Document objects with safeguards."""
    # Safeguard 1: File size safeguard
    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        st.error(f"❌ File `{uploaded_file.name}` exceeds the maximum allowed limit of {MAX_FILE_SIZE_MB}MB. (Actual: {file_size_mb:.2f}MB)")
        return []

    suffix = Path(uploaded_file.name).suffix.lower()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
        elif suffix == ".txt":
            loader = TextLoader(tmp_path, encoding="utf-8")
        elif suffix == ".docx":
            loader = Docx2txtLoader(tmp_path)
        else:
            st.warning(f"⚠️ Unsupported file type: `{suffix}`. Use PDF, TXT, or DOCX.")
            return []

        docs = loader.load()

        # Safeguard 2: PDF Page Limit safeguard
        if suffix == ".pdf" and len(docs) > MAX_PAGES:
            st.error(f"❌ PDF `{uploaded_file.name}` exceeds the maximum allowed limit of {MAX_PAGES} pages. (Actual: {len(docs)} pages)")
            return []

        # Safeguard 3: Character length limit safeguard for TXT / DOCX
        if suffix in {".txt", ".docx"}:
            total_chars = sum(len(doc.page_content) for doc in docs)
            if total_chars > MAX_CHAR_LIMIT:
                st.error(f"❌ Document `{uploaded_file.name}` text content exceeds the character limit of {MAX_CHAR_LIMIT}. (Actual: {total_chars} chars)")
                return []

        for doc in docs:
            doc.metadata["source_file"] = uploaded_file.name
        return docs

    except Exception as e:
        st.error(f"❌ Failed to load `{uploaded_file.name}`: {e}")
        return []
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def process_documents(uploaded_files) -> bool:
    """Chunk, embed, and index new documents into FAISS."""
    new_files = [f for f in uploaded_files
                 if f.name not in st.session_state.processed_files]
    if not new_files:
        return False

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    embeddings = get_embeddings()
    all_chunks = []
    processed_names = []

    progress = st.sidebar.progress(0, text="Processing documents…")

    for idx, f in enumerate(new_files):
        progress.progress(idx / len(new_files), text=f"Loading `{f.name}`…")
        docs = load_document(f)
        if not docs:
            continue
        chunks = splitter.split_documents(docs)
        all_chunks.extend(chunks)
        processed_names.append(f.name)

    progress.progress(0.85, text="Building vector index…")

    if not all_chunks:
        progress.empty()
        return False

    try:
        new_store = FAISS.from_documents(all_chunks, embeddings)
        if st.session_state.vector_store is None:
            st.session_state.vector_store = new_store
        else:
            st.session_state.vector_store.merge_from(new_store)

        st.session_state.processed_files.extend(processed_names)
        st.session_state.total_chunks += len(all_chunks)

        progress.progress(1.0, text="✅ Indexing complete!")
        time.sleep(0.8)
        progress.empty()
        return True

    except Exception as e:
        progress.empty()
        st.error(f"❌ Indexing failed: {e}")
        return False

# =============================================================================
# AUTO-INDEXING FOR DEV MODE
# =============================================================================

def auto_load_local_files():
    """Automatically index local files during development mode. Bypassed in production cloud environments."""
    # Check if running in Streamlit Cloud environment to skip
    is_production = (
        "STREAMLIT_SHARING_AUTHOR_KEY" in os.environ or 
        os.environ.get("STREAMLIT_RUNTIME_ENV") == "cloud" or
        "STREAMLIT_SECRETS" in os.environ
    )
    if is_production:
        return
        
    if st.session_state.processed_files:
        return
        
    supported_extensions = {".txt", ".pdf", ".docx"}
    local_files = []
    for p in Path(".").iterdir():
        if p.is_file() and p.suffix.lower() in supported_extensions:
            # Skip temp or system files
            if p.name.startswith("~") or p.name.startswith("."):
                continue
            local_files.append(p)
            
    if not local_files:
        return
        
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    
    embeddings = get_embeddings()
    all_chunks = []
    processed_names = []
    
    for f_path in local_files:
        # Mock class to act like Streamlit UploadedFile
        class MockUploadedFile:
            def __init__(self, path: Path):
                self.name = path.name
                self._path = path
                self.size = path.stat().st_size
            def read(self):
                with open(self._path, "rb") as f:
                    return f.read()
                    
        mock_file = MockUploadedFile(f_path)
        docs = load_document(mock_file)
        if not docs:
            continue
        chunks = splitter.split_documents(docs)
        all_chunks.extend(chunks)
        processed_names.append(f_path.name)
        
    if all_chunks:
        try:
            new_store = FAISS.from_documents(all_chunks, embeddings)
            st.session_state.vector_store = new_store
            st.session_state.processed_files.extend(processed_names)
            st.session_state.total_chunks += len(all_chunks)
        except Exception as e:
            st.error(f"❌ Auto-indexing failed: {e}")

# =============================================================================
# RETRIEVAL AND PROMPT PREPARATION
# =============================================================================

def execute_retrieval_and_prepare_prompt(user_query: str) -> None:
    """Perform similarity search, extract similarity scores, format metadata, check thresholds, and prepare final prompt."""
    st.session_state.last_query = user_query
    st.session_state.last_retrieved_chunks = []
    st.session_state.last_context_length = 0
    st.session_state.last_final_context = ""
    st.session_state.last_final_system_prompt = ""
    st.session_state.last_final_messages = []
    st.session_state.last_weak_match = False

    retrieved_docs_with_scores = []
    if st.session_state.vector_store is not None:
        # Retrieve chunks using similarity_search_with_score to extract similarity metrics
        retrieved_docs_with_scores = st.session_state.vector_store.similarity_search_with_score(
            user_query, k=TOP_K_RESULTS
        )

    # Logging headers to python console
    print("\n" + "="*80)
    print(f"RAG CONSOLE LOG: SIMILARITY SEARCH FOR QUERY: '{user_query}'")
    print("="*80)
    print(f"Number of retrieved chunks: {len(retrieved_docs_with_scores)}")

    context_chunks = []
    for idx, (doc, score) in enumerate(retrieved_docs_with_scores):
        source = doc.metadata.get("source_file", "Unknown")
        page = doc.metadata.get("page", None)
        page_val = page + 1 if page is not None else None
        page_str = f" | Page: {page_val}" if page_val is not None else ""

        # Populating retrieved chunks metadata and scores
        chunk_info = {
            "index": idx + 1,
            "text": doc.page_content,
            "score": float(score),
            "source": source,
            "page": page_val,
            "size": len(doc.page_content)
        }
        st.session_state.last_retrieved_chunks.append(chunk_info)

        # Print details to standard console log safely
        print(f"--- Chunk {idx+1} ---")
        print(f"Similarity Score (L2 Distance): {score:.4f}")
        print(f"Source Filename: {source}{page_str}")
        print(f"Chunk Size: {len(doc.page_content)} characters")
        try:
            print(f"Chunk Text: {doc.page_content}")
        except UnicodeEncodeError:
            safe_text = doc.page_content.encode('ascii', errors='replace').decode('ascii')
            print(f"Chunk Text (safe-ascii): {safe_text}")
        print("-" * 40)

        # Formatting metadata inside the context block sent to the LLM
        context_chunks.append(
            f"--- Chunk {idx+1} [Source: {source}{page_str}] ---\n{doc.page_content}"
        )

    context_text = "\n\n".join(context_chunks)
    st.session_state.last_context_length = len(context_text)
    st.session_state.last_final_context = context_text

    # Evaluate weak match threshold
    if retrieved_docs_with_scores:
        best_score = retrieved_docs_with_scores[0][1]
        if best_score > WEAK_MATCH_THRESHOLD:
            st.session_state.last_weak_match = True
            try:
                print(f"⚠️ WEAK MATCH WARNING: Best L2 score {best_score:.4f} exceeds threshold {WEAK_MATCH_THRESHOLD}")
            except UnicodeEncodeError:
                print(f"[WARNING] WEAK MATCH: Best L2 score {best_score:.4f} exceeds threshold {WEAK_MATCH_THRESHOLD}")

    # Format the strict grounding prompt template
    system_content = SYSTEM_PROMPT.format(
        context=context_text if context_text else "No documents uploaded yet."
    )
    st.session_state.last_final_system_prompt = system_content

    # Construct the message payload list for historical logging
    messages = [SystemMessage(content=system_content)]
    messages += st.session_state.lc_messages[-(MAX_HISTORY * 2):]
    messages.append(HumanMessage(content=user_query))

    st.session_state.last_final_messages = [
        {"role": type(m).__name__, "content": m.content} for m in messages
    ]
    print("="*80 + "\n")

# =============================================================================
# RAG RESPONSE STREAMER (GEMINI CLIENT MIGRATION)
# =============================================================================

def get_rag_response(user_query: str, api_key: str) -> Generator[str, None, None]:
    """
    RAG streaming response pipeline using official Google Gemini GenAI SDK:
      1. Reads system content & context from session state (prepared by execute_retrieval_and_prepare_prompt).
      2. Streams Gemini response token by token.
    """
    try:
        client = get_gemini_client(api_key)
        
        # Build contents from messages history & system prompt
        contents = []
        for msg in st.session_state.lc_messages[-(MAX_HISTORY * 2):]:
            role = "user" if isinstance(msg, HumanMessage) else "model"
            contents.append(types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg.content)]
            ))
        
        # Add current query
        contents.append(types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_query)]
        ))
        
        # Request options config
        config = types.GenerateContentConfig(
            system_instruction=st.session_state.last_final_system_prompt,
            temperature=0.2,
            max_output_tokens=1024,
        )
        
        # Stream from Gemini API using gemini-2.5-flash
        response = client.models.generate_content_stream(
            model=LLM_MODEL,
            contents=contents,
            config=config
        )
        
        full_response = ""
        for chunk in response:
            token = chunk.text
            if token:
                full_response += token
                yield token
                
    except APIError as e:
        err_msg = f"❌ Gemini API Error: {e.message} (Status: {e.code})"
        st.error(err_msg)
        yield f"\n\n*Error: {e.message}*"
        return
    except Exception as e:
        err_msg = f"❌ Unexpected API Error: {str(e)}"
        st.error(err_msg)
        yield f"\n\n*Unexpected error occurred during generation.*"
        return

    # Citations footer
    if st.session_state.last_retrieved_chunks:
        sources = sorted({c["source"] for c in st.session_state.last_retrieved_chunks})
        footer = f"\n\n---\n*📎 Retrieval Sources: {', '.join(f'`{s}`' for s in sources)}*"
        full_response += footer
        yield footer

    # Persist turn
    st.session_state.lc_messages.append(HumanMessage(content=user_query))
    st.session_state.lc_messages.append(AIMessage(content=full_response))

# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar() -> str | None:
    with st.sidebar:
        st.markdown(f"## {APP_ICON} {APP_TITLE}")
        st.markdown("*Powered by Google Gemini 2.5 + local Embeddings*")
        st.markdown("---")

        # API Key
        st.markdown("### 🔑 Gemini API Key (Free)")
        st.markdown("[Get free key at Google AI Studio](https://aistudio.google.com/)")
        
        # Load API Key supporting secrets, .env and textbox fallback
        api_key = get_gemini_api_key()
        
        if api_key:
            st.success("Gemini API key loaded successfully.", icon="✅")
        else:
            api_key = st.text_input(
                "Enter your Gemini API key",
                type="password",
                placeholder="AIzaSy...",
            )
            if not api_key:
                st.warning("Enter a Gemini API key to start chatting.", icon="⚠️")

        st.markdown("---")

        # File Upload
        st.markdown("### 📂 Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT or DOCX documents",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
        )
        
        # Enforce Document Isolation: Clear store if files in uploader change
        if uploaded_files:
            uploaded_names = [f.name for f in uploaded_files]
            if sorted(uploaded_names) != sorted(st.session_state.processed_files):
                # Clear previous index to isolate new uploads
                st.session_state.vector_store = None
                st.session_state.processed_files = []
                st.session_state.total_chunks = 0
                if process_documents(uploaded_files):
                    if not st.session_state.keep_chat_history_on_upload:
                        st.session_state.chat_history = []
                        st.session_state.lc_messages = []
                    st.rerun()
        else:
            # Clear vector store if uploader is cleared
            if st.session_state.processed_files:
                st.session_state.vector_store = None
                st.session_state.processed_files = []
                st.session_state.total_chunks = 0
                st.session_state.chat_history = []
                st.session_state.lc_messages = []
                st.rerun()

        # Index Status
        st.markdown("---")
        st.markdown("### 📊 Index Status")
        if st.session_state.vector_store is not None:
            st.markdown('<span class="badge badge-ready">● Index Ready</span>', unsafe_allow_html=True)
            st.metric("Documents indexed", len(st.session_state.processed_files))
            st.metric("Total chunks", st.session_state.total_chunks)
            with st.expander("📄 Indexed files"):
                for fname in st.session_state.processed_files:
                    st.markdown(f"- `{fname}`")
            if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
                st.session_state.vector_store = None
                st.session_state.processed_files = []
                st.session_state.total_chunks = 0
                st.rerun()
        else:
            st.markdown('<span class="badge badge-pending">○ No Documents Loaded</span>', unsafe_allow_html=True)
            st.caption("Upload documents above to enable RAG mode.")

        st.markdown("---")
        if st.button("🔄 Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.lc_messages = []
            st.rerun()

        # Configuration & Debug Toggles
        st.markdown("---")
        st.markdown("### ⚙️ Settings & Debugging")
        
        st.session_state.show_debug_info = st.checkbox(
            "Show Debug Information",
            value=st.session_state.show_debug_info,
            help="Display similarity search chunks, L2 scores, prompt templates, and API payloads."
        )

        st.session_state.keep_chat_history_on_upload = st.checkbox(
            "Keep history on upload",
            value=st.session_state.keep_chat_history_on_upload,
            help="Do not clear conversation history when new files are processed."
        )

        # Show verification toggle only if debug info is enabled
        if st.session_state.show_debug_info:
            st.session_state.retrieval_verification = st.checkbox(
                "Retrieval Verification Mode",
                value=st.session_state.retrieval_verification,
                help="Perform similarity search and show retrieval stats without calling the LLM."
            )
        else:
            st.session_state.retrieval_verification = False

        with st.expander("⚙️ Config Info"):
            st.json({
                "llm": LLM_MODEL,
                "embeddings": EMBEDDING_MODEL,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "top_k": TOP_K_RESULTS,
                "weak_match_threshold": WEAK_MATCH_THRESHOLD,
                "max_upload_size_mb": MAX_FILE_SIZE_MB,
                "max_pdf_pages": MAX_PAGES,
                "max_char_limit": MAX_CHAR_LIMIT
            })

    return api_key if api_key else None

# =============================================================================
# MAIN CHAT UI
# =============================================================================

def render_chat(api_key: str) -> None:
    rag_mode = st.session_state.vector_store is not None
    
    # Clear visual banner separating Grounded Mode from General Chat
    if rag_mode:
        st.markdown(
            '<div class="mode-banner-grounded">'
            '🟢 <b>Document-Grounded Mode Active</b><br>'
            'Answers are strictly restricted to the content of the uploaded documents. '
            'Citations are enforced. Chat history is isolated on new document uploads.'
            '</div>', 
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="mode-banner-general">'
            '🟡 <b>General Chat Mode Active</b><br>'
            'No documents are loaded. Chatbot acts as a general assistant using Gemini 2.5 Flash. '
            'Upload a PDF, TXT, or DOCX in the sidebar to enable Document-Grounded Mode.'
            '</div>', 
            unsafe_allow_html=True
        )

    st.markdown(
        f"<h3 style='margin:0'>{APP_ICON} {APP_TITLE} "
        f"<span style='font-size:0.55em;font-weight:400;opacity:0.7'>v1.1 (Gemini)</span></h3>",
        unsafe_allow_html=True,
    )
    st.markdown("Powered by **Google Gemini 2.5 Flash**")
    st.markdown("---")

    # Render existing messages
    for role, content in st.session_state.chat_history:
        avatar = "🧑" if role == "user" else ("🧪" if "Verification Mode" in content else "🤖")
        with st.chat_message(role, avatar=avatar):
            st.markdown(content)

    # Welcome message
    if not st.session_state.chat_history:
        with st.chat_message("assistant", avatar="🤖"):
            if rag_mode:
                st.markdown("👋 Documents loaded! Ask me anything about them. I will answer strictly based on their contents.")
            else:
                st.markdown(
                    "👋 Hello! I'm your RAG assistant powered by Google Gemini 2.5 Flash.\n\n"
                    "📂 Upload a **PDF, TXT, or DOCX** in the sidebar to enable document-grounded answers, "
                    "or just ask me anything!"
                )

    # Chat input - enabled if API key is present or verification mode is active
    chat_disabled = not (api_key or st.session_state.retrieval_verification)
    user_input = st.chat_input("Ask a question…", disabled=chat_disabled)

    if user_input:
        with st.chat_message("user", avatar="🧑"):
            st.markdown(user_input)
        st.session_state.chat_history.append(("user", user_input))

        # Retrieve and format chunks for every query
        execute_retrieval_and_prepare_prompt(user_input)

        if st.session_state.retrieval_verification:
            # Retrieval Verification Mode active - bypass LLM
            with st.chat_message("assistant", avatar="🧪"):
                ver_msg = "🧪 **Retrieval Verification Mode Active**\nSimilarity search executed. See retrieval details and scores in the **RAG Debugging Console** below."
                st.markdown(ver_msg)
            st.session_state.chat_history.append(("assistant", ver_msg))
            st.rerun()
        else:
            # Standard LLM response generation using Gemini
            with st.chat_message("assistant", avatar="🤖"):
                placeholder = st.empty()
                full_response = ""
                for token in get_rag_response(user_input, api_key):
                    full_response += token
                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)

            st.session_state.chat_history.append(("assistant", full_response))

    # RAG Debugging & Prompt Verification Console (shown only if show_debug_info is enabled)
    if st.session_state.show_debug_info and st.session_state.last_query is not None:
        with st.expander("🛠️ RAG Debugging & Prompt Verification Console", expanded=True):
            st.markdown("### 🔍 Query Information")
            st.write(f"**User Query:** `{st.session_state.last_query}`")
            st.write(f"**Total Context Length:** `{st.session_state.last_context_length}` characters")
            st.write(f"**Number of Chunks Retrieved:** `{len(st.session_state.last_retrieved_chunks)}` / `{TOP_K_RESULTS}`")

            # Weak retrieval warning display
            if st.session_state.last_weak_match:
                st.warning(
                    f"⚠️ **Weak Retrieval Warning:** The highest similarity score (L2 distance) "
                    f"exceeded the threshold of `{WEAK_MATCH_THRESHOLD}`. "
                    f"The retrieved chunks may not be highly relevant to the query."
                )

            st.markdown("---")
            st.markdown("### 📂 Retrieved Chunks & Similarity Scores")
            if not st.session_state.last_retrieved_chunks:
                st.info("No chunks were retrieved (vector index is empty or documents not uploaded).")
            else:
                for chunk in st.session_state.last_retrieved_chunks:
                    page_label = f", Page {chunk['page']}" if chunk['page'] else ""
                    st.markdown(
                        f"**Chunk {chunk['index']}** | "
                        f"Source: `{chunk['source']}`{page_label} | "
                        f"Size: `{chunk['size']}` chars | "
                        f"**L2 Score (Distance):** `{chunk['score']:.4f}`"
                    )
                    st.code(chunk['text'], language="text")

            st.markdown("---")
            st.markdown("### 📝 Prompt Verification")
            st.markdown("**Final Context Block formatted for LLM:**")
            st.code(st.session_state.last_final_context if st.session_state.last_final_context else "[Empty Context]", language="text")
            
            st.markdown("**System Prompt Template:**")
            st.code(st.session_state.last_final_system_prompt, language="text")
            
            st.markdown("**Final Message Payload sent to API:**")
            st.json(st.session_state.last_final_messages)

# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    init_session_state()
    auto_load_local_files()
    api_key = render_sidebar()
    if not api_key and not st.session_state.retrieval_verification:
        st.info("👈 Enter your **free** Gemini API key in the sidebar to begin.", icon="🔑")
        st.markdown("### Get your free API key in 1 minute:")
        st.markdown("1. Go to **[aistudio.google.com](https://aistudio.google.com/)**")
        st.markdown("2. Sign up / log in with a Google account")
        st.markdown("3. Click **Get API Key** → **Create API Key**")
        st.markdown("4. Paste it in the sidebar ✅")
        st.stop()
    render_chat(api_key)

if __name__ == "__main__":
    main()
