import streamlit as st
import os
import tempfile
from pathlib import Path

# Page config
st.set_page_config(
    page_title="EventOps AI — Event Planning Explainer Bot",
    page_icon="🎪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #e94560;
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 0 0 20px rgba(233,69,96,0.5);
    }
    .main-header p {
        color: #a0aec0;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    .badge {
        display: inline-block;
        background: rgba(233,69,96,0.2);
        color: #e94560;
        border: 1px solid #e94560;
        border-radius: 20px;
        padding: 0.2rem 0.8rem;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    .info-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .info-card h4 {
        color: #e94560;
        margin-bottom: 0.5rem;
        font-size: 1rem;
    }
    .info-card p {
        color: #a0aec0;
        font-size: 0.85rem;
        margin: 0;
    }
    .chat-message-user {
        background: linear-gradient(135deg, #0f3460, #16213e);
        border-left: 4px solid #e94560;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
        color: #e2e8f0;
    }
    .chat-message-bot {
        background: linear-gradient(135deg, #1a1a2e, #0d1117);
        border-left: 4px solid #4ecdc4;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
        color: #e2e8f0;
    }
    .source-citation {
        background: rgba(78,205,196,0.1);
        border: 1px solid rgba(78,205,196,0.3);
        border-radius: 8px;
        padding: 0.5rem 0.8rem;
        margin-top: 0.8rem;
        font-size: 0.78rem;
        color: #4ecdc4;
    }
    .stButton > button {
        background: linear-gradient(135deg, #0f3460, #1a1a2e);
        color: #e2e8f0;
        border: 1px solid #e94560;
        border-radius: 8px;
        font-size: 0.82rem;
        padding: 0.4rem 0.6rem;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #e94560, #c62a47);
        border-color: #e94560;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(233,69,96,0.3);
    }
    .status-ok { color: #68d391; font-weight: 600; }
    .status-warn { color: #f6ad55; font-weight: 600; }
    .role-tag {
        background: rgba(233,69,96,0.15);
        border: 1px solid rgba(233,69,96,0.4);
        color: #e94560;
        border-radius: 6px;
        padding: 0.15rem 0.5rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Helper: check API keys ──────────────────────────────────────────────────
def get_api_config():
    groq_key = st.session_state.get("groq_api_key", "")
    astra_token = st.session_state.get("astra_token", "")
    astra_db_id = st.session_state.get("astra_db_id", "")
    return groq_key, astra_token, astra_db_id

# ── Vector store connection ─────────────────────────────────────────────────
# FIX 1: @st.cache_resource can't hash custom objects reliably across calls.
# Use st.cache_resource with a hashable key string instead of passing the object.
@st.cache_resource(show_spinner=False)
def get_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

@st.cache_resource(show_spinner=False)
def get_vector_store(astra_token: str, astra_db_id: str):
    """Connect to Astra DB vector store.
    FIX 1: Removed _embedding_model parameter (unhashable). 
    We call get_embeddings() inside instead.
    """
    import cassio
    from langchain_community.vectorstores import Cassandra

    cassio.init(token=astra_token, database_id=astra_db_id)
    embedding_model = get_embeddings()
    vector_store = Cassandra(
        embedding=embedding_model,
        table_name="eventops_docs",
        session=None,
        keyspace=None,
    )
    return vector_store

@st.cache_resource(show_spinner=False)
def get_llm(groq_api_key: str):
    from langchain_groq import ChatGroq
    return ChatGroq(
        groq_api_key=groq_api_key,
	model_name="llama-3.3-70b-versatile",

        temperature=0.3,
        max_tokens=2048,
    )

# ── PDF Ingestion ────────────────────────────────────────────────────────────
def ingest_pdfs(uploaded_files, vector_store):
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    all_docs = []

    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()

            for page in pages:
                page.metadata["source_file"] = uploaded_file.name

            chunks = splitter.split_documents(pages)
            all_docs.extend(chunks)
        finally:
            # FIX 2: Ensure temp file is always cleaned up even if loading fails
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if all_docs:
        vector_store.add_documents(all_docs)

    return len(all_docs)

# ── QA Chain ─────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are EventOps AI, an educational assistant that ONLY explains event management concepts.

STRICT RULES:
1. You ONLY explain, educate, and clarify — never perform bookings, scheduling, or registrations.
2. Never give operational approvals or commands.
3. Never provide instructions that could cause harm.
4. If a user asks you to DO something (book, register, approve), politely decline and offer to EXPLAIN instead.
5. Base answers strictly on the provided context documents. If context is insufficient, say so clearly.
6. Always structure workflow explanations as numbered steps.
7. Use simple, non-technical language.

Your role is that of an EDUCATOR, not an operator.
"""

def build_answer(question: str, role: str, language: str, vector_store, llm) -> dict:
    # FIX 3: Use HumanMessage/SystemMessage from langchain_core (not langchain.schema,
    # which is deprecated in newer LangChain versions).
    from langchain_core.messages import SystemMessage, HumanMessage

    docs = vector_store.similarity_search_with_score(question, k=4)

    if not docs:
        return {
            "answer": "I couldn't find relevant information in the uploaded documents. Please upload event planning documents first, or rephrase your question.",
            "sources": []
        }

    context_parts = []
    sources = []
    for doc, score in docs:
        meta = doc.metadata
        src = f"📄 {meta.get('source_file', 'Unknown')} — Page {meta.get('page', '?')}"
        context_parts.append(f"[Source: {src}]\n{doc.page_content}")
        if src not in sources:
            sources.append(src)

    context = "\n\n---\n\n".join(context_parts)

    lang_instruction = {
        "English": "Respond in English.",
        "Hindi": "Respond in Hindi (हिंदी में उत्तर दें).",
        "Telugu": "Respond in Telugu (తెలుగులో సమాధానం ఇవ్వండి).",
    }.get(language, "Respond in English.")

    role_instruction = f"The user's role is: {role}. Tailor your explanation to be most relevant for a {role}."

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""
Context from uploaded documents:
{context}

{role_instruction}
{lang_instruction}

Question: {question}

Provide a clear, educational explanation based ONLY on the context above. 
Format workflows as numbered steps. Use simple language.
""")
    ]

    # FIX 4: Use .invoke() instead of calling llm directly (deprecated in newer LangChain)
    response = llm.invoke(messages)
    return {"answer": response.content, "sources": sources}

# ── Summarization ─────────────────────────────────────────────────────────────
def summarize_docs(vector_store, llm, language: str) -> str:
    from langchain_core.messages import SystemMessage, HumanMessage  # FIX 3 (same as above)

    docs = vector_store.similarity_search("event planning overview summary", k=6)
    if not docs:
        return "No documents found. Please upload documents first."

    context = "\n\n".join([d.page_content for d in docs])
    lang_instruction = {
        "English": "Respond in English.",
        "Hindi": "Respond in Hindi.",
        "Telugu": "Respond in Telugu.",
    }.get(language, "Respond in English.")

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Summarize the following event management documents concisely:\n\n{context}\n\n{lang_instruction}")
    ]
    # FIX 4: Use .invoke() instead of calling llm directly
    response = llm.invoke(messages)
    return response.content

# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>🎪 EventOps AI</h1>
    <p>Event Planning &amp; Operations Explainer Bot</p>
    <div>
        <span class="badge">🤖 Groq LLaMA-3</span>
        <span class="badge">🗄️ Astra DB RAG</span>
        <span class="badge">📚 LangChain</span>
        <span class="badge">🔍 Semantic Search</span>
        <span class="badge">✅ Explanation Only</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Session State ────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "docs_ingested" not in st.session_state:
    st.session_state.docs_ingested = 0
if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = ""
if "astra_token" not in st.session_state:
    st.session_state.astra_token = ""
if "astra_db_id" not in st.session_state:
    st.session_state.astra_db_id = ""

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    with st.expander("🔑 API Credentials", expanded=True):
        groq_key = st.text_input(
            "Groq API Key",
            type="password",
            value=st.session_state.groq_api_key,
            placeholder="gsk_...",
            help="Get from console.groq.com"
        )
        astra_token = st.text_input(
            "Astra DB Token",
            type="password",
            value=st.session_state.astra_token,
            placeholder="AstraCS:...",
            help="From Astra DB console"
        )
        astra_db_id = st.text_input(
            "Astra DB ID",
            value=st.session_state.astra_db_id,
            placeholder="xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
            help="Database UUID from Astra console"
        )
        if st.button("💾 Save Credentials"):
            st.session_state.groq_api_key = groq_key
            st.session_state.astra_token = astra_token
            st.session_state.astra_db_id = astra_db_id
            st.success("Credentials saved!")

    st.markdown("---")

    st.markdown("### 👤 Your Role")
    role = st.selectbox(
        "Select your role",
        ["Organizer", "Volunteer", "Vendor", "Security Staff", "Attendee"],
        help="Responses will be tailored to your role"
    )

    st.markdown("### 🌍 Output Language")
    language = st.selectbox(
        "Select language",
        ["English", "Hindi", "Telugu"],
    )

    st.markdown("---")

    st.markdown("### 📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Event manuals, venue guides, handbooks, protocols"
    )

    if uploaded_files:
        if st.button("📥 Ingest Documents", type="primary"):
            groq_key_cfg, astra_token_cfg, astra_db_id_cfg = get_api_config()
            if not all([groq_key_cfg, astra_token_cfg, astra_db_id_cfg]):
                st.error("Please save API credentials first.")
            else:
                with st.spinner("Processing documents..."):
                    try:
                        # FIX 1: Pass only hashable strings to get_vector_store
                        vs = get_vector_store(astra_token_cfg, astra_db_id_cfg)
                        count = ingest_pdfs(uploaded_files, vs)
                        st.session_state.docs_ingested += count
                        st.success(f"✅ Ingested {count} chunks from {len(uploaded_files)} file(s)!")
                    except Exception as e:
                        st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("### 📊 Status")
    groq_key_cfg, astra_token_cfg, astra_db_id_cfg = get_api_config()
    groq_status = '<span class="status-ok">✓ Set</span>' if groq_key_cfg else '<span class="status-warn">⚠ Not set</span>'
    astra_status = '<span class="status-ok">✓ Set</span>' if (astra_token_cfg and astra_db_id_cfg) else '<span class="status-warn">⚠ Not set</span>'
    st.markdown(f"**Groq API:** {groq_status}", unsafe_allow_html=True)
    st.markdown(f"**Astra DB:** {astra_status}", unsafe_allow_html=True)
    st.markdown(f"**Chunks stored:** `{st.session_state.docs_ingested}`")

    st.markdown("---")

    if st.button("📋 Summarize Uploaded Docs"):
        groq_key_cfg, astra_token_cfg, astra_db_id_cfg = get_api_config()
        if not all([groq_key_cfg, astra_token_cfg, astra_db_id_cfg]):
            st.error("Configure credentials first.")
        else:
            with st.spinner("Summarizing..."):
                try:
                    vs = get_vector_store(astra_token_cfg, astra_db_id_cfg)  # FIX 1
                    llm = get_llm(groq_key_cfg)
                    summary = summarize_docs(vs, llm, language)
                    st.session_state.chat_history.append({
                        "role": "user", "content": "📋 Summarize uploaded documents"
                    })
                    st.session_state.chat_history.append({
                        "role": "bot", "content": summary, "sources": []
                    })
                except Exception as e:
                    st.error(f"Error: {e}")

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# ── Main content area ────────────────────────────────────────────────────────
col_main, col_help = st.columns([3, 1])

with col_main:
    st.markdown("### ⚡ Quick Questions")
    qcols = st.columns(5)
    quick_questions = [
        ("🗓️ Planning Stages", "Explain the main stages of event planning"),
        ("🏛️ Venue Setup", "What is the venue setup workflow?"),
        ("📅 Event Day Ops", "What happens on event day? Walk me through operations"),
        ("🙋 Volunteer Duties", "What are volunteer responsibilities during an event?"),
        ("🚨 Emergency Procs", "What are the emergency procedures at an event?"),
    ]

    triggered_question = None
    for i, (label, question) in enumerate(quick_questions):
        with qcols[i]:
            if st.button(label, key=f"quick_{i}"):
                triggered_question = question

    st.markdown("### ✅ Generate Checklists")
    ccols = st.columns(3)
    checklist_questions = [
        ("📋 Venue Checklist", "Generate a venue setup checklist"),
        ("🙋 Volunteer Checklist", "Generate a volunteer checklist for event day"),
        ("📅 Event-Day Checklist", "Generate an event-day preparation checklist"),
    ]
    for i, (label, question) in enumerate(checklist_questions):
        with ccols[i]:
            if st.button(label, key=f"check_{i}"):
                triggered_question = question

    st.markdown("---")

    st.markdown("### 💬 Chat")
    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
<div class="chat-message-user">
    <strong>👤 You <span class="role-tag">{role}</span></strong><br><br>
    {msg['content']}
</div>""", unsafe_allow_html=True)
            else:
                sources_html = ""
                if msg.get("sources"):
                    sources_list = "<br>".join(msg["sources"])
                    sources_html = f'<div class="source-citation">📚 <strong>Sources:</strong><br>{sources_list}</div>'

                # FIX 5: Escape HTML in bot content to prevent XSS / rendering issues
                # Use replace only on newlines for line breaks, but wrap content safely
                safe_content = msg['content'].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
                st.markdown(f"""
<div class="chat-message-bot">
    <strong>🤖 EventOps AI</strong><br><br>
    {safe_content}
    {sources_html}
</div>""", unsafe_allow_html=True)

    st.markdown("### 🔍 Ask a Question")
    user_input = st.text_area(
        "Type your question here",
        placeholder="e.g., Explain the coordinator roles for a large conference...",
        height=100,
        label_visibility="collapsed"
    )

    ask_col, _ = st.columns([1, 3])
    with ask_col:
        ask_clicked = st.button("🚀 Ask EventOps AI", type="primary", use_container_width=True)

    # FIX 6: Strip whitespace before checking to avoid empty-string questions
    final_question = triggered_question or (user_input.strip() if ask_clicked and user_input.strip() else None)

    if final_question:
        groq_key_cfg, astra_token_cfg, astra_db_id_cfg = get_api_config()
        if not all([groq_key_cfg, astra_token_cfg, astra_db_id_cfg]):
            st.error("⚠️ Please configure and save your API credentials in the sidebar first.")
        else:
            st.session_state.chat_history.append({
                "role": "user", "content": final_question
            })

            with st.spinner("🔍 Searching knowledge base and generating explanation..."):
                try:
                    vs = get_vector_store(astra_token_cfg, astra_db_id_cfg)  # FIX 1
                    llm = get_llm(groq_key_cfg)
                    result = build_answer(final_question, role, language, vs, llm)
                    st.session_state.chat_history.append({
                        "role": "bot",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })
                except Exception as e:
                    st.session_state.chat_history.append({
                        "role": "bot",
                        "content": f"⚠️ Error generating response: {str(e)}\n\nPlease check your API credentials and ensure documents are uploaded.",
                        "sources": []
                    })
            st.rerun()

# Right column: info cards
with col_help:
    st.markdown("### ℹ️ About")
    st.markdown("""
<div class="info-card">
    <h4>🎯 What I Do</h4>
    <p>I explain event planning concepts, workflows, and procedures based on your uploaded documents.</p>
</div>
<div class="info-card">
    <h4>🚫 What I Don't Do</h4>
    <p>I do NOT book venues, register attendees, approve vendors, or make operational decisions.</p>
</div>
<div class="info-card">
    <h4>📚 Best Documents</h4>
    <p>• Event planning manuals<br>• Venue setup guides<br>• Volunteer handbooks<br>• Safety protocols<br>• Event schedules</p>
</div>
<div class="info-card">
    <h4>🌍 Languages</h4>
    <p>Supports English, Hindi, and Telugu output.</p>
</div>
<div class="info-card">
    <h4>🏗️ Tech Stack</h4>
    <p>• Groq LLaMA-3 70B<br>• Astra DB Vector Store<br>• LangChain RAG<br>• MiniLM Embeddings<br>• Streamlit UI</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 💡 Tips")
    st.markdown("""
<div class="info-card">
    <p>
    1. Upload PDFs in sidebar<br>
    2. Click Ingest Documents<br>
    3. Select your role<br>
    4. Ask questions or use quick buttons<br>
    5. Switch language anytime
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#4a5568; font-size:0.8rem; padding:1rem;">
    🎪 <strong>EventOps AI</strong> — Educational Event Planning Assistant | 
    Powered by Groq LLaMA-3 + Astra DB RAG | 
    <em>For explanation purposes only. Not for operational decisions.</em>
</div>
""", unsafe_allow_html=True)
