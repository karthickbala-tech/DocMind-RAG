"""
app.py — DocMind RAG (Tamil-aware version)
Streamlit UI with:
  - Tamil font (Noto Sans Tamil from Google Fonts)
  - Language mode toggle (Tamil / English)
  - Tanglish query → Tamil script conversion before BM25 retrieval
  - Translated query display ("நீங்கள் இதை கேட்டீர்கள்: ...")
"""

import streamlit as st
import tempfile
import os

from chunker import extract_text_from_pdf, clean_text, chunk_text, OCR_AVAILABLE
from retriever import BM25Retriever
from llm_client import detect_language, tanglish_to_tamil, get_answer


# ──────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind RAG",
    page_icon="📄",
    layout="centered"
)

# ──────────────────────────────────────────────────────────────
# TAMIL FONT INJECTION
# Streamlit doesn't ship with Tamil fonts — Tamil unicode renders
# as empty boxes by default.
#
# Fix: inject a <link> to Google Fonts (Noto Sans Tamil) and apply
# it globally using st.markdown() with unsafe_allow_html=True.
#
# Noto Sans Tamil covers all Unicode Tamil characters (U+0B80-U+0BFF).
# We apply it to ALL text elements so the full UI renders Tamil correctly.
# ──────────────────────────────────────────────────────────────
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Tamil:wght@400;600&display=swap" rel="stylesheet">
<style>
    /* Apply Noto Sans Tamil globally so Tamil script renders correctly */
    html, body, [class*="css"], .stMarkdown, .stText, .stChatMessage, p, span, div {
        font-family: 'Noto Sans Tamil', sans-serif !important;
    }
    /* Slightly larger for chat messages — Tamil script is denser than Latin */
    .stChatMessage p {
        font-size: 15px;
        line-height: 1.8;
    }
</style>
""", unsafe_allow_html=True)
# unsafe_allow_html=True: required to inject raw HTML into Streamlit
# Without it, the <link> and <style> tags would be shown as text

st.title("📄 DocMind RAG")
st.caption("Vectorless RAG — BM25 + Groq LLaMA | தமிழ் PDF support")


# ──────────────────────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────────────────────
if "retriever" not in st.session_state:
    st.session_state.retriever = BM25Retriever()
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "num_chunks" not in st.session_state:
    st.session_state.num_chunks = 0


# ──────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    groq_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    st.divider()

    # ── Language Mode Toggle ─────────────────────────────────────
    # This controls whether we instruct the LLM to reply in Tamil.
    # "Tamil Mode" ON  → reply_in_tamil=True  (Tanglish→Tamil + Tamil answer)
    # "Tamil Mode" OFF → reply_in_tamil=False (standard English RAG)
    #
    # Why give an option? If the PDF has mixed English/Tamil content,
    # the user might want an English answer. Toggle handles both cases.
    st.subheader("🌐 Language Mode")
    tamil_mode = st.toggle(
        "Tamil Mode (தமிழ் பதில்)",
        value=True,
        help="ON: Tanglish queries converted to Tamil, replies in Tamil. OFF: English mode."
    )

    if tamil_mode:
        # Visual cue so users know what to expect
        st.info("✅ நீங்கள் Tanglish-ல் கேட்கலாம். பதில் தமிழில் வரும்.")
        # Translation: "You can ask in Tanglish. Answer will come in Tamil."
    else:
        st.info("💬 English mode. Type your question in English.")

    st.divider()
    st.subheader("Chunking Settings")

    chunk_size = st.slider("Chunk Size (words)", 100, 600, 300, 50)
    overlap    = st.slider("Overlap (words)", 0, 150, 50, 10)
    top_k      = st.slider("Top-K Chunks", 1, 8, 3)

    st.divider()
    if OCR_AVAILABLE:
        st.success("🔍 OCR ready (legacy Tamil font PDFs supported)")
        poppler_path_input = st.text_input(
            "Poppler bin/ path (Windows)",
            placeholder=r"C:\poppler-24.08.0\Library\bin",
            help="Paste the full path to poppler's bin folder. Find it wherever you extracted poppler."
        )
        # Strip quotes in case user pastes with surrounding quotes
        poppler_path = poppler_path_input.strip().strip('"').strip("'") or None
    else:
        st.warning("⚠️ OCR not installed. Only Unicode Tamil PDFs work.\n`pip install pdf2image pytesseract pillow`")
        poppler_path = None

    st.subheader("Document")

    uploaded_file = st.file_uploader("Upload PDF (Tamil or English)", type=["pdf"])

    if uploaded_file:
        if st.button("📥 Index Document", use_container_width=True):
            with st.spinner("Reading and indexing..."):

                # Save uploaded file to disk (PyMuPDF needs a path, not bytes)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                raw_text = extract_text_from_pdf(tmp_path, poppler_path=poppler_path)
                clean    = clean_text(raw_text)
                chunks   = chunk_text(clean, chunk_size=chunk_size, overlap=overlap)

                # Build BM25 index
                # If the PDF is Tamil, chunks will contain Tamil Unicode tokens.
                # BM25Okapi tokenizes them by whitespace — Tamil uses spaces too,
                # so this works correctly for Tamil text without any modification.
                st.session_state.retriever.index(chunks)
                st.session_state.indexed    = True
                st.session_state.num_chunks = len(chunks)
                st.session_state.chat_history = []

                os.unlink(tmp_path)

            st.success(f"✅ {len(chunks)} chunks indexed!")


# ──────────────────────────────────────────────────────────────
# MAIN CHAT AREA
# ──────────────────────────────────────────────────────────────
if st.session_state.indexed:

    col1, col2, col3 = st.columns(3)
    col1.metric("Chunks", st.session_state.num_chunks)
    col2.metric("Retrieval", f"BM25 top-{top_k}")
    col3.metric("Mode", "தமிழ்" if tamil_mode else "English")

    st.divider()

    # Replay chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            # Show "Translated to" hint if present (only for Tanglish queries)
            if msg.get("translated_hint"):
                st.caption(f"🔄 Tanglish → Tamil: **{msg['translated_hint']}**")
            st.write(msg["content"])

    # ── Query Input ───────────────────────────────────────────────
    placeholder = "Tanglish-ல் கேளுங்கள்... (e.g. kathai enna sollutu iruku?)" if tamil_mode else "Ask a question..."
    query = st.chat_input(placeholder)

    if query:
        if not os.environ.get("GROQ_API_KEY"):
            st.error("⚠️ Groq API key missing. Enter it in the sidebar.")
            st.stop()

        # Save and display user message
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):
            with st.spinner("BM25 தேடுகிறது... பதில் தயாரிக்கிறது..." if tamil_mode else "Searching and generating..."):

                # ── Key logic: Tamil-aware retrieval ─────────────────
                # Problem: user types Tanglish, PDF has Tamil script.
                # BM25 can only match if BOTH query and chunks are in same script.
                #
                # Solution:
                # 1. detect_language() — check if query needs conversion
                # 2. tanglish_to_tamil() — convert to Tamil script
                # 3. Use TRANSLATED query for BM25 retrieval
                # 4. LLM gets translated query + Tamil chunks → replies in Tamil

                lang = detect_language(query)
                translated_hint = None  # will be shown as "Translated to: ..."

                if tamil_mode and lang == "tanglish":
                    # This Groq call converts: "kathai enna" → "கதை என்ன"
                    retrieval_query = tanglish_to_tamil(query)
                    translated_hint = retrieval_query
                    # retrieval_query is now Tamil script — matches PDF chunks
                else:
                    # Tamil script or English — use directly
                    retrieval_query = query

                # Show translation hint in real-time so user knows what BM25 searched
                if translated_hint:
                    st.caption(f"🔄 Tanglish → Tamil: **{translated_hint}**")

                # BM25 retrieval using the Tamil-script query
                # This is where exact token matching happens on Tamil text
                results = st.session_state.retriever.retrieve(retrieval_query, top_k=top_k)

                # Pass the Tamil query and context to Groq for generation
                # get_answer() does detect+translate internally too, but since
                # we already translated above, it will detect "tamil" and skip translation
                tamil_query_used, answer = get_answer(
                    original_query=retrieval_query,     # pass already-translated query
                    context_chunks=results,
                    reply_in_tamil=tamil_mode           # controlled by sidebar toggle
                )

            st.write(answer)

            # Show BM25 evidence (what chunks were used)
            with st.expander("📎 BM25 Evidence (Retrieved Chunks)"):
                for i, (chunk_text_val, score) in enumerate(results):
                    st.markdown(f"**Chunk {i+1}** — BM25 Score: `{score}`")
                    preview = chunk_text_val[:300] + "..." if len(chunk_text_val) > 300 else chunk_text_val
                    st.text(preview)
                    if i < len(results) - 1:
                        st.divider()

        # Save assistant message with translation hint for replay
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "translated_hint": translated_hint
        })

else:
    st.info("👈 Upload a PDF in the sidebar and click **Index Document** to begin.")
    st.markdown("""
    **Tamil PDF support:**
    - Upload a Tamil PDF ✅
    - Type your question in Tanglish (e.g. `kathai enna sollutu iruku`) ✅
    - App converts Tanglish → Tamil script for BM25 matching ✅
    - Get your answer in Tamil ✅
    """)