import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LinguaGroq Translator",
    page_icon="🌐",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:ital,wght@0,300;0,400;1,300&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Syne', sans-serif !important;
    }

    /* Dark background */
    .stApp {
        background: #0d0d0f;
        color: #e8e6e1;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #131316 !important;
        border-right: 1px solid #2a2a35;
    }

    /* Cards */
    .card {
        background: #17171c;
        border: 1px solid #2a2a35;
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    /* Translated text area */
    .result-box {
        background: #111116;
        border: 1px solid #3a3a55;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        font-size: 1.05rem;
        line-height: 1.7;
        color: #c8f7dc;
        min-height: 120px;
        white-space: pre-wrap;
    }

    .badge {
        display: inline-block;
        background: #1e1e28;
        border: 1px solid #3a3a55;
        border-radius: 999px;
        padding: 2px 12px;
        font-size: 0.75rem;
        color: #9090b8;
        margin-bottom: 0.4rem;
    }

    .title-accent {
        color: #7cffa0;
    }

    /* Buttons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #3dffa0, #00c9ff);
        color: #0d0d0f;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.5rem;
        transition: opacity 0.2s;
    }
    .stButton > button:hover {
        opacity: 0.88;
    }

    /* Select boxes & text area */
    .stTextArea textarea, .stSelectbox select {
        background: #17171c !important;
        color: #e8e6e1 !important;
        border: 1px solid #2a2a35 !important;
        border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='margin-bottom:0'>🌐 Lingua<span class='title-accent'>Groq</span></h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#6060a0;font-size:0.95rem;margin-top:0'>AI translator powered by Groq × LangChain ChatPromptTemplate</p>",
    unsafe_allow_html=True,
)
st.divider()

# ── Sidebar – settings ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get yours at console.groq.com",
    )

    model_choice = st.selectbox(
        "Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ],
        index=0,
    )

    tone = st.selectbox(
        "Translation Tone",
        options=["Neutral", "Formal", "Informal / Casual", "Technical", "Literary"],
        index=0,
    )

    st.divider()
    st.markdown(
        "<small style='color:#505070'>Built with LangChain ChatPromptTemplate + Groq</small>",
        unsafe_allow_html=True,
    )

# ── Language list ─────────────────────────────────────────────────────────────
LANGUAGES = [
    "Auto-detect",
    "Arabic", "Chinese (Simplified)", "Chinese (Traditional)",
    "Dutch", "English", "French", "German", "Greek",
    "Hebrew", "Hindi", "Indonesian", "Italian", "Japanese",
    "Korean", "Persian", "Polish", "Portuguese", "Russian",
    "Spanish", "Swedish", "Thai", "Turkish", "Ukrainian",
    "Urdu", "Vietnamese",
]

# ── Language selectors ────────────────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    source_lang = st.selectbox("Source Language", LANGUAGES, index=0)
with col2:
    target_lang = st.selectbox(
        "Target Language",
        [l for l in LANGUAGES if l != "Auto-detect"],
        index=4,  # English
    )

# ── Input text ────────────────────────────────────────────────────────────────
st.markdown("<div class='card'>", unsafe_allow_html=True)
source_text = st.text_area(
    "Text to translate",
    placeholder="Enter text here…",
    height=160,
    label_visibility="collapsed",
)
st.markdown("</div>", unsafe_allow_html=True)

# ── ChatPromptTemplate ────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert multilingual translator with deep linguistic and cultural knowledge.
Your task is to translate text accurately and naturally.

Guidelines:
- Preserve the original meaning, nuance, and intent
- Adapt idioms and cultural references appropriately
- Tone to use: {tone}
- If source language is 'Auto-detect', identify it first
- Output ONLY the translated text, nothing else
"""

HUMAN_PROMPT = """Translate the following text from {source_lang} to {target_lang}:

{text}"""

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ]
)

# ── Translate ─────────────────────────────────────────────────────────────────
if st.button("✨ Translate"):
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not source_text.strip():
        st.warning("Please enter some text to translate.")
    else:
        with st.spinner("Translating…"):
            try:
                llm = ChatGroq(
                    api_key=api_key,
                    model_name=model_choice,
                    temperature=0.2,
                )
                chain = prompt_template | llm | StrOutputParser()

                result = chain.invoke(
                    {
                        "source_lang": source_lang,
                        "target_lang": target_lang,
                        "text": source_text,
                        "tone": tone,
                    }
                )

                # Store in session state
                st.session_state["last_translation"] = result
                st.session_state["last_target"] = target_lang
                st.session_state["last_model"] = model_choice

            except Exception as e:
                st.error(f"Error: {e}")

# ── Result ────────────────────────────────────────────────────────────────────
if "last_translation" in st.session_state:
    st.markdown("---")
    st.markdown(
        f"<span class='badge'>→ {st.session_state['last_target']} · {st.session_state['last_model']}</span>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='result-box'>{st.session_state['last_translation']}</div>",
        unsafe_allow_html=True,
    )
    st.download_button(
        label="⬇ Download translation (.txt)",
        data=st.session_state["last_translation"],
        file_name="translation.txt",
        mime="text/plain",
    )
