# =============================================================================
# streamlit_app/app.py
# =============================================================================
# FILE OVERVIEW:
#   Full-featured Streamlit dashboard for the Knowledge Distillation project.
#   Provides a beautiful visual interface to interact with all components:
#   - Student model text generation
#   - Teacher vs student comparison
#   - RAG-powered Q&A
#   - LangGraph agent
#   - Real-time evaluation charts and metrics
#
# ARCHITECTURE:
#   This app calls the FastAPI backend (api/main.py) via HTTP requests.
#   The FastAPI server must be running before launching this dashboard.
#
# PAGES:
#   🏠 Home       — Project overview, key results, architecture diagram
#   🤖 Generate   — Type a prompt, get student model output in real-time
#   ⚖️ Compare    — Run teacher vs student side-by-side on any prompt
#   💬 Ask (RAG)  — Ask anything about finance or the KD experiment
#   🧠 Agent      — LangGraph multi-step reasoning agent interface
#   📊 Metrics    — Evaluation results, charts, and comparison table
#
# HOW TO RUN:
#   # Start API first:
#   uvicorn api.main:app --port 8000
#
#   # Then start Streamlit:
#   streamlit run streamlit_app/app.py
#
#   OR use the pipeline:
#   python pipeline.py --serve
# =============================================================================

import sys
from pathlib import Path
import requests
import json

import pandas as pd

# Ensure project imports work
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from core.config import cfg

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Knowledge Distillation — Finance",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM CSS — Dark premium theme
# =============================================================================

st.markdown("""
<style>
    /* --- Global dark theme --- */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: #e0e0e0;
    }

    /* --- Sidebar --- */
    [data-testid="stSidebar"] {
        background: rgba(22, 33, 62, 0.95);
        border-right: 1px solid rgba(78, 205, 196, 0.2);
    }

    [data-testid="stSidebar"] .badge-green { color: #4ECDC4 !important; }
    [data-testid="stSidebar"] .badge-red   { color: #FF6B6B !important; }
    [data-testid="stSidebar"] .badge-gold  { color: #FFD700 !important; }

    /* --- Global text contrast fix --- */
    /* Default Streamlit caption/widget-label grey is too dark on this background */
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    .stRadio label p,
    .stMarkdown p,
    small {
        color: #e8e8e8 !important;
    }

    /* --- Cards --- */
    .kd-card {
        background: rgba(22, 33, 62, 0.8);
        border: 1px solid rgba(78, 205, 196, 0.25);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        backdrop-filter: blur(10px);
    }

    /* --- Metric cards --- */
    .metric-card {
        background: linear-gradient(135deg, rgba(78,205,196,0.15), rgba(255,107,107,0.1));
        border: 1px solid rgba(78, 205, 196, 0.3);
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #4ECDC4;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #cccccc;
        margin-top: 0.3rem;
    }

    /* --- Headers --- */
    h1, h2, h3 { color: #4ECDC4 !important; }

    /* --- Buttons --- */
    .stButton > button {
        background: linear-gradient(135deg, #4ECDC4, #44a5a0);
        color: #0f0c29;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(78, 205, 196, 0.4);
    }

    /* --- Text areas and inputs --- */
    .stTextArea textarea, .stTextInput input {
        background: rgba(22, 33, 62, 0.8) !important;
        border: 1px solid rgba(78, 205, 196, 0.3) !important;
        color: #e0e0e0 !important;
        border-radius: 8px !important;
    }

    /* --- Code/output blocks --- */
    .output-block {
        background: rgba(15, 12, 41, 0.9);
        border: 1px solid rgba(78, 205, 196, 0.2);
        border-radius: 8px;
        padding: 1rem;
        font-family: monospace;
        font-size: 0.9rem;
        color: #d4e6f1;
        white-space: pre-wrap;
        word-break: break-word;
        max-height: 400px;
        overflow-y: auto;
    }

    /* --- Status badges --- */
    .badge-green { color: #4ECDC4; font-weight: bold; }
    .badge-red   { color: #FF6B6B; font-weight: bold; }
    .badge-gold  { color: #FFD700; font-weight: bold; }

    /* --- Divider --- */
    hr { border-color: rgba(78, 205, 196, 0.2); }

    /* --- Tabs --- */
    .stTabs [data-baseweb="tab"] { color: #cccccc; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #4ECDC4; }

    /* --- Quota / warning notice --- */
    .quota-card {
        background: linear-gradient(135deg, rgba(255,215,0,0.12), rgba(255,107,107,0.08));
        border: 1px solid rgba(255, 215, 0, 0.4);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        color: #FFD700;
        font-weight: 600;
    }

    /* --- Page header --- */
    .page-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .page-subtitle { color: #cccccc; font-size: 0.95rem; }

    /* --- Footer --- */
    .kd-footer {
        text-align: center;
        color: #bbbbbb;
        font-size: 0.8rem;
        padding: 1.5rem 0 0.5rem 0;
    }

    /* --- Spinner text --- */
    .stSpinner > div > div { border-top-color: #4ECDC4 !important; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# API HELPER
# =============================================================================

API_BASE = f"http://localhost:{cfg.API_PORT}"

# Friendly display name for the configured Gemini model (e.g. "Gemini 2.0 Flash Lite")
GEMINI_DISPLAY_NAME = "Gemini " + cfg.GEMINI_MODEL.replace("gemini-", "").replace("-", " ").title()

# Returned by api_call() when the Gemini free-tier quota has been exhausted (HTTP 429 /
# RESOURCE_EXHAUSTED). Pages check for this exact message to show a friendly warning
# instead of a raw error.
QUOTA_EXCEEDED_MSG = (
    f"⏳ The quota for the {GEMINI_DISPLAY_NAME} model has expired for today. "
    "Please come back again later — the free daily limit resets every 24 hours."
)


def api_call(method: str, endpoint: str, **kwargs) -> tuple[dict | None, str | None]:
    """
    Make an API call and return (data, error).
    Returns (None, error_message) on failure, (data_dict, None) on success.
    """
    try:
        url = f"{API_BASE}{endpoint}"
        if method == "GET":
            resp = requests.get(url, timeout=30)
        else:
            resp = requests.post(url, timeout=120, **kwargs)

        if resp.status_code == 200:
            return resp.json(), None

        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text

        detail_str = str(detail)
        if resp.status_code == 429 or "RESOURCE_EXHAUSTED" in detail_str or "quota" in detail_str.lower():
            return None, QUOTA_EXCEEDED_MSG

        return None, f"API error {resp.status_code}: {detail}"
    except requests.ConnectionError:
        return None, (
            "❌ Cannot connect to API server.\n"
            f"Start it with: `uvicorn api.main:app --port {cfg.API_PORT}`"
        )
    except Exception as e:
        return None, f"Request failed: {str(e)}"


@st.cache_data(ttl=15, show_spinner=False)
def cached_get(endpoint: str) -> tuple[dict | None, str | None]:
    """Cached wrapper for read-only GET calls (health, metrics) to avoid
    re-hitting the API on every widget interaction/page rerun."""
    return api_call("GET", endpoint)


def show_error(err: str) -> None:
    """Render an API error: a friendly quota notice for 429s, st.error otherwise."""
    if err == QUOTA_EXCEEDED_MSG:
        st.markdown(f"<div class='quota-card'>{err}</div>", unsafe_allow_html=True)
    else:
        st.error(err)


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown("## 🧠 Knowledge Distillation")
    st.markdown("*Finance Domain · GPT-2*")
    st.markdown("---")

    # Health check (cached briefly so it doesn't re-fetch on every interaction)
    health, err = cached_get("/health")
    if health:
        st.markdown(f"**API:** <span class='badge-green'>● Online</span>", unsafe_allow_html=True)
        st.markdown(f"**Student:** {'<span class=\"badge-green\">✅ Loaded</span>' if health['student_loaded'] else '<span class=\"badge-red\">❌ Not loaded</span>'}", unsafe_allow_html=True)
        st.markdown(f"**Teacher:** {'<span class=\"badge-green\">✅ Loaded</span>' if health['teacher_loaded'] else '<span class=\"badge-red\">❌ Not loaded</span>'}", unsafe_allow_html=True)
        st.markdown(f"**RAG:** {'<span class=\"badge-green\">✅ Ready</span>' if health['rag_available'] else '<span class=\"badge-red\">❌ Unavailable</span>'}", unsafe_allow_html=True)
        st.caption(f"LLM: `{cfg.GEMINI_MODEL}`")
    else:
        st.markdown("**API:** <span class='badge-red'>● Offline</span>", unsafe_allow_html=True)
        st.caption("Start API: `uvicorn api.main:app --port 8000`")

    if st.button("🔄 Refresh status", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.markdown("**Navigate:**")
    page = st.radio(
        "",
        ["🏠 Home", "🤖 Generate", "⚖️ Compare", "💬 Ask (RAG)", "🧠 Agent", "📊 Metrics"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        "<div class='kd-footer'>Teacher: GPT-2 Medium (354.8M)<br/>"
        "Student: Custom GPT-2 (distilled)<br/>"
        f"<a href='{API_BASE}/docs' target='_blank' style='color:#4ECDC4;'>API docs ↗</a></div>",
        unsafe_allow_html=True,
    )


# =============================================================================
# PAGE: HOME
# =============================================================================

if page == "🏠 Home":
    st.title("🧠 Knowledge Distillation — Finance Domain")
    st.markdown("*A large teacher model (GPT-2 Medium, 354M) teaches a smaller student (~45M) to mimic its behaviour*")

    st.markdown("---")

    # Key metrics row
    metrics_data, _ = cached_get("/metrics")
    if metrics_data:
        col1, col2, col3, col4 = st.columns(4)
        compare = metrics_data.get("comparison", {})
        teacher = metrics_data.get("teacher", {})
        student = metrics_data.get("student", {})

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{compare.get('compression_pct', 76.0):.0f}%</div>
                <div class="metric-label">Parameter Compression</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{compare.get('speedup_x', 0):.1f}×</div>
                <div class="metric-label">Inference Speedup</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{teacher.get('parameters_M', 354.8):.0f}M</div>
                <div class="metric-label">Teacher Parameters</div>
            </div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{student.get('parameters_M', 85):.0f}M</div>
                <div class="metric-label">Student Parameters</div>
            </div>""", unsafe_allow_html=True)
    else:
        st.info("Run `python phase6_evaluation.py` to see live metrics here.")

    st.markdown("---")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("""
        <div class="kd-card">
        <h3>What is Knowledge Distillation?</h3>

        Instead of training the student only on ground-truth labels (<em>hard targets</em>),
        KD also trains it on the <strong>teacher's probability distributions</strong> (<em>soft targets</em>).

        These soft targets carry richer information — the teacher implicitly encodes
        semantic relationships between tokens in its probability scores.

        <br/><br/>

        <strong>Loss Function:</strong><br/>
        <code>L = α × KL(soft) + (1-α) × CE(hard)</code><br/>
        <code>α = 0.7 | Temperature T = 3.0</code>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("""
        <div class="kd-card">
        <h3>Architecture Comparison</h3>

        | Dimension    | Teacher | Student |
        |---|---|---|
        | Model        | GPT-2 Medium | Custom GPT-2 |
        | Parameters   | 354.8M  | ~45M    |
        | n_layer      | 24      | 6       |
        | n_embd       | 1024    | 512     |
        | n_head       | 16      | 8       |
        | Vocab        | 50,257  | 50,257  |
        | Weights      | Pretrained | Distilled |
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="kd-card">
    <h3>Tech Stack</h3>
    <p>
    🔥 <strong>PyTorch</strong> · 🤗 <strong>HuggingFace</strong> · 📊 <strong>Weights & Biases</strong> ·
    🔗 <strong>LangChain</strong> · 🕸 <strong>LangGraph</strong> · 🔍 <strong>FAISS</strong> ·
    ✨ <strong>{gemini_name}</strong> · ⚡ <strong>FastAPI</strong> · 🎯 <strong>MCP</strong>
    </p>
    </div>
    """.format(gemini_name=GEMINI_DISPLAY_NAME), unsafe_allow_html=True)


# =============================================================================
# PAGE: GENERATE
# =============================================================================

elif page == "🤖 Generate":
    st.title("🤖 Student Model — Text Generation")
    st.markdown("Generate financial text using the distilled student GPT-2 (~45M params)")
    st.markdown("---")

    col1, col2 = st.columns([3, 1])
    with col1:
        prompt = st.text_area(
            "Financial Prompt",
            value="What are the key principles of value investing and how should a long-term investor",
            height=100,
            help="Enter any financial text to continue",
        )
    with col2:
        max_tokens  = st.slider("Max tokens", 50, 500, 150)
        temperature = st.slider("Temperature", 0.1, 2.0, 0.8, step=0.1)

    if st.button("⚡ Generate", use_container_width=True):
        with st.spinner("Generating..."):
            data, err = api_call("POST", "/generate", json={
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            })

        if err:
            st.error(err)
        else:
            st.markdown("#### Generated Output")
            st.markdown(f"""
            <div class="output-block">
            <span style="color:#cccccc">Prompt: {data['prompt'][:100]}...</span>

            <span style="color:#4ECDC4">{data['generated']}</span>
            </div>
            """, unsafe_allow_html=True)
            st.caption(f"~{data['num_tokens']} tokens generated | Model: {data['model']}")


# =============================================================================
# PAGE: COMPARE
# =============================================================================

elif page == "⚖️ Compare":
    st.title("⚖️ Teacher vs Student Comparison")
    st.markdown("Run the same prompt through both models and see how much knowledge was transferred")
    st.markdown("---")

    prompt = st.text_area(
        "Comparison Prompt",
        value="Explain the concept of compound interest and its importance in long-term wealth building.",
        height=100,
    )
    max_tokens = st.slider("Max tokens per model", 50, 400, 120)

    if st.button("⚖️ Compare Models", use_container_width=True):
        with st.spinner("Running both models (this may take a moment)..."):
            data, err = api_call("POST", "/compare", json={
                "prompt": prompt,
                "max_tokens": max_tokens,
            })

        if err:
            st.error(err)
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 🎓 Teacher — GPT-2 Medium")
                st.caption("354M parameters | Pretrained by OpenAI")
                st.markdown(f"""<div class="output-block" style="border-color: rgba(78,205,196,0.4)">
                {data['teacher_output']}
                </div>""", unsafe_allow_html=True)

            with col2:
                st.markdown("#### 🎯 Student — Custom GPT-2 (Distilled)")
                metrics_data, _ = cached_get("/metrics")
                if metrics_data:
                    s, c = metrics_data["student"], metrics_data["comparison"]
                    st.caption(f"{s['parameters_M']:.0f}M parameters | {c['compression_pct']:.0f}% smaller | {c['speedup_x']:.1f}x faster")
                else:
                    st.caption("~45M parameters | ~87% smaller | ~7.5x faster")
                st.markdown(f"""<div class="output-block" style="border-color: rgba(255,107,107,0.4)">
                {data['student_output']}
                </div>""", unsafe_allow_html=True)

            # Output-length comparison chart
            st.markdown("---")
            st.markdown("#### Output Length Comparison")
            teacher_words = len(data["teacher_output"].split())
            student_words = len(data["student_output"].split())
            st.bar_chart(
                pd.DataFrame(
                    {"Teacher": [teacher_words], "Student": [student_words]},
                    index=["Words generated"],
                ).T,
                use_container_width=True,
            )


# =============================================================================
# PAGE: ASK (RAG)
# =============================================================================

elif page == "💬 Ask (RAG)":
    st.title("💬 Finance & KD Knowledge Assistant")
    st.markdown("Ask anything about financial concepts, knowledge distillation, or this experiment")
    st.markdown(f"*Powered by FAISS retrieval + Google {GEMINI_DISPLAY_NAME}*")
    st.markdown("---")

    # Suggested questions
    suggestions = [
        "What is the student model's perplexity?",
        "How does temperature scaling affect knowledge transfer?",
        "What is a P/E ratio?",
        "How much faster is the student model?",
        "Explain the KD loss function in this project.",
    ]

    st.markdown("**Suggested questions:**")
    for q in suggestions:
        if st.button(q, key=f"q_{q[:20]}"):
            st.session_state["rag_question"] = q

    question = st.text_input(
        "Or type your question:",
        value=st.session_state.get("rag_question", ""),
        placeholder="e.g. What are the evaluation results for the student model?",
    )

    col1, col2 = st.columns([3, 1])
    with col2:
        show_sources = st.checkbox("Show sources", value=True)

    if st.button("💬 Ask", use_container_width=True) and question:
        with st.spinner("Retrieving context + generating answer..."):
            data, err = api_call("POST", "/ask", json={
                "question": question,
                "include_sources": show_sources,
            })

        if err:
            show_error(err)
        else:
            st.markdown("#### Answer")
            st.markdown(f"""<div class="kd-card">{data['answer']}</div>""", unsafe_allow_html=True)

            if show_sources and data.get("sources"):
                with st.expander(f"📚 Retrieved Sources ({data['num_sources']} chunks)"):
                    for i, src in enumerate(data["sources"], 1):
                        st.markdown(f"**Source {i}** — `{src['source']}` / `{src['topic']}`")
                        st.caption(src["content_preview"])
                        st.markdown("---")


# =============================================================================
# PAGE: AGENT
# =============================================================================

elif page == "🧠 Agent":
    st.title("🧠 LangGraph Reasoning Agent")
    st.markdown("The agent automatically classifies your query and routes it to the right tool")
    st.markdown("---")

    st.markdown("""
    <div class="kd-card">
    <strong>How it works:</strong><br/>
    Your query → Intent classification → Route to best tool → Synthesize response<br/><br/>
    <strong>Supported intents:</strong>
    <ul>
        <li>🤖 <code>inference</code> — Generate text with student model</li>
        <li>⚖️ <code>compare</code> — Compare teacher vs student</li>
        <li>📊 <code>metrics</code> — Get evaluation metrics</li>
        <li>💬 <code>rag</code> — Answer from knowledge base</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    example_queries = [
        "What are the evaluation metrics for this experiment?",
        "Generate a paragraph about portfolio risk management.",
        "Compare teacher and student on: What is inflation?",
        "Explain the temperature parameter in knowledge distillation.",
    ]
    selected = st.selectbox("Try an example:", ["(type your own)"] + example_queries)

    query = st.text_area(
        "Your query:",
        value="" if selected == "(type your own)" else selected,
        height=80,
    )

    if st.button("🧠 Run Agent", use_container_width=True) and query:
        with st.spinner("Agent thinking... (classifying → routing → synthesizing)"):
            data, err = api_call("POST", "/agent", json={"query": query})

        if err:
            show_error(err)
        else:
            col1, col2 = st.columns([1, 3])
            with col1:
                intent_colors = {
                    "inference": "#4ECDC4", "compare": "#FFD700",
                    "metrics": "#FF6B6B",   "rag": "#a29bfe"
                }
                color = intent_colors.get(data["intent"], "#cccccc")
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="color:{color}">{data['intent']}</div>
                    <div class="metric-label">Classified Intent</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown("#### Agent Response")
                st.markdown(f"""<div class="kd-card">{data['response']}</div>""", unsafe_allow_html=True)


# =============================================================================
# PAGE: METRICS
# =============================================================================

elif page == "📊 Metrics":
    st.title("📊 Evaluation Results")
    st.markdown("Teacher vs. student — language quality, inference speed, and model size")
    st.markdown("---")

    data, err = cached_get("/metrics")
    if err:
        show_error(err)
        st.info(
            "No evaluation results yet. Generate them once with:\n\n"
            "```\n.venv\\Scripts\\python.exe phase6_evaluation.py\n```\n\n"
            "This loads the teacher + student models, benchmarks both, "
            "and writes `outputs/results.json` plus the charts below."
        )
    else:
        teacher = data["teacher"]
        student = data["student"]
        compare = data["comparison"]

        st.caption(f"Last evaluated: {data['evaluation_timestamp']}")

        # Key stats row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{compare['compression_pct']:.1f}%</div>
            <div class="metric-label">Compression</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{compare['speedup_x']:.2f}×</div>
            <div class="metric-label">Speedup</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{teacher['perplexity']:.1f}</div>
            <div class="metric-label">Teacher PPL</div>
            </div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{student['perplexity']:.1f}</div>
            <div class="metric-label">Student PPL</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # Detailed table
        st.markdown("#### Full Comparison")
        df = pd.DataFrame({
            "Metric":  ["Parameters (M)", "Disk Size (MB)", "Perplexity ↓", "Latency (ms)", "ms/token"],
            "Teacher": [teacher["parameters_M"], teacher["disk_size_mb"], teacher["perplexity"],
                        teacher["latency_ms"], teacher["ms_per_token"]],
            "Student": [student["parameters_M"], student["disk_size_mb"], student["perplexity"],
                        student["latency_ms"], student["ms_per_token"]],
        })
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Quick interactive comparison charts (native Streamlit, always available)
        st.markdown("#### Quick Comparison Charts")
        qcol1, qcol2 = st.columns(2)
        with qcol1:
            st.bar_chart(
                pd.DataFrame({"Teacher": [teacher["parameters_M"]], "Student": [student["parameters_M"]]},
                              index=["Parameters (M)"]).T,
                use_container_width=True,
            )
        with qcol2:
            st.bar_chart(
                pd.DataFrame({"Teacher": [teacher["latency_ms"]], "Student": [student["latency_ms"]]},
                              index=["Latency (ms/fwd)"]).T,
                use_container_width=True,
            )

        # Saved charts (generated by phase6_evaluation.py)
        st.markdown("---")
        st.markdown("#### Evaluation Charts")
        col1, col2 = st.columns(2)
        acc_path = Path(cfg.ACCURACY_CHART)
        spd_path = Path(cfg.SPEED_CHART)
        with col1:
            if acc_path.exists():
                st.image(str(acc_path), caption="Language Quality (Perplexity)", use_container_width=True)
            else:
                st.info("Run phase6_evaluation.py to generate charts.")
        with col2:
            if spd_path.exists():
                st.image(str(spd_path), caption="Inference Speed", use_container_width=True)
            else:
                st.info("Run phase6_evaluation.py to generate charts.")

        # Raw metrics download
        st.markdown("---")
        st.download_button(
            "⬇️ Download results.json",
            data=json.dumps(data, indent=2),
            file_name="results.json",
            mime="application/json",
        )
