"""MedAnswer AI — Biomedical Research Question Answering Platform.

Runs local inference using Qwen/Qwen2.5-0.5B-Instruct combined with the
trained GRPO LoRA adapter from hacene0602/pubmedqa-grpo.
"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from model import (
    ADAPTER_REPO_ID,
    BASE_MODEL_ID,
    InferenceError,
    LoadedMedAnswerModel,
    ModelLoadError,
    PredictionResult,
    get_device_summary,
    get_loaded_model_info,
    is_model_loaded,
    load_medanswer_model,
    predict_pubmedqa,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "medanswer_logo.svg"

PAGES: tuple[tuple[str, str], ...] = (
    ("Home", "Overview of the biomedical research assistant and classification task."),
    (
        "Research Analyzer",
        "Evaluate a biomedical research context and question using local GRPO inference.",
    ),
    (
        "Model Information",
        "Architecture, verified LoRA configuration, reward specification, and runtime status.",
    ),
    (
        "About",
        "Academic objective, reinforcement learning methodology, and intended-use scope.",
    ),
)
PAGE_NAMES = tuple(name for name, _ in PAGES)
PAGE_SUBTITLES = dict(PAGES)

SAMPLE_CASES: dict[str, tuple[str, str]] = {
    "Select a sample abstract (optional)...": ("", ""),
    "Cardiovascular Risk & Statin Therapy": (
        "Background: Statins are widely prescribed for primary and secondary prevention "
        "of cardiovascular events. In a multicenter randomized controlled trial of 4,200 "
        "patients with elevated LDL cholesterol and moderate cardiovascular risk, "
        "atorvastatin 20 mg daily reduced major adverse cardiovascular events by 24% "
        "compared with placebo over a median follow-up of 3.5 years (HR 0.76, 95% CI "
        "0.66-0.88, p < 0.001), with no significant increase in serious adverse events.",
        "Does atorvastatin reduce major adverse cardiovascular events in patients with moderate risk?",
    ),
    "Postoperative Antibiotic Prophylaxis": (
        "Background: Prolonged postoperative antibiotic prophylaxis is frequently used "
        "after elective colorectal surgery, though guidelines recommend single-dose "
        "preoperative administration. A prospective cohort study of 1,180 patients "
        "compared 24-hour versus 72-hour postoperative antibiotic regimens and found "
        "surgical site infection rates of 6.4% and 6.1%, respectively (p = 0.81), "
        "while Clostridioides difficile infection was more frequent in the 72-hour group.",
        "Does extending postoperative antibiotic prophylaxis to 72 hours reduce surgical site infections?",
    ),
    "Biomarker Screening in Early Sepsis": (
        "Background: Early identification of sepsis in emergency department patients "
        "remains challenging. In a single-center observational study of 310 patients "
        "presenting with suspected infection, serum procalcitonin showed moderate "
        "discrimination for bacteremia (AUC 0.71) but overlapped substantially between "
        "viral and bacterial etiologies in immunocompromised subgroups.",
        "Is serum procalcitonin alone sufficient to rule out bacterial sepsis in emergency department patients?",
    ),
}


def configure_page() -> None:
    """Configure page metadata and apply the biomedical SaaS design system."""
    st.set_page_config(
        page_title="MedAnswer AI | Biomedical Research Platform",
        page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --navy-primary: #102A43;
            --navy-secondary: #243B53;
            --cyan-accent: #0891B2;
            --bg-app: #F5F7FA;
            --surface: #FFFFFF;
            --text-primary: #172B4D;
            --text-secondary: #627D98;
            --border-subtle: #E2E8F0;
            --success-text: #15803D;
            --success-bg: #F0FDF4;
            --success-border: #BBF7D0;
            --warning-text: #B45309;
            --warning-bg: #FFFBEB;
            --warning-border: #FDE68A;
            --error-text: #B91C1C;
            --error-bg: #FEF2F2;
            --error-border: #FECACA;
            --radius: 8px;
        }

        html, body, .stApp {
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: var(--bg-app);
            color: var(--text-primary);
        }

        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }

        /* Compact Sidebar */
        section[data-testid="stSidebar"] {
            background-color: var(--surface);
            border-right: 1px solid var(--border-subtle);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
            padding-bottom: 1.25rem;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding-bottom: 0.85rem;
            margin-bottom: 0.85rem;
            border-bottom: 1px solid var(--border-subtle);
        }
        .sidebar-brand-title {
            font-size: 1rem;
            font-weight: 700;
            color: var(--navy-primary);
            line-height: 1.2;
            letter-spacing: -0.01em;
        }
        .sidebar-brand-sub {
            font-size: 0.74rem;
            color: var(--text-secondary);
            margin-top: 0.1rem;
        }
        .sidebar-section-label {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-secondary);
            margin: 0.5rem 0 0.4rem 0;
        }
        .sidebar-status-box {
            background-color: var(--bg-app);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius);
            padding: 0.65rem 0.75rem;
            margin-top: 0.75rem;
            font-size: 0.78rem;
            color: var(--text-secondary);
        }

        /* Sidebar navigation buttons */
        section[data-testid="stSidebar"] div.stButton > button {
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            border-radius: var(--radius);
            font-size: 0.88rem;
            font-weight: 500;
            padding: 0.5rem 0.75rem;
            margin-bottom: 0.15rem;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
            background-color: transparent;
            color: var(--text-primary);
            border: 1px solid transparent;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
            background-color: var(--bg-app);
            border-color: var(--border-subtle);
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
            background-color: var(--navy-primary);
            color: #FFFFFF;
            border: 1px solid var(--navy-primary);
            font-weight: 600;
        }

        /* Consistent Top Header */
        .page-topbar {
            background-color: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius);
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.25rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .page-title {
            font-size: 1.35rem;
            font-weight: 700;
            color: var(--navy-primary);
            margin: 0;
            letter-spacing: -0.015em;
            line-height: 1.25;
        }
        .page-subtitle {
            font-size: 0.88rem;
            color: var(--text-secondary);
            margin: 0.25rem 0 0 0;
            line-height: 1.45;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.7rem;
            border-radius: 9999px;
            font-size: 0.76rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 9999px;
            display: inline-block;
        }
        .status-loaded {
            background-color: var(--success-bg);
            color: var(--success-text);
            border: 1px solid var(--success-border);
        }
        .status-loaded .status-dot {
            background-color: var(--success-text);
        }
        .status-idle {
            background-color: #F8FAFC;
            color: var(--text-secondary);
            border: 1px solid var(--border-subtle);
        }
        .status-idle .status-dot {
            background-color: var(--cyan-accent);
        }

        /* Surface Cards */
        .sci-card {
            background-color: var(--surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius);
            padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
            height: 100%;
        }
        .sci-card h3 {
            font-size: 0.98rem;
            font-weight: 600;
            color: var(--navy-primary);
            margin: 0 0 0.5rem 0;
        }
        .sci-card p, .sci-card li {
            font-size: 0.89rem;
            color: var(--text-primary);
            line-height: 1.6;
            margin: 0;
        }
        .sci-card ul {
            margin: 0.35rem 0 0 0;
            padding-left: 1.1rem;
        }
        .sci-card li {
            margin-bottom: 0.35rem;
        }
        .section-heading {
            font-size: 1rem;
            font-weight: 600;
            color: var(--navy-primary);
            margin: 1.15rem 0 0.6rem 0;
        }

        /* Classification Pills */
        .cls-badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .cls-yes {
            background-color: var(--success-bg);
            color: var(--success-text);
            border: 1px solid var(--success-border);
        }
        .cls-no {
            background-color: var(--error-bg);
            color: var(--error-text);
            border: 1px solid var(--error-border);
        }
        .cls-maybe {
            background-color: var(--warning-bg);
            color: var(--warning-text);
            border: 1px solid var(--warning-border);
        }

        /* Workflow Steps */
        .step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 24px;
            height: 24px;
            border-radius: 6px;
            background-color: var(--navy-primary);
            color: #FFFFFF;
            font-size: 0.76rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }

        /* Analyzer Result Panel */
        .result-panel {
            background-color: var(--surface);
            border: 1px solid var(--border-subtle);
            border-top: 3px solid var(--navy-primary);
            border-radius: var(--radius);
            padding: 1.35rem 1.5rem;
            margin-top: 0.75rem;
        }
        .result-empty {
            background-color: var(--surface);
            border: 1px dashed #CBD5E1;
            border-radius: var(--radius);
            padding: 1.75rem 1.5rem;
            text-align: center;
            color: var(--text-secondary);
            font-size: 0.9rem;
            margin-top: 0.75rem;
        }
        .result-label-display {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin: 0.3rem 0 0.5rem 0;
        }
        .meta-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.75rem;
            margin-top: 1rem;
            padding-top: 1rem;
            border-top: 1px solid var(--border-subtle);
        }
        .meta-cell {
            background-color: var(--bg-app);
            border: 1px solid var(--border-subtle);
            border-radius: 6px;
            padding: 0.6rem 0.8rem;
        }
        .meta-label {
            font-size: 0.71rem;
            font-weight: 600;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .meta-value {
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--navy-primary);
            margin-top: 0.2rem;
            word-break: break-word;
        }

        /* Primary & Secondary Action Buttons */
        div.stButton > button[kind="primary"] {
            background-color: var(--navy-primary);
            color: #FFFFFF;
            border: 1px solid var(--navy-primary);
            border-radius: var(--radius);
            font-weight: 600;
            font-size: 0.88rem;
            min-height: 2.5rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: var(--navy-secondary);
            border-color: var(--cyan-accent);
        }
        div.stButton > button[kind="secondary"] {
            border-radius: var(--radius);
            font-size: 0.88rem;
            font-weight: 500;
            min-height: 2.5rem;
            border-color: var(--border-subtle);
            color: var(--text-primary);
            background-color: var(--surface);
        }

        /* Input Helpers & Crisp White Input Text */
        div[data-testid="stTextArea"] label,
        div[data-testid="stTextInput"] label,
        div[data-testid="stSelectbox"] label {
            color: var(--navy-primary) !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
        }
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stTextInput"] input {
            color: #FFFFFF !important;
            background-color: var(--navy-primary) !important;
            caret-color: #FFFFFF !important;
            border: 1px solid var(--navy-secondary) !important;
            border-radius: var(--radius) !important;
            font-size: 0.92rem !important;
            line-height: 1.55 !important;
        }
        div[data-testid="stTextArea"] textarea::placeholder,
        div[data-testid="stTextInput"] input::placeholder {
            color: #CBD5E1 !important;
            opacity: 0.85 !important;
        }
        div[data-testid="stTextArea"] textarea:focus,
        div[data-testid="stTextInput"] input:focus {
            border-color: var(--cyan-accent) !important;
            box-shadow: 0 0 0 1px var(--cyan-accent) !important;
        }
        .char-counter {
            font-size: 0.76rem;
            color: var(--text-secondary);
            text-align: right;
            margin-top: -0.45rem;
            margin-bottom: 0.65rem;
        }

        /* Disclaimer Box */
        .disclaimer-panel {
            background-color: #F8FAFC;
            border: 1px solid var(--border-subtle);
            border-left: 4px solid var(--navy-primary);
            border-radius: var(--radius);
            padding: 1rem 1.2rem;
            color: var(--navy-primary);
            font-size: 0.89rem;
            font-weight: 500;
            line-height: 1.55;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model() -> LoadedMedAnswerModel:
    """Cache the loaded PEFT model across Streamlit reruns."""
    return load_medanswer_model()


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults = {
        "active_page": "Home",
        "context_input": "",
        "question_input": "",
        "last_prediction": None,
        "sample_selector": "Select a sample abstract (optional)...",
        "is_analyzing": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _status_badge_html() -> str:
    """Return a truthful model status indicator pill."""
    if is_model_loaded():
        device = get_device_summary()
        return (
            '<span class="status-pill status-loaded">'
            '<span class="status-dot"></span>'
            f"Model Loaded ({html.escape(device)})"
            "</span>"
        )
    return (
        '<span class="status-pill status-idle">'
        '<span class="status-dot"></span>'
        "Model Not Loaded"
        "</span>"
    )


def render_sidebar() -> str:
    """Render the compact application sidebar."""
    with st.sidebar:
        logo_html = ""
        if LOGO_PATH.exists():
            col_logo, col_title = st.columns([1, 4], vertical_alignment="center")
            with col_logo:
                st.image(str(LOGO_PATH), width=36)
            with col_title:
                st.markdown(
                    '<div class="sidebar-brand-title">MedAnswer AI</div>'
                    '<div class="sidebar-brand-sub">Biomedical Research QA</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div class="sidebar-brand-title">MedAnswer AI</div>'
                '<div class="sidebar-brand-sub">Biomedical Research QA</div>',
                unsafe_allow_html=True,
            )
        st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)

        for page_name in PAGE_NAMES:
            is_active = st.session_state["active_page"] == page_name
            if st.button(
                page_name,
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if not is_active:
                    st.session_state["active_page"] = page_name
                    st.rerun()

        loaded = is_model_loaded()
        status_label = "Loaded in memory" if loaded else "Not loaded yet"
        st.markdown(
            f"""
            <div class="sidebar-status-box">
                <div style="font-weight:600; color:#102A43; margin-bottom:0.25rem;">Local Runtime</div>
                <div>Status: <strong>{status_label}</strong></div>
                <div>Device: <strong>{html.escape(get_device_summary())}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["active_page"]


def render_top_header(page_name: str) -> None:
    """Render the consistent top header with page title, subtitle, and status."""
    subtitle = PAGE_SUBTITLES.get(page_name, "")
    badge = _status_badge_html()
    st.markdown(
        f"""
        <div class="page-topbar">
            <div>
                <h1 class="page-title">{html.escape(page_name)}</h1>
                <p class="page-subtitle">{html.escape(subtitle)}</p>
            </div>
            <div>{badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home_page() -> None:
    """Render the Home landing dashboard."""
    col_intro, col_cta = st.columns([3, 1], vertical_alignment="center")
    with col_intro:
        st.markdown(
            """
            <div class="sci-card">
                <h3>Biomedical Research Assistant</h3>
                <p>
                    MedAnswer AI evaluates biomedical research questions against scientific
                    abstracts using a local <strong>Qwen2.5-0.5B-Instruct</strong> model
                    aligned with a <strong>GRPO-trained LoRA adapter</strong>
                    (<code>hacene0602/pubmedqa-grpo</code>). All inference executes locally
                    in Python without external APIs.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_cta:
        if st.button("Start Analysis", type="primary", use_container_width=True):
            st.session_state["active_page"] = "Research Analyzer"
            st.rerun()

    st.markdown(
        """
        <div class="sci-card">
            <h3>PubMedQA Research Task</h3>
            <p>
                Built on the <strong>PubMedQA (pqa_labeled)</strong> benchmark, the system
                reads a biomedical abstract context and a corresponding yes/no/maybe
                research question, then outputs a single discrete decision label reflecting
                whether the provided evidence supports, refutes, or remains inconclusive
                regarding the question.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Classification Categories</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="sci-card">
                <span class="cls-badge cls-yes">YES</span>
                <p style="margin-top:0.65rem;">
                    The provided biomedical context contains sufficient evidence supporting
                    an affirmative answer to the research question.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="sci-card">
                <span class="cls-badge cls-no">NO</span>
                <p style="margin-top:0.65rem;">
                    The provided biomedical context presents evidence that refutes or
                    contradicts the research question.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="sci-card">
                <span class="cls-badge cls-maybe">MAYBE</span>
                <p style="margin-top:0.65rem;">
                    The evidence in the context is mixed, conditional, or insufficient
                    to establish a definitive yes or no conclusion.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Analysis Workflow</div>', unsafe_allow_html=True)
    w1, w2, w3, w4 = st.columns(4, gap="small")
    steps = (
        ("1", "Provide Context", "Paste a biomedical research abstract or study summary."),
        ("2", "Enter Question", "Specify the research question to evaluate."),
        ("3", "Run Trained Model", "Execute local inference with the GRPO LoRA adapter."),
        ("4", "Review Prediction", "Inspect the predicted label, raw output, and runtime."),
    )
    for col, (num, title, desc) in zip((w1, w2, w3, w4), steps):
        with col:
            st.markdown(
                f"""
                <div class="sci-card">
                    <div class="step-num">{num}</div>
                    <h3>{title}</h3>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _on_sample_change() -> None:
    """Populate inputs when a sample abstract is selected."""
    choice = st.session_state["sample_selector"]
    ctx, q = SAMPLE_CASES.get(choice, ("", ""))
    if ctx and q:
        st.session_state["context_input"] = ctx
        st.session_state["question_input"] = q
        st.session_state["last_prediction"] = None


def _clear_analyzer() -> None:
    """Reset Research Analyzer inputs and previous prediction."""
    st.session_state["context_input"] = ""
    st.session_state["question_input"] = ""
    st.session_state["last_prediction"] = None
    st.session_state["sample_selector"] = "Select a sample abstract (optional)..."


def render_prediction_panel(result: PredictionResult) -> None:
    """Render the scientific prediction result panel."""
    badge_class = f"cls-{result.label}"
    color_map = {"yes": "#15803D", "no": "#B91C1C", "maybe": "#B45309"}
    label_color = color_map.get(result.label, "#102A43")

    safe_raw = html.escape(result.raw_output)
    safe_base = html.escape(result.base_model_id)
    safe_adapter = html.escape(result.adapter_repo_id)
    safe_device = html.escape(f"{result.device} ({result.dtype})")

    st.markdown(
        f"""
        <div class="result-panel">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <span style="font-size:0.76rem; font-weight:600; color:#627D98; text-transform:uppercase; letter-spacing:0.05em;">
                    Predicted Classification
                </span>
                <span class="cls-badge {badge_class}">{result.label.upper()}</span>
            </div>
            <div class="result-label-display" style="color:{label_color};">
                {result.label.upper()}
            </div>
            <div style="font-size:0.86rem; color:#243B53;">
                <strong>Original raw model output:</strong> <code>{safe_raw}</code>
            </div>
            <div class="meta-grid">
                <div class="meta-cell">
                    <div class="meta-label">Processing Time</div>
                    <div class="meta-value">{result.processing_time_sec:.2f} s</div>
                </div>
                <div class="meta-cell">
                    <div class="meta-label">Execution Device</div>
                    <div class="meta-value">{safe_device}</div>
                </div>
                <div class="meta-cell">
                    <div class="meta-label">Base Model</div>
                    <div class="meta-value">{safe_base}</div>
                </div>
                <div class="meta-cell">
                    <div class="meta-label">Fine-Tuned Adapter</div>
                    <div class="meta-value">{safe_adapter}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analyzer_page() -> None:
    """Render the distraction-free Research Analyzer workspace."""
    st.selectbox(
        "Sample Input (optional)",
        options=list(SAMPLE_CASES.keys()),
        key="sample_selector",
        on_change=_on_sample_change,
    )

    context = st.text_area(
        "Biomedical Context",
        key="context_input",
        height=210,
        placeholder="Paste the PubMed abstract, study methods, or biomedical research findings...",
    )
    st.markdown(
        f'<div class="char-counter">{len(context):,} characters</div>',
        unsafe_allow_html=True,
    )

    question = st.text_area(
        "Research Question",
        key="question_input",
        height=85,
        placeholder="Enter a yes/no/maybe biomedical research question...",
    )

    col_analyze, col_clear, _ = st.columns([1.2, 1, 4.8])
    with col_analyze:
        analyze_clicked = st.button(
            "Analyze",
            type="primary",
            use_container_width=True,
            disabled=st.session_state["is_analyzing"],
        )
    with col_clear:
        st.button(
            "Clear",
            on_click=_clear_analyzer,
            use_container_width=True,
            disabled=st.session_state["is_analyzing"],
        )

    if analyze_clicked:
        ctx_clean = context.strip()
        q_clean = question.strip()

        if not ctx_clean and not q_clean:
            st.warning("Enter both a biomedical context and a research question to run analysis.")
        elif not ctx_clean:
            st.warning("Biomedical Context is required.")
        elif not q_clean:
            st.warning("Research Question is required.")
        elif len(ctx_clean) < 20:
            st.warning("Biomedical Context is too short. Provide a complete research abstract or passage.")
        else:
            st.session_state["is_analyzing"] = True
            try:
                with st.spinner("Loading local model and running inference..."):
                    cached_model = get_cached_model()
                    prediction = predict_pubmedqa(
                        context=ctx_clean,
                        question=q_clean,
                        loaded_model=cached_model,
                    )
                st.session_state["last_prediction"] = prediction
            except ValueError as exc:
                st.warning(str(exc))
            except ModelLoadError as exc:
                st.error(f"Model loading error: {exc}")
            except InferenceError as exc:
                st.error(f"Inference error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error during analysis: {exc}")
            finally:
                st.session_state["is_analyzing"] = False

    if st.session_state["last_prediction"] is not None:
        render_prediction_panel(st.session_state["last_prediction"])
    else:
        st.markdown(
            """
            <div class="result-empty">
                Submit a biomedical context and research question above to run local inference
                and view the predicted <strong>YES</strong>, <strong>NO</strong>, or
                <strong>MAYBE</strong> classification.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_model_info_page() -> None:
    """Render the technical Model Information card."""
    loaded_info = get_loaded_model_info()
    lora_r = loaded_info.lora_r if loaded_info and loaded_info.lora_r is not None else 8
    lora_alpha = (
        loaded_info.lora_alpha if loaded_info and loaded_info.lora_alpha is not None else 16
    )
    target_modules_str = (
        ", ".join(loaded_info.target_modules)
        if loaded_info and loaded_info.target_modules
        else "down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj"
    )

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown(
            f"""
            <div class="sci-card">
                <h3>Model Architecture</h3>
                <ul>
                    <li><strong>Base Model:</strong> <code>{html.escape(BASE_MODEL_ID)}</code></li>
                    <li><strong>Adapter Type:</strong> LoRA (PEFT <code>CAUSAL_LM</code>)</li>
                    <li><strong>Alignment Method:</strong> GRPO (Group Relative Policy Optimization)</li>
                    <li><strong>PEFT Integration:</strong> Loaded locally via <code>PeftModel.from_pretrained</code></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="sci-card">
                <h3>Training Configuration</h3>
                <ul>
                    <li><strong>Dataset:</strong> PubMedQA (<code>pqa_labeled</code>)</li>
                    <li><strong>LoRA Rank (r):</strong> {lora_r}</li>
                    <li><strong>LoRA Alpha:</strong> {lora_alpha}</li>
                    <li><strong>LoRA Dropout:</strong> 0.05</li>
                    <li><strong>Target Modules:</strong> <code>{html.escape(target_modules_str)}</code></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col3, col4 = st.columns(2, gap="medium")
    with col3:
        st.markdown(
            """
            <div class="sci-card">
                <h3>Reward Function</h3>
                <p style="margin-bottom:0.5rem;">
                    Verifiable binary classification reward used during GRPO training:
                </p>
                <ul>
                    <li><strong>Correct answer:</strong> <code>1.0</code></li>
                    <li><strong>Incorrect answer:</strong> <code>0.0</code></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        loading_status = (
            f"Loaded ({loaded_info.dtype})" if loaded_info else "Not currently loaded in memory"
        )
        repo_url = f"https://huggingface.co/{ADAPTER_REPO_ID}"
        st.markdown(
            f"""
            <div class="sci-card">
                <h3>Runtime Information</h3>
                <ul>
                    <li><strong>Model Loading Status:</strong> {html.escape(loading_status)}</li>
                    <li><strong>Execution Device:</strong> <code>{html.escape(get_device_summary())}</code></li>
                    <li><strong>Model Repository:</strong> <a href="{repo_url}" target="_blank">{html.escape(ADAPTER_REPO_ID)}</a></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.button("Load / Verify Local Model", type="primary"):
        try:
            with st.spinner("Loading tokenizer, base model, and LoRA adapter..."):
                loaded = get_cached_model()
            st.success(
                f"Verified: {loaded.adapter_repo_id} attached to {loaded.base_model_id} "
                f"on {loaded.device} ({loaded.dtype})."
            )
        except ModelLoadError as exc:
            st.error(f"Model loading failed: {exc}")


def render_about_page() -> None:
    """Render the concise academic About page."""
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown(
            """
            <div class="sci-card">
                <h3>Project Objective &amp; Biomedical QA</h3>
                <p>
                    MedAnswer AI is a university research project focused on automated
                    biomedical question answering over PubMed abstracts. Given a study
                    context and a research question, the system classifies the answer into
                    one of three discrete outcomes: <strong>yes</strong>,
                    <strong>no</strong>, or <strong>maybe</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="sci-card">
                <h3>GRPO &amp; LoRA Fine-Tuning</h3>
                <p>
                    The model combines <strong>Qwen/Qwen2.5-0.5B-Instruct</strong> with
                    a parameter-efficient <strong>LoRA</strong> adapter trained via
                    <strong>Group Relative Policy Optimization (GRPO)</strong>, aligning
                    generations toward accurate single-label classification without a
                    separate critic model.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col3, col4 = st.columns(2, gap="medium")
    with col3:
        st.markdown(
            """
            <div class="sci-card">
                <h3>Local Inference Architecture</h3>
                <p>
                    All model weights and adapters are executed locally on CPU or CUDA
                    using deterministic decoding under <code>torch.inference_mode()</code>.
                    No external inference APIs or third-party cloud LLM services are used.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            """
            <div class="sci-card">
                <h3>Technical Stack</h3>
                <ul>
                    <li><strong>Frontend:</strong> Streamlit</li>
                    <li><strong>Deep Learning:</strong> PyTorch</li>
                    <li><strong>Model &amp; Adapters:</strong> Hugging Face Transformers &amp; PEFT</li>
                    <li><strong>Model Distribution:</strong> Hugging Face Hub</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="disclaimer-panel">
            MedAnswer AI is an academic research prototype. Its predictions are not medical
            advice and must not be used as a substitute for professional medical diagnosis or
            treatment.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Application entry point."""
    configure_page()
    init_session_state()
    active_page = render_sidebar()
    render_top_header(active_page)

    if active_page == "Home":
        render_home_page()
    elif active_page == "Research Analyzer":
        render_analyzer_page()
    elif active_page == "Model Information":
        render_model_info_page()
    elif active_page == "About":
        render_about_page()


if __name__ == "__main__":
    main()
