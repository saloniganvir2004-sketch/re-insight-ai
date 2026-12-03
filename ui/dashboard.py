"""Main Streamlit entrypoint for RE-Insight AI."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai.ollama_client import check_ollama_status
from analysis.ghidra_runner import find_ghidra_install
from ml.predict import DEFAULT_BEST_MODEL_PATH
from ui.pages import (
    render_ai_explanation,
    render_binary_upload,
    render_control_flow_graphs,
    render_downloadable_reports,
    render_function_analysis,
    render_ml_classification,
    render_model_evaluation,
    render_project_overview,
    render_shap_explainability,
    render_static_analysis,
)
from ui.theme import inject_dark_research_css

PAGES = {
    "1. Project Overview": render_project_overview,
    "2. Binary Upload": render_binary_upload,
    "3. Static Analysis": render_static_analysis,
    "4. Function Analysis": render_function_analysis,
    "5. Control-Flow Graphs": render_control_flow_graphs,
    "6. ML Classification": render_ml_classification,
    "7. Model Evaluation": render_model_evaluation,
    "8. SHAP Explainability": render_shap_explainability,
    "9. AI Function Explanation": render_ai_explanation,
    "10. Downloadable Reports": render_downloadable_reports,
}


def run_dashboard() -> None:
    st.set_page_config(
        page_title="RE-Insight AI | Reverse Engineering & XAI",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dark_research_css()

    with st.sidebar:
        st.title("RE-Insight AI")
        st.caption("Evidence-Grounded Reverse Engineering")
        selected_page = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")

        st.divider()
        st.markdown("**Runtime Capabilities**")
        ghidra = find_ghidra_install()
        ollama = check_ollama_status(timeout=0.8)
        st.write(f"- Ghidra 12.2: {'Ready' if ghidra else 'Not Detected'}")
        st.write(f"- EMBER ML Model: {'Ready' if DEFAULT_BEST_MODEL_PATH.is_file() else 'Missing'}")
        st.write(f"- Ollama Local AI: {ollama['selected_model'] if ollama['available'] else 'Fallback Mode'}")

        if st.session_state.get("static_result"):
            meta = st.session_state["static_result"]["metadata"]
            st.divider()
            st.markdown("**Active Binary**")
            st.caption(f"{meta.get('filename')} ({meta.get('file_format')})")

    PAGES[selected_page]()


if __name__ == "__main__":
    run_dashboard()
