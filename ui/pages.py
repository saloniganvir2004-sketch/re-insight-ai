"""Page renderers for all 10 sections of the RE-Insight AI Streamlit dashboard."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from ai.explainer import explain_decompiled_function, summarize_binary_analysis
from ai.ollama_client import check_ollama_status
from analysis.cfg import build_cfg_graph_data
from analysis.ghidra_runner import find_ghidra_install, run_ghidra_analysis
from analysis.static_analyzer import analyze_binary_static
from ml.explainability import (
    DEFAULT_GLOBAL_SHAP_JSON,
    DEFAULT_SHAP_SUMMARY_PNG,
    compute_global_shap_importance,
    explain_binary_file,
    explain_prediction_from_features,
)
from ml.predict import (
    DEFAULT_BEST_MODEL_PATH,
    load_evaluation_report,
    load_model_bundle,
    predict_binary_file,
)
from reports.generator import build_json_report, generate_pdf_report
from ui.theme import render_metric_card, status_pill
from ui.visualizations import (
    plot_call_graph,
    plot_cfg_graph,
    plot_confusion_matrix,
    plot_global_shap_groups,
    plot_local_shap_contributions,
    plot_model_comparison,
    plot_roc_curves,
    plot_section_entropy,
)

SAMPLE_BINARY_PATH = Path("data/sample_programs/sample")
EMBER_SAMPLE_PATH = Path("data/ember_eval_sample.npz")


def _require_static_result() -> dict[str, Any] | None:
    res = st.session_state.get("static_result")
    if res is None:
        st.info("No binary analyzed yet. Go to **Binary Upload** to upload a file or load the sample program.")
    return res


def _run_full_pipeline_on_path(file_path: Path, run_ghidra: bool = True) -> None:
    """Execute strictly static analysis, optional Ghidra headless analysis, ML, and SHAP."""
    with st.spinner("Running static binary inspection (LIEF, hashing, strings, indicators)..."):
        static_res = analyze_binary_static(file_path)
    st.session_state["binary_path"] = str(file_path)
    st.session_state["static_result"] = static_res
    st.session_state["ai_summary"] = None
    st.session_state["function_explanations"] = {}

    if run_ghidra:
        with st.spinner("Running Ghidra 12.2 headless analysis (functions, decompilation, CFGs)..."):
            ghidra_res = run_ghidra_analysis(file_path)
        st.session_state["ghidra_result"] = ghidra_res
    else:
        st.session_state["ghidra_result"] = None

    if DEFAULT_BEST_MODEL_PATH.is_file():
        try:
            with st.spinner("Computing EMBER-2018 ML prediction and SHAP attributions..."):
                bundle = load_model_bundle(DEFAULT_BEST_MODEL_PATH)
                ml_pred = predict_binary_file(file_path, bundle=bundle)
                shap_exp = explain_binary_file(file_path, bundle=bundle, top_k=15)
            st.session_state["ml_prediction"] = ml_pred
            st.session_state["shap_explanation"] = shap_exp
        except Exception as exc:
            st.session_state["ml_prediction"] = {"error": str(exc)}
            st.session_state["shap_explanation"] = None
    else:
        st.session_state["ml_prediction"] = None
        st.session_state["shap_explanation"] = None


# ---------------------------------------------------------------------------
# 1. Project Overview
# ---------------------------------------------------------------------------
def render_project_overview() -> None:
    st.markdown(
        """
        <div class="re-hero">
            <h1>RE-Insight AI — Evidence-Grounded Software Reverse Engineering</h1>
            <p>Combining LIEF static binary analysis, Ghidra 12.2 headless decompilation &amp; CFG extraction,
            EMBER-2018 ML malware classification, SHAP explainability, and optional local Ollama summarization.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ghidra_install = find_ghidra_install()
    ollama_status = check_ollama_status(timeout=1.0)
    eval_report = load_evaluation_report()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "Static Engine",
            "LIEF + Python",
            "ELF / PE / Mach-O (Zero Execution)",
        )
    with c2:
        render_metric_card(
            "Ghidra Headless",
            f"v{ghidra_install.version}" if ghidra_install else "Unavailable",
            str(ghidra_install.home.name) if ghidra_install else "Local mode required",
        )
    with c3:
        best_auc = "Not Trained"
        best_name = "Run ml.train"
        if eval_report:
            best_name = eval_report.get("best_model", "LightGBM")
            for m in eval_report.get("models", []):
                if m["model_name"] == best_name:
                    best_auc = f"ROC-AUC {m['roc_auc']:.4f}"
        render_metric_card("ML Classifier", best_auc, best_name)
    with c4:
        render_metric_card(
            "Local AI (Ollama)",
            ollama_status["selected_model"] if ollama_status["available"] else "Offline Fallback",
            "Evidence-grounded synthesis",
        )

    st.subheader("Research Separation of Concerns")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="re-card">
                <div class="re-card-label">Track A — Binary Malware Classification</div>
                <div class="re-card-value">EMBER-2018 ML + SHAP</div>
                <div class="re-card-sub">
                    Classifies whole-binary Windows PE structural features (byte entropy histograms,
                    PE headers, section statistics, imports/exports, data directories) into Benign vs. Malicious
                    with exact per-feature SHAP attributions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="re-card">
                <div class="re-card-label">Track B — Software Function Understanding</div>
                <div class="re-card-value">Ghidra 12.2 + Evidence-Grounded AI</div>
                <div class="re-card-sub">
                    Recovers functions, addresses, decompiled C pseudocode, call graphs, and basic-block CFGs
                    via Ghidra headless execution, then generates evidence-cited behavioral explanations.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("System Architecture & Workflow")
    st.markdown(
        """
        1. **Binary Ingestion (`Binary Upload`)**: Validates file integrity and computes MD5 / SHA-1 / SHA-256 without ever executing the binary.
        2. **Static Inspection (`Static Analysis`)**: Extracts format, architecture, Shannon entropy, sections, segments, imports/exports, categorized strings, and heuristic indicators.
        3. **Headless Reverse Engineering (`Function Analysis` & `Control-Flow Graphs`)**: Invokes Ghidra 12.2 `analyzeHeadless` to recover functions, decompiled C code, and basic-block CFGs.
        4. **ML + XAI (`ML Classification`, `Model Evaluation`, `SHAP Explainability`)**: Scores binaries with the EMBER-2018 LightGBM/RF/LogReg pipeline and computes exact SHAP contributions.
        5. **Evidence-Grounded AI & Reporting (`AI Function Explanation`, `Downloadable Reports`)**: Summarizes functions/binaries with optional local Ollama (or deterministic static fallback) and exports JSON/PDF reports.
        """
    )


# ---------------------------------------------------------------------------
# 2. Binary Upload
# ---------------------------------------------------------------------------
def render_binary_upload() -> None:
    st.header("Binary Upload & Analysis Launcher")
    st.caption("Uploaded binaries are inspected strictly statically in memory/disk and are never executed.")

    ghidra_install = find_ghidra_install()
    run_ghidra = st.checkbox(
        "Run Ghidra 12.2 Headless Analysis (decompilation + CFGs)",
        value=ghidra_install is not None,
        disabled=ghidra_install is None,
        help="Requires local Ghidra installation (unavailable on Streamlit Community Cloud).",
    )
    if ghidra_install is None:
        st.warning(
            "Ghidra installation was not detected in this environment. "
            "LIEF static analysis, ML classification, SHAP explainability, and deterministic AI reporting still run normally."
        )

    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader(
            "Upload an ELF, PE (.exe/.dll), Mach-O, or raw binary file",
            type=None,
            help="Max 100 MB. Stored in a temporary session directory only.",
        )
        if uploaded is not None and st.button("Analyze Uploaded Binary", type="primary"):
            tmp_dir = Path(tempfile.mkdtemp(prefix="re_insight_upload_"))
            safe_name = Path(uploaded.name).name or "uploaded_binary.bin"
            target = tmp_dir / safe_name
            target.write_bytes(uploaded.getvalue())
            try:
                _run_full_pipeline_on_path(target, run_ghidra=run_ghidra)
                st.success(f"Analysis completed for `{safe_name}`.")
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

    with col2:
        st.markdown("#### Quick Sample Analysis")
        st.write("Test the entire pipeline immediately on the bundled Mach-O ARM64 sample program:")
        if SAMPLE_BINARY_PATH.is_file():
            if st.button("Load & Analyze `sample` Binary", width="stretch"):
                try:
                    _run_full_pipeline_on_path(SAMPLE_BINARY_PATH, run_ghidra=run_ghidra)
                    st.success("Sample binary analyzed successfully.")
                except Exception as exc:
                    st.error(f"Sample analysis failed: {exc}")

    static_res = st.session_state.get("static_result")
    if static_res:
        meta = static_res["metadata"]
        st.divider()
        st.subheader("Active Binary Summary")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Filename", meta.get("filename", "Unknown"), f"{meta.get('file_size', 0):,} bytes")
        with m2:
            render_metric_card("Format", meta.get("file_format", "Unknown"), meta.get("binary_type") or "N/A")
        with m3:
            render_metric_card("Architecture", meta.get("architecture", "Unknown"), f"{meta.get('bits') or '?'}-bit")
        with m4:
            render_metric_card("Entropy", f"{meta.get('file_entropy', 0.0)} / 8.0", f"SHA-256: {static_res['sha256'][:12]}...")


# ---------------------------------------------------------------------------
# 3. Static Analysis
# ---------------------------------------------------------------------------
def render_static_analysis() -> None:
    st.header("Static Binary Analysis (LIEF)")
    res = _require_static_result()
    if res is None:
        return

    meta = res["metadata"]
    hashes = res.get("hashes", {})
    indicators = res.get("suspicious_indicators", {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("File Format", meta.get("file_format", "Unknown"), f"LIEF parsed: {meta.get('lief_parsed')}")
    with c2:
        render_metric_card("Architecture", meta.get("architecture", "Unknown"), f"Endianness: {meta.get('endianness')}")
    with c3:
        render_metric_card("Entrypoint", str(meta.get("entrypoint") or "N/A"), f"NX={meta.get('has_nx')} | PIE={meta.get('is_pie')}")
    with c4:
        render_metric_card("Indicators", str(indicators.get("indicator_count", 0)), f"High: {indicators.get('severity_counts', {}).get('high', 0)}")

    with st.expander("Cryptographic Hashes", expanded=True):
        st.code(
            f"SHA-256: {hashes.get('sha256', res.get('sha256'))}\n"
            f"SHA-1:   {hashes.get('sha1', 'N/A')}\n"
            f"MD5:     {hashes.get('md5', 'N/A')}",
            language="text",
        )

    tab_sec, tab_imp, tab_str, tab_ind = st.tabs(
        ["Sections & Segments", "Imports & Exports", "Extracted Strings", "Suspicious Indicators"]
    )

    with tab_sec:
        sections = res.get("sections", [])
        if sections:
            st.plotly_chart(plot_section_entropy(sections), width="stretch")
            st.dataframe(pd.DataFrame(sections), width="stretch")
        else:
            st.info("No sections extracted.")

        segments = res.get("segments", [])
        if segments:
            st.subheader("Segments / Program Headers")
            st.dataframe(pd.DataFrame(segments), width="stretch")

    with tab_imp:
        imp = res.get("imports", {})
        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader(f"Imported Libraries ({imp.get('library_count', 0)})")
            st.write(imp.get("libraries", []) or ["None"])
            st.subheader(f"Imported Symbols ({imp.get('function_count', 0)})")
            st.dataframe(pd.DataFrame({"symbol": imp.get("functions", [])}), width="stretch")
        with col_r:
            exports = res.get("exports", [])
            st.subheader(f"Exported Symbols ({len(exports)})")
            if exports:
                st.dataframe(pd.DataFrame(exports), width="stretch")
            else:
                st.info("No exported symbols found.")

    with tab_str:
        strings_info = res.get("strings", {})
        st.write(f"Total printable strings extracted: **{strings_info.get('total_count', 0)}**")
        cats = strings_info.get("categorized", {})
        c_a, c_b, c_c = st.columns(3)
        c_a.metric("URLs", len(cats.get("urls", [])))
        c_b.metric("IPv4 Patterns", len(cats.get("ipv4_addresses", [])))
        c_c.metric("Suspicious Tokens", len(cats.get("suspicious_commands_or_paths", [])))
        search_q = st.text_input("Filter extracted strings", "")
        items = strings_info.get("items", [])
        if search_q:
            items = [s for s in items if search_q.lower() in s.lower()]
        st.dataframe(pd.DataFrame({"string": items[:500]}), width="stretch")

    with tab_ind:
        ind_list = indicators.get("indicators", [])
        if not ind_list:
            st.success("No suspicious heuristic static indicators triggered.")
        else:
            for item in ind_list:
                sev = str(item.get("severity", "info")).upper()
                st.markdown(f"**[{sev}] `{item.get('category')}`** — {item.get('evidence')}")


# ---------------------------------------------------------------------------
# 4. Function Analysis
# ---------------------------------------------------------------------------
def render_function_analysis() -> None:
    st.header("Function Discovery & Ghidra Decompilation")
    ghidra = st.session_state.get("ghidra_result")
    static_res = st.session_state.get("static_result")

    if ghidra is None:
        st.info("Ghidra headless analysis has not been run for the current session.")
        if static_res and static_res.get("functions", {}).get("items"):
            st.subheader("LIEF-Identified Functions (Fallback Table)")
            st.dataframe(pd.DataFrame(static_res["functions"]["items"]), width="stretch")
        return

    status = ghidra.get("status")
    if status != "success":
        st.warning(f"Ghidra status `{status}`: {ghidra.get('message')}")
        if ghidra.get("stderr"):
            with st.expander("Ghidra Diagnostic Log"):
                st.code(ghidra["stderr"])
        return

    summary = ghidra.get("summary", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Functions", str(summary.get("function_count", 0)), f"Internal: {summary.get('internal_function_count', 0)}")
    with c2:
        render_metric_card("Decompiled", str(summary.get("decompiled_function_count", 0)), f"Thunks: {summary.get('thunk_function_count', 0)}")
    with c3:
        render_metric_card("Basic Blocks", str(summary.get("total_basic_blocks", 0)), f"CFG Edges: {summary.get('total_cfg_edges', 0)}")
    with c4:
        render_metric_card("Max Complexity", str(summary.get("max_cyclomatic_complexity", 0)), f"Exec: {ghidra.get('execution_time_seconds', '?')}s")

    funcs = ghidra.get("functions", [])
    if not funcs:
        st.info("No functions recovered.")
        return

    table_rows = [
        {
            "name": f.get("name"),
            "address": f.get("address"),
            "size": f.get("size"),
            "complexity": f.get("cyclomatic_complexity"),
            "blocks": (f.get("cfg") or {}).get("node_count", 0),
            "is_thunk": f.get("is_thunk"),
            "decompile_status": f.get("decompile_status"),
            "signature": f.get("signature"),
        }
        for f in funcs
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch")

    func_names = [f"{f['name']} @ 0x{f['address']}" for f in funcs]
    selected_label = st.selectbox("Inspect Decompiled Function", func_names)
    selected_fn = funcs[func_names.index(selected_label)]

    col_code, col_meta = st.columns([2, 1])
    with col_code:
        st.subheader("Decompiled C Pseudocode")
        code = selected_fn.get("decompiled_code") or "// Decompiled code unavailable for this function."
        st.code(code, language="c")
    with col_meta:
        st.subheader("Function Evidence")
        st.write(f"**Signature:** `{selected_fn.get('signature')}`")
        st.write(f"**Address Range:** `0x{selected_fn.get('body_start')}` - `0x{selected_fn.get('body_end')}`")
        st.write(f"**Size:** {selected_fn.get('size')} bytes")
        st.write(f"**Cyclomatic Complexity:** {selected_fn.get('cyclomatic_complexity')}")
        st.write("**Called Functions:**", [c["name"] for c in selected_fn.get("called_functions", [])] or ["None"])
        st.write("**Calling Functions:**", [c["name"] for c in selected_fn.get("calling_functions", [])] or ["None"])


# ---------------------------------------------------------------------------
# 5. Control-Flow Graphs
# ---------------------------------------------------------------------------
def render_control_flow_graphs() -> None:
    st.header("Control-Flow Graphs & Program Call Graph")
    ghidra = st.session_state.get("ghidra_result")
    if ghidra is None or ghidra.get("status") != "success":
        st.info("Run Ghidra headless analysis on an ELF, PE, or Mach-O binary to explore interactive basic-block CFGs.")
        return

    funcs = ghidra.get("functions", [])
    if not funcs:
        st.info("No functions available for CFG rendering.")
        return

    tab_cfg, tab_cg = st.tabs(["Per-Function Basic-Block CFG", "Program Call Graph"])

    with tab_cfg:
        labels = [f"{f['name']} @ 0x{f['address']} ({(f.get('cfg') or {}).get('node_count', 0)} blocks)" for f in funcs]
        choice = st.selectbox("Select Function for CFG", labels)
        fn = funcs[labels.index(choice)]
        graph_data = build_cfg_graph_data(fn)

        m = graph_data["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Basic Blocks", m["node_count"])
        c2.metric("CFG Edges", m["edge_count"])
        c3.metric("Instructions", m["total_instructions"])
        c4.metric("Cyclomatic Complexity", m["cyclomatic_complexity"])

        st.plotly_chart(plot_cfg_graph(graph_data), width="stretch")
        if graph_data["nodes"]:
            with st.expander("Basic Block Table"):
                st.dataframe(pd.DataFrame(graph_data["nodes"]), width="stretch")

    with tab_cg:
        cg = ghidra.get("call_graph", {})
        st.write(f"Call Graph Nodes: **{cg.get('node_count', 0)}** | Edges: **{cg.get('edge_count', 0)}**")
        st.plotly_chart(plot_call_graph(cg), width="stretch")


# ---------------------------------------------------------------------------
# 6. ML Classification
# ---------------------------------------------------------------------------
def render_ml_classification() -> None:
    st.header("ML Malware Classification (EMBER-2018)")
    st.caption(
        "Scope: Whole-binary Windows PE malware classification. "
        "Distinct from semantic function understanding in Ghidra/AI pages."
    )

    if not DEFAULT_BEST_MODEL_PATH.is_file():
        st.error("Trained model artifact `artifacts/models/best_model.joblib` not found. Run `python -m ml.train`.")
        return

    mode = st.radio(
        "Classification Input Source",
        ["Active Uploaded / Sample Binary", "Held-Out EMBER-2018 PE Test Sample"],
        horizontal=True,
    )

    if mode == "Active Uploaded / Sample Binary":
        pred = st.session_state.get("ml_prediction")
        if pred is None:
            st.info("Upload or select a binary in **Binary Upload** first.")
            return
        if "error" in pred:
            st.error(pred["error"])
            return

        if pred.get("domain_applicability") == "out_of_domain_warning":
            st.warning(pred.get("domain_note"))

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("Predicted Class", pred["predicted_class"], pred["model_name"])
        with c2:
            render_metric_card("Malicious Probability", f"{pred['malicious_probability']:.2%}", f"Benign: {pred['benign_probability']:.2%}")
        with c3:
            render_metric_card("Confidence", f"{pred['confidence']:.2%}", "Threshold = 0.50")
        with c4:
            render_metric_card("Domain Scope", pred.get("file_format", "Unknown"), pred.get("domain_applicability", ""))

        st.progress(float(pred["malicious_probability"]), text=f"Malicious Risk Score: {pred['malicious_probability']:.4f}")
        st.info(pred.get("distinction_note", ""))

    else:
        if not EMBER_SAMPLE_PATH.is_file():
            st.warning("EMBER evaluation sample archive `data/ember_eval_sample.npz` not found.")
            return

        with np.load(EMBER_SAMPLE_PATH, allow_pickle=False) as data:
            X_s = data["X"]
            y_s = data["y"]
            sha_s = data["sha256"]
            av_s = data["avclass"]

        idx = st.slider("Select EMBER-2018 Held-Out PE Sample Index", 0, len(y_s) - 1, 0)
        bundle = load_model_bundle(DEFAULT_BEST_MODEL_PATH)
        exp = explain_prediction_from_features(X_s[idx], bundle=bundle, top_k=15)
        st.session_state["ember_sample_explanation"] = exp
        st.session_state["ember_sample_meta"] = {
            "index": idx,
            "true_label": "Malicious" if int(y_s[idx]) == 1 else "Benign",
            "sha256": str(sha_s[idx]),
            "avclass": str(av_s[idx]) or "N/A",
        }
        pred = exp["prediction"]
        true_lbl = st.session_state["ember_sample_meta"]["true_label"]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("Predicted Class", pred["predicted_class"], f"True Label: {true_lbl}")
        with c2:
            render_metric_card("Malicious Probability", f"{pred['malicious_probability']:.2%}", f"AVClass: {st.session_state['ember_sample_meta']['avclass']}")
        with c3:
            render_metric_card("Confidence", f"{pred['confidence']:.2%}", pred["model_name"])
        with c4:
            render_metric_card("SHA-256", f"{str(sha_s[idx])[:14]}...", "In-domain PE sample")
        st.progress(float(pred["malicious_probability"]), text=f"Malicious Probability: {pred['malicious_probability']:.4f}")


# ---------------------------------------------------------------------------
# 7. Model Evaluation
# ---------------------------------------------------------------------------
def render_model_evaluation() -> None:
    st.header("ML Pipeline Evaluation & Model Comparison")
    report = load_evaluation_report()
    if report is None:
        st.warning("Evaluation report not found at `artifacts/models/evaluation_report.json`. Run `python -m ml.train`.")
        return

    ds = report.get("dataset", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Dataset", "EMBER-2018", ds.get("split_mode", ""))
    with c2:
        render_metric_card("Train Samples", f"{ds.get('train_samples', 0):,}", f"Mal: {ds.get('train_malicious', 0):,} | Ben: {ds.get('train_benign', 0):,}")
    with c3:
        render_metric_card("Held-Out Test", f"{ds.get('test_samples', 0):,}", f"Mal: {ds.get('test_malicious', 0):,} | Ben: {ds.get('test_benign', 0):,}")
    with c4:
        render_metric_card("Selected Model", report.get("best_model", "Unknown"), f"{ds.get('feature_count', 2381)} features")

    models = report.get("models", [])
    summary_rows = [
        {
            "Model": m["model_name"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-Score": m["f1_score"],
            "ROC-AUC": m["roc_auc"],
            "CV ROC-AUC": (m.get("tuning") or {}).get("cv_roc_auc"),
            "Train Time (s)": (m.get("tuning") or {}).get("train_seconds"),
        }
        for m in models
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(plot_model_comparison(models), width="stretch")
    with col_b:
        st.plotly_chart(plot_roc_curves(models), width="stretch")

    selected_model = st.selectbox("Inspect Confusion Matrix & Hyperparameters", [m["model_name"] for m in models])
    m_obj = next(m for m in models if m["model_name"] == selected_model)
    col_cm, col_hp = st.columns(2)
    with col_cm:
        st.plotly_chart(plot_confusion_matrix(m_obj["confusion_matrix"], selected_model), width="stretch")
    with col_hp:
        st.subheader("Hyperparameter Tuning Details")
        st.json(m_obj.get("tuning", {}))


# ---------------------------------------------------------------------------
# 8. SHAP Explainability
# ---------------------------------------------------------------------------
def render_shap_explainability() -> None:
    st.header("SHAP Explainable AI (Global & Local Attribution)")

    tab_global, tab_local = st.tabs(["Global Feature Importance", "Individual Prediction Explanation"])

    with tab_global:
        global_summary = None
        if DEFAULT_GLOBAL_SHAP_JSON.is_file():
            global_summary = json.loads(DEFAULT_GLOBAL_SHAP_JSON.read_text(encoding="utf-8"))
        elif DEFAULT_BEST_MODEL_PATH.is_file():
            if st.button("Compute Global SHAP Importance"):
                with st.spinner("Computing global SHAP values..."):
                    global_summary = compute_global_shap_importance()

        if global_summary:
            c1, c2 = st.columns([1.2, 1])
            with c1:
                if DEFAULT_SHAP_SUMMARY_PNG.is_file():
                    st.image(str(DEFAULT_SHAP_SUMMARY_PNG), caption="SHAP Beeswarm Summary Plot (EMBER-2018)", width="stretch")
            with c2:
                st.plotly_chart(plot_global_shap_groups(global_summary["group_importance"]), width="stretch")

            st.subheader("Top Global SHAP Features")
            st.dataframe(pd.DataFrame(global_summary["top_features"]), width="stretch")
        else:
            st.info("Global SHAP summary not computed yet. Run `python -m ml.explainability`.")

    with tab_local:
        source_choice = st.radio(
            "Explain Prediction For",
            ["Active Uploaded Binary", "Last Inspected EMBER-2018 Test Sample"],
            horizontal=True,
        )
        exp = (
            st.session_state.get("shap_explanation")
            if source_choice == "Active Uploaded Binary"
            else st.session_state.get("ember_sample_explanation")
        )

        if exp is None:
            st.info("Run a binary upload or inspect an EMBER-2018 sample on the **ML Classification** page first.")
            return

        pred = exp["prediction"]
        if pred.get("domain_applicability") == "out_of_domain_warning":
            st.warning(pred.get("domain_note"))

        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", pred["predicted_class"])
        c2.metric("Malicious Probability", f"{pred['malicious_probability']:.4f}")
        c3.metric("SHAP Reconstructed Prob", f"{exp['reconstructed_probability']:.4f}")

        st.plotly_chart(plot_local_shap_contributions(exp["top_contributions"]), width="stretch")
        st.subheader("Explainable Prediction Report")
        st.code(exp["explainable_report_text"], language="text")


# ---------------------------------------------------------------------------
# 9. AI Function Explanation
# ---------------------------------------------------------------------------
def render_ai_explanation() -> None:
    st.header("Evidence-Grounded AI Reverse-Engineering Assistant")
    ollama_status = check_ollama_status(timeout=1.5)

    if ollama_status["available"]:
        st.markdown(
            status_pill(f"Ollama Connected: {ollama_status['selected_model']}", "ok"),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            status_pill("Ollama Offline — Deterministic Evidence Fallback Active", "warn"),
            unsafe_allow_html=True,
        )

    use_ollama = st.checkbox(
        "Use Local Ollama LLM when available",
        value=ollama_status["available"],
        disabled=not ollama_status["available"],
    )
    selected_model = None
    if ollama_status["available"] and ollama_status["models"]:
        selected_model = st.selectbox("Local Ollama Model", ollama_status["models"])

    tab_fn, tab_bin = st.tabs(["Decompiled Function Explanation", "Holistic Binary Summary"])

    with tab_fn:
        ghidra = st.session_state.get("ghidra_result")
        if ghidra is None or ghidra.get("status") != "success" or not ghidra.get("functions"):
            st.info("Run Ghidra analysis on a binary first to select a decompiled function for AI explanation.")
        else:
            funcs = ghidra["functions"]
            fn_labels = [f"{f['name']} @ 0x{f['address']}" for f in funcs]
            choice = st.selectbox("Select Function to Explain", fn_labels, key="ai_fn_select")
            fn = funcs[fn_labels.index(choice)]

            if st.button("Generate Evidence-Grounded Function Explanation", type="primary"):
                with st.spinner("Synthesizing explanation strictly from Ghidra CFG & decompiled evidence..."):
                    ai_res = explain_decompiled_function(
                        fn,
                        binary_context=st.session_state.get("static_result"),
                        use_ollama=use_ollama,
                        model=selected_model,
                    )
                st.session_state.setdefault("function_explanations", {})[fn["address"]] = ai_res

            cached = st.session_state.get("function_explanations", {}).get(fn["address"])
            if cached:
                st.caption(f"Source: `{cached['source']}` | Model: `{cached['model_used'] or 'Deterministic Fallback'}`")
                exp = cached["explanation"]
                st.subheader("Purpose Summary")
                st.write(exp.get("purpose_summary"))
                st.subheader("Behavior Description")
                st.write(exp.get("behavior_description"))
                st.subheader("Key Operations")
                for op in exp.get("key_operations", []):
                    st.write(f"- {op}")
                with st.expander("Observed Binary Evidence (Never Replaced by LLM)", expanded=True):
                    st.json(cached["evidence"])

    with tab_bin:
        static_res = _require_static_result()
        if static_res:
            if st.button("Generate Holistic Binary Analysis Summary"):
                with st.spinner("Generating evidence-grounded binary summary..."):
                    sum_res = summarize_binary_analysis(
                        static_result=static_res,
                        ghidra_result=st.session_state.get("ghidra_result"),
                        ml_prediction=st.session_state.get("ml_prediction"),
                        shap_explanation=st.session_state.get("shap_explanation"),
                        use_ollama=use_ollama,
                        model=selected_model,
                    )
                st.session_state["ai_summary"] = sum_res

            if st.session_state.get("ai_summary"):
                s = st.session_state["ai_summary"]
                st.caption(f"Source: `{s['source']}` | Model: `{s['model_used'] or 'Deterministic Fallback'}`")
                st.markdown(s["summary_text"])
                with st.expander("Grounded Evidence Payload"):
                    st.json(s["evidence"])


# ---------------------------------------------------------------------------
# 10. Downloadable Reports
# ---------------------------------------------------------------------------
def render_downloadable_reports() -> None:
    st.header("Downloadable Research Reports (JSON & PDF)")
    static_res = _require_static_result()
    if static_res is None:
        return

    report_dict = build_json_report(
        static_result=static_res,
        ghidra_result=st.session_state.get("ghidra_result"),
        ml_prediction=st.session_state.get("ml_prediction"),
        shap_explanation=st.session_state.get("shap_explanation"),
        ai_summary=st.session_state.get("ai_summary"),
    )

    filename_stem = Path(static_res["metadata"].get("filename", "binary")).stem
    json_bytes = json.dumps(report_dict, indent=2).encode("utf-8")

    with st.spinner("Preparing PDF report..."):
        pdf_bytes = generate_pdf_report(report_dict)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            label="Download Full Analysis Report (JSON)",
            data=json_bytes,
            file_name=f"{filename_stem}_re_insight_report.json",
            mime="application/json",
            type="primary",
            width="stretch",
        )
    with c2:
        st.download_button(
            label="Download Executive Report (PDF)",
            data=pdf_bytes,
            file_name=f"{filename_stem}_re_insight_report.pdf",
            mime="application/pdf",
            width="stretch",
        )

    with st.expander("Preview JSON Report Structure"):
        st.json(
            {
                "report_metadata": report_dict["report_metadata"],
                "sha256": static_res.get("sha256"),
                "ml_classification": report_dict.get("ml_classification"),
                "ghidra_summary": (report_dict.get("ghidra_analysis") or {}).get("summary"),
            }
        )
