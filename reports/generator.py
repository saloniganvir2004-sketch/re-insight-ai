"""Structured JSON and PDF report generator for RE-Insight AI."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_json_report(
    *,
    static_result: dict[str, Any],
    ghidra_result: dict[str, Any] | None = None,
    ml_prediction: dict[str, Any] | None = None,
    shap_explanation: dict[str, Any] | None = None,
    ai_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a structured, evidence-grounded reverse-engineering report dictionary."""
    clean_ml = None
    if ml_prediction:
        clean_ml = {k: v for k, v in ml_prediction.items() if k != "feature_vector"}

    return {
        "report_metadata": {
            "platform": "RE-Insight AI",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "methodology_note": (
                "Static binary inspection, Ghidra headless decompilation/CFG analysis, "
                "EMBER-2018 ML malware classification, SHAP feature attribution, and "
                "evidence-grounded AI summarization. Uploaded binaries are never executed."
            ),
        },
        "static_analysis": static_result,
        "ghidra_analysis": ghidra_result,
        "ml_classification": clean_ml,
        "shap_explainability": shap_explanation,
        "ai_summary": ai_summary,
    }


def export_json_report(report_data: dict[str, Any], output_path: str | Path) -> Path:
    """Write report dictionary as formatted JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    return out


def _escape_xml(text: Any) -> str:
    s = str(text if text is not None else "")
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def generate_pdf_report(
    report_data: dict[str, Any],
    output_path: str | Path | None = None,
) -> bytes:
    """Render an analytical PDF report using ReportLab and return the raw PDF bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="RE-Insight AI Reverse Engineering Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1f2937"),
    )
    mono_style = ParagraphStyle(
        "MonoCustom",
        parent=styles["Code"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#111827"),
    )

    story: list[Any] = []
    meta_block = report_data.get("report_metadata", {})
    static = report_data.get("static_analysis", {})
    file_meta = static.get("metadata", {})
    hashes = static.get("hashes", {})

    story.append(Paragraph("RE-Insight AI — Reverse Engineering &amp; Malware Analysis Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {_escape_xml(meta_block.get('generated_at_utc', ''))} | "
            "Static-Only Analysis (Binaries Never Executed)",
            body_style,
        )
    )
    story.append(Spacer(1, 10))

    # 1. File Metadata & Hashes
    story.append(Paragraph("1. Binary Metadata &amp; Cryptographic Hashes", h2_style))
    meta_rows = [
        ["Filename", _escape_xml(file_meta.get("filename", "Unknown"))],
        ["Format", _escape_xml(file_meta.get("file_format", "Unknown"))],
        ["Architecture", f"{_escape_xml(file_meta.get('architecture', 'Unknown'))} ({_escape_xml(file_meta.get('bits', '?'))}-bit, {_escape_xml(file_meta.get('endianness', '?'))})"],
        ["File Size", f"{file_meta.get('file_size', 0)} bytes"],
        ["Entrypoint", _escape_xml(file_meta.get("entrypoint", "N/A"))],
        ["File Entropy", f"{file_meta.get('file_entropy', 0.0)} bits/byte"],
        ["NX / PIE", f"NX={file_meta.get('has_nx')} | PIE={file_meta.get('is_pie')}"],
        ["SHA-256", _escape_xml(hashes.get("sha256", static.get("sha256", "N/A")))],
        ["MD5", _escape_xml(hashes.get("md5", "N/A"))],
    ]
    t = Table(meta_rows, colWidths=[1.6 * inch, 5.4 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t)

    # 2. Static Indicators
    story.append(Paragraph("2. Static Structure &amp; Suspicious Heuristic Indicators", h2_style))
    indicators = static.get("suspicious_indicators", {})
    story.append(
        Paragraph(
            f"Sections: {len(static.get('sections', []))} | "
            f"Segments: {len(static.get('segments', []))} | "
            f"Imported Libraries: {static.get('imports', {}).get('library_count', 0)} | "
            f"Imported Symbols: {static.get('imports', {}).get('function_count', 0)} | "
            f"Exports: {len(static.get('exports', []))} | "
            f"Heuristic Indicators: {indicators.get('indicator_count', 0)}",
            body_style,
        )
    )
    for item in indicators.get("indicators", [])[:12]:
        story.append(
            Paragraph(
                f"• <b>[{_escape_xml(str(item.get('severity', 'info')).upper())}]</b> "
                f"{_escape_xml(item.get('category', ''))}: {_escape_xml(item.get('evidence', ''))}",
                body_style,
            )
        )

    # 3. ML Malware Classification & SHAP
    ml_pred = report_data.get("ml_classification")
    if ml_pred:
        story.append(Paragraph("3. EMBER-2018 ML Malware Classification &amp; SHAP Attribution", h2_style))
        story.append(
            Paragraph(
                f"<b>Model:</b> {_escape_xml(ml_pred.get('model_name'))} | "
                f"<b>Prediction:</b> {_escape_xml(ml_pred.get('predicted_class'))} | "
                f"<b>Malicious Probability:</b> {ml_pred.get('malicious_probability', 0.0):.4f} | "
                f"<b>Domain Applicability:</b> {_escape_xml(ml_pred.get('domain_applicability', 'N/A'))}",
                body_style,
            )
        )
        if ml_pred.get("domain_note"):
            story.append(Paragraph(f"<i>Note: {_escape_xml(ml_pred['domain_note'])}</i>", body_style))

    shap_exp = report_data.get("shap_explainability")
    if shap_exp and shap_exp.get("top_contributions"):
        story.append(Spacer(1, 6))
        shap_rows = [["Feature Name", "Group", "Value", "SHAP Contribution", "Impact"]]
        for contrib in shap_exp["top_contributions"][:10]:
            shap_rows.append(
                [
                    _escape_xml(contrib.get("feature_name")),
                    _escape_xml(contrib.get("feature_group")),
                    f"{contrib.get('feature_value', 0):.4g}",
                    f"{contrib.get('shap_value', 0):+.4f}",
                    "Risk +" if contrib.get("shap_value", 0) > 0 else "Benign -",
                ]
            )
        st = Table(shap_rows, colWidths=[2.1 * inch, 1.7 * inch, 0.9 * inch, 1.3 * inch, 1.0 * inch])
        st.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(st)

    # 4. Ghidra Analysis
    ghidra = report_data.get("ghidra_analysis")
    if ghidra:
        story.append(Paragraph("4. Ghidra Headless Decompilation &amp; CFG Summary", h2_style))
        gs = ghidra.get("summary", {})
        story.append(
            Paragraph(
                f"Status: {_escape_xml(ghidra.get('status'))} | "
                f"Functions: {gs.get('function_count', 0)} | "
                f"Decompiled: {gs.get('decompiled_function_count', 0)} | "
                f"Basic Blocks: {gs.get('total_basic_blocks', 0)} | "
                f"CFG Edges: {gs.get('total_cfg_edges', 0)} | "
                f"Max Cyclomatic Complexity: {gs.get('max_cyclomatic_complexity', 0)}",
                body_style,
            )
        )
        funcs = ghidra.get("functions", [])[:15]
        if funcs:
            fn_rows = [["Function", "Address", "Size (B)", "Blocks", "Complexity", "Decompile"]]
            for fn in funcs:
                cfg = fn.get("cfg", {}) or {}
                fn_rows.append(
                    [
                        _escape_xml(fn.get("name", "")[:28]),
                        _escape_xml(fn.get("address", "")),
                        str(fn.get("size", 0)),
                        str(cfg.get("node_count", 0)),
                        str(fn.get("cyclomatic_complexity", 0)),
                        _escape_xml(fn.get("decompile_status", "")),
                    ]
                )
            ft = Table(fn_rows, colWidths=[2.0 * inch, 1.1 * inch, 0.8 * inch, 0.7 * inch, 0.9 * inch, 1.5 * inch])
            ft.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("PADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(Spacer(1, 4))
            story.append(ft)

    # 5. Evidence-Grounded AI Summary
    ai_sum = report_data.get("ai_summary")
    if ai_sum and ai_sum.get("summary_text"):
        story.append(Paragraph("5. Evidence-Grounded AI Synthesis", h2_style))
        story.append(
            Paragraph(
                f"Source: {_escape_xml(ai_sum.get('source'))} "
                f"(Model: {_escape_xml(ai_sum.get('model_used') or 'Deterministic Static Engine')})",
                mono_style,
            )
        )
        story.append(Spacer(1, 4))
        story.append(Paragraph(_escape_xml(ai_sum.get("summary_text", "")).replace("\n", "<br/>"), body_style))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(pdf_bytes)

    return pdf_bytes
