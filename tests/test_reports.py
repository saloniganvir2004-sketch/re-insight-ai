import json

from analysis.static_analyzer import analyze_binary_static
from reports.generator import build_json_report, export_json_report, generate_pdf_report


def test_build_and_export_json_and_pdf_report(tmp_path):
    static_res = analyze_binary_static("data/sample_programs/sample")
    report = build_json_report(
        static_result=static_res,
        ghidra_result=None,
        ml_prediction={
            "model_name": "LightGBM (Gradient Boosting)",
            "predicted_class": "Benign",
            "malicious_probability": 0.12,
            "domain_applicability": "out_of_domain_warning",
            "domain_note": "Non-PE sample",
            "feature_vector": [0.0, 1.0],
        },
        shap_explanation={
            "top_contributions": [
                {
                    "feature_name": "strings_entropy",
                    "feature_group": "String Statistics",
                    "feature_value": 4.2,
                    "shap_value": -0.35,
                }
            ]
        },
        ai_summary={
            "source": "deterministic_evidence_fallback",
            "model_used": None,
            "summary_text": "Static summary grounded in observed Mach-O metadata.",
        },
    )
    assert "feature_vector" not in report["ml_classification"]

    json_path = tmp_path / "report.json"
    export_json_report(report, json_path)
    assert json_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["static_analysis"]["metadata"]["filename"] == "sample"

    pdf_path = tmp_path / "report.pdf"
    pdf_bytes = generate_pdf_report(report, output_path=pdf_path)
    assert pdf_bytes.startswith(b"%PDF-")
    assert pdf_path.is_file()
    assert pdf_path.stat().st_size > 1000
