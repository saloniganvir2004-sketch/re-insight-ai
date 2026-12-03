from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from ml.predict import DEFAULT_BEST_MODEL_PATH

client = TestClient(app)
SAMPLE_PATH = Path("data/sample_programs/sample")


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "ghidra_available" in data
    assert "ml_model_ready" in data
    assert "ollama_available" in data


def test_metadata_endpoint_and_empty_rejection():
    with SAMPLE_PATH.open("rb") as f:
        resp = client.post("/metadata", files={"file": ("sample", f, "application/octet-stream")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["filename"] == "sample"
    assert len(data["hashes"]["sha256"]) == 64
    assert data["metadata"]["architecture"] == "ARM64"

    empty_resp = client.post("/metadata", files={"file": ("empty.bin", b"", "application/octet-stream")})
    assert empty_resp.status_code == 400


def test_analyze_endpoint():
    with SAMPLE_PATH.open("rb") as f:
        resp = client.post(
            "/analyze?include_ghidra=false&include_ml=true&include_ai_summary=true&use_ollama=false",
            files={"file": ("sample", f, "application/octet-stream")},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert data["static_analysis"]["metadata"]["file_format"] == "Mach-O / Universal Binary"
    assert data["ai_summary"]["source"] == "deterministic_evidence_fallback"
    if DEFAULT_BEST_MODEL_PATH.is_file():
        assert data["ml_classification"]["predicted_class"] in {"Benign", "Malicious"}


def test_functions_endpoint():
    with SAMPLE_PATH.open("rb") as f:
        resp = client.post(
            "/functions?use_ghidra=false",
            files={"file": ("sample", f, "application/octet-stream")},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ghidra_status"] == "skipped"
    assert data["lief_functions"]["total_count"] >= 2


def test_predict_and_explain_endpoints(monkeypatch):
    if not DEFAULT_BEST_MODEL_PATH.is_file():
        return

    with SAMPLE_PATH.open("rb") as f:
        pred_resp = client.post("/predict", files={"file": ("sample", f, "application/octet-stream")})
    assert pred_resp.status_code == 200
    pred = pred_resp.json()
    assert pred["predicted_class"] in {"Benign", "Malicious"}
    assert pred["domain_applicability"] == "out_of_domain_warning"

    with SAMPLE_PATH.open("rb") as f:
        exp_resp = client.post("/explain?top_k=10", files={"file": ("sample", f, "application/octet-stream")})
    assert exp_resp.status_code == 200
    exp = exp_resp.json()
    assert len(exp["top_contributions"]) == 10

    bad_k = client.post("/explain?top_k=500", files={"file": ("sample", b"MZ" + b"\x00" * 50)})
    assert bad_k.status_code == 422

    # Missing model returns 503 cleanly
    monkeypatch.setattr("api.main.DEFAULT_BEST_MODEL_PATH", Path("/tmp/nonexistent_model_123.joblib"))
    missing_resp = client.post("/predict", files={"file": ("sample", b"MZ" + b"\x00" * 50)})
    assert missing_resp.status_code == 503


def test_report_generation_json_and_pdf():
    with SAMPLE_PATH.open("rb") as f:
        json_resp = client.post(
            "/report?format=json&include_ghidra=false&use_ollama=false",
            files={"file": ("sample", f, "application/octet-stream")},
        )
    assert json_resp.status_code == 200
    payload = json_resp.json()
    assert payload["report_metadata"]["platform"] == "RE-Insight AI"
    assert "static_analysis" in payload

    with SAMPLE_PATH.open("rb") as f:
        pdf_resp = client.post(
            "/report?format=pdf&include_ghidra=false&use_ollama=false",
            files={"file": ("sample", f, "application/octet-stream")},
        )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")
