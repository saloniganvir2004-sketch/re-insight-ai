"""FastAPI application exposing static analysis, Ghidra, ML, SHAP, and report endpoints."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response

from ai.explainer import summarize_binary_analysis
from ai.ollama_client import check_ollama_status
from analysis.ghidra_runner import find_ghidra_install, run_ghidra_analysis
from analysis.hashing import calculate_hashes
from analysis.metadata import get_file_metadata
from analysis.static_analyzer import analyze_binary_static
from api.schemas import HealthResponse, MetadataResponse, PredictionResponse
from ml.explainability import explain_binary_file
from ml.predict import DEFAULT_BEST_MODEL_PATH, load_model_bundle, predict_binary_file
from reports.generator import build_json_report, generate_pdf_report

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB limit

app = FastAPI(
    title="RE-Insight AI API",
    description=(
        "Evidence-grounded software reverse engineering API combining LIEF static analysis, "
        "Ghidra 12.2 headless decompilation/CFGs, EMBER-2018 ML malware classification, "
        "SHAP explainability, and optional local Ollama synthesis."
    ),
    version="1.0.0",
)


async def _stage_uploaded_binary(upload: UploadFile) -> tuple[Path, Path]:
    """Validate and stage an uploaded file into an isolated temporary directory without executing it."""
    if not upload.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must include a filename.")

    content = await upload.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_BYTES} bytes.",
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="re_insight_api_"))
    safe_name = Path(upload.filename).name or "binary.bin"
    staged_path = tmp_dir / safe_name
    staged_path.write_bytes(content)
    return tmp_dir, staged_path


def _ensure_model_available() -> dict[str, Any]:
    if not DEFAULT_BEST_MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Trained ML model artifact not found. Run `python -m ml.train` first.",
        )
    return load_model_bundle(DEFAULT_BEST_MODEL_PATH)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health and availability of Ghidra, ML model, and local Ollama."""
    ghidra = find_ghidra_install()
    ollama = check_ollama_status(timeout=0.8)
    return HealthResponse(
        status="ok",
        ghidra_available=ghidra is not None,
        ghidra_version=ghidra.version if ghidra else None,
        ml_model_ready=DEFAULT_BEST_MODEL_PATH.is_file(),
        ollama_available=ollama["available"],
        ollama_model=ollama.get("selected_model"),
    )


@app.post("/metadata", response_model=MetadataResponse, tags=["Static Analysis"])
async def extract_metadata_endpoint(file: UploadFile = File(...)) -> MetadataResponse:
    """Extract binary format, architecture, entropy, and cryptographic hashes."""
    tmp_dir, staged = await _stage_uploaded_binary(file)
    try:
        metadata = get_file_metadata(staged)
        hashes = calculate_hashes(staged)
        return MetadataResponse(
            filename=metadata["filename"],
            hashes=hashes,
            metadata=metadata,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/analyze", tags=["Static Analysis"])
async def analyze_binary_endpoint(
    file: UploadFile = File(...),
    include_ghidra: bool = Query(False, description="Run Ghidra headless decompilation & CFG extraction"),
    include_ml: bool = Query(True, description="Run EMBER-2018 ML malware classification if model is available"),
    include_ai_summary: bool = Query(False, description="Generate evidence-grounded summary"),
    use_ollama: bool = Query(False, description="Use local Ollama if available for summary"),
) -> JSONResponse:
    """Run static analysis and optional Ghidra, ML, and AI summary on an uploaded binary."""
    tmp_dir, staged = await _stage_uploaded_binary(file)
    try:
        static_res = analyze_binary_static(staged)
        ghidra_res = run_ghidra_analysis(staged) if include_ghidra else None

        ml_pred = None
        if include_ml and DEFAULT_BEST_MODEL_PATH.is_file():
            bundle = load_model_bundle(DEFAULT_BEST_MODEL_PATH)
            raw_pred = predict_binary_file(staged, bundle=bundle)
            ml_pred = {k: v for k, v in raw_pred.items() if k != "feature_vector"}

        ai_sum = None
        if include_ai_summary:
            ai_sum = summarize_binary_analysis(
                static_result=static_res,
                ghidra_result=ghidra_res,
                ml_prediction=ml_pred,
                use_ollama=use_ollama,
            )

        return JSONResponse(
            content={
                "status": "success",
                "static_analysis": static_res,
                "ghidra_analysis": ghidra_res,
                "ml_classification": ml_pred,
                "ai_summary": ai_sum,
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/functions", tags=["Reverse Engineering"])
async def extract_functions_endpoint(
    file: UploadFile = File(...),
    use_ghidra: bool = Query(True, description="Use Ghidra 12.2 headless analyzer when available"),
) -> JSONResponse:
    """Extract functions, addresses, sizes, decompiled code, and CFGs from an uploaded binary."""
    tmp_dir, staged = await _stage_uploaded_binary(file)
    try:
        static_res = analyze_binary_static(staged)
        ghidra_res = run_ghidra_analysis(staged) if use_ghidra else None
        return JSONResponse(
            content={
                "filename": static_res["metadata"]["filename"],
                "sha256": static_res["sha256"],
                "lief_functions": static_res["functions"],
                "ghidra_status": ghidra_res["status"] if ghidra_res else "skipped",
                "ghidra_available": ghidra_res["ghidra_available"] if ghidra_res else False,
                "ghidra_summary": ghidra_res["summary"] if ghidra_res else None,
                "ghidra_functions": ghidra_res["functions"] if ghidra_res else [],
                "call_graph": ghidra_res["call_graph"] if ghidra_res else None,
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/predict", response_model=PredictionResponse, tags=["Machine Learning"])
async def predict_malware_endpoint(file: UploadFile = File(...)) -> PredictionResponse:
    """Classify an uploaded binary using the trained EMBER-2018 malware classifier."""
    bundle = _ensure_model_available()
    tmp_dir, staged = await _stage_uploaded_binary(file)
    try:
        pred = predict_binary_file(staged, bundle=bundle)
        pred_clean = {k: v for k, v in pred.items() if k != "feature_vector"}
        return PredictionResponse(**pred_clean)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/explain", tags=["Explainable AI"])
async def explain_prediction_endpoint(
    file: UploadFile = File(...),
    top_k: int = Query(15, ge=1, le=50, description="Number of top SHAP contributors to return"),
) -> JSONResponse:
    """Compute EMBER-2018 prediction and exact local SHAP feature contributions."""
    bundle = _ensure_model_available()
    tmp_dir, staged = await _stage_uploaded_binary(file)
    try:
        explanation = explain_binary_file(staged, bundle=bundle, top_k=top_k)
        return JSONResponse(content=explanation)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/report", tags=["Reporting"])
async def generate_report_endpoint(
    file: UploadFile = File(...),
    format: Literal["json", "pdf"] = Query("json", description="Report output format"),
    include_ghidra: bool = Query(False, description="Include Ghidra headless analysis"),
    use_ollama: bool = Query(False, description="Use local Ollama if available"),
) -> Response:
    """Generate a downloadable JSON or PDF reverse-engineering report for an uploaded binary."""
    tmp_dir, staged = await _stage_uploaded_binary(file)
    try:
        static_res = analyze_binary_static(staged)
        ghidra_res = run_ghidra_analysis(staged) if include_ghidra else None

        ml_pred = None
        shap_exp = None
        if DEFAULT_BEST_MODEL_PATH.is_file():
            bundle = load_model_bundle(DEFAULT_BEST_MODEL_PATH)
            shap_exp = explain_binary_file(staged, bundle=bundle, top_k=15)
            ml_pred = shap_exp["prediction"]

        ai_sum = summarize_binary_analysis(
            static_result=static_res,
            ghidra_result=ghidra_res,
            ml_prediction=ml_pred,
            shap_explanation=shap_exp,
            use_ollama=use_ollama,
        )

        report_dict = build_json_report(
            static_result=static_res,
            ghidra_result=ghidra_res,
            ml_prediction=ml_pred,
            shap_explanation=shap_exp,
            ai_summary=ai_sum,
        )

        stem = Path(static_res["metadata"].get("filename", "binary")).stem
        if format == "pdf":
            pdf_bytes = generate_pdf_report(report_dict)
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="{stem}_re_insight_report.pdf"'},
            )
        return JSONResponse(content=report_dict)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
