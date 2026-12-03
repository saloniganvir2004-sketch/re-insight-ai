"""Pydantic response schemas for RE-Insight AI FastAPI endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., description="Service health status")
    platform: str = "RE-Insight AI"
    ghidra_available: bool
    ghidra_version: str | None = None
    ml_model_ready: bool
    ollama_available: bool
    ollama_model: str | None = None


class MetadataResponse(BaseModel):
    filename: str
    hashes: dict[str, str]
    metadata: dict[str, Any]


class PredictionResponse(BaseModel):
    predicted_label: int
    predicted_class: str
    malicious_probability: float
    benign_probability: float
    confidence: float
    model_name: str
    classification_scope: str
    distinction_note: str
    file_format: str
    is_pe: bool
    domain_applicability: str
    domain_note: str
