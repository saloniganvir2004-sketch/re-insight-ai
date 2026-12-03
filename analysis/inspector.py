"""High-level binary inspection orchestrator combining static analysis and optional Ghidra."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from analysis.file_validator import validate_file
from analysis.ghidra_runner import run_ghidra_analysis
from analysis.hashing import calculate_sha256
from analysis.metadata import get_file_metadata
from analysis.static_analyzer import analyze_binary_static
from analysis.strings import extract_strings


def inspect_file(file_path: str) -> dict[str, Any]:
    """Preserve original lightweight inspection API for CLI and existing callers."""
    path = validate_file(file_path)

    return {
        "metadata": get_file_metadata(path),
        "sha256": calculate_sha256(path),
        "strings": extract_strings(path),
    }


def inspect_binary_full(
    file_path: str | Path,
    include_ghidra: bool = True,
    ghidra_dir: str | Path | None = None,
    ghidra_output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run full static analysis and optional headless Ghidra analysis on a binary."""
    static_result = analyze_binary_static(file_path)
    ghidra_result = (
        run_ghidra_analysis(
            file_path,
            output_json_path=ghidra_output_json,
            ghidra_dir=ghidra_dir,
        )
        if include_ghidra
        else None
    )

    return {
        "static_analysis": static_result,
        "ghidra_analysis": ghidra_result,
    }
