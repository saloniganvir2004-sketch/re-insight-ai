import json
from pathlib import Path

import pytest

from ai.explainer import explain_decompiled_function, summarize_binary_analysis
from ai.ollama_client import check_ollama_status
from analysis.static_analyzer import analyze_binary_static


def _sample_function() -> dict:
    return {
        "name": "entry",
        "address": "100000460",
        "size": 168,
        "signature": "undefined entry()",
        "parameter_count": 0,
        "is_thunk": False,
        "is_external": False,
        "decompile_status": "success",
        "cyclomatic_complexity": 4,
        "called_functions": [
            {"name": "_printf", "address": "100000514"},
            {"name": "_strlen", "address": "100000520"},
        ],
        "calling_functions": [],
        "decompiled_code": (
            'undefined8 entry(void) {\n'
            '  char local_30[24];\n'
            '  builtin_strncpy(local_30, "Reverse Engineering", 20);\n'
            '  _printf("%s\\n", local_30);\n'
            '  if (_strlen(local_30) > 10) {\n'
            '    _printf("Long message\\n");\n'
            '  }\n'
            '  return 0;\n'
            '}\n'
        ),
        "cfg": {"node_count": 7, "edge_count": 7},
    }


def test_function_explanation_works_without_ollama(monkeypatch):
    monkeypatch.setattr(
        "ai.ollama_client.requests.get",
        lambda *args, **kwargs: (_ for _ in ()).throw(ConnectionError("Ollama down")),
    )
    res = explain_decompiled_function(_sample_function(), use_ollama=True)

    assert res["llm_used"] is False
    assert res["source"] == "deterministic_evidence_fallback"
    assert res["evidence"]["function_name"] == "entry"
    assert "Reverse Engineering" in res["evidence"]["decompiled_string_literals"]
    assert len(res["explanation"]["evidence_citations"]) >= 3
    assert "entry" in res["explanation"]["purpose_summary"]


def test_binary_summary_works_without_ollama(monkeypatch):
    monkeypatch.setattr(
        "ai.ollama_client.requests.get",
        lambda *args, **kwargs: (_ for _ in ()).throw(ConnectionError("Ollama down")),
    )
    static_res = analyze_binary_static("data/sample_programs/sample")
    summary = summarize_binary_analysis(static_res, use_ollama=True)

    assert summary["llm_used"] is False
    assert summary["source"] == "deterministic_evidence_fallback"
    assert summary["evidence"]["filename"] == "sample"
    assert "sample" in summary["summary_text"]


def test_live_ollama_if_running():
    status = check_ollama_status(timeout=1.5)
    if not status["available"] or not status["selected_model"]:
        pytest.skip("Local Ollama daemon not reachable in this environment")

    res = explain_decompiled_function(
        _sample_function(),
        use_ollama=True,
        model=status["selected_model"],
    )
    assert res["llm_used"] is True
    assert res["source"] == "ollama_evidence_grounded"
    assert res["model_used"] == status["selected_model"]
    assert len(res["explanation"]["purpose_summary"]) > 10
