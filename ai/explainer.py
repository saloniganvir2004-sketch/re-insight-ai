"""Evidence-grounded function and binary analysis explanations with optional Ollama."""

from __future__ import annotations

import json
import re
from typing import Any

from ai.ollama_client import generate_ollama_completion

_SYSTEM_PROMPT = (
    "You are a senior reverse-engineering researcher. Produce concise, technically accurate "
    "explanations strictly grounded in the provided binary-analysis evidence. "
    "NEVER invent functions, APIs, addresses, strings, or vulnerabilities not present in the evidence. "
    "Clearly separate observed facts from inferred intent. Respond in valid JSON with keys: "
    "\"purpose_summary\", \"behavior_description\", \"key_operations\", \"evidence_citations\"."
)


def _extract_json_block(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return None
    return None


def _build_function_evidence(function_entry: dict[str, Any]) -> dict[str, Any]:
    cfg = function_entry.get("cfg", {}) or {}
    called = [
        f"{c.get('name', '')} ({c.get('address', '')})"
        for c in function_entry.get("called_functions", [])
    ]
    callers = [
        f"{c.get('name', '')} ({c.get('address', '')})"
        for c in function_entry.get("calling_functions", [])
    ]
    decompiled = (function_entry.get("decompiled_code") or "").strip()
    string_literals = re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', decompiled)

    return {
        "function_name": function_entry.get("name", "unknown"),
        "address": function_entry.get("address", "unknown"),
        "size_bytes": int(function_entry.get("size", 0) or 0),
        "signature": function_entry.get("signature", ""),
        "parameter_count": int(function_entry.get("parameter_count", 0) or 0),
        "is_thunk": bool(function_entry.get("is_thunk", False)),
        "is_external": bool(function_entry.get("is_external", False)),
        "decompile_status": function_entry.get("decompile_status", "unavailable"),
        "basic_block_count": int(cfg.get("node_count", 0) or 0),
        "cfg_edge_count": int(cfg.get("edge_count", 0) or 0),
        "cyclomatic_complexity": int(function_entry.get("cyclomatic_complexity", 0) or 0),
        "called_functions": called,
        "calling_functions": callers,
        "decompiled_string_literals": string_literals[:20],
        "has_decompiled_code": bool(decompiled),
    }


def _deterministic_function_explanation(evidence: dict[str, Any], decompiled_code: str) -> dict[str, Any]:
    name = evidence["function_name"]
    callees = [c.split(" (")[0] for c in evidence["called_functions"]]
    strings = evidence["decompiled_string_literals"]
    bb_count = evidence["basic_block_count"]
    complexity = evidence["cyclomatic_complexity"]

    if evidence["is_thunk"]:
        purpose = (
            f"Import/jump thunk `{name}` at 0x{evidence['address']} forwarding execution "
            f"to an external or indirect target ({evidence['signature'] or 'indirect jump'})."
        )
    elif callees:
        purpose = (
            f"Function `{name}` (0x{evidence['address']}, {evidence['size_bytes']} bytes) "
            f"executes across {bb_count} basic block(s) (cyclomatic complexity {complexity}) "
            f"and invokes {', '.join(callees[:6])}."
        )
    else:
        purpose = (
            f"Leaf/self-contained function `{name}` at 0x{evidence['address']} "
            f"({evidence['size_bytes']} bytes, {bb_count} basic block(s), complexity {complexity})."
        )

    operations: list[str] = []
    if strings:
        operations.append(f"References literal strings: {', '.join(repr(s) for s in strings[:5])}.")
    if "if (" in decompiled_code:
        operations.append("Contains conditional branching (`if`) controlling execution paths.")
    if "while (" in decompiled_code or "for (" in decompiled_code:
        operations.append("Contains iterative loop constructs (`while`/`for`).")
    if "__stack_chk" in decompiled_code or any("stack_chk" in c for c in callees):
        operations.append("Includes stack canary protection (`__stack_chk_guard`/`___stack_chk_fail`).")
    if callees:
        operations.append(f"Calls {len(callees)} downstream symbol(s): {', '.join(callees[:8])}.")
    if not operations:
        operations.append("No high-level C control structures or external calls extracted.")

    behavior = " ".join(operations)
    citations = [
        f"Address: 0x{evidence['address']}",
        f"Signature: {evidence['signature'] or 'unknown'}",
        f"CFG: {bb_count} basic blocks, {evidence['cfg_edge_count']} edges, complexity={complexity}",
    ]
    if callees:
        citations.append(f"Callees: {', '.join(callees[:8])}")
    if strings:
        citations.append(f"Strings: {', '.join(repr(s) for s in strings[:5])}")

    return {
        "purpose_summary": purpose,
        "behavior_description": behavior,
        "key_operations": operations,
        "evidence_citations": citations,
    }


def explain_decompiled_function(
    function_entry: dict[str, Any],
    binary_context: dict[str, Any] | None = None,
    use_ollama: bool = True,
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Explain a decompiled function grounded in Ghidra CFG/decompilation evidence."""
    evidence = _build_function_evidence(function_entry)
    decompiled_code = (function_entry.get("decompiled_code") or "").strip()
    fallback = _deterministic_function_explanation(evidence, decompiled_code)

    llm_used = False
    model_used = None
    ollama_error = None
    explanation = dict(fallback)
    source = "deterministic_evidence_fallback"

    if use_ollama:
        ctx_snippet = ""
        if binary_context:
            meta = binary_context.get("metadata", {})
            ctx_snippet = (
                f"Binary: {meta.get('filename', 'unknown')} "
                f"({meta.get('file_format', 'Unknown')}, {meta.get('architecture', 'Unknown')})\n"
            )
        code_excerpt = decompiled_code[:4000] if decompiled_code else "(Decompiled C code unavailable)"
        prompt = (
            f"{ctx_snippet}"
            f"Function Evidence:\n{json.dumps(evidence, indent=2)}\n\n"
            f"Decompiled C Code:\n```c\n{code_excerpt}\n```\n\n"
            "Explain the function's purpose, step-by-step code behavior, key operations, "
            "and cite exact addresses/APIs/strings from the evidence above."
        )
        res = generate_ollama_completion(
            prompt=prompt,
            system_prompt=_SYSTEM_PROMPT,
            model=model,
            base_url=base_url,
            json_mode=True,
        )
        if res["success"] and res["response"]:
            parsed = _extract_json_block(res["response"])
            llm_used = True
            model_used = res["model"]
            source = "ollama_evidence_grounded"
            if parsed:
                explanation = {
                    "purpose_summary": str(parsed.get("purpose_summary") or fallback["purpose_summary"]),
                    "behavior_description": str(
                        parsed.get("behavior_description") or fallback["behavior_description"]
                    ),
                    "key_operations": parsed.get("key_operations") or fallback["key_operations"],
                    "evidence_citations": parsed.get("evidence_citations") or fallback["evidence_citations"],
                }
            else:
                explanation["behavior_description"] = res["response"]
        else:
            ollama_error = res.get("error")

    return {
        "function_name": evidence["function_name"],
        "address": evidence["address"],
        "source": source,
        "llm_used": llm_used,
        "model_used": model_used,
        "ollama_error": ollama_error,
        "evidence": evidence,
        "explanation": explanation,
    }


def summarize_binary_analysis(
    static_result: dict[str, Any],
    ghidra_result: dict[str, Any] | None = None,
    ml_prediction: dict[str, Any] | None = None,
    shap_explanation: dict[str, Any] | None = None,
    use_ollama: bool = True,
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Produce an evidence-grounded holistic analysis summary for a binary."""
    meta = static_result.get("metadata", {})
    indicators = static_result.get("suspicious_indicators", {})
    ghidra_summary = (ghidra_result or {}).get("summary", {})

    evidence = {
        "filename": meta.get("filename"),
        "sha256": static_result.get("sha256"),
        "file_format": meta.get("file_format"),
        "architecture": meta.get("architecture"),
        "bits": meta.get("bits"),
        "file_entropy": meta.get("file_entropy"),
        "section_count": len(static_result.get("sections", [])),
        "imported_libraries": static_result.get("imports", {}).get("libraries", [])[:15],
        "imported_functions_sample": static_result.get("imports", {}).get("functions", [])[:25],
        "suspicious_indicator_count": indicators.get("indicator_count", 0),
        "severity_counts": indicators.get("severity_counts", {}),
        "indicator_evidences": [i.get("evidence") for i in indicators.get("indicators", [])[:8]],
        "ghidra_status": (ghidra_result or {}).get("status", "not_run"),
        "ghidra_function_count": ghidra_summary.get("function_count", 0),
        "ghidra_decompiled_count": ghidra_summary.get("decompiled_function_count", 0),
        "ml_prediction": (
            {
                "predicted_class": ml_prediction.get("predicted_class"),
                "malicious_probability": ml_prediction.get("malicious_probability"),
                "domain_applicability": ml_prediction.get("domain_applicability"),
            }
            if ml_prediction
            else None
        ),
        "top_shap_drivers": [
            f"{d['feature_name']} (SHAP {d['shap_value']:+.4f})"
            for d in (shap_explanation or {}).get("top_contributions", [])[:5]
        ],
    }

    fallback_summary = (
        f"Static inspection of `{evidence['filename']}` ({evidence['file_format']}, "
        f"{evidence['architecture']}, {evidence['bits']}-bit, SHA-256 `{str(evidence['sha256'])[:16]}...`) "
        f"identified {evidence['section_count']} section(s), "
        f"{len(static_result.get('imports', {}).get('functions', []))} imported symbol(s), "
        f"and {evidence['suspicious_indicator_count']} heuristic indicator(s). "
    )
    if ghidra_result and ghidra_result.get("status") == "success":
        fallback_summary += (
            f"Ghidra headless analysis recovered {evidence['ghidra_function_count']} function(s) "
            f"({evidence['ghidra_decompiled_count']} decompiled). "
        )
    if ml_prediction:
        fallback_summary += (
            f"EMBER-2018 classifier output: {ml_prediction.get('predicted_class')} "
            f"(p={ml_prediction.get('malicious_probability')}, "
            f"scope={ml_prediction.get('domain_applicability')})."
        )

    llm_used = False
    model_used = None
    ollama_error = None
    narrative = fallback_summary
    source = "deterministic_evidence_fallback"

    if use_ollama:
        prompt = (
            "Summarize this reverse-engineering session in 1 concise research paragraph followed by "
            "3-5 bulleted evidence findings. Clearly distinguish binary malware classification from "
            "function-level software understanding, and never claim facts outside the JSON below:\n\n"
            f"{json.dumps(evidence, indent=2)}"
        )
        res = generate_ollama_completion(
            prompt=prompt,
            system_prompt=(
                "You are an expert reverse-engineering assistant. Summarize ONLY what is supported "
                "by the supplied static, Ghidra, ML, and SHAP evidence."
            ),
            model=model,
            base_url=base_url,
        )
        if res["success"] and res["response"]:
            llm_used = True
            model_used = res["model"]
            source = "ollama_evidence_grounded"
            narrative = res["response"]
        else:
            ollama_error = res.get("error")

    return {
        "source": source,
        "llm_used": llm_used,
        "model_used": model_used,
        "ollama_error": ollama_error,
        "evidence": evidence,
        "summary_text": narrative,
    }
