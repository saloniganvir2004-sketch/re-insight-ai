"""Control-Flow Graph (CFG) and Call Graph analysis utilities."""

from __future__ import annotations

from typing import Any


def compute_cfg_metrics(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute structural graph metrics for a function's control-flow graph.

    Args:
        cfg: Dictionary containing ``basic_blocks`` and ``edges`` lists.

    Returns:
        Dictionary of structural graph metrics including node count, edge count,
        entry/exit block counts, max out-degree, and cyclomatic complexity.
    """
    blocks = cfg.get("basic_blocks", [])
    edges = cfg.get("edges", [])

    node_ids = {b["id"] for b in blocks if "id" in b}
    node_count = len(blocks)
    edge_count = len(edges)

    in_degree: dict[str, int] = {nid: 0 for nid in node_ids}
    out_degree: dict[str, int] = {nid: 0 for nid in node_ids}
    flow_types: dict[str, int] = {}

    for edge in edges:
        src = edge.get("source")
        tgt = edge.get("target")
        ftype = edge.get("flow_type", "UNKNOWN")
        flow_types[ftype] = flow_types.get(ftype, 0) + 1
        if src in out_degree:
            out_degree[src] += 1
        if tgt in in_degree:
            in_degree[tgt] += 1

    entry_blocks = [nid for nid, deg in in_degree.items() if deg == 0]
    exit_blocks = [nid for nid, deg in out_degree.items() if deg == 0]
    branch_blocks = [nid for nid, deg in out_degree.items() if deg > 1]

    # Standard McCabe cyclomatic complexity for single connected component: E - N + 2
    cyclomatic = max(1, edge_count - node_count + 2) if node_count > 0 else 0
    total_instructions = sum(int(b.get("instruction_count", 0)) for b in blocks)

    return {
        "node_count": node_count,
        "edge_count": edge_count,
        "total_instructions": total_instructions,
        "entry_block_count": len(entry_blocks),
        "exit_block_count": len(exit_blocks),
        "branch_block_count": len(branch_blocks),
        "max_out_degree": max(out_degree.values(), default=0),
        "max_in_degree": max(in_degree.values(), default=0),
        "cyclomatic_complexity": cyclomatic,
        "flow_type_counts": flow_types,
    }


def build_cfg_graph_data(function_entry: dict[str, Any]) -> dict[str, Any]:
    """Build a normalized node-link representation for a function CFG.

    Args:
        function_entry: Function dictionary produced by Ghidra export.

    Returns:
        Normalized graph dictionary with ``function_name``, ``function_address``,
        ``nodes``, ``edges``, and ``metrics``.
    """
    cfg = function_entry.get("cfg", {}) or {}
    blocks = cfg.get("basic_blocks", [])
    edges = cfg.get("edges", [])

    nodes = []
    for idx, block in enumerate(blocks):
        block_id = block.get("id", f"bb_{idx}")
        nodes.append(
            {
                "id": block_id,
                "label": f"0x{block_id}" if not str(block_id).startswith("0x") else str(block_id),
                "start_address": block.get("start_address", block_id),
                "end_address": block.get("end_address", block_id),
                "size": int(block.get("size", 0)),
                "instruction_count": int(block.get("instruction_count", 0)),
                "is_entry": idx == 0,
                "successors": block.get("successors", []),
            }
        )

    normalized_edges = [
        {
            "source": edge.get("source"),
            "target": edge.get("target"),
            "flow_type": edge.get("flow_type", "UNKNOWN"),
        }
        for edge in edges
        if edge.get("source") and edge.get("target")
    ]

    return {
        "function_name": function_entry.get("name", "unknown"),
        "function_address": function_entry.get("address", ""),
        "nodes": nodes,
        "edges": normalized_edges,
        "metrics": compute_cfg_metrics({"basic_blocks": blocks, "edges": normalized_edges}),
    }


def enrich_ghidra_cfg_data(ghidra_result: dict[str, Any]) -> dict[str, Any]:
    """Attach computed CFG metrics to every function and compute global CFG stats."""
    functions = ghidra_result.get("functions", [])
    enriched_functions = []
    max_complexity = 0
    total_branches = 0

    for func in functions:
        cfg = func.get("cfg", {}) or {}
        metrics = compute_cfg_metrics(cfg)
        func_copy = dict(func)
        func_copy["cfg_metrics"] = metrics
        if "cyclomatic_complexity" not in func_copy or func_copy["cyclomatic_complexity"] == 0:
            func_copy["cyclomatic_complexity"] = metrics["cyclomatic_complexity"]
        max_complexity = max(max_complexity, int(func_copy.get("cyclomatic_complexity", 0)))
        total_branches += metrics["branch_block_count"]
        enriched_functions.append(func_copy)

    summary = dict(ghidra_result.get("summary", {}))
    summary["max_cyclomatic_complexity"] = max_complexity
    summary["total_branch_blocks"] = total_branches

    updated = dict(ghidra_result)
    updated["summary"] = summary
    updated["functions"] = enriched_functions
    return updated
