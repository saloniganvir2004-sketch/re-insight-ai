"""Interactive Plotly + NetworkX visualizations for RE-Insight AI."""

from __future__ import annotations

from typing import Any

import networkx as nx
import plotly.graph_objects as go


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0", size=12),
        height=height,
        margin=dict(l=40, r=25, t=50, b=40),
    )
    return fig


def plot_section_entropy(sections: list[dict[str, Any]]) -> go.Figure:
    names = [s.get("name", "(unnamed)") for s in sections]
    entropies = [float(s.get("entropy", 0.0)) for s in sections]
    colors = ["#ef4444" if e >= 7.0 else "#38bdf8" for e in entropies]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=entropies,
                marker_color=colors,
                text=[f"{e:.2f}" for e in entropies],
                textposition="auto",
            )
        ]
    )
    fig.add_hline(y=7.0, line_dash="dash", line_color="#f59e0b", annotation_text="High Entropy Threshold (7.0)")
    fig.update_yaxes(range=[0, 8.3], title="Shannon Entropy (bits/byte)")
    fig.update_xaxes(title="Section")
    return _apply_dark_layout(fig, "Section Shannon Entropy Profile", height=380)


def plot_cfg_graph(graph_data: dict[str, Any]) -> go.Figure:
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])
    func_name = graph_data.get("function_name", "unknown")

    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["id"], **n)
    for e in edges:
        G.add_edge(e["source"], e["target"], flow_type=e.get("flow_type", "FLOW"))

    if len(G.nodes) == 0:
        fig = go.Figure()
        return _apply_dark_layout(fig, f"No CFG basic blocks for {func_name}", height=360)

    try:
        pos = nx.kamada_kawai_layout(G) if len(G.nodes) > 2 else nx.spring_layout(G, seed=42)
    except Exception:
        pos = nx.spring_layout(G, seed=42)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for src, tgt in G.edges():
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.6, color="#64748b"),
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_text, node_hover, node_colors = [], [], [], [], []
    for node_id in G.nodes():
        x, y = pos[node_id]
        attrs = G.nodes[node_id]
        node_x.append(x)
        node_y.append(y)
        node_text.append(f"{attrs.get('label', node_id)}\n({attrs.get('instruction_count', 0)} ins)")
        node_hover.append(
            f"Block: {attrs.get('label', node_id)}<br>"
            f"Range: {attrs.get('start_address')} - {attrs.get('end_address')}<br>"
            f"Size: {attrs.get('size', 0)} bytes<br>"
            f"Instructions: {attrs.get('instruction_count', 0)}"
        )
        node_colors.append("#22c55e" if attrs.get("is_entry") else "#38bdf8")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_text,
        textposition="top center",
        hovertext=node_hover,
        hoverinfo="text",
        marker=dict(size=18, color=node_colors, line=dict(width=2, color="#0f172a")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False)
    return _apply_dark_layout(fig, f"Control-Flow Graph: {func_name}", height=500)


def plot_call_graph(call_graph: dict[str, Any], max_nodes: int = 80) -> go.Figure:
    nodes = call_graph.get("nodes", [])[:max_nodes]
    node_ids = {n["id"] for n in nodes}
    edges = [e for e in call_graph.get("edges", []) if e["source"] in node_ids and e["target"] in node_ids]

    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["id"], **n)
    for e in edges:
        G.add_edge(e["source"], e["target"])

    if len(G.nodes) == 0:
        return _apply_dark_layout(go.Figure(), "Function Call Graph (No nodes)", height=360)

    pos = nx.spring_layout(G, seed=42, k=0.8)
    edge_x, edge_y = [], []
    for src, tgt in G.edges():
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1.2, color="#475569"), hoverinfo="none")
    node_x, node_y, labels, colors = [], [], [], []
    for nid in G.nodes():
        x, y = pos[nid]
        attrs = G.nodes[nid]
        node_x.append(x)
        node_y.append(y)
        labels.append(attrs.get("name", nid))
        colors.append("#f59e0b" if attrs.get("is_thunk") else ("#a855f7" if attrs.get("is_external") else "#38bdf8"))

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=labels,
        textposition="top center",
        marker=dict(size=15, color=colors, line=dict(width=1.5, color="#0f172a")),
    )
    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False)
    return _apply_dark_layout(fig, "Program Function Call Graph", height=460)


def plot_model_comparison(models: list[dict[str, Any]]) -> go.Figure:
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    fig = go.Figure()
    palette = ["#64748b", "#38bdf8", "#22c55e"]
    for idx, m in enumerate(models):
        fig.add_trace(
            go.Bar(
                name=m["model_name"],
                x=[k.upper().replace("_", "-") for k in metrics],
                y=[m[k] for k in metrics],
                marker_color=palette[idx % len(palette)],
                text=[f"{m[k]:.3f}" for k in metrics],
                textposition="auto",
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.08], title="Score")
    return _apply_dark_layout(fig, "EMBER-2018 Held-Out Test Model Comparison", height=400)


def plot_roc_curves(models: list[dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    palette = ["#94a3b8", "#38bdf8", "#22c55e"]
    for idx, m in enumerate(models):
        rc = m.get("roc_curve", {})
        fig.add_trace(
            go.Scatter(
                x=rc.get("fpr", []),
                y=rc.get("tpr", []),
                mode="lines",
                name=f"{m['model_name']} (AUC={m['roc_auc']:.4f})",
                line=dict(width=2.5, color=palette[idx % len(palette)]),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color="#475569"),
        )
    )
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="True Positive Rate")
    return _apply_dark_layout(fig, "ROC Curves on EMBER-2018 Test Set", height=400)


def plot_confusion_matrix(cm_data: dict[str, Any], model_name: str) -> go.Figure:
    matrix = cm_data.get("matrix", [[0, 0], [0, 0]])
    labels = cm_data.get("labels", ["Benign (0)", "Malicious (1)"])
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[f"Pred {l}" for l in labels],
            y=[f"True {l}" for l in labels],
            text=[[str(val) for val in row] for row in matrix],
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=True,
        )
    )
    return _apply_dark_layout(fig, f"Confusion Matrix — {model_name}", height=360)


def plot_local_shap_contributions(contributions: list[dict[str, Any]]) -> go.Figure:
    ordered = list(reversed(contributions))
    names = [c["feature_name"] for c in ordered]
    vals = [c["shap_value"] for c in ordered]
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in vals]

    fig = go.Figure(
        data=go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_xaxes(title="SHAP Value (Log-Odds Contribution: + Malicious / - Benign)")
    return _apply_dark_layout(fig, "Local SHAP Feature Contributions", height=max(380, len(names) * 28))


def plot_global_shap_groups(group_importance: list[dict[str, Any]]) -> go.Figure:
    ordered = list(reversed(group_importance))
    fig = go.Figure(
        data=go.Bar(
            x=[g["share_percent"] for g in ordered],
            y=[g["feature_group"] for g in ordered],
            orientation="h",
            marker_color="#38bdf8",
            text=[f"{g['share_percent']:.1f}%" for g in ordered],
            textposition="outside",
        )
    )
    fig.update_xaxes(title="Share of Total Mean |SHAP| Mass (%)")
    return _apply_dark_layout(fig, "Global EMBER Feature Group Importance", height=380)
