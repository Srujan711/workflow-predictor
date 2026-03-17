"""
Cost estimator: execution paths + knowledge files → CostEstimate + NetworkCall list.

Computes token and USD cost ranges across all enumerated paths.
Maps tool calls to latency estimates from tool_latency.json.
"""

import json
from pathlib import Path
from typing import Optional

from models.workflow_graph import WorkflowGraph, NodeType
from models.execution_path import ExecutionPath, PathSummary
from models.prediction import CostEstimate, NetworkCall

# ── Load knowledge files ──────────────────────────────────────────────────────

_KNOWLEDGE_DIR = Path(__file__).parent.parent / "knowledge"


def _load_json(filename: str) -> dict:
    path = _KNOWLEDGE_DIR / filename
    with open(path) as f:
        return json.load(f)


_MODEL_COSTS: dict = _load_json("model_costs.json")["models"]
_TOOL_LATENCY: dict = _load_json("tool_latency.json")["tool_types"]

# Multiplier for worst-case token estimates (system prompt overhead, history accumulation)
WORST_CASE_MULTIPLIER = 3.0
# Multiplier for best-case (short inputs, no context accumulation)
BEST_CASE_MULTIPLIER = 0.5


def estimate_cost(
    graph: WorkflowGraph,
    paths: list[ExecutionPath],
    summary: PathSummary,
) -> tuple[CostEstimate, list[NetworkCall]]:
    """
    Entry point. Returns (CostEstimate, list[NetworkCall]).
    """
    network_calls = _build_network_calls(graph)
    cost_estimate = _compute_cost(graph, paths, summary, network_calls)
    return cost_estimate, network_calls


# ── Network call mapping ──────────────────────────────────────────────────────

def _build_network_calls(graph: WorkflowGraph) -> list[NetworkCall]:
    calls: list[NetworkCall] = []

    for node in graph.nodes:
        if node.type == NodeType.LLM:
            model = node.model or "_default"
            latency = _TOOL_LATENCY.get("llm_api", {}).get("typical_ms")
            calls.append(NetworkCall(
                node_id=node.id,
                node_name=node.name,
                call_type="llm_api",
                target=model,
                estimated_latency_ms=latency,
            ))

        elif node.type == NodeType.TOOL:
            tool_type = node.metadata.get("tool_type", "tool_decorator")
            target = node.metadata.get("target") or node.name
            latency_data = _TOOL_LATENCY.get(tool_type) or _TOOL_LATENCY.get("tool_decorator", {})
            latency = latency_data.get("typical_ms")
            calls.append(NetworkCall(
                node_id=node.id,
                node_name=node.name,
                call_type=tool_type,
                target=str(target),
                estimated_latency_ms=latency,
            ))

        # For LLM nodes, also add tool calls they invoke
        if node.type == NodeType.LLM and node.tools:
            for tool_name in node.tools:
                calls.append(NetworkCall(
                    node_id=node.id,
                    node_name=f"{node.name} → {tool_name}",
                    call_type="tool_decorator",
                    target=tool_name,
                    estimated_latency_ms=_TOOL_LATENCY.get("tool_decorator", {}).get("typical_ms"),
                ))

    return calls


# ── Cost computation ──────────────────────────────────────────────────────────

def _compute_cost(
    graph: WorkflowGraph,
    paths: list[ExecutionPath],
    summary: PathSummary,
    network_calls: list[NetworkCall],
) -> CostEstimate:
    assumptions: list[str] = []

    # Build a map of node_id → model costs
    node_cost_map: dict[str, dict] = {}
    for node in graph.nodes:
        if node.type == NodeType.LLM:
            model_key = _resolve_model_key(node.model)
            node_cost_map[node.id] = _MODEL_COSTS[model_key]

    if not node_cost_map:
        assumptions.append("No LLM nodes detected — cost estimate is $0.")
        return CostEstimate(
            min_tokens=0, max_tokens=0, likely_tokens=0.0,
            min_cost_usd=0.0, max_cost_usd=0.0, likely_cost_usd=0.0,
            assumptions=assumptions,
        )

    if not paths:
        # Fallback: estimate from graph structure alone
        return _estimate_from_graph(graph, node_cost_map, assumptions)

    # Per-path cost calculation
    path_costs: list[tuple[float, float, float]] = []  # (tokens, cost, probability)

    for path in paths:
        path_tokens = 0.0
        path_cost = 0.0
        for step in path.steps:
            if step.node_type == "llm":
                costs = node_cost_map.get(step.node_id)
                if costs:
                    typical_in = costs["typical_input_tokens"]
                    typical_out = costs["typical_output_tokens"]
                    in_cost = (typical_in / 1_000_000) * costs["input_per_1m"]
                    out_cost = (typical_out / 1_000_000) * costs["output_per_1m"]
                    path_tokens += typical_in + typical_out
                    path_cost += in_cost + out_cost

        path_costs.append((path_tokens, path_cost, path.probability))

    total_prob = sum(p for _, _, p in path_costs) or 1.0
    likely_tokens = sum(t * p for t, _, p in path_costs) / total_prob
    likely_cost = sum(c * p for _, c, p in path_costs) / total_prob

    min_tokens = min(t for t, _, _ in path_costs)
    max_tokens = max(t for t, _, _ in path_costs)
    min_cost = min(c for _, c, _ in path_costs)
    max_cost = max(c for _, c, _ in path_costs)

    # Apply multipliers for range bounds
    min_tokens_adj = int(min_tokens * BEST_CASE_MULTIPLIER)
    max_tokens_adj = int(max_tokens * WORST_CASE_MULTIPLIER)
    min_cost_adj = round(min_cost * BEST_CASE_MULTIPLIER, 6)
    max_cost_adj = round(max_cost * WORST_CASE_MULTIPLIER, 6)

    assumptions.append(
        "Token counts use typical input/output sizes per model. "
        "Actual counts depend on prompt content and conversation history."
    )
    assumptions.append(
        f"Min cost assumes {BEST_CASE_MULTIPLIER}x typical tokens (short prompts, no history). "
        f"Max cost assumes {WORST_CASE_MULTIPLIER}x typical tokens (long context, accumulated history)."
    )

    if any(node.model is None for node in graph.nodes if node.type == NodeType.LLM):
        assumptions.append(
            "One or more LLM nodes had no detectable model name. "
            "Default pricing was used for those nodes."
        )

    return CostEstimate(
        min_tokens=min_tokens_adj,
        max_tokens=max_tokens_adj,
        likely_tokens=round(likely_tokens, 1),
        min_cost_usd=min_cost_adj,
        max_cost_usd=max_cost_adj,
        likely_cost_usd=round(likely_cost, 6),
        assumptions=assumptions,
    )


def _estimate_from_graph(
    graph: WorkflowGraph,
    node_cost_map: dict[str, dict],
    assumptions: list[str],
) -> CostEstimate:
    """Fallback when no paths were enumerated."""
    total_tokens = 0
    total_cost = 0.0
    for node_id, costs in node_cost_map.items():
        total_tokens += costs["typical_input_tokens"] + costs["typical_output_tokens"]
        in_cost = (costs["typical_input_tokens"] / 1_000_000) * costs["input_per_1m"]
        out_cost = (costs["typical_output_tokens"] / 1_000_000) * costs["output_per_1m"]
        total_cost += in_cost + out_cost

    assumptions.append("No paths were enumerated — estimate is based on single traversal of all LLM nodes.")

    return CostEstimate(
        min_tokens=int(total_tokens * BEST_CASE_MULTIPLIER),
        max_tokens=int(total_tokens * WORST_CASE_MULTIPLIER),
        likely_tokens=float(total_tokens),
        min_cost_usd=round(total_cost * BEST_CASE_MULTIPLIER, 6),
        max_cost_usd=round(total_cost * WORST_CASE_MULTIPLIER, 6),
        likely_cost_usd=round(total_cost, 6),
        assumptions=assumptions,
    )


def _resolve_model_key(model: Optional[str]) -> str:
    """Find the best matching key in _MODEL_COSTS, fallback to _default."""
    if not model:
        return "_default"
    model_lower = model.lower()
    # Exact match
    if model_lower in _MODEL_COSTS:
        return model_lower
    # Prefix match
    for key in _MODEL_COSTS:
        if key != "_default" and model_lower.startswith(key):
            return key
        if key != "_default" and key.startswith(model_lower):
            return key
    return "_default"
