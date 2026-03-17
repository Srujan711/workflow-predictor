"""
Formatter: assembles all pipeline outputs into the final Prediction response.
"""

from models.workflow_graph import WorkflowGraph, WorkflowNode, WorkflowEdge
from models.execution_path import PathSummary
from models.risk import Risk
from models.prediction import (
    Prediction,
    PredictedNode, PredictedEdge,
    NodeTypeLiteral, RiskSeverityLiteral,
    StepRange, NetworkCall, CostEstimate, RiskFlag,
)
from core.parser import ParseResult


def format_prediction(
    parse_result: ParseResult,
    graph: WorkflowGraph,
    summary: PathSummary,
    risks: list[Risk],
    cost_estimate: CostEstimate,
    network_calls: list[NetworkCall],
    confidence_score: float,
) -> Prediction:
    """
    Assemble all pipeline outputs into a final Prediction object.
    """
    predicted_nodes = [_format_node(n) for n in graph.nodes]
    predicted_edges = [_format_edge(e) for e in graph.edges]
    risk_flags = [_format_risk(r) for r in risks]

    warnings = list(parse_result.warnings)
    if graph.has_dynamic_routing:
        warnings.append(
            "Dynamic routing detected — some execution paths cannot be statically determined."
        )
    if summary.has_unbounded_paths:
        warnings.append(
            "One or more execution paths have no reachable terminal node."
        )

    return Prediction(
        code_hash=parse_result.code_hash,
        framework_detected=parse_result.framework,
        nodes=predicted_nodes,
        edges=predicted_edges,
        step_range=StepRange(
            min=summary.min_steps,
            max=summary.max_steps,
            likely=summary.likely_steps,
        ),
        llm_call_range=StepRange(
            min=summary.min_llm_calls,
            max=summary.max_llm_calls,
            likely=summary.likely_llm_calls,
        ),
        tool_call_range=StepRange(
            min=summary.min_tool_calls,
            max=summary.max_tool_calls,
            likely=summary.likely_tool_calls,
        ),
        network_calls=network_calls,
        risks=risk_flags,
        cost_estimate=cost_estimate,
        confidence_score=confidence_score,
        has_dynamic_routing=graph.has_dynamic_routing,
        has_cycles=graph.has_cycles,
        warnings=warnings,
    )


def _format_node(node: WorkflowNode) -> PredictedNode:
    return PredictedNode(
        id=node.id,
        name=node.name,
        type=NodeTypeLiteral(node.type.value),
        model=node.model,
        tools=node.tools,
        line_number=node.line_number,
        confidence=node.confidence,
    )


def _format_edge(edge: WorkflowEdge) -> PredictedEdge:
    return PredictedEdge(
        from_node=edge.from_node,
        to_node=edge.to_node,
        condition=edge.condition,
        probability=edge.probability,
    )


def _format_risk(risk: Risk) -> RiskFlag:
    return RiskFlag(
        category=risk.category.value,
        severity=RiskSeverityLiteral(risk.severity.value),
        code=risk.code,
        title=risk.title,
        description=risk.description,
        node_id=risk.node_id,
        line_number=risk.line_number,
        suggestion=risk.suggestion,
    )
