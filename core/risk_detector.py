"""
Risk detector: paths + graph → list[Risk].

Analyzes the workflow graph and execution paths for potential issues:
  - unbounded loops / retries
  - missing exit paths
  - dynamic routing
  - high-cost model usage
  - missing error handling
  - low-confidence / unknown nodes
"""

from models.workflow_graph import WorkflowGraph, NodeType
from models.execution_path import PathSummary
from models.risk import Risk, RiskSeverity, RiskCategory
from core.parser import ParseResult

# Models considered expensive (cost per 1M output tokens > $5)
EXPENSIVE_MODELS: set[str] = {
    "claude-opus-4-6", "claude-opus-4-5", "claude-3-opus-20240229",
    "gpt-4o", "gpt-4-turbo", "gpt-4", "o1", "o1-preview",
    "gemini-ultra",
}

CONFIDENCE_WARN_THRESHOLD = 0.5
UNKNOWN_NODE_RATIO_WARN = 0.3   # warn if >30% of nodes are unknown


def detect_risks(
    graph: WorkflowGraph,
    summary: PathSummary,
    parse_result: ParseResult,
) -> list[Risk]:
    risks: list[Risk] = []

    risks.extend(_check_loops(graph))
    risks.extend(_check_missing_exit(graph, summary))
    risks.extend(_check_dynamic_routing(graph))
    risks.extend(_check_high_cost(graph))
    risks.extend(_check_error_handling(parse_result))
    risks.extend(_check_unknown_nodes(graph))

    return risks


# ── Individual risk checks ────────────────────────────────────────────────────

def _check_loops(graph: WorkflowGraph) -> list[Risk]:
    risks: list[Risk] = []

    loop_nodes = [n for n in graph.nodes if n.type == NodeType.LOOP]
    for node in loop_nodes:
        risk_level = node.metadata.get("risk_level", "unknown")
        loop_type = node.metadata.get("loop_type", "unknown")

        if loop_type == "retry_decorator" and not node.metadata.get("has_limit", False):
            risks.append(Risk(
                category=RiskCategory.LOOP,
                severity=RiskSeverity.HIGH,
                code="unbounded_retry",
                title="Retry decorator without attempt limit",
                description=(
                    "A retry decorator was found without a stop_after_attempt or max_tries limit. "
                    "This can cause indefinite retries on persistent failures."
                ),
                node_id=node.id,
                line_number=node.line_number,
                suggestion="Add stop=stop_after_attempt(N) or equivalent to all retry decorators.",
            ))
        elif risk_level == "unbounded":
            risks.append(Risk(
                category=RiskCategory.LOOP,
                severity=RiskSeverity.CRITICAL,
                code="unbounded_loop",
                title="Unbounded loop detected",
                description=(
                    "A while True or recursive call without a proven exit condition was found. "
                    "This agent may run indefinitely, incurring unlimited token and cost spend."
                ),
                node_id=node.id,
                line_number=node.line_number,
                suggestion="Add a max_iterations guard and ensure every loop path can reach it.",
            ))

    # Cycles in the graph without an explicit loop node
    if graph.has_cycles and not loop_nodes:
        for edge in _find_back_edges(graph):
            src_node = graph.get_node(edge.from_node)
            risks.append(Risk(
                category=RiskCategory.LOOP,
                severity=RiskSeverity.HIGH,
                code="implicit_cycle",
                title="Implicit cycle in execution graph",
                description=(
                    f"An edge from '{edge.from_node}' back to '{edge.to_node}' "
                    "creates a cycle. No explicit loop bounds were detected."
                ),
                node_id=edge.from_node,
                line_number=src_node.line_number if src_node else None,
                suggestion="Add a max_iterations guard to prevent infinite execution.",
            ))

    return risks


def _check_missing_exit(graph: WorkflowGraph, summary: PathSummary) -> list[Risk]:
    if summary.has_unbounded_paths:
        return [Risk(
            category=RiskCategory.ROUTING,
            severity=RiskSeverity.HIGH,
            code="missing_exit",
            title="No terminal node reachable",
            description=(
                "One or more execution paths have no reachable terminal node. "
                "The workflow may never complete on certain inputs."
            ),
            suggestion="Ensure every conditional branch leads to a node with no outgoing edges.",
        )]

    if not graph.terminal_nodes() and graph.nodes:
        return [Risk(
            category=RiskCategory.ROUTING,
            severity=RiskSeverity.HIGH,
            code="no_terminal_node",
            title="No terminal node in graph",
            description=(
                "Every node in the workflow has at least one outgoing edge. "
                "There is no node that definitively ends execution."
            ),
            suggestion="Ensure at least one node has no outgoing edges to mark workflow completion.",
        )]

    return []


def _check_dynamic_routing(graph: WorkflowGraph) -> list[Risk]:
    if not graph.has_dynamic_routing:
        return []
    return [Risk(
        category=RiskCategory.ROUTING,
        severity=RiskSeverity.MEDIUM,
        code="dynamic_routing",
        title="Dynamic routing — path unpredictable",
        description=(
            "Routing decisions depend on LLM output that cannot be statically analyzed. "
            "Actual execution paths may differ significantly from the prediction."
        ),
        suggestion=(
            "Consider constraining LLM routing output to a known enum of node names "
            "for more reliable static analysis."
        ),
    )]


def _check_high_cost(graph: WorkflowGraph) -> list[Risk]:
    risks: list[Risk] = []
    for node in graph.nodes:
        if node.type == NodeType.LLM and node.model:
            if node.model.lower() in {m.lower() for m in EXPENSIVE_MODELS}:
                risks.append(Risk(
                    category=RiskCategory.COST,
                    severity=RiskSeverity.MEDIUM,
                    code="high_cost_path",
                    title="High-cost execution path",
                    description=(
                        f"Node '{node.name}' uses '{node.model}', an expensive model. "
                        "On long or looping workflows this could lead to significant cost."
                    ),
                    node_id=node.id,
                    line_number=node.line_number,
                    suggestion="Consider using cheaper models for intermediate reasoning steps.",
                ))
    return risks


def _check_error_handling(parse_result: ParseResult) -> list[Risk]:
    llm_detections = [n for n in parse_result.nodes if n.type == "llm_call"]
    if not llm_detections:
        return []

    has_any_error_handling = any(
        n.metadata.get("has_try_except", False) for n in llm_detections
    )
    if has_any_error_handling:
        return []

    return [Risk(
        category=RiskCategory.RELIABILITY,
        severity=RiskSeverity.MEDIUM,
        code="no_error_handling",
        title="No error handling on LLM calls",
        description=(
            "LLM calls were detected without surrounding try/except blocks. "
            "API errors, rate limits, or timeouts may cause unhandled exceptions."
        ),
        suggestion="Wrap LLM calls in try/except and implement fallback behavior.",
    )]


def _check_unknown_nodes(graph: WorkflowGraph) -> list[Risk]:
    risks: list[Risk] = []

    unknown_nodes = [n for n in graph.nodes if n.type == NodeType.UNKNOWN]
    total = len(graph.nodes)

    if not unknown_nodes or total == 0:
        return risks

    ratio = len(unknown_nodes) / total
    if ratio >= UNKNOWN_NODE_RATIO_WARN or len(unknown_nodes) >= 2:
        risks.append(Risk(
            category=RiskCategory.OBSERVABILITY,
            severity=RiskSeverity.LOW,
            code="unknown_nodes",
            title="Unresolved nodes in graph",
            description=(
                f"{len(unknown_nodes)} of {total} nodes could not be confidently typed "
                f"({ratio:.0%}). The prediction may be incomplete or inaccurate."
            ),
            suggestion=(
                "Ensure imports are explicit and variable names are descriptive. "
                "Dynamic imports (importlib) cannot be resolved statically."
            ),
        ))

    for node in graph.nodes:
        if node.confidence < CONFIDENCE_WARN_THRESHOLD:
            risks.append(Risk(
                category=RiskCategory.OBSERVABILITY,
                severity=RiskSeverity.LOW,
                code="low_confidence_node",
                title=f"Low-confidence detection: '{node.name}'",
                description=(
                    f"Node '{node.name}' was detected with {node.confidence:.0%} confidence. "
                    "The node type assignment may be incorrect."
                ),
                node_id=node.id,
                line_number=node.line_number,
                suggestion="Ensure imports are explicit and variable names follow conventions.",
            ))

    return risks


# ── Graph utilities ───────────────────────────────────────────────────────────

def _find_back_edges(graph: WorkflowGraph):
    visited: set[str] = set()
    rec_stack: set[str] = set()
    back_edges = []

    def dfs(node_id: str):
        visited.add(node_id)
        rec_stack.add(node_id)
        for edge in graph.outgoing_edges(node_id):
            if edge.to_node not in visited:
                dfs(edge.to_node)
            elif edge.to_node in rec_stack:
                back_edges.append(edge)
        rec_stack.discard(node_id)

    for node in graph.nodes:
        if node.id not in visited:
            dfs(node.id)

    return back_edges


def compute_confidence_score(
    graph: WorkflowGraph,
    parse_result: ParseResult,
) -> float:
    score = 1.0

    if graph.nodes:
        avg_node_conf = sum(n.confidence for n in graph.nodes) / len(graph.nodes)
        score *= avg_node_conf

    if graph.has_dynamic_routing:
        score *= 0.7

    unknown_ratio = sum(1 for n in graph.nodes if n.type == NodeType.UNKNOWN) / max(len(graph.nodes), 1)
    score *= (1 - unknown_ratio * 0.5)

    if parse_result.warnings:
        score *= max(0.6, 1.0 - 0.1 * len(parse_result.warnings))

    if graph.has_cycles:
        score *= 0.85

    return round(max(0.0, min(1.0, score)), 3)
