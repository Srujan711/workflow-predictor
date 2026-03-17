"""
Graph builder: converts DetectedNode list → WorkflowGraph.

Strategy:
  1. Deduplicate detections — multiple detections in the same function get merged
     into a single WorkflowNode representing that function's role.
  2. Infer edges from:
     a. function call order within the source (sequential flow)
     b. router destinations (conditional branches)
     c. loop back-edges (retry / while loops)
  3. Assign edge probabilities based on edge type.
"""

from collections import defaultdict
from typing import Optional

from core.parser import DetectedNode, ParseResult
from models.workflow_graph import WorkflowGraph, WorkflowNode, WorkflowEdge, NodeType


# ── Node type precedence (highest wins when merging) ─────────────────────────
# A function detected as both llm_call and tool_call → llm_call wins
NODE_TYPE_PRIORITY = {
    "router": 5,
    "llm_call": 4,
    "tool_call": 3,
    "loop": 2,
    "unknown": 1,
}

NODE_TYPE_MAP: dict[str, NodeType] = {
    "llm_call": NodeType.LLM,
    "tool_call": NodeType.TOOL,
    "router": NodeType.ROUTER,
    "loop": NodeType.LOOP,
    "unknown": NodeType.UNKNOWN,
}

# Edge probabilities by edge type
PROB_SEQUENTIAL = 0.9      # normal flow from one function to the next
PROB_CONDITIONAL = 0.5     # one branch of a conditional router
PROB_LOOP_BACK = 0.3       # retry / loop-back edge
PROB_ERROR = 0.1           # error / exception path


def build_graph(parse_result: ParseResult) -> WorkflowGraph:
    """
    Entry point: parse result → WorkflowGraph.
    """
    graph = WorkflowGraph(framework=parse_result.framework)

    if not parse_result.nodes:
        return graph

    # ── Step 1: group detections by function name ──
    by_function: dict[str, list[DetectedNode]] = defaultdict(list)
    for dn in parse_result.nodes:
        by_function[dn.function_name].append(dn)

    # ── Step 2: build one WorkflowNode per function ──
    # Preserve function encounter order for sequential edge inference
    func_order: list[str] = []
    seen_funcs: set[str] = set()
    for dn in parse_result.nodes:
        if dn.function_name not in seen_funcs:
            func_order.append(dn.function_name)
            seen_funcs.add(dn.function_name)

    func_to_node: dict[str, WorkflowNode] = {}
    for func_name in func_order:
        detections = by_function[func_name]
        node = _merge_detections(func_name, detections)
        func_to_node[func_name] = node
        graph.nodes.append(node)

    # ── Step 3: infer edges ──
    _add_sequential_edges(graph, func_order, func_to_node)
    _add_router_edges(graph, by_function, func_to_node)
    _add_loop_edges(graph, by_function, func_to_node)

    # ── Step 4: detect graph properties ──
    graph.has_cycles = graph.has_back_edge()
    graph.has_dynamic_routing = _has_dynamic_routing(by_function)

    return graph


# ── Node merging ──────────────────────────────────────────────────────────────

def _merge_detections(func_name: str, detections: list[DetectedNode]) -> WorkflowNode:
    """
    Merge multiple detections for the same function into one WorkflowNode.
    The dominant type (highest priority) wins.
    """
    # Pick the highest-priority type
    best = max(detections, key=lambda d: NODE_TYPE_PRIORITY.get(d.type, 0))

    # Collect all tools mentioned across detections
    all_tools: list[str] = []
    for d in detections:
        all_tools.extend(d.tools)

    # Collect first model found
    model = next((d.model for d in detections if d.model), None)

    # Average confidence of all detections (weighted toward highest)
    avg_confidence = sum(d.confidence for d in detections) / len(detections)

    # Collect line numbers for metadata
    line_numbers = sorted({d.line_number for d in detections})

    # Aggregate metadata
    merged_meta: dict = {}
    for d in detections:
        merged_meta.update(d.metadata)
    merged_meta["all_line_numbers"] = line_numbers
    merged_meta["detection_count"] = len(detections)

    return WorkflowNode(
        id=func_name,
        type=NODE_TYPE_MAP.get(best.type, NodeType.UNKNOWN),
        name=func_name,
        tools=list(set(all_tools)),
        model=model,
        line_number=best.line_number,
        confidence=round(avg_confidence, 3),
        metadata=merged_meta,
    )


# ── Edge inference ────────────────────────────────────────────────────────────

def _add_sequential_edges(
    graph: WorkflowGraph,
    func_order: list[str],
    func_to_node: dict[str, WorkflowNode],
):
    """
    Add edges between functions in encounter order.
    Skips tool functions (they are called BY LLM nodes, not chained in sequence).
    """
    non_tool_funcs = [
        f for f in func_order
        if func_to_node[f].type != NodeType.TOOL
    ]

    for i in range(len(non_tool_funcs) - 1):
        src = non_tool_funcs[i]
        dst = non_tool_funcs[i + 1]
        src_node = func_to_node[src]
        dst_node = func_to_node[dst]

        # Don't add sequential edge FROM router — it gets conditional edges instead
        if src_node.type == NodeType.ROUTER:
            continue

        graph.edges.append(WorkflowEdge(
            from_node=src,
            to_node=dst,
            condition=None,
            probability=PROB_SEQUENTIAL,
        ))


def _add_router_edges(
    graph: WorkflowGraph,
    by_function: dict[str, list[DetectedNode]],
    func_to_node: dict[str, WorkflowNode],
):
    """
    For each router node, add conditional edges to its detected destinations.
    Destinations are matched against known node names in the graph.
    """
    known_node_ids = {n.id for n in graph.nodes}

    for func_name, detections in by_function.items():
        node = func_to_node.get(func_name)
        if not node or node.type != NodeType.ROUTER:
            continue

        router_detections = [d for d in detections if d.type == "router"]
        if not router_detections:
            continue

        # Collect all possible destinations across all router detections
        all_destinations: set[str] = set()
        for rd in router_detections:
            dests = rd.metadata.get("destinations", [])
            all_destinations.update(dests)

        # Match destinations to actual node IDs (by name similarity)
        matched_destinations = _match_destinations(all_destinations, known_node_ids)

        if not matched_destinations:
            # Dynamic routing — mark graph and add unknown edge
            graph.has_dynamic_routing = True
            continue

        # Distribute probability evenly so all branches from this router sum to ≤ 1.0.
        # Terminal branches (e.g. "done", "end") are less likely to fire on any given
        # iteration, so they get half the weight of non-terminal branches.
        terminal_dests = {d for d in matched_destinations if d in _terminal_node_ids(graph)}
        non_terminal = matched_destinations - terminal_dests

        # Weight: non-terminal branches each get 1.0 unit, terminal branches 0.5 units.
        total_weight = len(non_terminal) * 1.0 + len(terminal_dests) * 0.5
        if total_weight == 0:
            total_weight = 1.0

        for dest in matched_destinations:
            weight = 1.0 if dest not in terminal_dests else 0.5
            prob = round(weight / total_weight, 3)
            graph.edges.append(WorkflowEdge(
                from_node=func_name,
                to_node=dest,
                condition=f"route == '{dest}'",
                probability=prob,
            ))


def _add_loop_edges(
    graph: WorkflowGraph,
    by_function: dict[str, list[DetectedNode]],
    func_to_node: dict[str, WorkflowNode],
):
    """
    For loop nodes, add a back-edge to the previous node in the graph.
    This represents the retry/re-entry path.
    """
    for func_name, detections in by_function.items():
        loop_detections = [d for d in detections if d.type == "loop"]
        if not loop_detections:
            continue

        # Find a predecessor to loop back to
        preds = graph.predecessors(func_name)
        if preds:
            target = preds[0]
            # Only add back-edge if it doesn't already exist
            existing = any(
                e.from_node == func_name and e.to_node == target.id
                for e in graph.edges
            )
            if not existing:
                graph.edges.append(WorkflowEdge(
                    from_node=func_name,
                    to_node=target.id,
                    condition="retry",
                    probability=PROB_LOOP_BACK,
                ))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _match_destinations(
    destination_strings: set[str],
    node_ids: set[str],
) -> set[str]:
    """
    Match router return strings to actual node IDs.
    Tries exact match, then substring match.
    """
    matched: set[str] = set()
    for dest in destination_strings:
        dest_lower = dest.lower()
        # Exact match
        if dest in node_ids:
            matched.add(dest)
            continue
        # Substring: "researcher" matches "researcher_agent"
        for nid in node_ids:
            if dest_lower in nid.lower() or nid.lower() in dest_lower:
                matched.add(nid)
                break
    return matched


def _terminal_node_ids(graph: WorkflowGraph) -> set[str]:
    return {n.id for n in graph.terminal_nodes()}


def _has_dynamic_routing(by_function: dict[str, list[DetectedNode]]) -> bool:
    """True if any router node has no resolvable destinations."""
    for detections in by_function.values():
        for d in detections:
            if d.type == "router":
                dests = d.metadata.get("destinations", [])
                if not dests:
                    return True
    return False
