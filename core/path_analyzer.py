"""
Path analyzer: WorkflowGraph → list[ExecutionPath] + PathSummary.

Walks all reachable paths from entry nodes using DFS with cycle detection.
Bounded: will not enumerate more than MAX_PATHS paths, and caps cycle traversal
at MAX_CYCLE_VISITS to handle loops without infinite recursion.
"""

from typing import Optional

from models.workflow_graph import WorkflowGraph, NodeType
from models.execution_path import ExecutionPath, PathStep, PathSummary

MAX_PATHS = 64              # cap on distinct paths enumerated
MAX_CYCLE_VISITS = 3        # max times a cycle node can be re-visited
MAX_PATH_LENGTH = 50        # safety cap on path length


def _reachable_from(graph: WorkflowGraph, start_ids: set[str]) -> set[str]:
    """BFS: return all node IDs reachable (following outgoing edges) from start_ids."""
    visited: set[str] = set()
    queue = list(start_ids)
    while queue:
        node_id = queue.pop()
        if node_id in visited:
            continue
        visited.add(node_id)
        for edge in graph.outgoing_edges(node_id):
            if edge.to_node not in visited:
                queue.append(edge.to_node)
    return visited


def analyze_paths(graph: WorkflowGraph) -> tuple[list[ExecutionPath], PathSummary]:
    """
    Entry point. Returns (paths, summary).
    If the graph is empty, returns empty paths and a zero summary.
    """
    if not graph.nodes:
        return [], _zero_summary()

    # Tool nodes with no incoming edges are leaf utilities, not pipeline entry points.
    # Build the seed set from non-tool entry nodes first.
    all_entry_nodes = graph.entry_nodes()
    non_tool_entries = [n for n in all_entry_nodes if n.type != NodeType.TOOL]
    seeds = non_tool_entries if non_tool_entries else all_entry_nodes

    # Find any non-tool node not reachable from the current seeds.
    # This handles cyclic subgraphs (e.g. supervisor→coder→reviewer→supervisor)
    # where back-edges cause every node to have an inbound edge, leaving the
    # subgraph unreachable from the seed set.
    reachable = _reachable_from(graph, {n.id for n in seeds})
    for node in graph.nodes:
        if node.type != NodeType.TOOL and node.id not in reachable:
            seeds.append(node)
            reachable |= _reachable_from(graph, {node.id})

    if not seeds:
        seeds = [max(graph.nodes, key=lambda n: len(graph.outgoing_edges(n.id)))]

    all_paths: list[ExecutionPath] = []

    for entry in seeds:
        paths = _dfs(graph, entry.id, [], 1.0, {}, all_paths)
        all_paths.extend(paths)
        if len(all_paths) >= MAX_PATHS:
            break

    # De-duplicate identical paths (same node sequence)
    seen: set[tuple] = set()
    unique_paths: list[ExecutionPath] = []
    for p in all_paths:
        key = tuple(p.node_ids)
        if key not in seen:
            seen.add(key)
            unique_paths.append(p)

    summary = _summarize(unique_paths, graph)
    return unique_paths, summary


def _dfs(
    graph: WorkflowGraph,
    node_id: str,
    current_path: list[PathStep],
    current_prob: float,
    visit_counts: dict[str, int],
    collected: list[ExecutionPath],
    inbound_edge_condition: Optional[str] = None,
    inbound_edge_probability: float = 1.0,
) -> list[ExecutionPath]:
    """
    DFS that enumerates execution paths.
    Returns a list of complete paths starting from node_id.

    edge_condition / edge_probability describe the edge that *led to* this node
    (i.e. they belong to the step being created here, not the outgoing edges).
    """
    if len(collected) >= MAX_PATHS:
        return []
    if len(current_path) >= MAX_PATH_LENGTH:
        return []

    node = graph.get_node(node_id)
    if not node:
        return []

    visit_counts = dict(visit_counts)  # copy to avoid mutation across branches
    visit_counts[node_id] = visit_counts.get(node_id, 0) + 1

    if visit_counts[node_id] > MAX_CYCLE_VISITS:
        return []

    # Build the step for this node — annotate with the inbound edge that led here
    step = PathStep(
        node_id=node_id,
        node_type=node.type.value,
        node_name=node.name,
        edge_condition=inbound_edge_condition,
        edge_probability=inbound_edge_probability,
    )
    new_path = current_path + [step]

    outgoing = graph.outgoing_edges(node_id)

    if not outgoing:
        # Terminal node — this path is complete
        return [ExecutionPath(
            steps=new_path,
            probability=current_prob,
            is_cycle=visit_counts.get(node_id, 0) > 1,
        )]

    result_paths: list[ExecutionPath] = []

    for edge in outgoing:
        if len(collected) + len(result_paths) >= MAX_PATHS:
            break

        child_paths = _dfs(
            graph,
            edge.to_node,
            new_path,
            current_prob * edge.probability,
            visit_counts,
            collected + result_paths,
            inbound_edge_condition=edge.condition,
            inbound_edge_probability=edge.probability,
        )
        result_paths.extend(child_paths)

    # If recursion bottomed out without producing paths (cycle hit visit limit),
    # record the current path as incomplete
    if not result_paths:
        result_paths.append(ExecutionPath(
            steps=new_path,
            probability=current_prob,
            is_cycle=True,
            cycle_entry_node=node_id,
        ))

    return result_paths


def _summarize(paths: list[ExecutionPath], graph: WorkflowGraph) -> PathSummary:
    if not paths:
        return _zero_summary()

    total_prob = sum(p.probability for p in paths)
    if total_prob == 0:
        total_prob = 1.0

    def weighted_avg(vals: list[float]) -> float:
        if not vals or not paths:
            return 0.0
        return sum(v * p.probability for v, p in zip(vals, paths)) / total_prob

    step_counts = [float(p.length) for p in paths]
    llm_counts = [float(p.llm_call_count) for p in paths]
    # Tool calls: sum the tool lists of each LLM node traversed in the path.
    # Tool nodes themselves are excluded from paths (they're leaf utilities),
    # but the LLM nodes that invoke them carry the tool list in their metadata.
    tool_counts = [float(_path_tool_call_count(p, graph)) for p in paths]

    has_unbounded = any(p.is_cycle and not _has_terminal(p, graph) for p in paths)

    return PathSummary(
        min_steps=int(min(p.length for p in paths)),
        max_steps=int(max(p.length for p in paths)),
        likely_steps=round(weighted_avg(step_counts), 1),
        min_llm_calls=int(min(p.llm_call_count for p in paths)),
        max_llm_calls=int(max(p.llm_call_count for p in paths)),
        likely_llm_calls=round(weighted_avg(llm_counts), 1),
        min_tool_calls=int(min(tool_counts)),
        max_tool_calls=int(max(tool_counts)),
        likely_tool_calls=round(weighted_avg(tool_counts), 1),
        path_count=len(paths),
        has_unbounded_paths=has_unbounded,
    )


def _path_tool_call_count(path: ExecutionPath, graph: WorkflowGraph) -> int:
    """Count tool invocations for a path via LLM nodes' tool lists."""
    count = 0
    for step in path.steps:
        if step.node_type == "llm":
            node = graph.get_node(step.node_id)
            if node:
                count += len(node.tools)
    return count


def _has_terminal(path: ExecutionPath, graph: WorkflowGraph) -> bool:
    """Check if the path ends at a terminal node."""
    if not path.steps:
        return False
    last_node_id = path.steps[-1].node_id
    return not bool(graph.outgoing_edges(last_node_id))


def _zero_summary() -> PathSummary:
    return PathSummary(
        min_steps=0, max_steps=0, likely_steps=0.0,
        min_llm_calls=0, max_llm_calls=0, likely_llm_calls=0.0,
        min_tool_calls=0, max_tool_calls=0, likely_tool_calls=0.0,
        path_count=0,
        has_unbounded_paths=False,
    )
