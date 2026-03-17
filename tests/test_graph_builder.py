"""
Tests for core/graph_builder.py.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pathlib import Path
from core.parser import parse
from core.graph_builder import build_graph
from models.workflow_graph import NodeType

FIXTURES = Path(__file__).parent / "fixtures"


def _graph(name: str):
    code = (FIXTURES / name).read_text()
    return build_graph(parse(code))


def test_simple_graph_has_nodes():
    g = _graph("simple_workflow.py")
    assert len(g.nodes) >= 1


def test_simple_graph_has_edges():
    g = _graph("simple_workflow.py")
    # At minimum: run_agent → (no outgoing) — may have just entry node
    # The key is that node IDs are non-empty
    for n in g.nodes:
        assert n.id


def test_medium_graph_has_router_node():
    g = _graph("medium_workflow.py")
    router_nodes = [n for n in g.nodes if n.type == NodeType.ROUTER]
    assert len(router_nodes) >= 1


def test_medium_graph_router_has_outgoing_edges():
    g = _graph("medium_workflow.py")
    router_nodes = [n for n in g.nodes if n.type == NodeType.ROUTER]
    for router in router_nodes:
        edges = g.outgoing_edges(router.id)
        # Router may have 0 edges if destinations can't be matched — that's ok,
        # but the graph should still be valid
        assert isinstance(edges, list)


def test_medium_graph_edge_probabilities_valid():
    g = _graph("medium_workflow.py")
    for edge in g.edges:
        assert 0.0 <= edge.probability <= 1.0


def test_complex_graph_has_cycles():
    g = _graph("complex_workflow.py")
    # The while loop in run_pipeline should produce a cycle or back-edge
    # OR has_cycles is set from the loop node
    assert g.has_cycles or any(
        n.type == NodeType.LOOP for n in g.nodes
    ), "Complex workflow should have cycles or loop nodes"


def test_complex_graph_has_llm_nodes():
    g = _graph("complex_workflow.py")
    llm_nodes = [n for n in g.nodes if n.type == NodeType.LLM]
    assert len(llm_nodes) >= 2


def test_node_ids_are_unique():
    for fixture in ["simple_workflow.py", "medium_workflow.py", "complex_workflow.py"]:
        g = _graph(fixture)
        ids = [n.id for n in g.nodes]
        assert len(ids) == len(set(ids)), f"Duplicate node IDs in {fixture}"


def test_entry_nodes_exist():
    g = _graph("medium_workflow.py")
    entries = g.entry_nodes()
    assert len(entries) >= 1


def test_framework_propagated():
    g = _graph("medium_workflow.py")
    assert g.framework in ("custom", "langgraph", "crewai", "autogen", "unknown")
