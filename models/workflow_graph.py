"""
Internal graph representation of a parsed workflow.
This is NOT a LangGraph — it's a lightweight, framework-agnostic model
used for path analysis and risk detection.
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class NodeType(str, Enum):
    LLM = "llm"
    TOOL = "tool"
    ROUTER = "router"
    HUMAN = "human"
    LOOP = "loop"
    UNKNOWN = "unknown"


@dataclass
class WorkflowNode:
    id: str
    type: NodeType
    name: str
    tools: list[str] = field(default_factory=list)
    model: Optional[str] = None
    line_number: Optional[int] = None
    confidence: float = 1.0          # how confident we are this node is correctly typed
    metadata: dict = field(default_factory=dict)


@dataclass
class WorkflowEdge:
    from_node: str
    to_node: str
    condition: Optional[str] = None  # what triggers this edge (e.g. "result == 'retry'")
    probability: float = 0.7         # estimated likelihood this edge fires


@dataclass
class WorkflowGraph:
    nodes: list[WorkflowNode] = field(default_factory=list)
    edges: list[WorkflowEdge] = field(default_factory=list)
    framework: str = "unknown"       # "langgraph" | "crewai" | "custom" | "unknown"
    has_dynamic_routing: bool = False
    has_cycles: bool = False

    def get_node(self, node_id: str) -> Optional[WorkflowNode]:
        for n in self.nodes:
            if n.id == node_id:
                return n
        return None

    def successors(self, node_id: str) -> list[WorkflowNode]:
        result = []
        for edge in self.edges:
            if edge.from_node == node_id:
                node = self.get_node(edge.to_node)
                if node:
                    result.append(node)
        return result

    def predecessors(self, node_id: str) -> list[WorkflowNode]:
        result = []
        for edge in self.edges:
            if edge.to_node == node_id:
                node = self.get_node(edge.from_node)
                if node:
                    result.append(node)
        return result

    def outgoing_edges(self, node_id: str) -> list[WorkflowEdge]:
        return [e for e in self.edges if e.from_node == node_id]

    def entry_nodes(self) -> list[WorkflowNode]:
        """Nodes with no incoming edges."""
        targets = {e.to_node for e in self.edges}
        return [n for n in self.nodes if n.id not in targets]

    def terminal_nodes(self) -> list[WorkflowNode]:
        """Nodes with no outgoing edges."""
        sources = {e.from_node for e in self.edges}
        return [n for n in self.nodes if n.id not in sources]

    def has_back_edge(self) -> bool:
        """Detect cycles via DFS."""
        visited: set[str] = set()
        rec_stack: set[str] = set()

        def dfs(node_id: str) -> bool:
            visited.add(node_id)
            rec_stack.add(node_id)
            for edge in self.outgoing_edges(node_id):
                if edge.to_node not in visited:
                    if dfs(edge.to_node):
                        return True
                elif edge.to_node in rec_stack:
                    return True
            rec_stack.discard(node_id)
            return False

        for node in self.nodes:
            if node.id not in visited:
                if dfs(node.id):
                    return True
        return False
