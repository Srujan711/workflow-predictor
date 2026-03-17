"""
Representation of a single possible execution path through the workflow graph.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PathStep:
    node_id: str
    node_type: str
    node_name: str
    edge_condition: Optional[str] = None   # condition that led here
    edge_probability: float = 1.0


@dataclass
class ExecutionPath:
    steps: list[PathStep] = field(default_factory=list)
    probability: float = 1.0        # product of edge probabilities along this path
    is_cycle: bool = False          # does this path loop?
    cycle_entry_node: Optional[str] = None

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def llm_call_count(self) -> int:
        return sum(1 for s in self.steps if s.node_type == "llm")

    @property
    def tool_call_count(self) -> int:
        return sum(1 for s in self.steps if s.node_type == "tool")

    @property
    def node_ids(self) -> list[str]:
        return [s.node_id for s in self.steps]


@dataclass
class PathSummary:
    """Aggregated stats across all enumerated execution paths."""
    min_steps: int
    max_steps: int
    likely_steps: float             # probability-weighted average
    min_llm_calls: int
    max_llm_calls: int
    likely_llm_calls: float
    min_tool_calls: int
    max_tool_calls: int
    likely_tool_calls: float
    path_count: int
    has_unbounded_paths: bool       # True if any path has no terminal node
