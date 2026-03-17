"""
Routing detection patterns.

Identifies functions that act as conditional routers in agent workflows:
  - return different string literals based on conditions
  - dictionary-based dispatch
  - conditional assignments that determine next node
"""

from dataclasses import dataclass


@dataclass
class RoutingPattern:
    """Describes a shape of routing logic."""
    name: str
    description: str
    min_branches: int   # minimum distinct return paths to qualify


# Named routing shapes to detect
ROUTING_PATTERNS: list[RoutingPattern] = [
    RoutingPattern(
        name="if_elif_return",
        description="if/elif/else chain returning string literals (classic router)",
        min_branches=2,
    ),
    RoutingPattern(
        name="dict_dispatch",
        description="dictionary mapping keys to callables or node names",
        min_branches=2,
    ),
    RoutingPattern(
        name="match_statement",
        description="Python 3.10+ match/case returning node names",
        min_branches=2,
    ),
    RoutingPattern(
        name="conditional_expression",
        description="ternary expression that picks between two string literals",
        min_branches=2,
    ),
]

# String values that are strong signals for node/edge names
# (short, snake_case, no spaces, not a URL or path)
NODE_NAME_HINTS: list[str] = [
    "agent", "node", "step", "router", "supervisor", "worker",
    "researcher", "writer", "coder", "reviewer", "planner",
    "executor", "validator", "critic", "tool", "human", "end",
    "done", "retry", "start", "finish", "complete",
]

# Return values that are definitive terminal nodes
TERMINAL_NODE_NAMES: set[str] = {
    "end", "done", "finish", "complete", "stop", "__end__",
    "terminal", "exit", "final",
}

# Max string length to consider as a node name (vs. a long message)
MAX_NODE_NAME_LENGTH = 64


def looks_like_node_name(s: str) -> bool:
    """
    Heuristic: does this string look like a node/edge name?
    True for short, identifier-like strings (no spaces or short with spaces).
    """
    if not s or len(s) > MAX_NODE_NAME_LENGTH:
        return False
    # Pure identifiers are strong signals
    if s.replace("_", "").replace("-", "").isalnum():
        return True
    # Allow single-space phrases like "human review"
    words = s.lower().split()
    if len(words) <= 3 and all(w.isalpha() for w in words):
        return True
    return False


def is_terminal(name: str) -> bool:
    return name.lower() in TERMINAL_NODE_NAMES


def get_routing_confidence(branch_count: int, all_strings: bool) -> float:
    """
    Estimate confidence that a function is a router based on detection signals.

    branch_count: number of distinct return string values found
    all_strings:  True if every return statement returns a string literal
    """
    if branch_count < 2:
        return 0.0
    base = 0.5
    if all_strings:
        base += 0.25
    if branch_count >= 3:
        base += 0.1
    if branch_count >= 5:
        base += 0.1
    return min(base, 0.95)
