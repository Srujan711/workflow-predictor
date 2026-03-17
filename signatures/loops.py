"""
Loop and retry detection patterns.

Identifies constructs that can cause repeated execution:
  - while True / while <condition> loops
  - recursive function calls
  - retry decorators (tenacity, backoff, stamina, etc.)
  - for loops over agent steps
  - edges that point back to earlier nodes (detected in graph_builder, flagged here)
"""

from dataclasses import dataclass


@dataclass
class RetryLibraryPattern:
    """A known retry/backoff library and the decorators it provides."""
    import_name: str
    decorator_names: list[str]
    has_attempt_limit: bool     # does it have a max attempts parameter?
    attempt_kwarg: str          # the kwarg name for max attempts


RETRY_LIBRARY_PATTERNS: list[RetryLibraryPattern] = [
    RetryLibraryPattern(
        import_name="tenacity",
        decorator_names=["retry"],
        has_attempt_limit=True,
        attempt_kwarg="stop",   # stop=stop_after_attempt(N)
    ),
    RetryLibraryPattern(
        import_name="backoff",
        decorator_names=["on_exception", "on_predicate"],
        has_attempt_limit=True,
        attempt_kwarg="max_tries",
    ),
    RetryLibraryPattern(
        import_name="stamina",
        decorator_names=["retry"],
        has_attempt_limit=True,
        attempt_kwarg="attempts",
    ),
    RetryLibraryPattern(
        import_name="retry",          # the `retry` package
        decorator_names=["retry"],
        has_attempt_limit=True,
        attempt_kwarg="tries",
    ),
    RetryLibraryPattern(
        import_name="functools",
        decorator_names=["lru_cache", "cache"],  # not retry but causes repeated calls
        has_attempt_limit=False,
        attempt_kwarg="",
    ),
]

# Variable names commonly used as loop counters / iteration limits
ITERATION_COUNTER_HINTS: list[str] = [
    "iteration", "iterations", "attempt", "attempts",
    "retry_count", "retries", "step", "steps", "turn", "turns",
    "i", "n", "count",
]

# Variable names for max-iteration guards
MAX_ITERATION_HINTS: list[str] = [
    "max_iterations", "max_attempts", "max_retries", "max_steps",
    "max_turns", "limit", "max_iter", "num_iterations",
]

# Condition patterns that indicate a bounded loop
BOUNDED_LOOP_PATTERNS: list[str] = [
    "< max_",
    "<= max_",
    "< limit",
    "<= limit",
    "< num_",
    "<= num_",
    "attempts <",
    "retries <",
    "iteration <",
    "step <",
]

# Condition patterns that indicate an UNBOUNDED loop (risky)
UNBOUNDED_LOOP_PATTERNS: list[str] = [
    "while True",
    "while 1",
    "while true",
]


def classify_loop(
    is_while_true: bool,
    has_break: bool,
    has_max_guard: bool,
    has_retry_decorator: bool,
    retry_has_limit: bool,
) -> tuple[str, float]:
    """
    Classify a loop construct and return (risk_level, confidence).

    risk_level: "safe" | "bounded" | "unbounded" | "unknown"
    confidence: 0.0–1.0
    """
    if has_retry_decorator:
        if retry_has_limit:
            return ("bounded", 0.9)
        else:
            return ("unbounded", 0.85)

    if is_while_true:
        if has_break and has_max_guard:
            return ("bounded", 0.8)
        elif has_break:
            return ("bounded", 0.6)   # break exists but guard unclear
        else:
            return ("unbounded", 0.9)

    if has_max_guard:
        return ("bounded", 0.75)

    return ("unknown", 0.4)
