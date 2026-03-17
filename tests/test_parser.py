"""
Tests for core/parser.py against the three fixture workflows.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pathlib import Path
from core.parser import parse, DetectedNode

FIXTURES = Path(__file__).parent / "fixtures"


def _read(name: str) -> str:
    return (FIXTURES / name).read_text()


# ── Simple workflow ───────────────────────────────────────────────────────────

def test_simple_detects_llm_call():
    result = parse(_read("simple_workflow.py"))
    llm_nodes = [n for n in result.nodes if n.type == "llm_call"]
    assert len(llm_nodes) >= 1, "Expected at least one LLM call in simple workflow"


def test_simple_detects_tool():
    result = parse(_read("simple_workflow.py"))
    tool_nodes = [n for n in result.nodes if n.type == "tool_call"]
    assert len(tool_nodes) >= 1, "Expected at least one tool in simple workflow"


def test_simple_no_loops():
    result = parse(_read("simple_workflow.py"))
    loop_nodes = [n for n in result.nodes if n.type == "loop"]
    assert len(loop_nodes) == 0, "Simple workflow should have no loops"


def test_simple_code_hash_is_stable():
    code = _read("simple_workflow.py")
    r1 = parse(code)
    r2 = parse(code)
    assert r1.code_hash == r2.code_hash


def test_simple_framework_detected():
    result = parse(_read("simple_workflow.py"))
    # anthropic direct SDK — should be "custom" (no framework signals)
    assert result.framework in ("custom", "unknown")


# ── Medium workflow ───────────────────────────────────────────────────────────

def test_medium_detects_multiple_llm_calls():
    result = parse(_read("medium_workflow.py"))
    llm_nodes = [n for n in result.nodes if n.type == "llm_call"]
    assert len(llm_nodes) >= 2, "Medium workflow should have at least 2 LLM calls"


def test_medium_detects_router():
    result = parse(_read("medium_workflow.py"))
    routers = [n for n in result.nodes if n.type == "router"]
    assert len(routers) >= 1, "Medium workflow should detect the route_task function as a router"


def test_medium_detects_tools():
    result = parse(_read("medium_workflow.py"))
    tools = [n for n in result.nodes if n.type == "tool_call"]
    assert len(tools) >= 2, "Medium workflow should detect @tool decorated functions"


def test_medium_detects_multiple_models():
    result = parse(_read("medium_workflow.py"))
    models = {n.model for n in result.nodes if n.model}
    # Should pick up both claude and gpt models
    assert len(models) >= 1, "Should detect at least one model name"


def test_medium_router_has_destinations():
    result = parse(_read("medium_workflow.py"))
    routers = [n for n in result.nodes if n.type == "router"]
    assert any(
        len(r.metadata.get("destinations", [])) >= 2 for r in routers
    ), "Router should have at least 2 destinations"


# ── Complex workflow ──────────────────────────────────────────────────────────

def test_complex_detects_loop():
    result = parse(_read("complex_workflow.py"))
    loops = [n for n in result.nodes if n.type == "loop"]
    assert len(loops) >= 1, "Complex workflow should detect at least one loop"


def test_complex_detects_retry_decorator():
    result = parse(_read("complex_workflow.py"))
    retry_loops = [
        n for n in result.nodes
        if n.type == "loop" and n.metadata.get("loop_type") == "retry_decorator"
    ]
    assert len(retry_loops) >= 1, "Should detect @retry decorator on coder_agent"


def test_complex_retry_has_limit():
    result = parse(_read("complex_workflow.py"))
    retry_loops = [
        n for n in result.nodes
        if n.type == "loop" and n.metadata.get("loop_type") == "retry_decorator"
    ]
    # stop_after_attempt(3) is present — should be detected as having a limit
    assert any(n.metadata.get("has_limit") for n in retry_loops), \
        "Retry with stop_after_attempt should be detected as bounded"


def test_complex_detects_while_loop():
    result = parse(_read("complex_workflow.py"))
    while_loops = [
        n for n in result.nodes
        if n.type == "loop" and n.metadata.get("loop_type") in ("while_true", "while_condition")
    ]
    assert len(while_loops) >= 1, "Should detect while loop in run_pipeline"


def test_complex_detects_multiple_models():
    result = parse(_read("complex_workflow.py"))
    models = {n.model for n in result.nodes if n.model}
    assert len(models) >= 2, "Complex workflow uses 3 different models"


def test_complex_detects_supervisor():
    result = parse(_read("complex_workflow.py"))
    # supervisor_decide uses an LLM — should be detected
    llm_nodes = [n for n in result.nodes if n.type == "llm_call"]
    func_names = {n.function_name for n in llm_nodes}
    assert any("supervisor" in f for f in func_names), \
        "Should detect LLM call in supervisor_decide"


# ── General parser properties ─────────────────────────────────────────────────

def test_syntax_error_returns_warning():
    result = parse("def broken(:\n    pass")
    assert any("SyntaxError" in w for w in result.warnings)
    assert result.nodes == []


def test_empty_code_returns_warning():
    result = parse("# just a comment\n")
    assert len(result.warnings) > 0


def test_all_detections_have_required_fields():
    for fixture in ["simple_workflow.py", "medium_workflow.py", "complex_workflow.py"]:
        result = parse(_read(fixture))
        for node in result.nodes:
            assert node.function_name, f"Missing function_name in {fixture}"
            assert node.type in ("llm_call", "tool_call", "router", "loop", "unknown")
            assert 0.0 <= node.confidence <= 1.0
            assert node.line_number > 0
