"""
End-to-end pipeline tests: parse → graph → paths → risks → cost → prediction.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pathlib import Path
from core.parser import parse
from core.graph_builder import build_graph
from core.path_analyzer import analyze_paths
from core.risk_detector import detect_risks, compute_confidence_score
from core.cost_estimator import estimate_cost
from core.formatter import format_prediction

FIXTURES = Path(__file__).parent / "fixtures"


def _run_pipeline(name: str):
    code = (FIXTURES / name).read_text()
    parse_result = parse(code)
    graph = build_graph(parse_result)
    paths, summary = analyze_paths(graph)
    risks = detect_risks(graph, summary, parse_result)
    cost_estimate, network_calls = estimate_cost(graph, paths, summary)
    confidence = compute_confidence_score(graph, parse_result)
    prediction = format_prediction(
        parse_result=parse_result,
        graph=graph,
        summary=summary,
        risks=risks,
        cost_estimate=cost_estimate,
        network_calls=network_calls,
        confidence_score=confidence,
    )
    return prediction, parse_result, graph, paths, summary, risks


# ── Simple workflow ───────────────────────────────────────────────────────────

def test_simple_pipeline_completes():
    prediction, *_ = _run_pipeline("simple_workflow.py")
    assert prediction is not None
    assert prediction.code_hash


def test_simple_has_network_calls():
    prediction, *_ = _run_pipeline("simple_workflow.py")
    assert len(prediction.network_calls) >= 1


def test_simple_cost_estimate_non_negative():
    prediction, *_ = _run_pipeline("simple_workflow.py")
    ce = prediction.cost_estimate
    assert ce.min_cost_usd >= 0
    assert ce.max_cost_usd >= ce.min_cost_usd
    assert ce.likely_cost_usd >= 0


def test_simple_confidence_in_range():
    prediction, *_ = _run_pipeline("simple_workflow.py")
    assert 0.0 <= prediction.confidence_score <= 1.0


def test_simple_prediction_is_serializable():
    prediction, *_ = _run_pipeline("simple_workflow.py")
    data = prediction.model_dump()
    assert isinstance(data, dict)
    assert "nodes" in data
    assert "risks" in data
    assert "cost_estimate" in data


# ── Medium workflow ───────────────────────────────────────────────────────────

def test_medium_pipeline_completes():
    prediction, *_ = _run_pipeline("medium_workflow.py")
    assert prediction is not None


def test_medium_has_multiple_nodes():
    prediction, *_ = _run_pipeline("medium_workflow.py")
    assert len(prediction.nodes) >= 2


def test_medium_step_range_sensible():
    prediction, *_ = _run_pipeline("medium_workflow.py")
    sr = prediction.step_range
    assert sr.min >= 0
    assert sr.max >= sr.min
    assert sr.likely >= 0


def test_medium_llm_call_range_sensible():
    prediction, *_ = _run_pipeline("medium_workflow.py")
    lr = prediction.llm_call_range
    assert lr.max >= lr.min >= 0


# ── Complex workflow ──────────────────────────────────────────────────────────

def test_complex_pipeline_completes():
    prediction, *_ = _run_pipeline("complex_workflow.py")
    assert prediction is not None


def test_complex_has_risks():
    prediction, *_ = _run_pipeline("complex_workflow.py")
    # Complex workflow has loops — expect at least one risk flag
    assert len(prediction.risks) >= 1


def test_complex_risk_codes_are_known():
    prediction, *_ = _run_pipeline("complex_workflow.py")
    known_codes = {
        "unbounded_loop", "missing_exit", "dynamic_routing",
        "high_cost_path", "no_error_handling", "unbounded_retry",
        "unknown_nodes", "low_confidence_node", "implicit_cycle",
        "no_terminal_node",
    }
    for risk in prediction.risks:
        assert risk.code in known_codes, f"Unknown risk code: {risk.code}"


def test_complex_has_cycles_flag():
    prediction, *_ = _run_pipeline("complex_workflow.py")
    # Should detect cycles from the while loop
    assert prediction.has_cycles or any(
        n.type == "loop" for n in prediction.nodes
    )


def test_complex_cost_range_reflects_expensive_models():
    prediction, *_ = _run_pipeline("complex_workflow.py")
    ce = prediction.cost_estimate
    # claude-opus + gpt-4o are expensive; even at minimum should be non-trivial
    assert ce.max_cost_usd > 0


def test_complex_network_calls_include_llm():
    prediction, *_ = _run_pipeline("complex_workflow.py")
    llm_calls = [c for c in prediction.network_calls if c.call_type == "llm_api"]
    assert len(llm_calls) >= 1


# ── Cross-workflow properties ─────────────────────────────────────────────────

def test_all_node_types_valid():
    valid_types = {"llm", "tool", "router", "human", "loop", "unknown"}
    for fixture in ["simple_workflow.py", "medium_workflow.py", "complex_workflow.py"]:
        prediction, *_ = _run_pipeline(fixture)
        for node in prediction.nodes:
            assert node.type in valid_types, f"Invalid type '{node.type}' in {fixture}"


def test_all_risk_severities_valid():
    valid = {"low", "medium", "high", "critical"}
    for fixture in ["simple_workflow.py", "medium_workflow.py", "complex_workflow.py"]:
        prediction, *_ = _run_pipeline(fixture)
        for risk in prediction.risks:
            assert risk.severity in valid


def test_edge_probabilities_in_range():
    for fixture in ["simple_workflow.py", "medium_workflow.py", "complex_workflow.py"]:
        prediction, *_ = _run_pipeline(fixture)
        for edge in prediction.edges:
            assert 0.0 <= edge.probability <= 1.0, f"Bad probability in {fixture}"
