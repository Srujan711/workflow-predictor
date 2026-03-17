"""
Final prediction schema — what the API returns.
"""

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class NodeTypeLiteral(str, Enum):
    LLM = "llm"
    TOOL = "tool"
    ROUTER = "router"
    HUMAN = "human"
    LOOP = "loop"
    UNKNOWN = "unknown"


class RiskSeverityLiteral(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PredictedNode(BaseModel):
    id: str
    name: str
    type: NodeTypeLiteral
    model: Optional[str] = None
    tools: list[str] = Field(default_factory=list)
    line_number: Optional[int] = None
    confidence: float = Field(ge=0.0, le=1.0)


class PredictedEdge(BaseModel):
    from_node: str
    to_node: str
    condition: Optional[str] = None
    probability: float = Field(ge=0.0, le=1.0)


class StepRange(BaseModel):
    min: int
    max: int
    likely: float


class NetworkCall(BaseModel):
    """Represents a single outbound network/API call the workflow will make."""
    node_id: str
    node_name: str
    call_type: str          # "llm_api" | "tool_http" | "tool_db" | "tool_file" | "tool_subprocess"
    target: str             # model name, URL pattern, or description
    estimated_latency_ms: Optional[float] = None


class CostEstimate(BaseModel):
    min_tokens: int
    max_tokens: int
    likely_tokens: float
    min_cost_usd: float
    max_cost_usd: float
    likely_cost_usd: float
    currency: str = "USD"
    assumptions: list[str] = Field(default_factory=list)


class RiskFlag(BaseModel):
    category: str
    severity: RiskSeverityLiteral
    code: str
    title: str
    description: str
    node_id: Optional[str] = None
    line_number: Optional[int] = None
    suggestion: Optional[str] = None


class Prediction(BaseModel):
    """Top-level prediction response returned by POST /predict."""

    # Identity
    code_hash: str
    framework_detected: str     # "langgraph" | "crewai" | "custom" | "unknown"

    # Graph
    nodes: list[PredictedNode]
    edges: list[PredictedEdge]

    # Execution profile
    step_range: StepRange
    llm_call_range: StepRange
    tool_call_range: StepRange
    network_calls: list[NetworkCall]

    # Risk
    risks: list[RiskFlag]

    # Cost
    cost_estimate: CostEstimate

    # Meta
    confidence_score: float = Field(ge=0.0, le=1.0)
    has_dynamic_routing: bool
    has_cycles: bool
    warnings: list[str] = Field(default_factory=list)
