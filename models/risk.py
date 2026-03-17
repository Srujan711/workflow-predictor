"""
Risk flag schema for workflow analysis.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class RiskSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RiskCategory(str, Enum):
    LOOP = "loop"
    ROUTING = "routing"
    COST = "cost"
    RELIABILITY = "reliability"
    OBSERVABILITY = "observability"


@dataclass
class Risk:
    category: RiskCategory
    severity: RiskSeverity
    code: str               # machine-readable slug, e.g. "unbounded_loop"
    title: str              # short human title
    description: str        # full explanation
    node_id: Optional[str] = None
    line_number: Optional[int] = None
    suggestion: Optional[str] = None
