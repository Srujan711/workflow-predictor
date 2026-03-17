"""
POST /predict endpoint.

Accepts raw Python source code, runs it through the full pipeline,
and returns a Prediction JSON response.
"""

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.parser import parse
from core.graph_builder import build_graph
from core.path_analyzer import analyze_paths
from core.risk_detector import detect_risks, compute_confidence_score
from core.cost_estimator import estimate_cost
from core.formatter import format_prediction
from models.prediction import Prediction
from storage.predictions import save_prediction

logger = logging.getLogger(__name__)

router = APIRouter()


class PredictRequest(BaseModel):
    code: str = Field(
        ...,
        min_length=10,
        description="Raw Python source code of the agentic workflow to analyze.",
    )
    save: bool = Field(
        default=True,
        description="Whether to persist this prediction to the database.",
    )


@router.post("/predict", response_model=Prediction)
async def predict(request: PredictRequest) -> Prediction:
    try:
        parse_result = parse(request.code)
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

        if request.save:
            try:
                await save_prediction(prediction)
            except Exception as e:
                logger.warning("Storage failed: %s", e)

        return prediction

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction pipeline failed: {str(e)}",
        )
