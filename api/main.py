"""
FastAPI application entry point.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.middleware.validation import ValidationMiddleware
from api.routes import health, predict
from storage.predictions import init_pool, close_pool


@asynccontextmanager
async def lifespan(_app):
    try:
        await init_pool()
    except Exception:
        # Don't crash startup if Postgres is unavailable
        pass
    yield
    await close_pool()


app = FastAPI(
    lifespan=lifespan,
    title="Workflow Predictor",
    description=(
        "You wouldn't deploy code without knowing what database queries it runs. "
        "Why deploy an agent without knowing what LLM calls it makes?"
    ),
    version="0.1.0",
)

# Middleware
app.add_middleware(ValidationMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Routes
app.include_router(health.router)
app.include_router(predict.router)
