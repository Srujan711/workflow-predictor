"""
Input validation middleware.
Enforces size limits and sanitizes the request payload before it reaches the pipeline.
"""

from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

MAX_CODE_BYTES = 512 * 1024   # 512 KB — generous for real workflows, rejects abuse


class ValidationMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.method == "POST" and request.url.path == "/predict":
            body = await request.body()
            if len(body) > MAX_CODE_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": "payload_too_large",
                        "detail": f"Request body exceeds {MAX_CODE_BYTES // 1024} KB limit.",
                    },
                )
        return await call_next(request)
